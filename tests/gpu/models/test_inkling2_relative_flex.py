#!/usr/bin/env python
"""Inkling 2 on ``inkling2_relative_flex``: the tiny model's logits and parameter gradients match the eager path on a
batch whose rows outrun the sliding window and the relative extent and one of which is left-padded, at 48 and at 300
tokens; a packed row of three documents scores each document as that document alone, in its logits and its gradients;
the tiny Inkling-2-Mini, whose looped layers run three times, does both at 48 tokens;
one Inkling-2-Small attention call at 8,192 tokens runs forward and backward faster and in less memory than eager; and
at 2,048 tokens its bf16 gradients are no further from the fp64 eager attention's than the bf16 eager attention's."""

import time

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling

from halo.kernels import attention_layouts
from halo.kernels.attention_layouts import (
    _t12_1d_kernel,
    _t12_2d_kernel,
    apply_attention_sink,
    coalesce_backward_middle_axes,
    supports_sink_apply,
    to_contiguous_middle_axes,
)
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
    warm_inkling2_relative_flex_kernels,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
# Past the tiny config's 16-token window and relative extent.
LENGTH = 48
# Past FlexAttention's 128-token tile, where a row's block mask has partial, full and empty blocks.
SEVERAL_TILES = 300
DOCUMENTS = (20, 33, 11)
TOLERANCE = 2e-4


def _model(family: str = "inkling2_text"):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    excite_messages(model)
    return model.to(DEV)


def _use(model, attn_implementation: str) -> None:
    model.config._attn_implementation = attn_implementation


def _forward_backward(model, input_ids, **kwargs):
    model.zero_grad(set_to_none=True)
    logits = model(input_ids=input_ids, use_cache=False, **kwargs).logits
    mask = kwargs.get("attention_mask")
    weights = torch.ones_like(logits[..., 0]) if mask is None else mask.to(logits.dtype)
    (logits.float().square().mean(-1) * weights).sum().backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    return logits.detach(), grads


def _max_gap(a: dict, b: dict) -> tuple[str, float]:
    assert a.keys() == b.keys(), sorted(a.keys() ^ b.keys())
    gaps = {name: ((a[name] - b[name]).abs().max() / b[name].abs().max().clamp(min=1e-6)).item() for name in a}
    worst = max(gaps, key=gaps.get)
    return worst, gaps[worst]


def check_matches_eager(length: int = LENGTH, family: str = "inkling2_text") -> None:
    model = _model(family)
    generator = torch.Generator(device=DEV).manual_seed(1)
    input_ids = torch.randint(3, model.config.vocab_size, (2, length), device=DEV, generator=generator)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :7] = 0
    _use(model, "eager")
    eager_logits, eager_grads = _forward_backward(model, input_ids, attention_mask=attention_mask)
    _use(model, INKLING2_RELATIVE_FLEX)
    flex_logits, flex_grads = _forward_backward(model, input_ids, attention_mask=attention_mask)
    real = attention_mask.bool()
    gap = ((flex_logits - eager_logits)[real].abs().max() / eager_logits[real].abs().max()).item()
    name, grad_gap = _max_gap(flex_grads, eager_grads)
    log(f"  logits gap {gap:.2e}, worst gradient gap {grad_gap:.2e} ({name})")
    assert gap < TOLERANCE, f"logits differ from eager by {gap:.2e}"
    assert grad_gap < TOLERANCE, f"{name} gradient differs from eager by {grad_gap:.2e}"


def check_packed_documents_stay_apart(family: str = "inkling2_text") -> None:
    model = _model(family)
    _use(model, INKLING2_RELATIVE_FLEX)
    generator = torch.Generator(device=DEV).manual_seed(2)
    documents = [torch.randint(3, model.config.vocab_size, (1, n), device=DEV, generator=generator) for n in DOCUMENTS]
    position_ids = torch.cat([torch.arange(n, device=DEV) for n in DOCUMENTS]).unsqueeze(0)
    packed_logits, packed_grads = _forward_backward(model, torch.cat(documents, dim=1), position_ids=position_ids)

    alone_logits, alone_grads = [], {}
    for document in documents:
        logits, grads = _forward_backward(model, document)
        alone_logits.append(logits)
        for name, grad in grads.items():
            alone_grads[name] = alone_grads.get(name, 0) + grad
    alone = torch.cat(alone_logits, dim=1)
    gap = ((packed_logits - alone).abs().max() / alone.abs().max()).item()
    name, grad_gap = _max_gap(packed_grads, alone_grads)
    log(f"  packed vs alone: logits gap {gap:.2e}, worst gradient gap {grad_gap:.2e} ({name})")
    assert gap < TOLERANCE, f"a packed document's logits differ from the document alone by {gap:.2e}"
    assert grad_gap < TOLERANCE, (
        f"{name} gradient of the packed row differs from the documents alone by {grad_gap:.2e}"
    )


class _Layer(torch.nn.Module):
    num_key_value_groups = 6
    training = True


def _eager_attention(query, key, value, relative, sinks) -> torch.Tensor:
    """The eager path of one full-attention call: the dense relative bias gathered per distance, under a causal
    mask. Returns ``[B, Q, H, D]``."""
    length, extent = query.shape[2], relative.shape[-1]
    positions = torch.arange(length, device=query.device)
    distance = positions[:, None] - positions[None, :]
    index = distance.clamp(0, extent - 1)[None, None].expand(1, query.shape[1], -1, -1)
    bias = relative.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)
    causal = torch.full((length, length), float("-inf"), device=query.device, dtype=query.dtype).triu(1)[None, None]
    out, _ = inkling2_modeling.eager_attention_forward(
        _Layer(), query, key, value, causal, scaling=query.shape[-1] ** -0.5, position_bias=bias, sinks=sinks
    )
    return out


def _flex_attention(query, key, value, relative, sinks) -> torch.Tensor:
    out, _ = inkling2_relative_flex_attention(
        _Layer(), query, key, value, None, scaling=query.shape[-1] ** -0.5, position_bias=relative, sinks=sinks
    )
    return out


def _time_and_peak(fn) -> tuple[float, float]:
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / 3 * 1e3, (torch.cuda.max_memory_allocated() - base) / 2**30


def check_speed_and_memory() -> None:
    """One full-attention call at Inkling-2-Small's shape: 48 query and 8 KV heads of 128, relative extent 1024, a
    sink per query; bf16, forward and backward."""
    heads, kv_heads, head_dim, extent, length = 48, 8, 128, 1024, 8192
    generator = torch.Generator(device=DEV).manual_seed(3)

    def tensor(*shape):
        return torch.randn(*shape, device=DEV, dtype=torch.bfloat16, generator=generator).requires_grad_()

    q, k, v = (
        tensor(1, heads, length, head_dim),
        tensor(1, kv_heads, length, head_dim),
        tensor(1, kv_heads, length, head_dim),
    )
    rel = tensor(1, heads, length, extent)
    sinks = tensor(1, heads, length, 1)
    positions = torch.arange(length, device=DEV)
    causal = torch.full((length, length), float("-inf"), device=DEV, dtype=torch.bfloat16).triu(1)[None, None]
    layer = _Layer()

    def eager():
        distance = positions[:, None] - positions[None, :]
        index = distance.clamp(0, extent - 1)[None, None].expand(1, heads, -1, -1)
        bias = rel.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)
        out, _ = inkling2_modeling.eager_attention_forward(
            layer, q, k, v, causal, scaling=head_dim**-0.5, position_bias=bias, sinks=sinks
        )
        out.float().square().mean().backward()

    def flex():
        out, _ = inkling2_relative_flex_attention(
            layer, q, k, v, None, scaling=head_dim**-0.5, position_bias=rel, sinks=sinks
        )
        out.float().square().mean().backward()

    times = {}
    for name, fn in (("eager", eager), ("flex", flex)):
        times[name] = _time_and_peak(fn)
        q.grad = k.grad = v.grad = rel.grad = sinks.grad = None
    log(
        f"  8,192 tokens fwd+bwd: eager {times['eager'][0]:.1f} ms / {times['eager'][1]:.1f} GiB peak, "
        f"flex {times['flex'][0]:.1f} ms / {times['flex'][1]:.1f} GiB peak"
    )
    assert times["flex"][0] < times["eager"][0], "flex is slower than eager"
    assert times["flex"][1] < times["eager"][1], "flex peaks above eager"


def check_bf16_against_fp64() -> None:
    """One full-attention call at Inkling-2-Small's head shape (48 query and 8 KV heads of 128, relative extent 1024),
    2,048 tokens. The bf16 kernel call takes ``_KERNEL_OPTIONS``, which the fp32 tiny model does not reach."""
    heads, kv_heads, head_dim, extent, length = 48, 8, 128, 1024, 2048
    generator = torch.Generator(device=DEV).manual_seed(4)
    shapes = {
        "query": (1, heads, length, head_dim),
        "key": (1, kv_heads, length, head_dim),
        "value": (1, kv_heads, length, head_dim),
        "relative": (1, heads, length, extent),
        "sinks": (1, heads, length, 1),
    }
    reference_inputs = {
        name: torch.randn(*shape, device=DEV, dtype=torch.float64, generator=generator)
        for name, shape in shapes.items()
    }

    def output_and_gradients(attention, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        inputs = {name: tensor.to(dtype).detach().requires_grad_() for name, tensor in reference_inputs.items()}
        out = attention(**inputs)
        out.double().square().mean().backward()
        return {"output": out.detach().double(), **{name: tensor.grad.double() for name, tensor in inputs.items()}}

    reference = output_and_gradients(_eager_attention, torch.float64)
    errors = {}
    for label, attention in (("eager", _eager_attention), ("flex", _flex_attention)):
        got = output_and_gradients(attention, torch.bfloat16)
        errors[label] = {
            name: ((got[name] - reference[name]).norm() / reference[name].norm()).item() for name in reference
        }
        del got
    for name in reference:
        log(f"  bf16 vs fp64, {name}: eager {errors['eager'][name]:.2e}, flex {errors['flex'][name]:.2e}")
    assert all(torch.isfinite(tensor).all() for tensor in reference.values()), "premise: a finite reference"
    gradients = [name for name in reference if name != "output"]
    flex_error, eager_error = (sum(errors[label][name] for name in gradients) for label in ("flex", "eager"))
    assert flex_error <= eager_error, (
        f"flex gradients are further from fp64 than eager's: summed relative error {flex_error:.2e} against "
        f"{eager_error:.2e}"
    )


def _eager_sink(out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
    sink_share = torch.sigmoid(lse - sinks.squeeze(-1).float())
    return (out.float() * sink_share.unsqueeze(-1)).to(out.dtype).transpose(1, 2).contiguous()


def check_layout_kernels_and_batched_bits() -> None:
    """Fused 4D middle-axis transpose and sink-apply kernels match PyTorch bit-for-bit across dtypes, broadcast
    sinks, inf/-inf/NaN edge cases, no_grad, and batched FlexAttention matches row-by-row raw bits."""
    saved_bytes, saved_elts = attention_layouts._TRANSPOSE_MIN_BYTES, attention_layouts._SINK_MIN_ELEMENTS
    attention_layouts._TRANSPOSE_MIN_BYTES = 0
    attention_layouts._SINK_MIN_ELEMENTS = 0
    try:
        for dtype, bits in ((torch.bfloat16, torch.int16), (torch.float32, torch.int32)):
            for d_dim in (19, 128, 1024):
                base = torch.randn(3, 40, 8, d_dim, device=DEV, dtype=dtype, requires_grad=True)
                view = base.transpose(1, 2)
                go = torch.randn(3, 8, 40, d_dim, device=DEV, dtype=dtype)
                ref = view.contiguous()
                got = to_contiguous_middle_axes(view)
                assert torch.equal(ref.view(bits), got.view(bits)), f"transpose fwd diff {dtype} D={d_dim}"
                g_ref = torch.autograd.grad(ref, base, go)[0]
                g_got = torch.autograd.grad(got, base, go)[0]
                assert torch.equal(g_ref.view(bits), g_got.view(bits)), f"transpose bwd diff {dtype} D={d_dim}"

                bwd_only = coalesce_backward_middle_axes(view)
                assert bwd_only.stride() == view.stride() and bwd_only.data_ptr() == base.data_ptr()
                assert torch.equal(bwd_only.contiguous().view(bits), ref.view(bits))
                g_bwd_only = torch.autograd.grad(bwd_only, base, go)[0]
                assert torch.equal(g_ref.view(bits), g_bwd_only.view(bits)), f"coalesce bwd diff {dtype} D={d_dim}"
                # Non-contiguous grad falls back cleanly without error or diff.
                go_nc = go.transpose(1, 2).contiguous().transpose(1, 2)
                g_ref_nc = torch.autograd.grad(view, base, go_nc)[0]
                g_got_nc = torch.autograd.grad(bwd_only, base, go_nc)[0]
                assert torch.equal(g_ref_nc.view(bits), g_got_nc.view(bits))

            out_e = torch.randn(3, 16, 40, 128, device=DEV, dtype=dtype, requires_grad=True)
            lse_e = torch.randn(3, 16, 40, device=DEV, dtype=torch.float32, requires_grad=True)
            with torch.no_grad():
                lse_e[0, 0, 0] = float("-inf")
                lse_e[1, 2, 5] = float("inf")
            sinks_e = torch.randn(1, 16, 40, 1, device=DEV, dtype=dtype, requires_grad=True)
            go_s = torch.randn(3, 40, 16, 128, device=DEV, dtype=dtype)
            assert supports_sink_apply(out_e, lse_e, sinks_e)
            r_ref = _eager_sink(out_e, lse_e, sinks_e)
            g_ref = torch.autograd.grad(r_ref, (out_e, lse_e, sinks_e), go_s)
            r_got = apply_attention_sink(out_e, lse_e, sinks_e)
            g_got = torch.autograd.grad(r_got, (out_e, lse_e, sinks_e), go_s)
            assert torch.equal(r_ref.view(bits), r_got.view(bits)), f"sink fwd diff {dtype}"
            for idx, btype in enumerate((bits, torch.int32, bits)):
                assert torch.equal(g_ref[idx].view(btype), g_got[idx].view(btype)), f"sink bwd[{idx}] diff {dtype}"

        # Preserve -0.0, subnormals, infinities, and custom NaN bit payloads through coalesce_backward_middle_axes.
        nan_bits = torch.tensor([0x8000, 0x0001, 0x7F80, 0xFF80, 0x7E12, 0xFE34], dtype=torch.uint16, device=DEV)
        special = nan_bits.view(torch.bfloat16).repeat(2, 3, 5, 4)
        sp_base = torch.zeros(2, 5, 3, 24, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        sp_view = sp_base.transpose(1, 2)
        g_sp_ref = torch.autograd.grad(sp_view, sp_base, special)[0]
        g_sp_got = torch.autograd.grad(coalesce_backward_middle_axes(sp_view), sp_base, special)[0]
        assert torch.equal(g_sp_ref.view(torch.uint16), g_sp_got.view(torch.uint16))

        # B == 1 passes through unchanged even when _TRANSPOSE_MIN_BYTES == 0.
        b1_view = torch.randn(1, 40, 8, 128, device=DEV, dtype=torch.bfloat16, requires_grad=True).transpose(1, 2)
        assert coalesce_backward_middle_axes(b1_view) is b1_view

        # @once_differentiable backward refuses second derivative.
        r2_base = torch.randn(2, 8, 4, 16, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        r2_go = torch.ones(2, 4, 8, 16, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        (g1,) = torch.autograd.grad(
            coalesce_backward_middle_axes(r2_base.transpose(1, 2)),
            r2_base,
            r2_go,
            create_graph=True,
        )
        with pytest.raises(RuntimeError, match="twice"):
            g1.sum().backward()

        # Batched FlexAttention (B=3, T=300) vs row-by-row call: 0 diff bits across all outputs and grads.
        batch, heads, kv_heads, length, head_dim, extent = 3, 16, 4, 300, 128, 64
        gen = torch.Generator(device=DEV).manual_seed(7)
        q_b = torch.randn(batch, length, heads, head_dim, device=DEV, dtype=torch.bfloat16, generator=gen)
        k_b = torch.randn(batch, length, kv_heads, head_dim, device=DEV, dtype=torch.bfloat16, generator=gen)
        v_b = torch.randn(batch, length, kv_heads, head_dim, device=DEV, dtype=torch.bfloat16, generator=gen)
        pb_b = torch.randn(batch, length, heads, extent, device=DEV, dtype=torch.bfloat16, generator=gen)
        s_b = torch.randn(1, heads, length, 1, device=DEV, dtype=torch.bfloat16, generator=gen)
        go_b = torch.randn(batch, length, heads, head_dim, device=DEV, dtype=torch.bfloat16, generator=gen)
        pos = torch.cat([torch.arange(150), torch.arange(150)]).to(DEV).unsqueeze(0)
        layer = _Layer()

        def run_row_loop():
            inps = [t.clone().detach().requires_grad_() for t in (q_b, k_b, v_b, pb_b, s_b)]
            s_per_row = inps[4].expand(batch, heads, length, 1).float().detach().requires_grad_()
            outs = []
            for row in range(batch):
                o, _ = inkling2_relative_flex_attention(
                    layer,
                    inps[0][row : row + 1].transpose(1, 2),
                    inps[1][row : row + 1].transpose(1, 2),
                    inps[2][row : row + 1].transpose(1, 2),
                    None,
                    head_dim**-0.5,
                    sliding_window=128,
                    position_bias=inps[3][row : row + 1].transpose(1, 2),
                    sinks=s_per_row[row : row + 1],
                    position_ids=pos,
                )
                outs.append(o)
            res = torch.cat(outs, dim=0)
            res.backward(go_b)
            # Original code applied sink once after cat(lse), summing d_sinks across batch in fp32 then casting to bf16.
            d_sinks = s_per_row.grad.sum(dim=0, keepdim=True).to(s_b.dtype)
            return res, [*[t.grad for t in inps[:4]], d_sinks]

        def run_batched():
            inps = [t.clone().detach().requires_grad_() for t in (q_b, k_b, v_b, pb_b, s_b)]
            res, _ = inkling2_relative_flex_attention(
                layer,
                inps[0].transpose(1, 2),
                inps[1].transpose(1, 2),
                inps[2].transpose(1, 2),
                None,
                head_dim**-0.5,
                sliding_window=128,
                position_bias=inps[3].transpose(1, 2),
                sinks=inps[4],
                position_ids=pos,
            )
            res.backward(go_b)
            return res, [t.grad for t in inps]

        res_loop, grads_loop = run_row_loop()
        res_batch, grads_batch = run_batched()
        assert torch.equal(res_loop.view(torch.int16), res_batch.view(torch.int16)), "batched flex output diff"
        for idx, (ga, gb) in enumerate(zip(grads_loop, grads_batch, strict=True)):
            assert torch.equal(ga.view(torch.int16), gb.view(torch.int16)), f"batched flex grad[{idx}] diff"

        # Warmup compiles nothing mid-run on subsequent B=1, B=2, B=4 calls (with and without grad).
        torch._dynamo.reset()
        model = _model("inkling2_text").to(torch.bfloat16)
        _use(model, INKLING2_RELATIVE_FLEX)
        warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16, device=torch.device(DEV))
        dev_idx = torch.cuda.current_device()
        warm_triton = (len(_t12_1d_kernel.device_caches[dev_idx][0]), len(_t12_2d_kernel.device_caches[dev_idx][0]))
        for b_sz in (1, 2, 4):
            ids = torch.randint(3, model.config.vocab_size, (b_sz, 300), device=DEV)
            with torch._dynamo.config.patch(error_on_recompile=True):
                with torch.no_grad():
                    model(input_ids=ids, use_cache=False)
                out = model(input_ids=ids, use_cache=False).logits
                out.float().square().mean().backward()
                model.zero_grad(set_to_none=True)
        assert (
            len(_t12_1d_kernel.device_caches[dev_idx][0]),
            len(_t12_2d_kernel.device_caches[dev_idx][0]),
        ) == warm_triton
    finally:
        attention_layouts._TRANSPOSE_MIN_BYTES = saved_bytes
        attention_layouts._SINK_MIN_ELEMENTS = saved_elts


@gpu_test_main(exact_world_size=1, prefix="inkling2_relative_flex", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks: dict[str, bool] = {}
    record_check(checks, "matches_eager", check_matches_eager)
    record_check(checks, "matches_eager_over_several_tiles", lambda: check_matches_eager(SEVERAL_TILES))
    record_check(checks, "packed_documents_stay_apart", check_packed_documents_stay_apart)
    record_check(checks, "mini_matches_eager", lambda: check_matches_eager(family="inkling2_loop_text"))
    record_check(
        checks, "mini_packed_documents_stay_apart", lambda: check_packed_documents_stay_apart("inkling2_loop_text")
    )
    record_check(checks, "speed_and_memory", check_speed_and_memory)
    record_check(checks, "bf16_against_fp64", check_bf16_against_fp64)
    record_check(checks, "layout_kernels_and_batched_bits", check_layout_kernels_and_batched_bits)
    return {"checks": checks}


if __name__ == "__main__":
    run()
