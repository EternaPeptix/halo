#!/usr/bin/env python
"""The fused logit softcap matches PyTorch's ``tanh(x / softcap) * softcap`` bit for bit, forward and backward,
across fp32, bf16, and fp16, including Inkling 2's softcap modules and HeadTransform, with lower peak memory."""

from unittest.mock import patch

import pytest
import torch
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.models.inkling2.modeling_inkling2 import Inkling2Softcap
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSoftcap

from halo.kernels import logit_softcap
from halo.kernels.logit_softcap import (
    MIN_SOFTCAP_ELEMENTS,
    _LogitSoftcap,
    _LogitSoftcapFp32,
    _softcap_bwd_kernel,
    _softcap_ce_bwd_kernel,
    _softcap_ce_fwd_kernel,
    _softcap_fp32_bwd_kernel,
    _softcap_fp32_fwd_kernel,
    _softcap_fwd_kernel,
    softcap_cross_entropy,
    softcap_logits,
    softcap_logits_fp32,
    supports_logit_softcap,
    warm_logit_softcap_kernels,
)
from halo.model_loading.liger.cross_entropy import patch_loss_utils_cross_entropy
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.head_transform import HeadTransform
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

_BITS = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}
_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _differing(got: torch.Tensor, want: torch.Tensor) -> int:
    assert got.shape == want.shape and got.dtype == want.dtype, (got.shape, want.shape, got.dtype, want.dtype)
    return int((got.contiguous().view(_BITS[got.dtype]) != want.contiguous().view(_BITS[want.dtype])).sum())


def _compiled_binaries(kernel) -> int:
    return len(kernel.device_caches[torch.cuda.current_device()][0])


def test_random_and_sliced_shapes_are_bit_identical() -> None:
    generator = torch.Generator(device="cuda").manual_seed(0)
    compared = 0
    for dtype in _DTYPES:
        for cap in (30.0, 20.0, 0.05, 17.3):
            for shape in ((1, 13, 333), (4, 17, 1025), (1, 8, 200058)):
                x0 = (torch.randn(shape, generator=generator, device="cuda") * 40.0).to(dtype)
                g0 = torch.randn(shape, generator=generator, device="cuda").to(dtype)

                x_ref = x0.clone().requires_grad_(True)
                y_ref = torch.tanh(x_ref / cap) * cap
                y_ref.backward(g0)

                x_got = x0.clone().requires_grad_(True)
                y_got = _LogitSoftcap.apply(x_got, cap)
                y_got.backward(g0)

                assert _differing(y_got.detach(), y_ref.detach()) == 0, f"{dtype} {cap} {shape} fwd"
                assert _differing(x_got.grad, x_ref.grad) == 0, f"{dtype} {cap} {shape} bwd"
                assert _differing(_LogitSoftcap.apply(x0, cap), y_ref.detach()) == 0, f"{dtype} {cap} {shape} no_grad"
                compared += y_ref.numel() * 2

        # Non-contiguous sliced vocab ``[..., :V]`` as ``HeadTransform.project`` produces.
        padded = (torch.randn((2, 33, 520), generator=generator, device="cuda") * 30.0).to(dtype)
        g_slice = torch.randn((2, 33, 513), generator=generator, device="cuda").to(dtype)
        p_ref = padded.clone().requires_grad_(True)
        (torch.tanh(p_ref[..., :513] / 30.0) * 30.0).backward(g_slice)
        p_got = padded.clone().requires_grad_(True)
        y_slice = _LogitSoftcap.apply(p_got[..., :513], 30.0)
        y_slice.backward(g_slice)
        assert _differing(p_got.grad, p_ref.grad) == 0, f"{dtype} sliced bwd"
        compared += g_slice.numel()
    # Public wrapper routes >= MIN_SOFTCAP_ELEMENTS through the fused kernel and smaller tensors to eager.
    assert not supports_logit_softcap(torch.empty((1, 8, 200058), device="cuda"), 30.0)
    big = torch.randn((1, 256, 200058), device="cuda", dtype=torch.float32, requires_grad=True)
    assert big.numel() >= MIN_SOFTCAP_ELEMENTS and supports_logit_softcap(big, 30.0)
    g_big = torch.randn_like(big)
    big_ref = big.detach().clone().requires_grad_(True)
    (torch.tanh(big_ref / 30.0) * 30.0).backward(g_big)
    softcap_logits(big, 30.0).backward(g_big)
    assert _differing(big.grad, big_ref.grad) == 0
    compared += big.numel()
    log(f"  compared {compared:,} elements (all 0 differing raw bits)")


def test_special_values_are_bit_identical() -> None:
    special = torch.tensor(
        [
            0.0,
            -0.0,
            1e-45,
            -1e-45,
            1e-40,
            -1e-40,
            1.175494e-38,
            -1.175494e-38,
            1e-10,
            0.5,
            -0.5,
            29.9,
            -29.9,
            1e4,
            -1e4,
            float("inf"),
            float("-inf"),
            float("nan"),
        ],
        device="cuda",
        dtype=torch.float32,
    )
    for dtype in _DTYPES:
        x_base = special.to(dtype)
        g_base = special.to(dtype)
        x_ref = x_base.clone().requires_grad_(True)
        y_ref = torch.tanh(x_ref / 30.0) * 30.0
        y_ref.backward(g_base)
        x_got = x_base.clone().requires_grad_(True)
        y_got = _LogitSoftcap.apply(x_got, 30.0)
        y_got.backward(g_base)
        assert _differing(y_got.detach(), y_ref.detach()) == 0, f"{dtype} special fwd"
        assert _differing(x_got.grad, x_ref.grad) == 0, f"{dtype} special bwd"


def test_a_second_derivative_raises() -> None:
    x = torch.randn(4, 16, device="cuda", requires_grad=True)
    grad_out = torch.randn(4, 16, device="cuda", requires_grad=True)
    (grad,) = torch.autograd.grad(_LogitSoftcap.apply(x, 30.0), x, grad_out, create_graph=True)
    with pytest.raises(RuntimeError, match="twice"):
        grad.sum().backward()


def test_warm_up_compiles_once_per_dtype_and_compiles_fallbacks_to_eager() -> None:
    for kernel in (_softcap_fwd_kernel, _softcap_bwd_kernel):
        kernel.device_caches.clear()
    warm_logit_softcap_kernels(torch.device("cuda"), _DTYPES)
    warm = [_compiled_binaries(k) for k in (_softcap_fwd_kernel, _softcap_bwd_kernel)]
    assert warm == [3, 3], warm
    for dtype in _DTYPES:
        for shape, cap in (((1, 1024, 200058), 30.0), ((2, 200, 100000), 17.3)):
            x = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
            softcap_logits(x, cap).sum().backward()
            softcap_logits(x.detach(), cap)
    assert [_compiled_binaries(k) for k in (_softcap_fwd_kernel, _softcap_bwd_kernel)] == warm

    def no_kernel(*_args, **_kwargs):
        raise AssertionError("torch.compiler.is_compiling() reached Triton kernel")

    with (
        patch.object(logit_softcap._LogitSoftcap, "apply", no_kernel),
        patch.object(torch.compiler, "is_compiling", return_value=True),
    ):
        x = torch.randn(1, 256, 200058, device="cuda", requires_grad=True)
        y = softcap_logits(x, 30.0)
        y.sum().backward()
        assert torch.equal(y.detach().view(torch.int32), (torch.tanh(x.detach() / 30.0) * 30.0).view(torch.int32))


def test_inkling2_modules_and_head_transform_match_eager() -> None:
    apply_inkling2_patches()
    x0 = torch.randn(1, 256, 200058, device="cuda", dtype=torch.float32) * 35.0
    g0 = torch.randn_like(x0)
    x_ref = x0.clone().requires_grad_(True)
    (torch.tanh(x_ref / 30.0) * 30.0).backward(g0)

    for obj in (Inkling2Softcap(30.0), Inkling2LoopSoftcap(30.0), HeadTransform(softcap=30.0).scale_logits):
        x = x0.clone().requires_grad_(True)
        y = obj(x)
        y.backward(g0)
        assert _differing(x.grad, x_ref.grad) == 0


def test_peak_memory_is_below_eager() -> None:
    x = torch.randn(1, 8192, 200058, device="cuda", dtype=torch.float32, requires_grad=True)
    g = torch.randn_like(x)
    peaks = []
    for fn in (lambda inp: torch.tanh(inp / 30.0) * 30.0, lambda inp: softcap_logits(inp, 30.0)):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        y = fn(x)
        y.backward(g)
        torch.cuda.synchronize()
        peaks.append((torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()))
        x.grad = None
        del y
        torch.cuda.empty_cache()
    log(
        f"  8192x200058 fp32 peak alloc {peaks[0][0] / 2**30:.2f} -> {peaks[1][0] / 2**30:.2f} GiB, "
        f"reserved {peaks[0][1] / 2**30:.2f} -> {peaks[1][1] / 2**30:.2f} GiB"
    )
    assert peaks[1][0] < peaks[0][0], f"alloc {peaks[1][0]} not below {peaks[0][0]}"
    assert peaks[1][1] <= peaks[0][1], f"reserved {peaks[1][1]} above {peaks[0][1]}"


def test_softcap_fp32_and_cross_entropy_are_bit_identical() -> None:
    patch_loss_utils_cross_entropy()
    for kernel in (
        _softcap_fp32_fwd_kernel,
        _softcap_fp32_bwd_kernel,
        _softcap_ce_fwd_kernel,
        _softcap_ce_bwd_kernel,
    ):
        kernel.device_caches.clear()
    warm_logit_softcap_kernels(torch.device("cuda"), (torch.float32, torch.bfloat16))
    ce_warm = [_compiled_binaries(k) for k in (_softcap_ce_fwd_kernel, _softcap_ce_bwd_kernel)]

    gen = torch.Generator(device="cuda").manual_seed(13)
    for dtype in (torch.bfloat16, torch.float32):
        raw_fp = (torch.randn((2, 19, 1025), generator=gen, device="cuda") * 35.0).to(dtype)
        g_fp = torch.randn((2, 19, 1025), generator=gen, device="cuda", dtype=torch.float32)
        xr = raw_fp.clone().requires_grad_(True)
        yr = _LogitSoftcap.apply(xr.float(), 30.0)
        yr.backward(g_fp)
        xg = raw_fp.clone().requires_grad_(True)
        yg = _LogitSoftcapFp32.apply(xg, 30.0) if dtype != torch.float32 else softcap_logits_fp32(xg, 30.0)
        yg.backward(g_fp)
        assert _differing(yg.detach(), yr.detach()) == 0, f"fp32_softcap fwd {dtype}"
        assert _differing(xg.grad, xr.grad) == 0, f"fp32_softcap bwd {dtype}"

        for shape in ((1, 16, 200058), (2, 9, 201024)):
            vocab = 200058
            raw0 = (torch.randn(shape, generator=gen, device="cuda") * 32.0).to(dtype)
            labels = torch.randint(0, vocab, shape[:2], generator=gen, device="cuda")
            labels[:, :3] = -100
            padded = torch.nn.functional.pad(labels, (0, 1), value=-100)
            shift_targets = padded[..., 1:].contiguous().view(-1)
            for num_items in (None, 24, torch.tensor(24, device="cuda")):
                for grad_scale in (1.0, 0.25):
                    r_ref = raw0.clone().requires_grad_(True)
                    sc_ref = _LogitSoftcap.apply(r_ref[..., :vocab].float(), 30.0)
                    l_ref = ForCausalLMLoss(
                        sc_ref,
                        labels=None,
                        shift_labels=shift_targets.view(shape[:2]),
                        vocab_size=vocab,
                        num_items_in_batch=num_items,
                    )
                    (l_ref * grad_scale).backward()

                    r_got = raw0.clone().requires_grad_(True)
                    s_got = r_got[..., :vocab].view(-1, vocab)
                    l_got, acc_got = softcap_cross_entropy(
                        s_got, shift_targets, 30.0, num_items_in_batch=num_items, return_token_accuracy=True
                    )
                    (l_got * grad_scale).backward()

                    assert _differing(l_got.detach(), l_ref.detach()) == 0, f"ce loss {dtype} {shape} {num_items}"
                    assert _differing(r_got.grad, r_ref.grad) == 0, f"ce dx {dtype} {shape} {num_items} {grad_scale}"
                    assert acc_got is not None

    assert [_compiled_binaries(k) for k in (_softcap_ce_fwd_kernel, _softcap_ce_bwd_kernel)] == ce_warm


@gpu_test_main(exact_world_size=1, prefix="logit_softcap", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "random_and_sliced_shapes_are_bit_identical", test_random_and_sliced_shapes_are_bit_identical)
    record_check(checks, "special_values_are_bit_identical", test_special_values_are_bit_identical)
    record_check(checks, "a_second_derivative_raises", test_a_second_derivative_raises)
    record_check(
        checks,
        "warm_up_compiles_once_per_dtype_and_compiles_fallbacks_to_eager",
        test_warm_up_compiles_once_per_dtype_and_compiles_fallbacks_to_eager,
    )
    record_check(
        checks, "inkling2_modules_and_head_transform_match_eager", test_inkling2_modules_and_head_transform_match_eager
    )
    record_check(checks, "peak_memory_is_below_eager", test_peak_memory_is_below_eager)
    record_check(
        checks,
        "softcap_fp32_and_cross_entropy_are_bit_identical",
        test_softcap_fp32_and_cross_entropy_are_bit_identical,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
