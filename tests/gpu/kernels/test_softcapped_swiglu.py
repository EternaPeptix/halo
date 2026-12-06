#!/usr/bin/env python
"""The fused Inkling 2 softcapped SwiGLU equals the upstream module bit for bit, forward and gradients, under autocast as
the trainer runs it. Patterns compare as raw integers, so a NaN payload or a signed zero counts."""

import copy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers.models.inkling2 import modeling_inkling2
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2MoELayer
from halo.kernels import softcapped_swiglu
from halo.kernels.softcapped_swiglu import SoftcappedSwiGLU, resolve_softcapped_swiglu
from tests.common.harness import gpu_test_main, record_check
from tests.common.parallelism import single_process_ep_config
from tests.common.rank_log import log

GATE_CAP, UP_CAP = 4.0, 25.0
WIDTH = 2304
# Rows with tails: 1, off a multiple of the 8-row program, the 4,096-token slot count, one past a multiple of 16.
ROW_COUNTS = (1, 7, 64, 333, 1025, 8129, 32572)
LARGE_ROWS = 262_144
LARGE_ROWS_MIN_GIB = 60
DTYPES = (torch.bfloat16, torch.float16, torch.float32)
BITS = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}


def _module(gate_cap: float = GATE_CAP, up_cap: float = UP_CAP):
    config = SimpleNamespace(mlp_gate_softcap=gate_cap, mlp_up_softcap=up_cap)
    return modeling_inkling2.Inkling2SoftcappedSwiGLU(config)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(BITS[t.dtype])


def _differing(got: torch.Tensor, want: torch.Tensor) -> int:
    assert got.shape == want.shape and got.dtype == want.dtype, (got.shape, want.shape, got.dtype, want.dtype)
    return int((_bits(got) != _bits(want)).sum())


def _eager_pass(module, gate_up: torch.Tensor, grad_out: torch.Tensor | None):
    """Output and gradient of the module as the trainer calls it: halves of one projection, under autocast."""
    gate_up = gate_up.clone().requires_grad_(grad_out is not None)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = module(*gate_up.chunk(2, dim=-1))
    if grad_out is None:
        return out, None
    out.backward(grad_out)
    return out.detach(), gate_up.grad


def _fused_pass(combine, gate_up: torch.Tensor, grad_out: torch.Tensor | None, *, packed: bool):
    gate_up = gate_up.clone().requires_grad_(grad_out is not None)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = combine.packed(gate_up) if packed else combine(*gate_up.chunk(2, dim=-1))
    if grad_out is None:
        return out, None
    out.backward(grad_out)
    return out.detach(), gate_up.grad


def _assert_bit_identical(module, combine, gate_up: torch.Tensor, grad_out: torch.Tensor, label: str) -> int:
    """Raises on any differing pattern; returns the element count compared."""
    want_out, want_grad = _eager_pass(module, gate_up, grad_out)
    for packed in (True, False):
        got_out, got_grad = _fused_pass(combine, gate_up, grad_out, packed=packed)
        assert _differing(got_out, want_out) == 0, f"{label} packed={packed}: {_differing(got_out, want_out)} forward"
        assert _differing(got_grad, want_grad) == 0, f"{label} packed={packed}: {_differing(got_grad, want_grad)} grad"
    no_grad_out, _ = _fused_pass(combine, gate_up, None, packed=True)
    assert _differing(no_grad_out, want_out) == 0, f"{label}: no-grad forward differs"
    return want_out.numel() + want_grad.numel()


def _random_rows(rows: int, dtype: torch.dtype, scale: float, seed: int):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    gate_up = (torch.randn(rows, 2 * WIDTH, generator=generator, device="cuda") * scale).to(dtype)
    grad_out = torch.randn(rows, WIDTH, generator=generator, device="cuda").to(dtype)
    return gate_up, grad_out


def test_random_data_is_bit_identical():
    """Scale 3 keeps both softcaps live, 30 saturates them and the sigmoid."""
    module = _module()
    combine = resolve_softcapped_swiglu(module)
    assert combine is not None
    compared = 0
    for dtype in DTYPES:
        for rows in ROW_COUNTS:
            for scale in (3.0, 30.0):
                gate_up, grad_out = _random_rows(rows, dtype, scale, seed=rows)
                compared += _assert_bit_identical(module, combine, gate_up, grad_out, f"{dtype} rows={rows} x{scale}")
    log(f"  compared {compared:,} elements")


def test_large_row_count_is_bit_identical():
    module = _module()
    combine = resolve_softcapped_swiglu(module)
    gate_up, grad_out = _random_rows(LARGE_ROWS, torch.bfloat16, 3.0, seed=1)
    compared = _assert_bit_identical(module, combine, gate_up, grad_out, f"rows={LARGE_ROWS}")
    log(f"  compared {compared:,} elements")


# Caps whose fp32 reciprocal is inexact or differs from fp32(1) / fp32(cap): torch multiplies by fp32(1 / double(cap)).
CAP_PAIRS = (
    (3.0, 7.0),
    (4.0, 25.0),
    (0.5, 100.0),
    (1e-3, 25.0),
    (25.0, 1e-3),
    (5e-4, 5e-4),
    (1e-3, 1e3),
    (0.01, 0.01),
    (0.1, 0.1),
    (0.3, 0.3),
    (4, 25),  # the ints a config may hold
)


def test_other_caps_and_widths_are_bit_identical():
    """A cap whose reciprocal is inexact, and widths off every tile and alignment."""
    for gate_cap, up_cap in CAP_PAIRS:
        module = _module(gate_cap, up_cap)
        combine = resolve_softcapped_swiglu(module)
        assert combine is not None, (gate_cap, up_cap)
        assert (combine.gate_cap, combine.up_cap) == (gate_cap, up_cap)
        for width in (5, 130, 1000, 2304):
            generator = torch.Generator(device="cuda").manual_seed(width)
            for dtype in DTYPES:
                for scale in (10.0, 0.01):
                    gate_up = (torch.randn(333, 2 * width, generator=generator, device="cuda") * scale).to(dtype)
                    grad_out = torch.randn(333, width, generator=generator, device="cuda").to(dtype)
                    _assert_bit_identical(module, combine, gate_up, grad_out, f"caps=({gate_cap},{up_cap}) w={width}")


def test_a_second_derivative_raises():
    """Eager supports ``create_graph=True``; the fused backward has no graph, so differentiating its gradient again
    raises rather than return a result cut off from the graph."""
    combine = resolve_softcapped_swiglu(_module())
    for packed in (True, False):
        gate_up = torch.randn(4, 2 * 64, device="cuda", dtype=torch.float32, requires_grad=True)
        grad_out = torch.randn(4, 64, device="cuda", requires_grad=True)
        out = combine.packed(gate_up) if packed else combine(*gate_up.chunk(2, dim=-1))
        (grad,) = torch.autograd.grad(out, gate_up, grad_out, create_graph=True)
        with pytest.raises(RuntimeError, match="twice"):
            grad.sum().backward()


def _special_values(dtype: torch.dtype) -> torch.Tensor:
    info = torch.finfo(dtype)
    tiny, subnormal = float(info.smallest_normal), float(info.smallest_normal) * info.eps
    values = [
        0.0, -0.0, float("inf"), float("-inf"), float("nan"), -float("nan"),
        GATE_CAP, -GATE_CAP, UP_CAP, -UP_CAP, 4.0001, 25.01, 100.0, -100.0, 1e4, 88.5, -88.5, 104.0, -104.0,
        1.0, -1.0, 0.5, 1e-3, -1e-3, tiny, -tiny, subnormal, -subnormal, 3 * subnormal, tiny / 2, -tiny / 2,
        float(info.max), -float(info.max), float(info.max) / 2,
    ]  # fmt: skip
    return torch.tensor(values, dtype=torch.float32).to(dtype)


def test_special_values_are_bit_identical():
    """Every pair of special values as (gate, up), under three gradients, and every 16-bit pattern as the gate."""
    module = _module()
    combine = resolve_softcapped_swiglu(module)
    for dtype in DTYPES:
        specials = _special_values(dtype).cuda()
        gate = specials.repeat_interleave(len(specials))
        up = specials.repeat(len(specials))
        for grad_value in (1.0, -1.0, 0.0, float("nan"), float("inf")):
            gate_up = torch.cat([gate, up]).view(1, -1)
            grad_out = torch.full((1, len(gate)), grad_value, device="cuda").to(dtype)
            _assert_bit_identical(module, combine, gate_up, grad_out, f"{dtype} specials grad={grad_value}")
    for dtype in (torch.bfloat16, torch.float16):
        patterns = torch.arange(-(2**15), 2**15, dtype=torch.int16, device="cuda").view(dtype)
        up_values = torch.cat([_special_values(dtype).cuda(), torch.randn(32, device="cuda").to(dtype) * 10])
        for up_value in up_values:
            gate_up = torch.cat([patterns, up_value.expand_as(patterns)]).view(1, -1)
            generator = torch.Generator(device="cuda").manual_seed(0)
            grad_out = (torch.randn(1, len(patterns), generator=generator, device="cuda") * 2).to(dtype)
            _assert_bit_identical(module, combine, gate_up, grad_out, f"{dtype} all patterns up={float(up_value)}")
    # fp32: every subnormal, either sign, as the gate and as the up.
    subnormals = torch.arange(1 << 23, dtype=torch.int32, device="cuda")
    subnormals = torch.cat([subnormals, subnormals - 2**31]).view(torch.float32)
    generator = torch.Generator(device="cuda").manual_seed(5)
    other = torch.randn(len(subnormals), generator=generator, device="cuda") * 3
    grad_out = torch.randn(1, len(subnormals), generator=generator, device="cuda")
    for gate, up in ((subnormals, other), (other, subnormals), (subnormals, subnormals.flip(0))):
        _assert_bit_identical(module, combine, torch.cat([gate, up]).view(1, -1), grad_out, "fp32 subnormals")
    # fp32: random bit patterns across the whole exponent range.
    generator = torch.Generator(device="cuda").manual_seed(7)
    bits = torch.randint(-(2**31), 2**31 - 1, (2, 1 << 22), generator=generator, device="cuda", dtype=torch.int32)
    gate_up = bits.view(torch.float32).reshape(1, -1)
    grad_out = torch.randn(1, 1 << 22, generator=generator, device="cuda")
    _assert_bit_identical(module, combine, gate_up, grad_out, "fp32 random bit patterns")


def test_the_switch_and_unsupported_inputs_run_the_module():
    """``HALO_FUSED_GLU=0``, a dtype the kernel does not take, a mismatched pair and an empty batch all return the
    module's own result without a launch."""
    module = _module()
    combine = resolve_softcapped_swiglu(module)
    gate, up = (torch.randn(8, 64, device="cuda", dtype=torch.bfloat16) for _ in range(2))

    def no_kernel(*_args):
        raise AssertionError("a call reached the fused kernel")

    with (
        patch.object(softcapped_swiglu._FusedSwiGLU, "apply", no_kernel),
        patch.object(softcapped_swiglu._FusedPackedSwiGLU, "apply", no_kernel),
    ):
        with patch.object(softcapped_swiglu, "fused_glu_enabled", lambda: False):
            assert torch.equal(combine(gate, up), module(gate, up))
            assert torch.equal(combine.packed(torch.cat([gate, up], -1)), module(gate, up))
        double = gate.double()
        assert torch.equal(combine(double, up.double()), module(double, up.double()))
        assert torch.equal(combine(gate[:0], up[:0]), module(gate[:0], up[:0]))
        assert torch.equal(combine(gate, up.to(torch.float32)), module(gate, up.to(torch.float32)))
        assert torch.equal(combine(gate.cpu(), up.cpu()), module(gate.cpu(), up.cpu()))


def _compiled_binaries(kernel) -> int:
    return len(kernel.device_caches[torch.cuda.current_device()][0])


def test_one_compile_per_dtype_serves_every_row_count_and_layout():
    """The dispatch's row count changes every step, and the packed and split forms must share a binary; only a new
    dtype may compile."""
    combine = resolve_softcapped_swiglu(_module())
    kernels = (softcapped_swiglu._swiglu_fwd_kernel, softcapped_swiglu._swiglu_bwd_kernel)

    def run(rows: int, dtype: torch.dtype, *, packed: bool) -> None:
        gate_up = torch.randn(rows, 2 * WIDTH, device="cuda", dtype=dtype, requires_grad=True)
        out = combine.packed(gate_up) if packed else combine(*gate_up.chunk(2, dim=-1))
        out.sum().backward()

    for kernel in kernels:
        kernel.device_caches.clear()
    for dtype in (torch.bfloat16, torch.float16):
        run(16, dtype, packed=True)
        warm = [_compiled_binaries(kernel) for kernel in kernels]
        for rows in (1, 17, 33, 48, 1025):
            run(rows, dtype, packed=rows % 2 == 0)
        assert [_compiled_binaries(kernel) for kernel in kernels] == warm, (
            f"{dtype}: a row count compiled a new binary"
        )
        with torch.no_grad():
            combine.packed(torch.zeros(5, 2 * WIDTH, device="cuda", dtype=dtype))
        assert [_compiled_binaries(kernel) for kernel in kernels] == warm, f"{dtype}: no-grad compiled a new binary"
    assert [_compiled_binaries(kernel) for kernel in kernels] == [2, 2]


def test_peak_memory_is_not_above_eager():
    module = _module()
    combine = resolve_softcapped_swiglu(module)
    gate_up, grad_out = _random_rows(8129, torch.bfloat16, 3.0, seed=3)
    peaks = []
    for fn in (lambda x: module(*x.chunk(2, dim=-1)), combine.packed):
        torch.cuda.empty_cache()
        x = gate_up.clone().requires_grad_(True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = fn(x)
        out.backward(grad_out)
        torch.cuda.synchronize()
        peaks.append(torch.cuda.max_memory_allocated())
        del x, out
    assert peaks[1] <= peaks[0], f"fused peak {peaks[1]} above eager {peaks[0]}"


def test_the_inkling2_layer_runs_the_same_bits_through_the_fused_and_the_eager_latch():
    """The whole expert path of one layer, on the per-expert loop and on the grouped GEMMs: output, token gradient and
    every parameter gradient."""
    experts, hidden = 8, 256
    config = Inkling2TextConfig(
        hidden_size=hidden,
        moe_intermediate_size=WIDTH,
        n_routed_experts=experts,
        num_experts_per_tok=2,
        route_scale=2.5,
        mlp_gate_softcap=GATE_CAP,
        mlp_up_softcap=UP_CAP,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=32,
    )
    torch.manual_seed(0)
    block = modeling_inkling2.Inkling2SparseMoeBlock(config).to("cuda", torch.bfloat16)
    for parameter in block.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    block.gate.float()
    tokens = torch.randn(2, 129, hidden, device="cuda", dtype=torch.bfloat16)
    cotangent = torch.randn_like(tokens)
    for grouped in (False, True):
        layers = [
            EPInkling2MoELayer(copy.deepcopy(block), single_process_ep_config(experts, use_grouped_gemm=grouped))
            for _ in range(2)
        ]
        fused_layer, eager_layer = layers
        assert isinstance(fused_layer._fused_glu_mul, SoftcappedSwiGLU)
        assert fused_layer._use_grouped_mm == grouped
        eager_layer._fused_glu_mul = eager_layer.act_fn.forward
        results = []
        for layer in layers:
            x = tokens.clone().requires_grad_(True)
            out = layer(x)
            out.backward(cotangent)
            grads = {n: p.grad for n, p in layer.named_parameters() if p.grad is not None}
            results.append((out.detach(), x.grad, grads))
        (fused_out, fused_dx, fused_grads), (eager_out, eager_dx, eager_grads) = results
        assert fused_grads.keys() == eager_grads.keys() and fused_grads
        assert _differing(fused_out, eager_out) == 0 and _differing(fused_dx, eager_dx) == 0, f"grouped={grouped}"
        for name, grad in fused_grads.items():
            assert torch.equal(grad, eager_grads[name]), f"grouped={grouped}: {name}"


@gpu_test_main(exact_world_size=1, prefix="softcapped_swiglu", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "random_data_is_bit_identical", test_random_data_is_bit_identical)
    record_check(checks, "other_caps_and_widths_are_bit_identical", test_other_caps_and_widths_are_bit_identical)
    record_check(checks, "a_second_derivative_raises", test_a_second_derivative_raises)
    record_check(checks, "special_values_are_bit_identical", test_special_values_are_bit_identical)
    record_check(
        checks,
        "the_switch_and_unsupported_inputs_run_the_module",
        test_the_switch_and_unsupported_inputs_run_the_module,
    )
    record_check(
        checks,
        "one_compile_per_dtype_serves_every_row_count_and_layout",
        test_one_compile_per_dtype_serves_every_row_count_and_layout,
    )
    record_check(checks, "peak_memory_is_not_above_eager", test_peak_memory_is_not_above_eager)
    record_check(
        checks,
        "the_inkling2_layer_runs_the_same_bits_through_the_fused_and_the_eager_latch",
        test_the_inkling2_layer_runs_the_same_bits_through_the_fused_and_the_eager_latch,
    )
    total_gib = torch.cuda.mem_get_info()[1] / 2**30
    if total_gib >= LARGE_ROWS_MIN_GIB:
        record_check(checks, "large_row_count_is_bit_identical", test_large_row_count_is_bit_identical)
    else:
        log(f"large_row_count_is_bit_identical not run: needs ~{LARGE_ROWS_MIN_GIB} GiB, have {total_gib:.0f} GiB")
    return {"checks": checks}


if __name__ == "__main__":
    run()
