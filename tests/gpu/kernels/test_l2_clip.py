#!/usr/bin/env python
"""The fused per-head L2 clip matches PyTorch's ``xs * (threshold / (norm + 1e-6)).clamp(max=1.0)`` bit for bit,
forward and backward, across D in {16, 128}, scaled and unscaled, and all six Inkling 2 / Mini norm classes."""

from unittest.mock import patch

import pytest
import torch
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import (
    Inkling2L2Clip,
    Inkling2LogScaledL2Clip,
    Inkling2ScaledL2Clip,
)
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopL2Clip,
    Inkling2LoopLogScaledL2Clip,
    Inkling2LoopScaledL2Clip,
)

from halo.kernels import l2_clip
from halo.kernels.l2_clip import (
    _clip_apply_kernel,
    _clip_bwd_kernel,
    _go_dot_xs_kernel,
    _scale_fp32_kernel,
    warm_l2_clip_kernels,
)
from halo.kernels.l2_clip import (
    l2_clip as fused_l2_clip,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

_BITS = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}
_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _differing(got: torch.Tensor, want: torch.Tensor) -> int:
    assert got.shape == want.shape and got.dtype == want.dtype, (got.shape, want.shape, got.dtype, want.dtype)
    return int((got.contiguous().view(_BITS[got.dtype]) != want.contiguous().view(_BITS[want.dtype])).sum())


def _eager_ref(x: torch.Tensor, thr: float, s: torch.Tensor | None) -> torch.Tensor:
    dtype = x.dtype
    xs = x.float() * s.float() if s is not None else x.float()
    norm = torch.linalg.vector_norm(xs, dim=-1, keepdim=True)
    return (xs * (thr / (norm + 1e-6)).clamp(max=1.0)).to(dtype)


def _compiled_binaries() -> int:
    dev = torch.cuda.current_device()
    return sum(
        len(k.device_caches[dev][0])
        for k in (_scale_fp32_kernel, _clip_apply_kernel, _go_dot_xs_kernel, _clip_bwd_kernel)
    )


def test_random_shapes_and_dtypes_are_bit_identical() -> None:
    generator = torch.Generator(device="cuda").manual_seed(0)
    compared = 0
    for dtype in _DTYPES:
        for batch, seq, heads, dim, has_scale, s_dtype, thr in (
            (1, 257, 48, 128, True, dtype, 2.0),
            (4, 129, 8, 128, False, None, 1.5),
            (1, 513, 48, 16, True, torch.float32, 3.0),
            (3, 65, 16, 64, True, dtype, 2.5),
        ):
            x0 = (torch.randn((batch, seq, heads, dim), generator=generator, device="cuda") * 3.5).to(dtype)
            g0 = torch.randn((batch, seq, heads, dim), generator=generator, device="cuda").to(dtype)
            s0 = (
                (torch.rand((heads, dim), generator=generator, device="cuda") + 0.25).to(s_dtype)
                if has_scale
                else None
            )

            for scale_grad in (True, False) if has_scale else (False,):
                x_ref = x0.clone().requires_grad_(True)
                s_ref = s0.clone().requires_grad_(scale_grad) if has_scale else None
                y_ref = _eager_ref(x_ref, thr, s_ref)
                y_ref.backward(g0)

                x_got = x0.clone().requires_grad_(True)
                s_got = s0.clone().requires_grad_(scale_grad) if has_scale else None
                y_got = fused_l2_clip(x_got, thr, s_got)
                y_got.backward(g0)

                assert _differing(y_got.detach(), y_ref.detach()) == 0, f"{dtype} {heads}x{dim} fwd"
                assert _differing(x_got.grad, x_ref.grad) == 0, f"{dtype} {heads}x{dim} dx"
                if scale_grad:
                    assert _differing(s_got.grad, s_ref.grad) == 0, f"{dtype} {heads}x{dim} ds"
                assert _differing(fused_l2_clip(x0, thr, s0), y_ref.detach()) == 0, f"{dtype} no_grad"
                compared += y_ref.numel() * 2
    log(f"  compared {compared:,} elements (all 0 differing raw bits)")


def test_special_values_are_bit_identical() -> None:
    thr = 2.0
    for dim in (16, 128):
        for dtype in _DTYPES:
            x0 = torch.randn((1, 8, 8, dim), device="cuda", dtype=dtype) * 3.0
            x0[0, 0, 0, :] = 0.0
            x0[0, 0, 1, :] = -0.0
            x0[0, 0, 2, :] = 1e-38
            x0[0, 0, 3, :] = thr / (dim**0.5)
            x0[0, 0, 4, 0] = float("inf")
            x0[0, 0, 5, 0] = float("-inf")
            x0[0, 0, 6, 0] = float("nan")
            s0 = torch.rand((8, dim), device="cuda", dtype=dtype) + 0.25
            g0 = torch.randn_like(x0)

            for s in (None, s0):
                xr = x0.clone().requires_grad_(True)
                sr = s.clone().requires_grad_(True) if s is not None else None
                _eager_ref(xr, thr, sr).backward(g0)

                xg = x0.clone().requires_grad_(True)
                sg = s.clone().requires_grad_(True) if s is not None else None
                yg = fused_l2_clip(xg, thr, sg)
                yg.backward(g0)
                assert _differing(xg.grad, xr.grad) == 0, f"D={dim} {dtype} special dx"
                if s is not None:
                    assert _differing(sg.grad, sr.grad) == 0, f"D={dim} {dtype} special ds"


def test_a_second_derivative_raises() -> None:
    x = torch.randn(1, 4, 8, 128, device="cuda", requires_grad=True)
    g = torch.randn_like(x, requires_grad=True)
    (grad,) = torch.autograd.grad(fused_l2_clip(x, 2.0), x, g, create_graph=True)
    with pytest.raises(RuntimeError, match="twice"):
        grad.sum().backward()


def test_warm_up_leaves_no_compile_and_compile_falls_back() -> None:
    for kernel in (_scale_fp32_kernel, _clip_apply_kernel, _go_dot_xs_kernel, _clip_bwd_kernel):
        kernel.device_caches.clear()
    dev = torch.device("cuda")
    warm_l2_clip_kernels(dev, 128, dtype=torch.bfloat16, scale_dtype=torch.bfloat16, scale_requires_grad=False)
    warm_l2_clip_kernels(dev, 128, dtype=torch.bfloat16)
    warm_l2_clip_kernels(dev, 16, dtype=torch.bfloat16, scale_dtype=torch.bfloat16, scale_requires_grad=False)
    warm = _compiled_binaries()

    for heads, dim, has_scale in ((48, 128, True), (8, 128, False), (48, 16, True), (32, 128, True)):
        for seq in (1, 17, 1024):
            x = torch.randn((1, seq, heads, dim), device=dev, dtype=torch.bfloat16, requires_grad=True)
            s = torch.ones((heads, dim), device=dev, dtype=torch.bfloat16) if has_scale else None
            fused_l2_clip(x, 2.0, s).sum().backward()
            fused_l2_clip(x.detach(), 2.0, s)
    assert _compiled_binaries() == warm, f"mid-run compile: {warm} -> {_compiled_binaries()}"

    def no_kernel(*_args, **_kwargs):
        raise AssertionError("torch.compiler.is_compiling() reached Triton")

    with (
        patch.object(l2_clip._L2Clip, "apply", no_kernel),
        patch.object(torch.compiler, "is_compiling", return_value=True),
    ):
        x = torch.randn(1, 4, 8, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        y = fused_l2_clip(x, 2.0)
        y.sum().backward()


def test_inkling2_modules_match_eager() -> None:
    apply_inkling2_patches()
    for cfg_cls, classes in (
        (Inkling2TextConfig, (Inkling2L2Clip, Inkling2ScaledL2Clip, Inkling2LogScaledL2Clip)),
        (Inkling2LoopTextConfig, (Inkling2LoopL2Clip, Inkling2LoopScaledL2Clip, Inkling2LoopLogScaledL2Clip)),
    ):
        cfg = cfg_cls(
            hidden_size=64, num_attention_heads=4, num_key_value_heads=4, head_dim=16, max_position_embeddings=64
        )
        pos = torch.arange(17, device="cuda")[None, :]
        x0 = (torch.randn(1, 17, 4, 16, device="cuda") * 3.0).bfloat16()
        g0 = torch.randn_like(x0)

        c0, c1, c2 = classes
        for mod, args in (
            (c0(2.0), ()),
            (c1(4, 16, 2.0).to("cuda", torch.bfloat16), ()),
            (c2(cfg, 4, 16, 2.0).to("cuda", torch.bfloat16), (pos,)),
        ):
            xr = x0.clone().requires_grad_(True)
            # Run eager directly using upstream logic via supports=False monkeypatch.
            with (
                patch.object(l2_clip, "supports_l2_clip", return_value=False),
                patch.object(l2_clip, "supports_pos_scale", return_value=False),
            ):
                yr = mod(xr, *args)
                yr.backward(g0)
            xr_grad = xr.grad.clone()
            mod.zero_grad(set_to_none=True)

            xg = x0.clone().requires_grad_(True)
            yg = mod(xg, *args)
            yg.backward(g0)
            assert _differing(yg.detach(), yr.detach()) == 0
            assert _differing(xg.grad, xr_grad) == 0


def test_peak_memory_is_not_above_eager() -> None:
    x = torch.randn(1, 8192, 48, 128, device="cuda", dtype=torch.bfloat16)
    s = torch.rand(48, 128, device="cuda", dtype=torch.bfloat16)
    g = torch.randn_like(x)
    peaks = []
    for use_fused in (False, True):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        inp = x.clone().requires_grad_(True)
        with patch.object(l2_clip, "supports_l2_clip", return_value=use_fused):
            out = fused_l2_clip(inp, 2.0, s)
            out.backward(g)
        torch.cuda.synchronize()
        peaks.append((torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()))
        del inp, out
        torch.cuda.empty_cache()
    log(
        f"  8192x48x128 bf16 peak alloc {peaks[0][0] / 2**20:.1f} -> {peaks[1][0] / 2**20:.1f} MiB, "
        f"reserved {peaks[0][1] / 2**20:.1f} -> {peaks[1][1] / 2**20:.1f} MiB"
    )
    assert peaks[1][0] <= peaks[0][0], f"alloc {peaks[1][0]} > {peaks[0][0]}"
    assert peaks[1][1] <= peaks[0][1], f"reserved {peaks[1][1]} > {peaks[0][1]}"


@gpu_test_main(exact_world_size=1, prefix="l2_clip", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "random_shapes_and_dtypes_are_bit_identical", test_random_shapes_and_dtypes_are_bit_identical)
    record_check(checks, "special_values_are_bit_identical", test_special_values_are_bit_identical)
    record_check(checks, "a_second_derivative_raises", test_a_second_derivative_raises)
    record_check(
        checks,
        "warm_up_leaves_no_compile_and_compile_falls_back",
        test_warm_up_leaves_no_compile_and_compile_falls_back,
    )
    record_check(checks, "inkling2_modules_match_eager", test_inkling2_modules_match_eager)
    record_check(checks, "peak_memory_is_not_above_eager", test_peak_memory_is_not_above_eager)
    return {"checks": checks}


if __name__ == "__main__":
    run()
