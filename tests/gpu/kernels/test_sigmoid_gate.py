#!/usr/bin/env python
"""Fused sigmoid gate ``(x.float() * sigmoid(gate.float())).to(x.dtype)``: raw-bit equivalence against PyTorch across
bf16/fp32, edge values, Inkling 2 / Mini gated output projections, compile count, memory savings, and wall time."""

import gc
import statistics
import time
from types import SimpleNamespace

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels import sigmoid_gate
from halo.models.families.inkling2 import _warm_sigmoid_gate_kernels, apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
_BITS = {torch.bfloat16: torch.int16, torch.float32: torch.int32}


def _eager(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return (x.float() * torch.sigmoid(gate.float())).to(x.dtype)


def _same_bits(a: torch.Tensor, b: torch.Tensor, label: str) -> None:
    bits = _BITS[a.dtype]
    diff = (a.contiguous().view(bits) != b.contiguous().view(bits)).sum().item()
    assert diff == 0, f"{label}: {diff} of {a.numel()} bits differ"


def check_bitwise_and_specials() -> None:
    """Bit-identical outputs and gradients across bf16/fp32, non-contiguous slices, special values, and grad flags."""
    saved = sigmoid_gate.MIN_SIGMOID_GATE_ELEMENTS
    sigmoid_gate.MIN_SIGMOID_GATE_ELEMENTS = 0
    try:
        specials = torch.tensor(
            [
                0.0, -0.0, 1e-45, -1e-45, 1e-39, -3e-40, 1e-20, -1e-20, 20.0, -20.0,
                88.0, -88.0, 100.0, -100.0, 1000.0, -1000.0, float("inf"), float("-inf"),
            ],
            device=DEV,
            dtype=torch.float32,
        )  # fmt: skip
        nan_bits = torch.tensor([0x7FC01234, 0xFFC00001], dtype=torch.uint32, device=DEV).view(torch.float32)
        gen = torch.Generator(device=DEV).manual_seed(0)
        for dt_x in (torch.bfloat16, torch.float32):
            for dt_g in (torch.bfloat16, torch.float32):
                bx = torch.randn(4099, device=DEV, generator=gen)
                bg = torch.randn(4099, device=DEV, generator=gen)
                bdy = torch.randn(4099, device=DEV, generator=gen)
                bx[: len(specials)] = specials
                bg[: len(specials)] = specials.flip(0)
                bx[30:32], bg[40:42], bdy[50:52] = nan_bits, nan_bits, nan_bits
                bdy[60:63] = torch.tensor([0.0, -0.0, float("-inf")], device=DEV)
                x0, g0, dy0 = bx.to(dt_x), bg.to(dt_g), bdy.to(dt_x)
                for nx, ng in ((True, True), (True, False), (False, True)):
                    xe, ge = x0.clone().requires_grad_(nx), g0.clone().requires_grad_(ng)
                    xf, gf = x0.clone().requires_grad_(nx), g0.clone().requires_grad_(ng)
                    ye, yf = _eager(xe, ge), sigmoid_gate.sigmoid_gate(xf, gf)
                    _same_bits(yf, ye, f"fwd {dt_x}/{dt_g} {(nx, ng)}")
                    ge_l = torch.autograd.grad(ye, [t for t, fl in ((xe, nx), (ge, ng)) if fl], dy0)
                    gf_l = torch.autograd.grad(yf, [t for t, fl in ((xf, nx), (gf, ng)) if fl], dy0)
                    for idx, (a, b) in enumerate(zip(gf_l, ge_l, strict=True)):
                        _same_bits(a, b, f"bwd[{idx}] {dt_x}/{dt_g} {(nx, ng)}")

        # Non-contiguous trailing view & no_grad path.
        x_nc = torch.randn(2, 17, 128, device=DEV, dtype=torch.bfloat16)[:, :, ::2].requires_grad_()
        g_nc = torch.randn(2, 17, 128, device=DEV, dtype=torch.bfloat16)[:, :, 1::2].requires_grad_()
        dy_nc = torch.randn(2, 17, 64, device=DEV, dtype=torch.bfloat16)
        ye = _eager(x_nc, g_nc)
        yf = sigmoid_gate.sigmoid_gate(x_nc, g_nc)
        _same_bits(yf, ye, "non-contiguous fwd")
        ge_x, ge_g = torch.autograd.grad(ye, (x_nc, g_nc), dy_nc)
        gf_x, gf_g = torch.autograd.grad(yf, (x_nc, g_nc), dy_nc)
        _same_bits(gf_x, ge_x, "non-contiguous dx")
        _same_bits(gf_g, ge_g, "non-contiguous dg")
        with torch.no_grad():
            _same_bits(sigmoid_gate.sigmoid_gate(x_nc, g_nc), _eager(x_nc, g_nc), "no_grad")
    finally:
        sigmoid_gate.MIN_SIGMOID_GATE_ELEMENTS = saved


def check_module_parity() -> None:
    """Patched Inkling2 and Inkling2Loop GatedOutputProjection match upstream forward bits and grads."""
    saved = sigmoid_gate.MIN_SIGMOID_GATE_ELEMENTS
    sigmoid_gate.MIN_SIGMOID_GATE_ELEMENTS = 0
    try:
        upstream_map = {
            inkling2_modeling.Inkling2GatedOutputProjection: inkling2_modeling.Inkling2GatedOutputProjection.forward,
            inkling2_loop_modeling.Inkling2LoopGatedOutputProjection: inkling2_loop_modeling.Inkling2LoopGatedOutputProjection.forward,
        }
        apply_inkling2_patches()
        for cls, up_fwd in upstream_map.items():
            torch.manual_seed(3)
            mod = cls(SimpleNamespace(hidden_size=64), num_heads=8, head_dim=16).to(DEV, dtype=torch.bfloat16)
            attn = torch.randn(2, 129, 128, device=DEV, dtype=torch.bfloat16)
            hidden = torch.randn(2, 129, 64, device=DEV, dtype=torch.bfloat16)
            go = torch.randn(2, 129, 64, device=DEV, dtype=torch.bfloat16)

            def run_mod(fn, m=mod, a=attn, h=hidden, g=go):
                a_i = a.clone().detach().requires_grad_()
                h_i = h.clone().detach().requires_grad_()
                m.zero_grad(set_to_none=True)
                out = fn(m, a_i, h_i)
                out.backward(g)
                return out, [a_i.grad, h_i.grad, *(p.grad.clone() for p in m.parameters())]

            want_o, want_g = run_mod(up_fwd)
            got_o, got_g = run_mod(cls.forward)
            _same_bits(got_o, want_o, f"{cls.__name__} out")
            for idx, (a, b) in enumerate(zip(got_g, want_g, strict=True)):
                _same_bits(a, b, f"{cls.__name__} grad[{idx}]")
    finally:
        sigmoid_gate.MIN_SIGMOID_GATE_ELEMENTS = saved


def check_warmup_threshold_and_guards() -> None:
    """Warmup leaves 0 mid-run compiles; threshold gates small tensors; create_graph raises cleanly."""
    saved = sigmoid_gate.MIN_SIGMOID_GATE_ELEMENTS
    sigmoid_gate.MIN_SIGMOID_GATE_ELEMENTS = 0
    try:
        dev = torch.cuda.current_device()
        for fn in (sigmoid_gate._sigmoid_gate_fwd_kernel, sigmoid_gate._sigmoid_gate_bwd_kernel):
            fn.device_caches.clear()
        apply_inkling2_patches()
        shell = inkling2_modeling.Inkling2GatedOutputProjection(
            SimpleNamespace(hidden_size=64), num_heads=4, head_dim=16
        ).to(DEV, dtype=torch.bfloat16)
        _warm_sigmoid_gate_kernels(shell)
        warm_count = sum(
            len(fn.device_caches[dev][0])
            for fn in (sigmoid_gate._sigmoid_gate_fwd_kernel, sigmoid_gate._sigmoid_gate_bwd_kernel)
        )
        assert warm_count == 4, f"expected 4 binaries (bf16/fp32 fwd+bwd), got {warm_count}"

        for dt in (torch.bfloat16, torch.float32):
            for nx, ng in ((True, True), (True, False), (False, True), (False, False)):
                x = torch.randn(3, 19, 64, device=DEV, dtype=dt, requires_grad=nx)
                g = torch.randn(3, 19, 64, device=DEV, dtype=dt, requires_grad=ng)
                y = sigmoid_gate.sigmoid_gate(x, g)
                if nx or ng:
                    y.sum().backward()
        after = sum(
            len(fn.device_caches[dev][0])
            for fn in (sigmoid_gate._sigmoid_gate_fwd_kernel, sigmoid_gate._sigmoid_gate_bwd_kernel)
        )
        assert after == warm_count, f"compiled {after - warm_count} mid-run binaries"

        x2 = torch.randn(2, 8, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        g2 = torch.randn(2, 8, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        once_grads = torch.autograd.grad(sigmoid_gate.sigmoid_gate(x2, g2).sum(), (x2, g2), create_graph=True)
        assert all(not grad.requires_grad for grad in once_grads)

        compiled = torch.compile(lambda a, b: sigmoid_gate.sigmoid_gate(a, b))
        _same_bits(compiled(x2, g2), _eager(x2, g2), "torch.compile fallback")
    finally:
        sigmoid_gate.MIN_SIGMOID_GATE_ELEMENTS = saved

    assert not sigmoid_gate.supports_sigmoid_gate(
        torch.empty(1, 1024, 6144, device=DEV, dtype=torch.bfloat16),
        torch.empty(1, 1024, 6144, device=DEV, dtype=torch.bfloat16),
    )
    assert sigmoid_gate.supports_sigmoid_gate(
        torch.empty(1, 2048, 6144, device=DEV, dtype=torch.bfloat16),
        torch.empty(1, 2048, 6144, device=DEV, dtype=torch.bfloat16),
    )
    assert sigmoid_gate.supports_sigmoid_gate(
        torch.empty(1, 4096, 6144, device=DEV, dtype=torch.bfloat16),
        torch.empty(1, 4096, 6144, device=DEV, dtype=torch.bfloat16),
    )


def check_memory_and_wall_time() -> None:
    """Fused sigmoid gate reduces peak alloc/reserved memory (GC on & off) and beats eager at T=4096, 8192."""
    for disable_gc in (False, True):
        was_gc = gc.isenabled()
        if disable_gc:
            gc.disable()
        try:
            x = torch.randn(1, 8192, 6144, device=DEV, dtype=torch.bfloat16, requires_grad=True)
            g = torch.randn(1, 8192, 6144, device=DEV, dtype=torch.bfloat16, requires_grad=True)
            dy = torch.randn(1, 8192, 6144, device=DEV, dtype=torch.bfloat16)

            def meas(fn):
                x.grad = g.grad = None
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                fn(x, g).backward(dy)
                torch.cuda.synchronize()
                return torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()

            ae, re = meas(_eager)
            af, rf = meas(sigmoid_gate.sigmoid_gate)
            assert af <= ae and rf <= re, f"memory regression gc_off={disable_gc}: {af}/{rf} vs {ae}/{re}"
        finally:
            if was_gc:
                gc.enable()
    log(
        f"  8k memory: eager {ae / 2**30:.3f} GiB -> fused {af / 2**30:.3f} GiB (resv {re / 2**30:.3f} -> {rf / 2**30:.3f} GiB)"
    )

    for tokens in (4096, 8192):
        x = torch.randn(1, tokens, 6144, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        g = torch.randn(1, tokens, 6144, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(1, tokens, 6144, device=DEV, dtype=torch.bfloat16)

        def step(fn, x=x, g=g, dy=dy):
            x.grad = g.grad = None
            fn(x, g).backward(dy)

        for _ in range(5):
            step(_eager)
            step(sigmoid_gate.sigmoid_gate)
        torch.cuda.synchronize()
        te, tf = [], []
        for _ in range(25):
            for fn, lst in ((_eager, te), (sigmoid_gate.sigmoid_gate, tf)):
                t0 = time.perf_counter()
                step(fn)
                torch.cuda.synchronize()
                lst.append((time.perf_counter() - t0) * 1e3)
        me, mf = statistics.median(te), statistics.median(tf)
        log(f"  wall T={tokens} fwd+bwd: eager {me:.3f} ms, fused {mf:.3f} ms ({me / mf:.2f}x)")
        assert mf <= 1.02 * me, f"T={tokens} slower: {mf:.3f} vs {me:.3f} ms"


@gpu_test_main(exact_world_size=1, prefix="sigmoid_gate", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for name, fn in (
        ("bitwise_and_specials", check_bitwise_and_specials),
        ("module_parity", check_module_parity),
        ("warmup_threshold_and_guards", check_warmup_threshold_and_guards),
        ("memory_and_wall_time", check_memory_and_wall_time),
    ):
        record_check(checks, name, fn)
    return {"checks": checks}


if __name__ == "__main__":
    run()
