#!/usr/bin/env python
"""Short-convolution kernels: raw-bit equivalence for post-conv residual scaling and 4-tap dynamic short convolution
across bf16/fp32, packed documents, edge values, Inkling 2 / Mini modules, compile count, memory, and wall time."""

import gc
import math
import statistics
import time

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels import short_conv_ops
from halo.models.families.inkling2 import _warm_short_conv_kernels, apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
_BITS = {torch.bfloat16: torch.int16, torch.float32: torch.int32}


def _same_bits(a: torch.Tensor, b: torch.Tensor, label: str) -> None:
    bits = _BITS[a.dtype]
    diff = (a.contiguous().view(bits) != b.contiguous().view(bits)).sum().item()
    assert diff == 0, f"{label}: {diff} of {a.numel()} bits differ"


def _eager_dyn(
    x: torch.Tensor, sw: torch.Tensor, dw: torch.Tensor, num_heads: int, pos: torch.Tensor | None
) -> torch.Tensor:
    b_dim, t_dim, hidden = x.shape
    head_dim = hidden // num_heads
    weights = sw.float().T.view(num_heads, head_dim, 4) + dw.float().view(b_dim, t_dim, num_heads, 1, 4)
    if pos is not None:
        reach = pos[:, None] >= torch.arange(4, device=pos.device)
        weights = weights * reach[None, :, None, None, :]
    res = x.float()
    ctx = torch.nn.functional.pad(res.transpose(1, 2), (3, 0))
    windows = ctx.unfold(-1, 4, 1).flip(-1).transpose(1, 2).reshape(b_dim, t_dim, num_heads, head_dim, 4)
    out = (windows * weights).sum(-1).reshape(b_dim, t_dim, hidden)
    return ((out + res) / math.sqrt(9)).to(x.dtype)


def check_bitwise_and_specials() -> None:
    """Bit-identical outputs and gradients across post-conv scaling, residual casts, and dynamic 4-tap convolution."""
    saved_post = short_conv_ops.MIN_POST_CONV_ELEMENTS
    saved_dyn = short_conv_ops.MIN_DYN_CONV_ELEMENTS
    saved_res = short_conv_ops.MIN_RESIDUAL_CAST_ELEMENTS
    short_conv_ops.MIN_POST_CONV_ELEMENTS = 0
    short_conv_ops.MIN_DYN_CONV_ELEMENTS = 0
    short_conv_ops.MIN_RESIDUAL_CAST_ELEMENTS = 0
    try:
        scale5 = math.sqrt(5)
        for out_dt in (torch.bfloat16, torch.float32):
            c = torch.randn(2, 37, 130, device=DEV, dtype=torch.float32, requires_grad=True)
            r = torch.randn(2, 37, 130, device=DEV, dtype=torch.float32, requires_grad=True)
            dy = torch.randn(2, 37, 130, device=DEV, dtype=out_dt)
            ye = ((c + r) / scale5).to(out_dt)
            d_ce, d_re = torch.autograd.grad(ye, (c, r), dy)
            yf = short_conv_ops.conv_residual_scale(c, r, scale5, out_dt)
            d_cf, d_rf = torch.autograd.grad(yf, (c, r), dy)
            _same_bits(yf, ye, f"post_conv fwd {out_dt}")
            _same_bits(d_cf, d_ce, f"post_conv dc {out_dt}")
            _same_bits(d_rf, d_re, f"post_conv dr {out_dt}")

        a0 = torch.randn(2, 37, 130, device=DEV, dtype=torch.bfloat16)
        b0 = torch.randn(2, 37, 130, device=DEV, dtype=torch.bfloat16)
        r0 = torch.randn(2, 37, 130, device=DEV, dtype=torch.float32)
        dy_fp32 = torch.randn(2, 37, 130, device=DEV, dtype=torch.float32)
        dy_bf16 = torch.randn(2, 37, 130, device=DEV, dtype=torch.bfloat16)
        dy_bf16.view(torch.uint16)[0, 0, :4] = torch.tensor(
            [0x8000, 0x7FC0, 0xFFC0, 0x7F80], dtype=torch.uint16, device=DEV
        )
        ae, be = a0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
        af, bf = a0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
        ye_add = ae.float() + be.float()
        yf_add = short_conv_ops.residual_add_fp32(af, bf)
        _same_bits(yf_add, ye_add, "res_add_fp32 fwd")
        dae, dbe = torch.autograd.grad(ye_add, (ae, be), dy_fp32)
        daf, dbf = torch.autograd.grad(yf_add, (af, bf), dy_fp32)
        _same_bits(daf, dae, "res_add_fp32 da")
        _same_bits(dbf, dbe, "res_add_fp32 db")

        re_t, xe_t = r0.clone().requires_grad_(True), a0.clone().requires_grad_(True)
        rf_t, xf_t = r0.clone().requires_grad_(True), a0.clone().requires_grad_(True)
        ye_cast = (re_t + xe_t).to(torch.bfloat16)
        yf_cast = short_conv_ops.residual_add_to_dtype(rf_t, xf_t, torch.bfloat16)
        _same_bits(yf_cast, ye_cast, "res_add_to_dtype fwd")
        dre, dxe = torch.autograd.grad(ye_cast, (re_t, xe_t), dy_bf16)
        drf, dxf = torch.autograd.grad(yf_cast, (rf_t, xf_t), dy_bf16)
        _same_bits(drf, dre, "res_add_to_dtype dr")
        _same_bits(dxf, dxe, "res_add_to_dtype dx")

        nan_bits = torch.tensor([0x7FC01234, 0xFFC00001], dtype=torch.uint32, device=DEV).view(torch.float32)
        gen = torch.Generator(device=DEV).manual_seed(11)
        pos = torch.cat([torch.arange(150), torch.arange(150)]).to(DEV)
        for dt in (torch.bfloat16, torch.float32):
            for num_heads, head_dim in ((8, 128), (4, 19)):
                b_dim, t_dim = 1, 300
                x0 = torch.randn(b_dim, t_dim, num_heads * head_dim, device=DEV, generator=gen).to(dt)
                sw0 = torch.randn(4, num_heads * head_dim, device=DEV, generator=gen).to(dt)
                dw0 = torch.randn(b_dim, t_dim, num_heads * 4, device=DEV, generator=gen).to(dt)
                dy = torch.randn(b_dim, t_dim, num_heads * head_dim, device=DEV, generator=gen).to(dt)
                with torch.no_grad():
                    x0[0, 5, 0], x0[0, 9, 1], x0[0, 12, 2] = 0.0, -0.0, nan_bits[0].to(dt)
                    sw0[1, 3] = nan_bits[1].to(dt)
                for p in (None, pos):
                    for nx, nsw, ndw in ((True, True, True), (True, False, True), (False, True, False)):
                        xe = x0.clone().requires_grad_(nx)
                        swe = sw0.clone().requires_grad_(nsw)
                        dwe = dw0.clone().requires_grad_(ndw)
                        xf = x0.clone().requires_grad_(nx)
                        swf = sw0.clone().requires_grad_(nsw)
                        dwf = dw0.clone().requires_grad_(ndw)
                        ye = _eager_dyn(xe, swe, dwe, num_heads, p)
                        yf = short_conv_ops.dynamic_short_conv(xf, swf, dwf, num_heads, p)
                        _same_bits(yf, ye, f"dyn fwd {dt} {(num_heads, head_dim)} pos={p is not None}")
                        ge = torch.autograd.grad(ye, [t for t, fl in ((xe, nx), (swe, nsw), (dwe, ndw)) if fl], dy)
                        gf = torch.autograd.grad(yf, [t for t, fl in ((xf, nx), (swf, nsw), (dwf, ndw)) if fl], dy)
                        for idx, (a, b) in enumerate(zip(gf, ge, strict=True)):
                            _same_bits(a, b, f"dyn bwd[{idx}] {dt} {(nx, nsw, ndw)}")
    finally:
        short_conv_ops.MIN_POST_CONV_ELEMENTS = saved_post
        short_conv_ops.MIN_DYN_CONV_ELEMENTS = saved_dyn
        short_conv_ops.MIN_RESIDUAL_CAST_ELEMENTS = saved_res


def check_module_parity() -> None:
    """Patched Inkling2 and Inkling2Loop DynamicShortConvolution match upstream bits on packed and unpacked rows."""
    saved_dyn = short_conv_ops.MIN_DYN_CONV_ELEMENTS
    short_conv_ops.MIN_DYN_CONV_ELEMENTS = 0
    try:
        apply_inkling2_patches()
        for cls in (
            inkling2_modeling.Inkling2DynamicShortConvolution,
            inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution,
        ):
            torch.manual_seed(7)
            mod = cls(hidden_size=1024, input_size=1024, num_heads=8, conv_kernel_size=4, layer_idx=0, conv_idx=0).to(
                DEV, dtype=torch.bfloat16
            )
            x = torch.randn(1, 256, 1024, device=DEV, dtype=torch.bfloat16)
            dyn = torch.randn(1, 256, 1024, device=DEV, dtype=torch.bfloat16)
            go = torch.randn(1, 256, 1024, device=DEV, dtype=torch.bfloat16)
            positions = torch.cat([torch.arange(100), torch.arange(156)]).to(DEV).unsqueeze(0)

            for pos in (None, positions):
                mod.document_positions = pos
                x_g = x.clone().requires_grad_()
                d_g = dyn.clone().requires_grad_()
                mod.zero_grad(set_to_none=True)
                y_got = mod(x_g, d_g)
                y_got.backward(go)
                grads_got = [x_g.grad, d_g.grad, *(p.grad.clone() for p in mod.parameters())]

                # Upstream path: call with seq_idx/mask or compare directly against eager reference + weight_proj.
                x_e = x.clone().requires_grad_()
                d_e = dyn.clone().requires_grad_()
                mod.zero_grad(set_to_none=True)
                y_want = _eager_dyn(
                    x_e, mod.static_weight, mod.weight_proj(d_e), 8, pos[0] if pos is not None else None
                )
                y_want.backward(go)
                grads_want = [x_e.grad, d_e.grad, *(p.grad.clone() for p in mod.parameters())]
                mod.document_positions = None
                _same_bits(y_got, y_want, f"{cls.__name__} out pos={pos is not None}")
                for idx, (a, b) in enumerate(zip(grads_got, grads_want, strict=True)):
                    _same_bits(a, b, f"{cls.__name__} grad[{idx}] pos={pos is not None}")
    finally:
        short_conv_ops.MIN_DYN_CONV_ELEMENTS = saved_dyn


def check_warmup_threshold_and_guards() -> None:
    """Warmup compiles 0 mid-run binaries; thresholds gate small inputs; torch.compile runs eager."""
    saved_post = short_conv_ops.MIN_POST_CONV_ELEMENTS
    saved_dyn = short_conv_ops.MIN_DYN_CONV_ELEMENTS
    saved_res = short_conv_ops.MIN_RESIDUAL_CAST_ELEMENTS
    short_conv_ops.MIN_POST_CONV_ELEMENTS = 0
    short_conv_ops.MIN_DYN_CONV_ELEMENTS = 0
    short_conv_ops.MIN_RESIDUAL_CAST_ELEMENTS = 0
    try:
        dev = torch.cuda.current_device()
        kernels = (
            short_conv_ops._post_conv_fwd_kernel,
            short_conv_ops._post_conv_bwd_kernel,
            short_conv_ops._dyn_conv_fwd_kernel,
            short_conv_ops._dyn_conv_bwd_kernel,
        )
        for fn in kernels:
            fn.device_caches.clear()
        apply_inkling2_patches()
        shell = inkling2_modeling.Inkling2DynamicShortConvolution(1024, 1024, 8, 4, 0, 0).to(DEV, dtype=torch.bfloat16)
        _warm_short_conv_kernels(shell)
        warm = sum(len(fn.device_caches[dev][0]) for fn in kernels)
        assert warm > 0
        pos = torch.arange(300, device=DEV)
        for dt in (torch.bfloat16, torch.float32):
            c = torch.randn(1, 300, 1024, device=DEV, dtype=torch.float32, requires_grad=True)
            r = torch.randn(1, 300, 1024, device=DEV, dtype=torch.float32, requires_grad=True)
            short_conv_ops.conv_residual_scale(c, r, math.sqrt(5), dt).float().sum().backward()
            for p in (None, pos):
                for nx, nw in ((True, True), (True, False), (False, True), (False, False)):
                    x = torch.randn(1, 300, 1024, device=DEV, dtype=dt, requires_grad=nx)
                    sw = torch.randn(4, 1024, device=DEV, dtype=dt, requires_grad=nw)
                    dw = torch.randn(1, 300, 32, device=DEV, dtype=dt, requires_grad=nw)
                    y = short_conv_ops.dynamic_short_conv(x, sw, dw, 8, p)
                    if nx or nw:
                        y.float().sum().backward()
        after = sum(len(fn.device_caches[dev][0]) for fn in kernels)
        assert after == warm, f"compiled {after - warm} binaries after warmup"

        x2 = torch.randn(1, 16, 64, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        sw2 = torch.randn(4, 64, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        dw2 = torch.randn(1, 16, 16, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        compiled = torch.compile(lambda a, b, c: short_conv_ops.dynamic_short_conv(a, b, c, 4, None))
        _same_bits(compiled(x2, sw2, dw2), _eager_dyn(x2, sw2, dw2, 4, None), "torch.compile fallback")
    finally:
        short_conv_ops.MIN_POST_CONV_ELEMENTS = saved_post
        short_conv_ops.MIN_DYN_CONV_ELEMENTS = saved_dyn
        short_conv_ops.MIN_RESIDUAL_CAST_ELEMENTS = saved_res

    assert not short_conv_ops.supports_dynamic_short_conv(
        torch.empty(1, 128, 1024, device=DEV, dtype=torch.bfloat16),
        torch.empty(4, 1024, device=DEV, dtype=torch.bfloat16),
        torch.empty(1, 128, 32, device=DEV, dtype=torch.bfloat16),
        num_heads=8,
        kernel_size=4,
    )

    # Short-conv residual guards: non-contiguous, D % 8 != 0, grad vs no_grad thresholds, and @once_differentiable.
    w_4608 = torch.empty(4608, 4, device=DEV, dtype=torch.bfloat16)
    x_nc = torch.randn(2, 4608, 769, device=DEV, dtype=torch.bfloat16).transpose(1, 2)
    assert not short_conv_ops.supports_short_conv_residual(x_nc, w_4608)
    assert not short_conv_ops.supports_short_conv_residual(
        torch.empty(1, 1024, 100, device=DEV, dtype=torch.bfloat16),
        torch.empty(100, 4, device=DEV, dtype=torch.bfloat16),
    )
    x_mid = torch.empty(1, 4096, 4608, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    x_big = torch.empty(1, 8192, 4608, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    x_small = torch.empty(1, 128, 4608, device=DEV, dtype=torch.bfloat16)
    assert not short_conv_ops.supports_short_conv_residual(x_mid, w_4608)
    assert short_conv_ops.supports_short_conv_residual(x_big, w_4608)
    with torch.no_grad():
        assert short_conv_ops.supports_short_conv_residual(x_mid, w_4608)
        assert not short_conv_ops.supports_short_conv_residual(x_small, w_4608)

    apply_inkling2_patches()
    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    saved_sc = short_conv_ops.MIN_SHORT_CONV_ELEMENTS
    saved_ng = short_conv_ops.MIN_SHORT_CONV_NO_GRAD_ELEMENTS
    short_conv_ops.MIN_SHORT_CONV_ELEMENTS = 0
    short_conv_ops.MIN_SHORT_CONV_NO_GRAD_ELEMENTS = 0
    try:
        mod_nc = inkling2_modeling.Inkling2ShortConvolution(4608, 4, 0, 0).to(DEV, dtype=torch.bfloat16)
        mod_nc.conv1d.bias = torch.nn.Parameter(torch.randn(4608, device=DEV, dtype=torch.bfloat16))
        x_nc_a = x_nc.clone().detach().requires_grad_(True)
        x_nc_b = x_nc.clone().detach().requires_grad_(True)
        go_nc = torch.randn_like(x_nc)

        res_ref = x_nc_a.float()
        conv_ref = inkling2_modeling.causal_conv1d_fn(
            res_ref.transpose(1, 2), mod_nc.conv1d.weight.squeeze(1), mod_nc.conv1d.bias
        )
        y_ref = ((conv_ref.transpose(1, 2) + res_ref) / math.sqrt(5)).to(torch.bfloat16)
        y_ref.backward(go_nc)
        gw_ref = mod_nc.conv1d.weight.grad.clone()
        gb_ref = mod_nc.conv1d.bias.grad.clone()

        mod_nc.conv1d.weight.grad = None
        mod_nc.conv1d.bias.grad = None
        y_nc = mod_nc(x_nc_b)
        y_nc.backward(go_nc)
        _same_bits(y_nc, y_ref, "non-contig fallback y")
        _same_bits(x_nc_b.grad, x_nc_a.grad, "non-contig fallback dx")
        _same_bits(mod_nc.conv1d.weight.grad, gw_ref, "non-contig fallback dw")
        _same_bits(mod_nc.conv1d.bias.grad, gb_ref, "non-contig fallback db")
    finally:
        short_conv_ops.MIN_SHORT_CONV_ELEMENTS = saved_sc
        short_conv_ops.MIN_SHORT_CONV_NO_GRAD_ELEMENTS = saved_ng
        torch.use_deterministic_algorithms(prev_det)

    x_od = torch.randn(1, 256, 4608, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    w_od = torch.randn(4608, 4, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    y_od = short_conv_ops.short_conv_residual(x_od, w_od, None, math.sqrt(5))
    (gx_od,) = torch.autograd.grad(
        y_od, (x_od,), grad_outputs=torch.ones_like(y_od, requires_grad=True), create_graph=True
    )
    try:
        gx_od.float().sum().backward()
        raise AssertionError("Expected @once_differentiable RuntimeError on double backward")
    except RuntimeError as err:
        assert "once_differentiable" in str(err), err


def check_memory_and_wall_time() -> None:
    """DynamicShortConvolution cuts peak memory (GC on/off) and speeds up T=1024, 8192."""
    for disable_gc in (False, True):
        was_gc = gc.isenabled()
        if disable_gc:
            gc.disable()
        try:
            x = torch.randn(1, 8192, 1024, device=DEV, dtype=torch.bfloat16, requires_grad=True)
            sw = torch.randn(4, 1024, device=DEV, dtype=torch.bfloat16, requires_grad=True)
            dw = torch.randn(1, 8192, 32, device=DEV, dtype=torch.bfloat16, requires_grad=True)
            dy = torch.randn(1, 8192, 1024, device=DEV, dtype=torch.bfloat16)

            def meas(fn):
                x.grad = sw.grad = dw.grad = None
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                fn(x, sw, dw).backward(dy)
                torch.cuda.synchronize()
                return torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()

            ae, re = meas(lambda a, b, c: _eager_dyn(a, b, c, 8, None))
            af, rf = meas(lambda a, b, c: short_conv_ops.dynamic_short_conv(a, b, c, 8, None))
            assert af <= ae and rf <= re, f"memory regression gc_off={disable_gc}: {af}/{rf} vs {ae}/{re}"
        finally:
            if was_gc:
                gc.enable()
    log(
        f"  8k memory: eager {ae / 2**20:.1f} MiB -> fused {af / 2**20:.1f} MiB (resv {re / 2**20:.1f} -> {rf / 2**20:.1f} MiB)"
    )

    for tokens in (1024, 8192):
        x = torch.randn(1, tokens, 1024, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        sw = torch.randn(4, 1024, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        dw = torch.randn(1, tokens, 32, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(1, tokens, 1024, device=DEV, dtype=torch.bfloat16)

        def step(fn, x=x, sw=sw, dw=dw, dy=dy):
            x.grad = sw.grad = dw.grad = None
            fn(x, sw, dw).backward(dy)

        for _ in range(5):
            step(lambda a, b, c: _eager_dyn(a, b, c, 8, None))
            step(lambda a, b, c: short_conv_ops.dynamic_short_conv(a, b, c, 8, None))
        torch.cuda.synchronize()
        te, tf = [], []
        for _ in range(25):
            for fn, lst in (
                (lambda a, b, c: _eager_dyn(a, b, c, 8, None), te),
                (lambda a, b, c: short_conv_ops.dynamic_short_conv(a, b, c, 8, None), tf),
            ):
                t0 = time.perf_counter()
                step(fn)
                torch.cuda.synchronize()
                lst.append((time.perf_counter() - t0) * 1e3)
        me, mf = statistics.median(te), statistics.median(tf)
        log(f"  wall T={tokens} fwd+bwd: eager {me:.3f} ms, fused {mf:.3f} ms ({me / mf:.2f}x)")
        assert mf <= 1.02 * me, f"T={tokens} slower: {mf:.3f} vs {me:.3f} ms"


@gpu_test_main(exact_world_size=1, prefix="short_conv_ops", partial_state=False)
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
