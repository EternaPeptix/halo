"""Bit-exact CUDA kernels for Inkling 2 short convolutions: post-convolution residual scaling for ``ShortConvolution``
and fused 4-tap forward/backward for ``DynamicShortConvolution`` (using ATen's exact strided pairwise reduction)."""

from __future__ import annotations

import math
from typing import Any

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.runtime.jit import JITFunction

try:
    from causal_conv1d.causal_conv1d_interface import (
        causal_conv1d_bwd_function as _causal_conv1d_bwd,
    )
    from causal_conv1d.causal_conv1d_interface import (
        causal_conv1d_fwd_function as _causal_conv1d_fwd,
    )
except (ImportError, TypeError):
    _causal_conv1d_fwd = None
    _causal_conv1d_bwd = None

BLOCK = 1024
BLOCK_HEAD = 128
NUM_WARPS = 4
NUM_POST_WARPS = 8
_FLOATS = (torch.bfloat16, torch.float32)
# Post-conv Triton beats PyTorch pointwise add/div/cast from 16M elements up (e.g. D=4608 at 4k+).
MIN_POST_CONV_ELEMENTS = 16 * 1024 * 1024
# Fused pre/post short-conv autograd beats upstream from 32M elements up in grad mode, and 1M in no_grad.
MIN_SHORT_CONV_ELEMENTS = 32 * 1024 * 1024
MIN_SHORT_CONV_NO_GRAD_ELEMENTS = 1024 * 1024
# DynamicShortConv fused kernel beats PyTorch pad/unfold/flip/sum from 512K elements up (T >= 512 at D=1024).
MIN_DYN_CONV_ELEMENTS = 512 * 1024
# Inter-sublayer fp32/bf16 residual add-and-cast beats multi-kernel PyTorch casts from 2M elements up (T >= 512 at D=4608).
MIN_RESIDUAL_CAST_ELEMENTS = 2 * 1024 * 1024
_I32_MAX = 2147483647
_post_conv_ck_cache: dict[tuple[int, torch.dtype], tuple[Any, Any, Any, Any]] = {}
_ck_cache: dict[tuple[Any, ...], Any] = {}


def _int_spec(v: int) -> tuple[bool, bool]:
    return (v > _I32_MAX or v < -2147483648, (v & 15) == 0)


def _ptr_spec(t: torch.Tensor) -> tuple[torch.dtype, bool]:
    return (t.dtype, (t.data_ptr() & 15) == 0)


def _launch_cached(
    kernel: Any,
    tag: str,
    key_extra: tuple[Any, ...],
    grid: tuple[int, int, int],
    tensors: tuple[torch.Tensor, ...],
    all_args: tuple[Any, ...],
    **options: Any,
) -> None:
    use_ck = isinstance(kernel, JITFunction) and all(type(t) is torch.Tensor and t.is_cuda for t in tensors)
    if use_ck:
        dev = tensors[0].device
        dev_idx = torch.cuda.current_device() if dev.index is None else dev.index
        dev_caches = kernel.device_caches.get(dev_idx)
        if not dev_caches or not dev_caches[0]:
            for key in [k for k in _ck_cache if k[0] == tag]:
                del _ck_cache[key]
        ck_key = (tag, dev_idx, *(_ptr_spec(t) for t in tensors), *key_extra)
        ck = _ck_cache.get(ck_key)
        if ck is not None:
            ck[grid](*all_args)
            return
    grid_arg = (grid[0],) if grid[1] == 1 and grid[2] == 1 else (grid[0], grid[1])
    ck = kernel[grid_arg](*all_args, **options)
    if use_ck and ck is not None and callable(getattr(ck, "__getitem__", None)):
        _ck_cache[ck_key] = ck


@triton.jit(do_not_specialize=["n_elts"])
def _cast_fp32_kernel(src_ptr, dst_ptr, n_elts, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elts
    x = tl.load(src_ptr + offs, mask=mask).to(tl.float32)
    tl.store(dst_ptr + offs, x, mask=mask)


@triton.jit(do_not_specialize=["n_elts", "inv_scale"])
def _post_conv_fwd_kernel(conv_ptr, res_ptr, out_ptr, n_elts, inv_scale, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elts
    c = tl.load(conv_ptr + offs, mask=mask)
    r = tl.load(res_ptr + offs, mask=mask).to(tl.float32)
    tl.store(out_ptr + offs, ((c + r) * inv_scale).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elts", "inv_scale"])
def _post_conv_bwd_kernel(dy_ptr, dconv_ptr, n_elts, inv_scale, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elts
    dy = tl.load(dy_ptr + offs, mask=mask).to(tl.float32)
    tl.store(dconv_ptr + offs, dy * inv_scale, mask=mask)


@triton.jit(do_not_specialize=["n_elts"])
def _add_cast_kernel(a_ptr, b_ptr, out_ptr, n_elts, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elts
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, (a + b).to(out_ptr.dtype.element_ty), mask=mask)


def _get_post_conv_kernels(device: torch.device, out_dtype: torch.dtype) -> tuple[Any, Any, Any, Any]:
    dev_idx = torch.cuda.current_device() if device.index is None else device.index
    key = (dev_idx, out_dtype)
    cached = _post_conv_ck_cache.get(key)
    dev_caches = _post_conv_fwd_kernel.device_caches.get(dev_idx)
    if cached is not None and dev_caches and dev_caches[0]:
        return cached
    with torch.cuda.device(device):
        out_dummy = torch.empty(1, device=device, dtype=out_dtype)
        fp32_dummy = torch.empty(1, device=device, dtype=torch.float32)
        cast_ck = (
            _cast_fp32_kernel.warmup(out_dummy, fp32_dummy, 1, BLOCK=BLOCK, num_warps=NUM_POST_WARPS, grid=(1,))
            if out_dtype != torch.float32
            else None
        )
        post_fwd_ck = _post_conv_fwd_kernel.warmup(
            fp32_dummy,
            fp32_dummy,
            out_dummy,
            1,
            1.0,
            BLOCK=BLOCK,
            num_warps=NUM_POST_WARPS,
            enable_fp_fusion=False,
            grid=(1,),
        )
        post_bwd_ck = _post_conv_bwd_kernel.warmup(
            out_dummy,
            fp32_dummy,
            1,
            1.0,
            BLOCK=BLOCK,
            num_warps=NUM_POST_WARPS,
            enable_fp_fusion=False,
            grid=(1,),
        )
        add_cast_ck = _add_cast_kernel.warmup(
            fp32_dummy,
            fp32_dummy,
            out_dummy,
            1,
            BLOCK=BLOCK,
            num_warps=NUM_POST_WARPS,
            enable_fp_fusion=False,
            grid=(1,),
        )
        for ck in (cast_ck, post_fwd_ck, post_bwd_ck, add_cast_ck):
            if ck is not None:
                ck._init_handles()
    kernels = (cast_ck, post_fwd_ck, post_bwd_ck, add_cast_ck)
    _post_conv_ck_cache[key] = kernels
    return kernels


class _PostConvScale(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, conv_btd: torch.Tensor, res_fp32: torch.Tensor, scale: float, out_dtype: torch.dtype
    ) -> torch.Tensor:
        c = conv_btd.contiguous()
        r = res_fp32.contiguous()
        inv_scale = float(1.0 / scale)
        out = torch.empty(c.shape, device=c.device, dtype=out_dtype)
        _, post_fwd_ck, _, _ = _get_post_conv_kernels(c.device, out_dtype)
        post_fwd_ck[(triton.cdiv(c.numel(), BLOCK), 1, 1)](c, r, out, c.numel(), inv_scale)
        ctx.inv_scale = inv_scale
        ctx.shape = c.shape
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        dy = grad_out.contiguous()
        d_both = torch.empty(ctx.shape, device=dy.device, dtype=torch.float32)
        _, _, post_bwd_ck, _ = _get_post_conv_kernels(dy.device, dy.dtype)
        post_bwd_ck[(triton.cdiv(dy.numel(), BLOCK), 1, 1)](dy, d_both, dy.numel(), ctx.inv_scale)
        return d_both, d_both, None, None


def conv_residual_scale(
    conv_btd: torch.Tensor, residual_fp32: torch.Tensor, scale: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """``((conv_btd + residual_fp32) / scale).to(out_dtype)``, fused above ``MIN_POST_CONV_ELEMENTS``."""
    if (
        not torch.compiler.is_compiling()
        and conv_btd.is_cuda
        and conv_btd.dtype == torch.float32
        and residual_fp32.is_cuda
        and residual_fp32.dtype == torch.float32
        and out_dtype in _FLOATS
        and conv_btd.numel() >= MIN_POST_CONV_ELEMENTS
    ):
        if torch.is_grad_enabled() and (conv_btd.requires_grad or residual_fp32.requires_grad):
            return _PostConvScale.apply(conv_btd, residual_fp32, scale, out_dtype)
        inv_scale = float(1.0 / scale)
        out = torch.empty(conv_btd.shape, device=conv_btd.device, dtype=out_dtype)
        c = conv_btd.contiguous()
        _, post_fwd_ck, _, _ = _get_post_conv_kernels(c.device, out_dtype)
        post_fwd_ck[(triton.cdiv(c.numel(), BLOCK), 1, 1)](c, residual_fp32.contiguous(), out, c.numel(), inv_scale)
        return out
    return ((conv_btd + residual_fp32) / scale).to(out_dtype)


def _run_short_conv_fwd(
    x_btd: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    seq_idx: torch.Tensor | None,
    inv_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    xc = x_btd.contiguous()
    n = xc.numel()
    gx = triton.cdiv(n, BLOCK)
    cast_ck, post_fwd_ck, _, _ = _get_post_conv_kernels(xc.device, xc.dtype)
    if cast_ck is not None:
        res = torch.empty(xc.shape, device=xc.device, dtype=torch.float32)
        cast_ck[(gx, 1, 1)](xc, res, n)
    else:
        res = xc
    x_bdt = res.transpose(1, 2)
    w_c = weight.contiguous()
    bias_c = bias.contiguous() if bias is not None else None
    seq_c = seq_idx.contiguous() if seq_idx is not None else None
    conv_bdt = _causal_conv1d_fwd(x_bdt, w_c, bias_c, seq_c, None, None, False)
    out = torch.empty(xc.shape, device=xc.device, dtype=xc.dtype)
    post_fwd_ck[(gx, 1, 1)](conv_bdt.transpose(1, 2), res, out, n, inv_scale)
    return out, x_bdt, w_c, bias_c, seq_c


class _ShortConvResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_btd: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
        inv_scale: float,
    ) -> torch.Tensor:
        out, x_bdt, w_c, bias_c, seq_c = _run_short_conv_fwd(x_btd, weight, bias, seq_idx, inv_scale)
        ctx.save_for_backward(x_bdt, w_c, bias_c, seq_c)
        ctx.inv_scale = inv_scale
        ctx.in_dtype = x_btd.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_bdt, w_c, bias_c, seq_c = ctx.saved_tensors
        dy = grad_out.contiguous()
        n = dy.numel()
        gx = triton.cdiv(n, BLOCK)
        _, _, post_bwd_ck, _ = _get_post_conv_kernels(dy.device, dy.dtype)
        d_both = torch.empty(dy.shape, device=dy.device, dtype=torch.float32)
        post_bwd_ck[(gx, 1, 1)](dy, d_both, n, ctx.inv_scale)
        dx_bdt, dw, db, _ = _causal_conv1d_bwd(
            x_bdt, w_c, bias_c, d_both.transpose(1, 2), seq_c, None, None, None, False, False
        )
        _, _, _, add_cast_ck = _get_post_conv_kernels(dy.device, ctx.in_dtype)
        dx_btd = torch.empty(dy.shape, device=dy.device, dtype=ctx.in_dtype)
        add_cast_ck[(gx, 1, 1)](dx_bdt.transpose(1, 2), d_both, dx_btd, n)
        return dx_btd, dw, db if bias_c is not None and ctx.needs_input_grad[2] else None, None, None


def supports_short_conv_residual(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
) -> bool:
    """Whether ``short_conv_residual`` handles this CUDA short convolution without falling back."""
    if not (
        not torch.compiler.is_compiling()
        and _causal_conv1d_fwd is not None
        and _causal_conv1d_bwd is not None
        and hidden_states.is_cuda
        and weight.is_cuda
        and hidden_states.ndim == 3
        and hidden_states.is_contiguous()
        and hidden_states.shape[-1] % 8 == 0
        and weight.ndim == 2
        and weight.shape[0] == hidden_states.shape[-1]
        and weight.shape[-1] in (2, 3, 4)
        and hidden_states.dtype in _FLOATS
        and weight.dtype in _FLOATS
        and (bias is None or (bias.is_cuda and bias.dtype in _FLOATS))
        and (seq_idx is None or seq_idx.is_cuda)
    ):
        return False
    if MIN_POST_CONV_ELEMENTS == 0:
        return True
    has_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (hidden_states, weight, bias)
    )
    threshold = MIN_SHORT_CONV_ELEMENTS if has_grad else MIN_SHORT_CONV_NO_GRAD_ELEMENTS
    return hidden_states.numel() >= threshold


def short_conv_residual(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    scale: float,
    seq_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-exact ``((causal_conv1d(x.float()) + x.float()) / scale).to(x.dtype)`` with fused pre/post kernels."""
    inv_scale = float(1.0 / scale)
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (hidden_states, weight, bias)):
        return _ShortConvResidual.apply(hidden_states, weight, bias, seq_idx, inv_scale)
    return _run_short_conv_fwd(hidden_states, weight, bias, seq_idx, inv_scale)[0]


@triton.jit(do_not_specialize=["B", "T", "H", "Dh", "scale"])
def _dyn_conv_fwd_kernel(
    x_ptr, sw_ptr, dw_ptr, pos_ptr, y_ptr, B, T, H, Dh, scale, has_pos: tl.constexpr, BLOCK_C: tl.constexpr
):
    pid0 = tl.program_id(0).to(tl.int64)
    c_tile = tl.program_id(1).to(tl.int64)
    cols = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = cols < Dh
    th = T * H
    b = pid0 // th
    rem = pid0 - b * th
    t = rem // H
    h = rem - t * H
    hd = H * Dh
    ch_offs = h * Dh + cols

    dw_base = ((b * T + t) * H + h) * 4
    dw0 = tl.load(dw_ptr + dw_base + 0).to(tl.float32)
    dw1 = tl.load(dw_ptr + dw_base + 1).to(tl.float32)
    dw2 = tl.load(dw_ptr + dw_base + 2).to(tl.float32)
    dw3 = tl.load(dw_ptr + dw_base + 3).to(tl.float32)
    w0 = tl.load(sw_ptr + 0 * hd + ch_offs, mask=mask_c).to(tl.float32) + dw0
    w1 = tl.load(sw_ptr + 1 * hd + ch_offs, mask=mask_c).to(tl.float32) + dw1
    w2 = tl.load(sw_ptr + 2 * hd + ch_offs, mask=mask_c).to(tl.float32) + dw2
    w3 = tl.load(sw_ptr + 3 * hd + ch_offs, mask=mask_c).to(tl.float32) + dw3
    if has_pos:
        pos = tl.load(pos_ptr + t)
        w0 = w0 * (pos >= 0).to(tl.float32)
        w1 = w1 * (pos >= 1).to(tl.float32)
        w2 = w2 * (pos >= 2).to(tl.float32)
        w3 = w3 * (pos >= 3).to(tl.float32)

    row_base = b * T * hd + ch_offs
    x0 = tl.load(x_ptr + row_base + t * hd, mask=mask_c, other=0.0).to(tl.float32)
    x1 = tl.load(x_ptr + row_base + (t - 1) * hd, mask=mask_c & (t >= 1), other=0.0).to(tl.float32)
    x2 = tl.load(x_ptr + row_base + (t - 2) * hd, mask=mask_c & (t >= 2), other=0.0).to(tl.float32)
    x3 = tl.load(x_ptr + row_base + (t - 3) * hd, mask=mask_c & (t >= 3), other=0.0).to(tl.float32)
    # Match ATen CUDA's strided pairwise sum over K=4 and CUDA forward div rounding.
    out_sum = (x0 * w0 + x2 * w2) + (x1 * w1 + x3 * w3)
    tl.store(y_ptr + row_base + t * hd, ((out_sum + x0) / scale).to(y_ptr.dtype.element_ty), mask=mask_c)


@triton.jit(do_not_specialize=["B", "T", "H", "Dh", "inv_scale", "need_x", "need_w"])
def _dyn_conv_bwd_kernel(
    dy_ptr,
    x_ptr,
    sw_ptr,
    dw_ptr,
    pos_ptr,
    dx_ptr,
    dw_elem_ptr,
    B,
    T,
    H,
    Dh,
    inv_scale,
    need_x,
    need_w,
    has_pos: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid0 = tl.program_id(0).to(tl.int64)
    c_tile = tl.program_id(1).to(tl.int64)
    cols = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = cols < Dh
    th = T * H
    b = pid0 // th
    rem = pid0 - b * th
    t = rem // H
    h = rem - t * H
    hd = H * Dh
    ch_offs = h * Dh + cols
    row_base = b * T * hd + ch_offs
    dy0 = tl.load(dy_ptr + row_base + t * hd, mask=mask_c, other=0.0).to(tl.float32) * inv_scale
    pos0 = tl.load(pos_ptr + t) if has_pos else 3
    bthc_base = (((b * T + t) * H + h) * Dh + cols) * 4

    t0_val = tl.zeros([BLOCK_C], dtype=tl.float32)
    t1_val = tl.zeros([BLOCK_C], dtype=tl.float32)
    t2_val = tl.zeros([BLOCK_C], dtype=tl.float32)
    t3_val = tl.zeros([BLOCK_C], dtype=tl.float32)
    for lag in tl.static_range(4):
        if need_x:
            tl_idx = t + lag
            in_t = tl_idx < T
            dy_f = tl.load(dy_ptr + row_base + tl_idx * hd, mask=mask_c & in_t, other=0.0).to(tl.float32) * inv_scale
            dw_f = tl.load(dw_ptr + ((b * T + tl_idx) * H + h) * 4 + lag, mask=in_t, other=0.0).to(tl.float32)
            sw_l = tl.load(sw_ptr + lag * hd + ch_offs, mask=mask_c, other=0.0).to(tl.float32)
            w_eff = sw_l + dw_f
            if has_pos:
                pos_f = tl.load(pos_ptr + tl_idx, mask=in_t, other=-1)
                w_eff = w_eff * (pos_f >= lag).to(tl.float32)
            term = tl.where(in_t, dy_f * w_eff, 0.0)
            if lag == 0:
                t0_val = term
            elif lag == 1:
                t1_val = term
            elif lag == 2:
                t2_val = term
            elif lag == 3:
                t3_val = term
        if need_w:
            tb_idx = t - lag
            in_b = tb_idx >= 0
            x_b = tl.load(x_ptr + row_base + tb_idx * hd, mask=mask_c & in_b, other=0.0).to(tl.float32)
            dw_val = tl.where(in_b, x_b, 0.0) * dy0
            if has_pos:
                dw_val = dw_val * (pos0 >= lag).to(tl.float32)
            tl.store(dw_elem_ptr + bthc_base + lag, dw_val, mask=mask_c)
    if need_x:
        d_ctx = ((t0_val + t1_val) + t2_val) + t3_val
        tl.store(dx_ptr + row_base + t * hd, (d_ctx + dy0).to(dx_ptr.dtype.element_ty), mask=mask_c)


class _DynamicShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        static_w: torch.Tensor,
        dyn_w: torch.Tensor,
        positions: torch.Tensor | None,
        num_heads: int,
    ) -> torch.Tensor:
        b_dim, t_dim, hidden = x.shape
        head_dim = hidden // num_heads
        xc, swc, dwc = x.contiguous(), static_w.contiguous(), dyn_w.contiguous()
        y = torch.empty_like(xc)
        has_pos = positions is not None
        pos_i32 = positions.to(torch.int32).contiguous() if has_pos else xc
        scale = math.sqrt(9)
        _launch_cached(
            _dyn_conv_fwd_kernel,
            "dyn_fwd",
            (_int_spec(b_dim), _int_spec(t_dim), _int_spec(num_heads), _int_spec(head_dim), has_pos),
            (b_dim * t_dim * num_heads, triton.cdiv(head_dim, BLOCK_HEAD), 1),
            (xc, swc, dwc, pos_i32, y),
            (xc, swc, dwc, pos_i32, y, b_dim, t_dim, num_heads, head_dim, scale, has_pos, BLOCK_HEAD),
            num_warps=NUM_WARPS,
            enable_fp_fusion=False,
        )
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(
                xc, swc, dwc, pos_i32 if has_pos else torch.empty(0, device=x.device, dtype=torch.int32)
            )
            ctx.dims = (b_dim, t_dim, num_heads, head_dim, has_pos)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, sw, dw, pos_i32 = ctx.saved_tensors
        b_dim, t_dim, num_heads, head_dim, has_pos = ctx.dims
        need_x, need_sw, need_dw = ctx.needs_input_grad[:3]
        need_w = need_sw or need_dw
        dy = grad_out.contiguous()
        dx = torch.empty_like(x) if need_x else torch.empty((1,), device=x.device, dtype=x.dtype)
        dw_elem = (
            torch.empty((b_dim, t_dim, num_heads, head_dim, 4), device=x.device, dtype=torch.float32)
            if need_w
            else torch.empty((1,), device=x.device, dtype=torch.float32)
        )
        _launch_cached(
            _dyn_conv_bwd_kernel,
            "dyn_bwd",
            (
                _int_spec(b_dim),
                _int_spec(t_dim),
                _int_spec(num_heads),
                _int_spec(head_dim),
                _int_spec(int(need_x)),
                _int_spec(int(need_w)),
                has_pos,
            ),
            (b_dim * t_dim * num_heads, triton.cdiv(head_dim, BLOCK_HEAD), 1),
            (dy, x, sw, dw, pos_i32, dx, dw_elem),
            (
                dy,
                x,
                sw,
                dw,
                pos_i32,
                dx,
                dw_elem,
                b_dim,
                t_dim,
                num_heads,
                head_dim,
                float(1.0 / math.sqrt(9)),
                int(need_x),
                int(need_w),
                has_pos,
                BLOCK_HEAD,
            ),
            num_warps=NUM_WARPS,
            enable_fp_fusion=False,
        )
        d_sw = dw_elem.sum(dim=(0, 1)).reshape(num_heads * head_dim, 4).T.to(sw.dtype) if need_sw else None
        d_dw = dw_elem.sum(dim=-2).reshape(b_dim, t_dim, num_heads * 4).to(dw.dtype) if need_dw else None
        del dw_elem
        return dx if need_x else None, d_sw, d_dw, None, None


def supports_dynamic_short_conv(
    x: torch.Tensor,
    static_weight: torch.Tensor,
    dynamic_weights: torch.Tensor,
    num_heads: int,
    kernel_size: int,
    positions: torch.Tensor | None = None,
) -> bool:
    """Whether ``dynamic_short_conv`` uses the fused 4-tap CUDA kernels."""
    if (
        torch.compiler.is_compiling()
        or not x.is_cuda
        or not static_weight.is_cuda
        or not dynamic_weights.is_cuda
        or kernel_size != 4
        or num_heads <= 0
    ):
        return False
    if x.dtype not in _FLOATS or static_weight.dtype not in _FLOATS or dynamic_weights.dtype not in _FLOATS:
        return False
    if x.ndim != 3 or x.shape[-1] % num_heads != 0 or x.numel() < MIN_DYN_CONV_ELEMENTS:
        return False
    if static_weight.shape != (4, x.shape[-1]) or dynamic_weights.shape != (x.shape[0], x.shape[1], num_heads * 4):
        return False
    return positions is None or (positions.is_cuda and positions.shape == (x.shape[1],))


def dynamic_short_conv(
    x: torch.Tensor,
    static_weight: torch.Tensor,
    dynamic_weights: torch.Tensor,
    num_heads: int,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-exact 4-tap dynamic short convolution with optional packed-document ``positions`` ``[T]``."""
    b_dim, t_dim, hidden = x.shape
    head_dim = hidden // num_heads
    if supports_dynamic_short_conv(x, static_weight, dynamic_weights, num_heads, 4, positions):
        if torch.is_grad_enabled() and any(t.requires_grad for t in (x, static_weight, dynamic_weights)):
            return _DynamicShortConv.apply(x, static_weight, dynamic_weights, positions, num_heads)
        y = torch.empty_like(x)
        has_pos = positions is not None
        xc, swc, dwc = x.contiguous(), static_weight.contiguous(), dynamic_weights.contiguous()
        pos_i32 = positions.to(torch.int32).contiguous() if has_pos else xc
        _launch_cached(
            _dyn_conv_fwd_kernel,
            "dyn_fwd",
            (_int_spec(b_dim), _int_spec(t_dim), _int_spec(num_heads), _int_spec(head_dim), has_pos),
            (b_dim * t_dim * num_heads, triton.cdiv(head_dim, BLOCK_HEAD), 1),
            (xc, swc, dwc, pos_i32, y),
            (xc, swc, dwc, pos_i32, y, b_dim, t_dim, num_heads, head_dim, math.sqrt(9), has_pos, BLOCK_HEAD),
            num_warps=NUM_WARPS,
            enable_fp_fusion=False,
        )
        return y
    weights = static_weight.float().T.view(num_heads, head_dim, 4) + dynamic_weights.float().view(
        b_dim, t_dim, num_heads, 1, 4
    )
    if positions is not None:
        reach = positions[:, None] >= torch.arange(4, device=positions.device)
        weights = weights * reach[None, :, None, None, :]
    res = x.float()
    ctx = torch.nn.functional.pad(res.transpose(1, 2), (3, 0))
    windows = ctx.unfold(-1, 4, 1).flip(-1).transpose(1, 2).reshape(b_dim, t_dim, num_heads, head_dim, 4)
    return (((windows * weights).sum(-1).reshape(b_dim, t_dim, hidden)) + res).div(math.sqrt(9)).to(x.dtype)


@triton.jit(do_not_specialize=["n_elts"], do_not_specialize_on_alignment=["n_elts"])
def _cast_from_fp32_kernel(src_ptr, dst_ptr, n_elts, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elts
    tl.store(dst_ptr + offs, tl.load(src_ptr + offs, mask=mask).to(dst_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elts"], do_not_specialize_on_alignment=["n_elts"])
def _res_add_fp32_fwd_kernel(a_ptr, b_ptr, out_ptr, n_elts, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elts
    a = tl.load(a_ptr + offs, mask=mask).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask).to(tl.float32)
    tl.store(out_ptr + offs, a + b, mask=mask)


@triton.jit(do_not_specialize=["n_elts"], do_not_specialize_on_alignment=["n_elts"])
def _res_add_to_dtype_fwd_kernel(r_ptr, x_ptr, out_ptr, n_elts, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elts
    r = tl.load(r_ptr + offs, mask=mask)
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    tl.store(out_ptr + offs, (r + x).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elts"], do_not_specialize_on_alignment=["n_elts"])
def _res_add_to_dtype_bwd_kernel(
    dy_ptr, dr_ptr, dx_ptr, n_elts, WRITE_DR: tl.constexpr, WRITE_DX: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elts
    dy_f = tl.load(dy_ptr + offs, mask=mask).to(tl.float32)
    if WRITE_DR:
        tl.store(dr_ptr + offs, dy_f, mask=mask)
    if WRITE_DX:
        if dx_ptr.dtype.element_ty == tl.bfloat16:
            dx = tl.inline_asm_elementwise(
                "cvt.rn.bf16.f32 $0, $1;", "=h,r", [dy_f], dtype=tl.uint16, is_pure=True, pack=1
            ).to(tl.bfloat16, bitcast=True)
        else:
            dx = dy_f.to(dx_ptr.dtype.element_ty)
        tl.store(dx_ptr + offs, dx, mask=mask)


def _run_res_add_fp32_fwd(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ac = a if a.is_contiguous() else a.contiguous()
    bc = b if b.is_contiguous() else b.contiguous()
    out = torch.empty(ac.shape, device=ac.device, dtype=torch.float32)
    n = ac.numel()
    _launch_cached(
        _res_add_fp32_fwd_kernel,
        "res_add_fp32_fwd",
        (n > _I32_MAX,),
        (triton.cdiv(n, BLOCK), 1, 1),
        (ac, bc, out),
        (ac, bc, out, n, BLOCK),
        num_warps=NUM_POST_WARPS,
        enable_fp_fusion=False,
    )
    return out


class _ResidualAddFp32(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        ctx.a_dtype, ctx.b_dtype = a.dtype, b.dtype
        ctx.shape = a.shape
        return _run_res_add_fp32_fwd(a, b)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        need_a, need_b = ctx.needs_input_grad[:2]
        if not (need_a or need_b):
            return None, None
        go = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        need_bf16 = (need_a and ctx.a_dtype == torch.bfloat16) or (need_b and ctx.b_dtype == torch.bfloat16)
        g_bf16 = None
        if need_bf16:
            g_bf16 = torch.empty(ctx.shape, device=go.device, dtype=torch.bfloat16)
            n = go.numel()
            _launch_cached(
                _cast_from_fp32_kernel,
                "cast_from_fp32",
                (n > _I32_MAX,),
                (triton.cdiv(n, BLOCK), 1, 1),
                (go, g_bf16),
                (go, g_bf16, n, BLOCK),
                num_warps=NUM_POST_WARPS,
                enable_fp_fusion=False,
            )
        da = (g_bf16 if ctx.a_dtype == torch.bfloat16 else go) if need_a else None
        db = (g_bf16 if ctx.b_dtype == torch.bfloat16 else go) if need_b else None
        return da, db


def supports_residual_add_fp32(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether ``residual_add_fp32`` fuses ``a.float() + b.float()`` in one CUDA kernel."""
    return (
        not torch.compiler.is_compiling()
        and a.is_cuda
        and b.is_cuda
        and a.shape == b.shape
        and a.dtype in _FLOATS
        and b.dtype in _FLOATS
        and (a.dtype != torch.float32 or b.dtype != torch.float32)
        and (MIN_RESIDUAL_CAST_ELEMENTS == 0 or a.numel() >= MIN_RESIDUAL_CAST_ELEMENTS)
    )


def residual_add_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Bit-exact ``a.float() + b.float()`` without intermediate fp32 cast allocations."""
    if supports_residual_add_fp32(a, b):
        if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
            return _ResidualAddFp32.apply(a, b)
        return _run_res_add_fp32_fwd(a, b)
    return a.float() + b.float()


def _run_res_add_to_dtype_fwd(r: torch.Tensor, x: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    rc = r if r.is_contiguous() else r.contiguous()
    xc = x if x.is_contiguous() else x.contiguous()
    out = torch.empty(rc.shape, device=rc.device, dtype=out_dtype)
    n = rc.numel()
    _launch_cached(
        _res_add_to_dtype_fwd_kernel,
        "res_add_dtype_fwd",
        (n > _I32_MAX,),
        (triton.cdiv(n, BLOCK), 1, 1),
        (rc, xc, out),
        (rc, xc, out, n, BLOCK),
        num_warps=NUM_POST_WARPS,
        enable_fp_fusion=False,
    )
    return out


class _ResidualAddToDtype(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual_fp32: torch.Tensor, x: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        ctx.x_dtype = x.dtype
        ctx.shape = residual_fp32.shape
        return _run_res_add_to_dtype_fwd(residual_fp32, x, out_dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        need_r, need_x = ctx.needs_input_grad[:2]
        if not (need_r or need_x):
            return None, None, None
        dy = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        dr = torch.empty(ctx.shape if need_r else (1,), device=dy.device, dtype=torch.float32)
        dx = torch.empty(ctx.shape if need_x else (1,), device=dy.device, dtype=ctx.x_dtype)
        n = dy.numel()
        _launch_cached(
            _res_add_to_dtype_bwd_kernel,
            "res_add_dtype_bwd",
            (n > _I32_MAX, need_r, need_x),
            (triton.cdiv(n, BLOCK), 1, 1),
            (dy, dr, dx),
            (dy, dr, dx, n, need_r, need_x, BLOCK),
            num_warps=NUM_POST_WARPS,
            enable_fp_fusion=False,
        )
        return dr if need_r else None, dx if need_x else None, None


def supports_residual_add_to_dtype(residual_fp32: torch.Tensor, x: torch.Tensor, out_dtype: torch.dtype) -> bool:
    """Whether ``residual_add_to_dtype`` fuses ``(residual_fp32 + x).to(out_dtype)`` in one CUDA kernel."""
    return (
        not torch.compiler.is_compiling()
        and residual_fp32.is_cuda
        and x.is_cuda
        and residual_fp32.shape == x.shape
        and residual_fp32.dtype == torch.float32
        and x.dtype in _FLOATS
        and out_dtype in _FLOATS
        and (x.dtype != torch.float32 or out_dtype != torch.float32)
        and (MIN_RESIDUAL_CAST_ELEMENTS == 0 or residual_fp32.numel() >= MIN_RESIDUAL_CAST_ELEMENTS)
    )


def residual_add_to_dtype(residual_fp32: torch.Tensor, x: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Bit-exact ``(residual_fp32 + x).to(out_dtype)`` without an intermediate fp32 sum plane."""
    if supports_residual_add_to_dtype(residual_fp32, x, out_dtype):
        if torch.is_grad_enabled() and (residual_fp32.requires_grad or x.requires_grad):
            return _ResidualAddToDtype.apply(residual_fp32, x, out_dtype)
        return _run_res_add_to_dtype_fwd(residual_fp32, x, out_dtype)
    return (residual_fp32 + x).to(out_dtype)


def warm_short_conv_kernels(device: torch.device, dtype: torch.dtype) -> None:
    """Compile all post-conv, residual-cast, and 4-tap dynamic short-conv forward/backward binaries for ``dtype``."""
    if device.type != "cuda" or dtype not in _FLOATS:
        return
    _get_post_conv_kernels(device, dtype)
    conv = torch.zeros(1, 4, 16, device=device, dtype=torch.float32, requires_grad=True)
    res = torch.zeros(1, 4, 16, device=device, dtype=torch.float32, requires_grad=True)
    _PostConvScale.apply(conv, res, math.sqrt(5), dtype).float().sum().backward()
    x = torch.zeros(1, 4, 16, device=device, dtype=dtype, requires_grad=True)
    if dtype != torch.float32:
        x2 = torch.zeros(1, 4, 16, device=device, dtype=dtype, requires_grad=True)
        _ResidualAddFp32.apply(x, x2).sum().backward()
        x.grad = None
        _ResidualAddToDtype.apply(res, x, dtype).float().sum().backward()
        res.grad = x.grad = None
    sw = torch.zeros(4, 16, device=device, dtype=dtype, requires_grad=True)
    dw = torch.zeros(1, 4, 8, device=device, dtype=dtype, requires_grad=True)
    pos = torch.arange(4, device=device, dtype=torch.int32)
    for p in (None, pos):
        _DynamicShortConv.apply(x, sw, dw, p, 2).float().sum().backward()
