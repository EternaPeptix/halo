"""Bit-exact CUDA kernels for Inkling 2 short convolutions: post-convolution residual scaling for ``ShortConvolution``
and fused 4-tap forward/backward for ``DynamicShortConvolution`` (using ATen's exact strided pairwise reduction)."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

BLOCK = 1024
BLOCK_HEAD = 128
NUM_WARPS = 4
_FLOATS = (torch.bfloat16, torch.float32)
# Post-conv Triton beats PyTorch pointwise add/div/cast from 64M elements up (e.g. D=4608 at 4k x 6 / 16k+).
MIN_POST_CONV_ELEMENTS = 64 * 1024 * 1024
# DynamicShortConv fused kernel beats PyTorch pad/unfold/flip/sum from 512K elements up (T >= 512 at D=1024).
MIN_DYN_CONV_ELEMENTS = 512 * 1024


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


class _PostConvScale(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, conv_btd: torch.Tensor, res_fp32: torch.Tensor, scale: float, out_dtype: torch.dtype
    ) -> torch.Tensor:
        c = conv_btd.contiguous()
        inv_scale = float(1.0 / scale)
        out = torch.empty(c.shape, device=c.device, dtype=out_dtype)
        _post_conv_fwd_kernel[(triton.cdiv(c.numel(), BLOCK),)](
            c,
            res_fp32.contiguous(),
            out,
            c.numel(),
            inv_scale,
            BLOCK=BLOCK,
            num_warps=NUM_WARPS,
            enable_fp_fusion=False,
        )
        ctx.inv_scale = inv_scale
        ctx.shape = c.shape
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        dy = grad_out.contiguous()
        d_both = torch.empty(ctx.shape, device=dy.device, dtype=torch.float32)
        _post_conv_bwd_kernel[(triton.cdiv(dy.numel(), BLOCK),)](
            dy, d_both, dy.numel(), ctx.inv_scale, BLOCK=BLOCK, num_warps=NUM_WARPS, enable_fp_fusion=False
        )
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
        _post_conv_fwd_kernel[(triton.cdiv(c.numel(), BLOCK),)](
            c, residual_fp32.contiguous(), out, c.numel(), inv_scale,
            BLOCK=BLOCK, num_warps=NUM_WARPS, enable_fp_fusion=False,
        )  # fmt: skip
        return out
    return ((conv_btd + residual_fp32) / scale).to(out_dtype)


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
        _dyn_conv_fwd_kernel[(b_dim * t_dim * num_heads, triton.cdiv(head_dim, BLOCK_HEAD))](
            xc, swc, dwc, pos_i32, y, b_dim, t_dim, num_heads, head_dim, scale,
            has_pos=has_pos, BLOCK_C=BLOCK_HEAD, num_warps=NUM_WARPS, enable_fp_fusion=False,
        )  # fmt: skip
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
        _dyn_conv_bwd_kernel[(b_dim * t_dim * num_heads, triton.cdiv(head_dim, BLOCK_HEAD))](
            dy, x, sw, dw, pos_i32, dx, dw_elem, b_dim, t_dim, num_heads, head_dim, float(1.0 / math.sqrt(9)),
            int(need_x), int(need_w), has_pos=has_pos, BLOCK_C=BLOCK_HEAD, num_warps=NUM_WARPS, enable_fp_fusion=False,
        )  # fmt: skip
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
        pos_i32 = positions.to(torch.int32).contiguous() if has_pos else x
        _dyn_conv_fwd_kernel[(b_dim * t_dim * num_heads, triton.cdiv(head_dim, BLOCK_HEAD))](
            x.contiguous(), static_weight.contiguous(), dynamic_weights.contiguous(), pos_i32, y,
            b_dim, t_dim, num_heads, head_dim, math.sqrt(9),
            has_pos=has_pos, BLOCK_C=BLOCK_HEAD, num_warps=NUM_WARPS, enable_fp_fusion=False,
        )  # fmt: skip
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


def warm_short_conv_kernels(device: torch.device, dtype: torch.dtype) -> None:
    """Compile all post-conv and 4-tap dynamic short-conv forward/backward binaries for ``dtype``."""
    if device.type != "cuda" or dtype not in _FLOATS:
        return
    conv = torch.zeros(1, 4, 16, device=device, dtype=torch.float32, requires_grad=True)
    res = torch.zeros(1, 4, 16, device=device, dtype=torch.float32, requires_grad=True)
    _PostConvScale.apply(conv, res, math.sqrt(5), dtype).float().sum().backward()
    x = torch.zeros(1, 4, 16, device=device, dtype=dtype, requires_grad=True)
    sw = torch.zeros(4, 16, device=device, dtype=dtype, requires_grad=True)
    dw = torch.zeros(1, 4, 8, device=device, dtype=dtype, requires_grad=True)
    pos = torch.arange(4, device=device, dtype=torch.int32)
    for p in (None, pos):
        _DynamicShortConv.apply(x, sw, dw, p, 2).float().sum().backward()
