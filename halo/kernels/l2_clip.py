"""Fused per-head L2 norm clipping ``xs * min(threshold / (||xs||_2 + 1e-6), 1.0)`` where ``xs = x * scale``,
using PyTorch reductions with Triton elementwise kernels so outputs and gradients match PyTorch bit for bit."""

from __future__ import annotations

import math
import struct
from typing import Any

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.runtime.jit import JITFunction

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_EPS = 1e-6
_POS_SCALE_BLOCK = 1024
_I32_MAX = 2147483647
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


@triton.jit
def _mul_rn(a, b):
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _add_rn(a, b):
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _div_rn(a, b):
    return tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit(do_not_specialize=["n_rows", "H"])
def _scale_fp32_kernel(x_ptr, s_ptr, xs_ptr, n_rows, H, D: tl.constexpr, BLOCK_D: tl.constexpr, ROWS: tl.constexpr):
    r = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)[:, None]
    cols = tl.arange(0, BLOCK_D)[None, :]
    mask = (r < n_rows) & (cols < D)
    x = tl.load(x_ptr + r * D + cols, mask=mask).to(tl.float32)
    s = tl.load(s_ptr + (r % H) * D + cols, mask=mask).to(tl.float32)
    tl.store(xs_ptr + r * D + cols, _mul_rn(x, s), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "threshold", "eps"])
def _clip_apply_kernel(
    xs_ptr, n_ptr, out_ptr, n_rows, D: tl.constexpr, BLOCK_D: tl.constexpr, threshold, eps, ROWS: tl.constexpr
):
    r = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)[:, None]
    cols = tl.arange(0, BLOCK_D)[None, :]
    mask = (r < n_rows) & (cols < D)
    xs = tl.load(xs_ptr + r * D + cols, mask=mask).to(tl.float32)
    n = tl.load(n_ptr + r, mask=r < n_rows)
    ratio = _mul_rn(threshold, _div_rn(1.0, _add_rn(n, eps)))
    out = _mul_rn(xs, tl.where(ratio > 1.0, 1.0, ratio))
    tl.store(out_ptr + r * D + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "H"])
def _go_dot_xs_kernel(
    x_ptr,
    s_ptr,
    go_ptr,
    out_ptr,
    n_rows,
    H,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    ROWS: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)[:, None]
    cols = tl.arange(0, BLOCK_D)[None, :]
    mask = (r < n_rows) & (cols < D)
    x = tl.load(x_ptr + r * D + cols, mask=mask).to(tl.float32)
    go = tl.load(go_ptr + r * D + cols, mask=mask).to(tl.float32)
    xs = _mul_rn(x, tl.load(s_ptr + (r % H) * D + cols, mask=mask).to(tl.float32)) if HAS_SCALE else x
    tl.store(out_ptr + r * D + cols, _mul_rn(go, xs), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "H", "threshold", "eps"])
def _clip_bwd_kernel(
    x_ptr,
    s_ptr,
    go_ptr,
    n_ptr,
    df_ptr,
    dx_ptr,
    ds_ptr,
    n_rows,
    H,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    threshold,
    eps,
    HAS_SCALE: tl.constexpr,
    WRITE_DS: tl.constexpr,
    ROWS: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)[:, None]
    cols = tl.arange(0, BLOCK_D)[None, :]
    rmask = r < n_rows
    mask = rmask & (cols < D)
    x = tl.load(x_ptr + r * D + cols, mask=mask).to(tl.float32)
    go = tl.load(go_ptr + r * D + cols, mask=mask).to(tl.float32)
    n = tl.load(n_ptr + r, mask=rmask)
    d_factor = tl.load(df_ptr + r, mask=rmask)
    if HAS_SCALE:
        s = tl.load(s_ptr + (r % H) * D + cols, mask=mask).to(tl.float32)
        xs = _mul_rn(x, s)
    else:
        xs = x
    denom = _add_rn(n, eps)
    inv_d = _div_rn(1.0, denom)
    ratio = _mul_rn(threshold, inv_d)
    d_ratio = tl.where(ratio <= 1.0, d_factor, 0.0)
    d_denom = _mul_rn(_mul_rn(-d_ratio, threshold), _mul_rn(inv_d, inv_d))
    d_xs_norm = tl.where(n == 0.0, _mul_rn(xs, 0.0), _mul_rn(_div_rn(xs, n), d_denom))
    d_xs = _add_rn(_mul_rn(go, tl.where(ratio > 1.0, 1.0, ratio)), d_xs_norm)
    if HAS_SCALE:
        tl.store(dx_ptr + r * D + cols, _mul_rn(d_xs, s).to(dx_ptr.dtype.element_ty), mask=mask)
        if WRITE_DS:
            tl.store(ds_ptr + r * D + cols, _mul_rn(d_xs, x), mask=mask)
    else:
        tl.store(dx_ptr + r * D + cols, d_xs.to(dx_ptr.dtype.element_ty), mask=mask)


def _fp32_scalars(threshold: float) -> tuple[float, float]:
    thr = struct.unpack("!f", struct.pack("!f", threshold))[0]
    eps = struct.unpack("!f", struct.pack("!f", _EPS))[0]
    return thr, eps


def _tile(dim: int) -> tuple[int, int]:
    block_d = triton.next_power_of_2(dim)
    rows = max(1, min(64, 1024 // block_d))
    return block_d, rows


def supports_l2_clip(hidden_states: torch.Tensor, threshold: float, scale: torch.Tensor | None = None) -> bool:
    """Whether ``l2_clip`` takes the fused path for ``hidden_states``, ``threshold``, and optional ``scale``."""
    return (
        hidden_states.is_cuda
        and hidden_states.numel() > 0
        and hidden_states.dim() >= (2 if scale is not None else 1)
        and hidden_states.dtype in _SUPPORTED_DTYPES
        and hidden_states.shape[-1] <= 1024
        and (
            scale is None
            or (
                scale.is_cuda
                and scale.dim() == 2
                and hidden_states.shape[-2:] == scale.shape
                and scale.dtype in _SUPPORTED_DTYPES
            )
        )
        and isinstance(threshold, (int, float))
        and not isinstance(threshold, bool)
        and math.isfinite(threshold)
        and threshold > 0.0
        and not torch.compiler.is_compiling()
    )


def _forward_hybrid(
    x2d: torch.Tensor, s2d: torch.Tensor | None, thr: float, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    n_rows, dim = x2d.shape
    block_d, rows = _tile(dim)
    grid = (triton.cdiv(n_rows, rows), 1, 1)
    if s2d is not None:
        heads = s2d.shape[0]
        xs = torch.empty((n_rows, dim), device=x2d.device, dtype=torch.float32)
        _launch_cached(
            _scale_fp32_kernel,
            "scale_fp32",
            (_int_spec(n_rows), _int_spec(heads), dim, block_d, rows),
            grid,
            (x2d, s2d, xs),
            (x2d, s2d, xs, n_rows, heads, dim, block_d, rows),
            num_warps=4,
            enable_fp_fusion=False,
        )
    elif x2d.dtype != torch.float32:
        xs = x2d.float()
    else:
        xs = x2d
    norm = torch.linalg.vector_norm(xs, dim=-1, keepdim=True)
    out = torch.empty((n_rows, dim), device=x2d.device, dtype=x2d.dtype)
    _launch_cached(
        _clip_apply_kernel,
        "clip_apply",
        (_int_spec(n_rows), dim, block_d, rows),
        grid,
        (xs, norm, out),
        (xs, norm, out, n_rows, dim, block_d, thr, eps, rows),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out, norm


class _L2Clip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, scale: torch.Tensor | None, threshold: float) -> torch.Tensor:
        shape = tuple(hidden_states.shape)
        x_c = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
        x2d = x_c.view(-1, shape[-1])
        s2d = None if scale is None else (scale if scale.is_contiguous() else scale.contiguous())
        thr, eps = _fp32_scalars(threshold)
        out, norm = _forward_hybrid(x2d, s2d, thr, eps)
        ctx.save_for_backward(x2d, s2d, norm)
        ctx.params = (shape, thr, eps)
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        need_x, need_s = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_x or need_s):
            return None, None, None
        x2d, s2d, norm = ctx.saved_tensors
        shape, thr, eps = ctx.params
        n_rows, dim = x2d.shape
        block_d, rows = _tile(dim)
        grid = (triton.cdiv(n_rows, rows), 1, 1)
        has_scale = s2d is not None
        heads = s2d.shape[0] if has_scale else 1
        go2d = grad_out.contiguous().view(n_rows, dim)
        go_xs = torch.empty((n_rows, dim), device=x2d.device, dtype=torch.float32)
        s_arg = s2d if has_scale else x2d
        _launch_cached(
            _go_dot_xs_kernel,
            "go_dot_xs",
            (_int_spec(n_rows), _int_spec(heads), dim, block_d, has_scale, rows),
            grid,
            (x2d, s_arg, go2d, go_xs),
            (x2d, s_arg, go2d, go_xs, n_rows, heads, dim, block_d, has_scale, rows),
            num_warps=4,
            enable_fp_fusion=False,
        )
        d_factor = go_xs.sum(dim=-1, keepdim=True)
        del go_xs
        dx = torch.empty((n_rows, dim), device=x2d.device, dtype=x2d.dtype)
        ds_buf = torch.empty((n_rows, dim), device=x2d.device, dtype=torch.float32) if need_s else dx
        _launch_cached(
            _clip_bwd_kernel,
            "clip_bwd",
            (_int_spec(n_rows), _int_spec(heads), dim, block_d, has_scale, need_s, rows),
            grid,
            (x2d, s_arg, go2d, norm, d_factor, dx, ds_buf),
            (
                x2d,
                s_arg,
                go2d,
                norm,
                d_factor,
                dx,
                ds_buf,
                n_rows,
                heads,
                dim,
                block_d,
                thr,
                eps,
                has_scale,
                need_s,
                rows,
            ),
            num_warps=4,
            enable_fp_fusion=False,
        )
        grad_x = dx.view(shape) if need_x else None
        grad_s = None
        if need_s and s2d is not None:
            reduce_dims = tuple(range(len(shape) - 2))
            ds_view = ds_buf.view(shape)
            grad_s = (ds_view.sum(dim=reduce_dims) if reduce_dims else ds_view).to(s2d.dtype)
        return grad_x, grad_s, None


@triton.jit(do_not_specialize=["width"], do_not_specialize_on_alignment=["width"])
def _pos_scale_kernel(x_ptr, ps_ptr, out_ptr, width, BLOCK: tl.constexpr):
    tok = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    x = tl.load(x_ptr + tok * width + cols, mask=mask).to(tl.float32)
    tau = tl.load(ps_ptr + tok)
    tl.store(out_ptr + tok * width + cols, _mul_rn(x, tau).to(out_ptr.dtype.element_ty), mask=mask)


def _run_pos_scale(x_4d: torch.Tensor, ps1d: torch.Tensor) -> torch.Tensor:
    xc = x_4d if x_4d.is_contiguous() else x_4d.contiguous()
    n_tokens = xc.shape[0] * xc.shape[1]
    width = xc.shape[2] * xc.shape[3]
    out = torch.empty_like(xc)
    _launch_cached(
        _pos_scale_kernel,
        "pos_scale",
        (width > _I32_MAX,),
        (n_tokens, triton.cdiv(width, _POS_SCALE_BLOCK), 1),
        (xc, ps1d, out),
        (xc, ps1d, out, width, _POS_SCALE_BLOCK),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


class _PosScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, ps1d: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(ps1d)
        return _run_pos_scale(hidden_states, ps1d)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None
        (ps1d,) = ctx.saved_tensors
        return _run_pos_scale(grad_out, ps1d), None


def supports_pos_scale(hidden_states: torch.Tensor, pos_scale: torch.Tensor) -> bool:
    """Whether ``apply_pos_scale`` runs the fused per-token fp32 scale-and-cast kernel."""
    return (
        not torch.compiler.is_compiling()
        and hidden_states.is_cuda
        and pos_scale.is_cuda
        and hidden_states.ndim == 4
        and pos_scale.ndim == 2
        and hidden_states.numel() > 0
        and hidden_states.dtype in _SUPPORTED_DTYPES
        and pos_scale.dtype == torch.float32
        and not pos_scale.requires_grad
        and pos_scale.shape[0] in (1, hidden_states.shape[0])
        and pos_scale.shape[1] == hidden_states.shape[1]
        and hidden_states.shape[2] * hidden_states.shape[3] <= 65535 * _POS_SCALE_BLOCK
    )


def apply_pos_scale(hidden_states: torch.Tensor, pos_scale: torch.Tensor) -> torch.Tensor:
    """Bit-exact ``(hidden_states.float() * pos_scale[..., None, None]).to(hidden_states.dtype)``."""
    if not supports_pos_scale(hidden_states, pos_scale):
        return (hidden_states.float() * pos_scale[..., None, None]).to(hidden_states.dtype)
    ps1d = pos_scale.expand(hidden_states.shape[0], hidden_states.shape[1]).contiguous().view(-1)
    if torch.is_grad_enabled() and hidden_states.requires_grad:
        return _PosScale.apply(hidden_states, ps1d)
    return _run_pos_scale(hidden_states, ps1d)


def l2_clip(hidden_states: torch.Tensor, threshold: float, scale: torch.Tensor | None = None) -> torch.Tensor:
    """Eager ``xs * min(threshold / (||xs||_2 + 1e-6), 1.0)`` fused bit for bit on CUDA."""
    if not supports_l2_clip(hidden_states, threshold, scale):
        input_dtype = hidden_states.dtype
        xs = hidden_states.float() * scale.float() if scale is not None else hidden_states.float()
        norm = torch.linalg.vector_norm(xs, dim=-1, keepdim=True)
        return (xs * (threshold / (norm + _EPS)).clamp(max=1.0)).to(input_dtype)
    if torch.is_grad_enabled() and (hidden_states.requires_grad or (scale is not None and scale.requires_grad)):
        return _L2Clip.apply(hidden_states, scale, float(threshold))
    shape = tuple(hidden_states.shape)
    x_c = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    s2d = None if scale is None else (scale if scale.is_contiguous() else scale.contiguous())
    thr, eps = _fp32_scalars(float(threshold))
    out, _ = _forward_hybrid(x_c.view(-1, shape[-1]), s2d, thr, eps)
    return out.view(shape)


def warm_l2_clip_kernels(
    device: torch.device,
    head_dim: int,
    *,
    dtype: torch.dtype,
    scale_dtype: torch.dtype | None = None,
    scale_requires_grad: bool = False,
    warm_pos_scale: bool = False,
) -> None:
    """Compile L2-clip forward and backward kernels for ``(head_dim, dtype, scale_dtype)`` at load time."""
    if device.type != "cuda":
        return
    with torch.inference_mode(False), torch.enable_grad():
        x = torch.ones((1, 2, 2, head_dim), device=device, dtype=dtype, requires_grad=True)
        s = (
            None
            if scale_dtype is None
            else torch.ones((2, head_dim), device=device, dtype=scale_dtype, requires_grad=scale_requires_grad)
        )
        out = l2_clip(x, 2.0, s)
        if warm_pos_scale:
            ps = torch.ones((1, 2), device=device, dtype=torch.float32)
            out = apply_pos_scale(out, ps)
        out.sum().backward()
