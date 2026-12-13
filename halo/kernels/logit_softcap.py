"""Fused logit softcapping ``tanh(x / softcap) * softcap`` and fused softcap cross-entropy in Triton, bit-identical to
PyTorch/Liger forward and backward across bf16, fp16, and fp32 without multi-gigabyte intermediate fp32 logit planes."""

from __future__ import annotations

import math
import struct
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh
from triton.runtime.jit import JITFunction

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_BLOCK = 512
_CE_BWD_BLOCK = 1024
_CE_MAX_BLOCK = 32768
_NUM_WARPS = 4
MIN_SOFTCAP_ELEMENTS = 32 * 1024 * 1024
_FP32_SMALLEST_NORMAL = tl.constexpr(1.1754943508222875e-38)
_LOG2_E = tl.constexpr(1.4426950408889634)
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
    *,
    unaligned_tensors: tuple[torch.Tensor, ...] = (),
    **options: Any,
) -> None:
    checked = (*tensors, *unaligned_tensors)
    use_ck = isinstance(kernel, JITFunction) and all(type(t) is torch.Tensor and t.is_cuda for t in checked)
    if use_ck:
        dev = checked[0].device
        dev_idx = torch.cuda.current_device() if dev.index is None else dev.index
        dev_caches = kernel.device_caches.get(dev_idx)
        if not dev_caches or not dev_caches[0]:
            for key in [k for k in _ck_cache if k[0] == tag]:
                del _ck_cache[key]
        ck_key = (
            tag,
            dev_idx,
            *(_ptr_spec(t) for t in tensors),
            *(t.dtype for t in unaligned_tensors),
            *key_extra,
        )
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
def _tanh_exact(scaled):
    return tl.where(tl.abs(scaled) < _FP32_SMALLEST_NORMAL, scaled, tanh(scaled))


@triton.jit(do_not_specialize=["n_rows", "width", "blocks_per_row", "stride_x", "stride_out", "cap", "inv_cap"])
def _softcap_fwd_kernel(
    x_ptr,
    out_ptr,
    n_rows,
    width,
    blocks_per_row,
    stride_x,
    stride_out,
    cap,
    inv_cap,
    BLOCK: tl.constexpr,
    ROUND_MID: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    zero = tl.full([], 0, tl.int64)
    blocks = blocks_per_row.to(tl.int64)
    row = zero if n_rows == 1 else pid // blocks
    col_blk = pid if n_rows == 1 else pid % blocks
    cols = col_blk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    dt = x_ptr.dtype.element_ty
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask).to(tl.float32)
    scaled = _mul_rn(x, inv_cap)
    if ROUND_MID:
        scaled = scaled.to(dt).to(tl.float32)
    t = _tanh_exact(scaled)
    if ROUND_MID:
        t = t.to(dt).to(tl.float32)
    out = _mul_rn(t, cap)
    tl.store(out_ptr + row * stride_out + cols, out.to(dt), mask=mask)


@triton.jit(
    do_not_specialize=["n_rows", "width", "blocks_per_row", "stride_x", "stride_dout", "stride_dx", "cap", "inv_cap"]
)
def _softcap_bwd_kernel(
    x_ptr,
    dout_ptr,
    dx_ptr,
    n_rows,
    width,
    blocks_per_row,
    stride_x,
    stride_dout,
    stride_dx,
    cap,
    inv_cap,
    BLOCK: tl.constexpr,
    ROUND_MID: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    zero = tl.full([], 0, tl.int64)
    blocks = blocks_per_row.to(tl.int64)
    row = zero if n_rows == 1 else pid // blocks
    col_blk = pid if n_rows == 1 else pid % blocks
    cols = col_blk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    dt = x_ptr.dtype.element_ty
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask).to(tl.float32)
    dout = tl.load(dout_ptr + row * stride_dout + cols, mask=mask).to(tl.float32)
    scaled = _mul_rn(x, inv_cap)
    if ROUND_MID:
        scaled = scaled.to(dt).to(tl.float32)
    t = _tanh_exact(scaled)
    if ROUND_MID:
        t = t.to(dt).to(tl.float32)
    d_t = _mul_rn(dout, cap)
    if ROUND_MID:
        d_t = d_t.to(dt).to(tl.float32)
        t_sq = _mul_rn(t, t).to(dt).to(tl.float32)
        one_minus = (1.0 - t_sq).to(dt).to(tl.float32)
        d_scaled = _mul_rn(d_t, one_minus).to(dt).to(tl.float32)
    else:
        d_scaled = _mul_rn(d_t, tl.fma(-t, t, 1.0))
    dx = _mul_rn(d_scaled, inv_cap)
    tl.store(dx_ptr + row * stride_dx + cols, dx.to(dt), mask=mask)


def _fp32_scalars(softcap: float) -> tuple[float, float]:
    cap = struct.unpack("!f", struct.pack("!f", softcap))[0]
    inv_cap = struct.unpack("!f", struct.pack("!f", 1.0 / softcap))[0]
    return cap, inv_cap


def _as_rows(t: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    """``[1, numel]`` when contiguous, else ``[n_rows, width]`` keeping sliced trailing layouts without copying."""
    shape = tuple(t.shape)
    if t.is_contiguous():
        return t.reshape(1, -1), shape
    if t.dim() >= 2 and t.stride(-1) == 1:
        try:
            return t.view(-1, shape[-1]), shape
        except RuntimeError:
            pass
    c = t.contiguous()
    return c.view(1, -1), shape


def supports_logit_softcap(x: torch.Tensor, softcap: float) -> bool:
    """Whether ``softcap_logits`` takes the fused Triton path for ``x`` and ``softcap``."""
    return (
        x.is_cuda
        and x.numel() >= MIN_SOFTCAP_ELEMENTS
        and x.dtype in _SUPPORTED_DTYPES
        and isinstance(softcap, (int, float))
        and not isinstance(softcap, bool)
        and math.isfinite(softcap)
        and softcap != 0.0
        and not torch.compiler.is_compiling()
    )


def _forward_rows(x2d: torch.Tensor, cap: float, inv_cap: float) -> torch.Tensor:
    n_rows, width = x2d.shape
    out = torch.empty((n_rows, width), device=x2d.device, dtype=x2d.dtype)
    blocks_per_row = triton.cdiv(width, _BLOCK)
    sx, so = x2d.stride(0), out.stride(0)
    round_mid = x2d.dtype != torch.float32
    _launch_cached(
        _softcap_fwd_kernel,
        "sc_fwd",
        (_int_spec(n_rows), _int_spec(width), _int_spec(blocks_per_row), _int_spec(sx), _int_spec(so), round_mid),
        (n_rows * blocks_per_row, 1, 1),
        (x2d, out),
        (x2d, out, n_rows, width, blocks_per_row, sx, so, cap, inv_cap, _BLOCK, round_mid),
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
    )
    return out


@triton.jit(do_not_specialize=["n_rows", "width", "blocks_per_row", "stride_x", "stride_out", "cap", "inv_cap"])
def _softcap_fp32_fwd_kernel(
    x_ptr,
    out_ptr,
    n_rows,
    width,
    blocks_per_row,
    stride_x,
    stride_out,
    cap,
    inv_cap,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    zero = tl.full([], 0, tl.int64)
    blocks = blocks_per_row.to(tl.int64)
    row = zero if n_rows == 1 else pid // blocks
    col_blk = pid if n_rows == 1 else pid % blocks
    cols = col_blk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask).to(tl.float32)
    t = _tanh_exact(_mul_rn(x, inv_cap))
    tl.store(out_ptr + row * stride_out + cols, _mul_rn(t, cap), mask=mask)


@triton.jit(
    do_not_specialize=["n_rows", "width", "blocks_per_row", "stride_x", "stride_dout", "stride_dx", "cap", "inv_cap"]
)
def _softcap_fp32_bwd_kernel(
    x_ptr,
    dout_ptr,
    dx_ptr,
    n_rows,
    width,
    blocks_per_row,
    stride_x,
    stride_dout,
    stride_dx,
    cap,
    inv_cap,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    zero = tl.full([], 0, tl.int64)
    blocks = blocks_per_row.to(tl.int64)
    row = zero if n_rows == 1 else pid // blocks
    col_blk = pid if n_rows == 1 else pid % blocks
    cols = col_blk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    dt = dx_ptr.dtype.element_ty
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask).to(tl.float32)
    dout = tl.load(dout_ptr + row * stride_dout + cols, mask=mask).to(tl.float32)
    t = _tanh_exact(_mul_rn(x, inv_cap))
    d_scaled = _mul_rn(_mul_rn(dout, cap), tl.fma(-t, t, 1.0))
    tl.store(dx_ptr + row * stride_dx + cols, _mul_rn(d_scaled, inv_cap).to(dt), mask=mask)


def _forward_rows_fp32(x2d: torch.Tensor, cap: float, inv_cap: float) -> torch.Tensor:
    n_rows, width = x2d.shape
    out = torch.empty((n_rows, width), device=x2d.device, dtype=torch.float32)
    blocks_per_row = triton.cdiv(width, _BLOCK)
    sx, so = x2d.stride(0), out.stride(0)
    _launch_cached(
        _softcap_fp32_fwd_kernel,
        "sc_fp32_fwd",
        (_int_spec(n_rows), _int_spec(width), _int_spec(blocks_per_row), _int_spec(sx), _int_spec(so)),
        (n_rows * blocks_per_row, 1, 1),
        (x2d, out),
        (x2d, out, n_rows, width, blocks_per_row, sx, so, cap, inv_cap, _BLOCK),
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
    )
    return out


class _LogitSoftcap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, softcap: float) -> torch.Tensor:
        x2d, shape = _as_rows(x)
        cap, inv_cap = _fp32_scalars(softcap)
        ctx.save_for_backward(x2d)
        ctx.params = (cap, inv_cap, shape)
        return _forward_rows(x2d, cap, inv_cap).view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None
        (x2d,) = ctx.saved_tensors
        cap, inv_cap, shape = ctx.params
        n_rows, width = x2d.shape
        g2d = (
            grad_out.reshape(1, -1)
            if (n_rows == 1 and grad_out.is_contiguous())
            else _as_rows_match(grad_out, n_rows, width)
        )
        if g2d.dtype != x2d.dtype:
            g2d = g2d.to(x2d.dtype)
        dx = torch.empty((n_rows, width), device=x2d.device, dtype=x2d.dtype)
        blocks_per_row = triton.cdiv(width, _BLOCK)
        sx, sg, sdx = x2d.stride(0), g2d.stride(0), dx.stride(0)
        round_mid = x2d.dtype != torch.float32
        _launch_cached(
            _softcap_bwd_kernel,
            "sc_bwd",
            (
                _int_spec(n_rows),
                _int_spec(width),
                _int_spec(blocks_per_row),
                _int_spec(sx),
                _int_spec(sg),
                _int_spec(sdx),
                round_mid,
            ),
            (n_rows * blocks_per_row, 1, 1),
            (x2d, g2d, dx),
            (x2d, g2d, dx, n_rows, width, blocks_per_row, sx, sg, sdx, cap, inv_cap, _BLOCK, round_mid),
            num_warps=_NUM_WARPS,
            enable_fp_fusion=False,
        )
        return dx.view(shape), None


class _LogitSoftcapFp32(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, softcap: float) -> torch.Tensor:
        x2d, shape = _as_rows(x)
        cap, inv_cap = _fp32_scalars(softcap)
        ctx.save_for_backward(x2d)
        ctx.params = (cap, inv_cap, shape)
        return _forward_rows_fp32(x2d, cap, inv_cap).view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None
        (x2d,) = ctx.saved_tensors
        cap, inv_cap, shape = ctx.params
        n_rows, width = x2d.shape
        g2d = (
            grad_out.reshape(1, -1)
            if (n_rows == 1 and grad_out.is_contiguous())
            else _as_rows_match(grad_out, n_rows, width)
        )
        if g2d.dtype != torch.float32:
            g2d = g2d.float()
        dx = torch.empty((n_rows, width), device=x2d.device, dtype=x2d.dtype)
        blocks_per_row = triton.cdiv(width, _BLOCK)
        sx, sg, sdx = x2d.stride(0), g2d.stride(0), dx.stride(0)
        _launch_cached(
            _softcap_fp32_bwd_kernel,
            "sc_fp32_bwd",
            (
                _int_spec(n_rows),
                _int_spec(width),
                _int_spec(blocks_per_row),
                _int_spec(sx),
                _int_spec(sg),
                _int_spec(sdx),
            ),
            (n_rows * blocks_per_row, 1, 1),
            (x2d, g2d, dx),
            (x2d, g2d, dx, n_rows, width, blocks_per_row, sx, sg, sdx, cap, inv_cap, _BLOCK),
            num_warps=_NUM_WARPS,
            enable_fp_fusion=False,
        )
        return dx.view(shape), None


def _as_rows_match(t: torch.Tensor, n_rows: int, width: int) -> torch.Tensor:
    if n_rows == 1:
        return t.contiguous().view(1, width)
    if t.dim() >= 2 and t.stride(-1) == 1:
        try:
            return t.view(n_rows, width)
        except RuntimeError:
            pass
    return t.contiguous().view(n_rows, width)


def softcap_logits(x: torch.Tensor, softcap: float) -> torch.Tensor:
    """``tanh(x / softcap) * softcap``, fused on CUDA and eager otherwise, bit-identical forward and backward."""
    if not supports_logit_softcap(x, softcap):
        return torch.tanh(x / softcap) * softcap
    if torch.is_grad_enabled() and x.requires_grad:
        return _LogitSoftcap.apply(x, float(softcap))
    x2d, shape = _as_rows(x)
    cap, inv_cap = _fp32_scalars(float(softcap))
    return _forward_rows(x2d, cap, inv_cap).view(shape)


def softcap_logits_fp32(x: torch.Tensor, softcap: float) -> torch.Tensor:
    """``tanh(x.float() / softcap) * softcap`` in fp32 without materializing an intermediate ``x.float()`` plane."""
    if x.dtype == torch.float32 or not supports_logit_softcap(x, softcap):
        return softcap_logits(x.float(), softcap)
    if torch.is_grad_enabled() and x.requires_grad:
        return _LogitSoftcapFp32.apply(x, float(softcap))
    x2d, shape = _as_rows(x)
    cap, inv_cap = _fp32_scalars(float(softcap))
    return _forward_rows_fp32(x2d, cap, inv_cap).view(shape)


@triton.jit(
    do_not_specialize=["stride_x", "n_cols", "ignore_index", "cap", "inv_cap"],
    do_not_specialize_on_alignment=["y_ptr", "n_non_ignore_ptr", "stride_x", "n_cols", "ignore_index"],
)
def _softcap_ce_fwd_kernel(
    x_ptr,
    y_ptr,
    n_non_ignore_ptr,
    loss_ptr,
    m_ptr,
    d_ptr,
    acc_ptr,
    stride_x,
    n_cols,
    ignore_index,
    cap,
    inv_cap,
    BLOCK_SIZE: tl.constexpr,
    ROUND_MID: tl.constexpr,
    IS_MEAN: tl.constexpr,
    SAVE_LSE: tl.constexpr,
    RETURN_ACC: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    y = tl.load(y_ptr + row)
    if y == ignore_index:
        return
    dt = x_ptr.dtype.element_ty
    row_x_ptr = x_ptr + row * stride_x
    raw_y = tl.load(row_x_ptr + y).to(tl.float32)
    sy = _mul_rn(raw_y, inv_cap)
    if ROUND_MID:
        sy = sy.to(dt).to(tl.float32)
    ty = _tanh_exact(sy)
    if ROUND_MID:
        ty = ty.to(dt).to(tl.float32)
    ori_x_y = _mul_rn(ty, cap)
    if ROUND_MID:
        ori_x_y = ori_x_y.to(dt).to(tl.float32)

    m = float("-inf")
    d = 0.0
    argmax_idx = 0
    for i in range(0, n_cols, BLOCK_SIZE):
        offs = i + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_cols
        raw_b = tl.load(row_x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sb = _mul_rn(raw_b, inv_cap)
        if ROUND_MID:
            sb = sb.to(dt).to(tl.float32)
        tb = _tanh_exact(sb)
        if ROUND_MID:
            tb = tb.to(dt).to(tl.float32)
        sc_b = _mul_rn(tb, cap)
        if ROUND_MID:
            sc_b = sc_b.to(dt).to(tl.float32)
        x_blk = tl.where(mask, sc_b, float("-inf"))
        block_max = tl.max(x_blk)
        if RETURN_ACC:
            cur_argmax = tl.min(tl.where(x_blk == block_max, offs, n_cols))
            argmax_idx = tl.where(block_max > m, cur_argmax, argmax_idx)
        m_new = tl.maximum(m, block_max)
        d = d * tl.exp2((m - m_new) * _LOG2_E) + tl.sum(tl.exp2((x_blk - m_new) * _LOG2_E))
        m = m_new

    lse = m + tl.log(d)
    loss = lse - ori_x_y
    if IS_MEAN:
        loss = loss / tl.load(n_non_ignore_ptr).to(tl.float32)
    tl.store(loss_ptr + row, loss)
    if SAVE_LSE:
        tl.store(m_ptr + row, m)
        tl.store(d_ptr + row, d)
    if RETURN_ACC:
        tl.store(acc_ptr + row, tl.where(argmax_idx == y, 1.0, 0.0))


@triton.jit(
    do_not_specialize=["stride_x", "n_cols", "ignore_index", "cap", "inv_cap"],
    do_not_specialize_on_alignment=["y_ptr", "n_non_ignore_ptr", "grad_out_ptr", "stride_x", "n_cols", "ignore_index"],
)
def _softcap_ce_bwd_kernel(
    x_ptr,
    y_ptr,
    m_ptr,
    d_ptr,
    n_non_ignore_ptr,
    grad_out_ptr,
    dx_ptr,
    stride_x,
    n_cols,
    ignore_index,
    cap,
    inv_cap,
    BLOCK: tl.constexpr,
    ROUND_MID: tl.constexpr,
    IS_MEAN: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    cols = col_blk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n_cols
    dt = dx_ptr.dtype.element_ty
    y = tl.load(y_ptr + row)
    go = tl.load(grad_out_ptr).to(tl.float32)
    out_offs = row * n_cols + cols
    if y == ignore_index:
        z = _mul_rn(0.0, go)
        tl.store(dx_ptr + out_offs, z.to(dt), mask=mask)
        return

    m = tl.load(m_ptr + row)
    d = tl.load(d_ptr + row)
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    scaled = _mul_rn(x, inv_cap)
    if ROUND_MID:
        scaled = scaled.to(dt).to(tl.float32)
    t = _tanh_exact(scaled)
    if ROUND_MID:
        t = t.to(dt).to(tl.float32)
    sc = _mul_rn(t, cap)
    if ROUND_MID:
        sc = sc.to(dt).to(tl.float32)

    prob = tl.exp2((sc - m) * _LOG2_E) / d
    g_ce = tl.where(cols == y, prob - 1.0, prob)
    if IS_MEAN:
        g_ce = g_ce / tl.load(n_non_ignore_ptr).to(tl.float32)
    dout = g_ce if go == 1.0 else _mul_rn(g_ce, go)
    if ROUND_MID:
        dout = dout.to(dt).to(tl.float32)
        d_t = _mul_rn(dout, cap).to(dt).to(tl.float32)
        t_sq = _mul_rn(t, t).to(dt).to(tl.float32)
        one_minus = (1.0 - t_sq).to(dt).to(tl.float32)
        d_scaled = _mul_rn(d_t, one_minus).to(dt).to(tl.float32)
    else:
        d_scaled = _mul_rn(_mul_rn(dout, cap), tl.fma(-t, t, 1.0))
    dx = _mul_rn(d_scaled, inv_cap)
    tl.store(dx_ptr + out_offs, dx.to(dt), mask=mask)


def supports_softcap_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, softcap: float) -> bool:
    """Whether ``softcap_cross_entropy`` runs the fused CUDA softcap + online-softmax kernel."""
    return (
        not torch.compiler.is_compiling()
        and logits.is_cuda
        and targets.is_cuda
        and logits.ndim == 2
        and targets.ndim == 1
        and logits.shape[0] == targets.shape[0]
        and logits.shape[0] > 0
        and logits.shape[1] > 0
        and logits.dtype in _SUPPORTED_DTYPES
        and targets.dtype == torch.long
        and isinstance(softcap, (int, float))
        and not isinstance(softcap, bool)
        and math.isfinite(softcap)
        and softcap != 0.0
    )


def _run_softcap_ce_fwd(
    x2d: torch.Tensor,
    y1d: torch.Tensor,
    n_non_ignore: torch.Tensor,
    cap: float,
    inv_cap: float,
    ignore_index: int,
    *,
    round_mid: bool,
    is_mean: bool,
    save_lse: bool,
    return_acc: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    n_rows, n_cols = x2d.shape
    block_size = min(_CE_MAX_BLOCK, max(1, triton.next_power_of_2(n_cols)))
    loss_1d = torch.zeros(n_rows, device=x2d.device, dtype=torch.float32)
    m_1d = torch.empty(n_rows if save_lse else 1, device=x2d.device, dtype=torch.float32)
    d_1d = torch.empty(n_rows if save_lse else 1, device=x2d.device, dtype=torch.float32)
    acc_1d = torch.zeros(n_rows, device=x2d.device, dtype=torch.float32) if return_acc else loss_1d
    sx = x2d.stride(0)
    _launch_cached(
        _softcap_ce_fwd_kernel,
        "sc_ce_fwd",
        (sx > _I32_MAX, n_cols > _I32_MAX, block_size, round_mid, is_mean, save_lse, return_acc),
        (n_rows, 1, 1),
        (x2d, loss_1d, m_1d, d_1d, acc_1d),
        (
            x2d,
            y1d,
            n_non_ignore,
            loss_1d,
            m_1d,
            d_1d,
            acc_1d,
            sx,
            n_cols,
            ignore_index,
            cap,
            inv_cap,
            block_size,
            round_mid,
            is_mean,
            save_lse,
            return_acc,
        ),
        unaligned_tensors=(y1d, n_non_ignore),
        num_warps=32,
    )
    token_acc = None
    if return_acc:
        token_acc = torch.where(n_non_ignore > 0, acc_1d.sum() / n_non_ignore, acc_1d.new_zeros(()))
    return loss_1d.sum(), m_1d, d_1d, token_acc


class _SoftcapCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x2d: torch.Tensor,
        y1d: torch.Tensor,
        n_non_ignore: torch.Tensor,
        softcap: float,
        ignore_index: int,
        round_mid: bool,
        is_mean: bool,
        return_acc: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        cap, inv_cap = _fp32_scalars(softcap)
        need_grad = ctx.needs_input_grad[0]
        loss, m_1d, d_1d, token_acc = _run_softcap_ce_fwd(
            x2d,
            y1d,
            n_non_ignore,
            cap,
            inv_cap,
            ignore_index,
            round_mid=round_mid,
            is_mean=is_mean,
            save_lse=need_grad,
            return_acc=return_acc,
        )
        if need_grad:
            ctx.save_for_backward(x2d, y1d, m_1d, d_1d, n_non_ignore)
            ctx.params = (cap, inv_cap, ignore_index, round_mid, is_mean)
        if token_acc is not None:
            ctx.mark_non_differentiable(token_acc)
        return loss, token_acc

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc: torch.Tensor | None):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None, None
        x2d, y1d, m_1d, d_1d, n_non_ignore = ctx.saved_tensors
        cap, inv_cap, ignore_index, round_mid, is_mean = ctx.params
        n_rows, n_cols = x2d.shape
        dx = torch.empty((n_rows, n_cols), device=x2d.device, dtype=x2d.dtype)
        go = grad_loss.contiguous()
        sx = x2d.stride(0)
        _launch_cached(
            _softcap_ce_bwd_kernel,
            "sc_ce_bwd",
            (sx > _I32_MAX, n_cols > _I32_MAX, round_mid, is_mean),
            (n_rows, triton.cdiv(n_cols, _CE_BWD_BLOCK), 1),
            (x2d, m_1d, d_1d, dx),
            (
                x2d,
                y1d,
                m_1d,
                d_1d,
                n_non_ignore,
                go,
                dx,
                sx,
                n_cols,
                ignore_index,
                cap,
                inv_cap,
                _CE_BWD_BLOCK,
                round_mid,
                is_mean,
            ),
            unaligned_tensors=(y1d, n_non_ignore, go),
            num_warps=_NUM_WARPS,
        )
        return dx, None, None, None, None, None, None, None


def softcap_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    softcap: float,
    *,
    num_items_in_batch: torch.Tensor | int | float | None = None,
    ignore_index: int = -100,
    return_token_accuracy: bool = False,
    fp32_softcap: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Cross-entropy (and optional token accuracy) over softcapped ``logits`` ``[N, V]`` without an fp32 logits plane."""
    is_mean = num_items_in_batch is None
    if not supports_softcap_cross_entropy(logits, targets, softcap):
        src = logits.float() if fp32_softcap else logits
        capped = (torch.tanh(src / float(softcap)) * float(softcap)).float()
        token_acc = None
        if return_token_accuracy:
            with torch.no_grad():
                mask = targets != ignore_index
                n_valid = mask.sum()
                correct = ((capped.argmax(dim=-1) == targets) & mask).sum().float()
                token_acc = torch.where(n_valid > 0, correct / n_valid, capped.new_zeros(()))
        loss = F.cross_entropy(capped, targets, ignore_index=ignore_index, reduction="mean" if is_mean else "sum")
        if not is_mean:
            denom = num_items_in_batch.to(loss.device) if torch.is_tensor(num_items_in_batch) else num_items_in_batch
            loss = loss / denom
        return loss, token_acc

    x2d = logits if logits.stride(-1) == 1 else logits.contiguous()
    y1d = targets if targets.is_contiguous() else targets.contiguous()
    n_non_ignore = (y1d != ignore_index).sum()
    round_mid = (not fp32_softcap) and (x2d.dtype != torch.float32)
    cap_f = float(softcap)
    if torch.is_grad_enabled() and x2d.requires_grad:
        loss, token_acc = _SoftcapCrossEntropy.apply(
            x2d, y1d, n_non_ignore, cap_f, int(ignore_index), round_mid, is_mean, return_token_accuracy
        )
    else:
        cap, inv_cap = _fp32_scalars(cap_f)
        loss, _, _, token_acc = _run_softcap_ce_fwd(
            x2d,
            y1d,
            n_non_ignore,
            cap,
            inv_cap,
            int(ignore_index),
            round_mid=round_mid,
            is_mean=is_mean,
            save_lse=False,
            return_acc=return_token_accuracy,
        )
    if not is_mean:
        denom = num_items_in_batch.to(loss.device) if torch.is_tensor(num_items_in_batch) else num_items_in_batch
        loss = loss / denom
    return loss, token_acc


def warm_logit_softcap_kernels(
    device: torch.device, dtypes: tuple[torch.dtype, ...] = (torch.float32, torch.bfloat16)
) -> None:
    """Compile forward and backward logit-softcap and softcap-cross-entropy kernels for ``dtypes`` on ``device``."""
    if device.type != "cuda":
        return
    with torch.inference_mode(False), torch.enable_grad():
        targets = torch.tensor([0], device=device, dtype=torch.long)
        for dtype in dtypes:
            x = torch.zeros((1, 8), device=device, dtype=dtype, requires_grad=True)
            out = _LogitSoftcap.apply(x, 30.0)
            out.sum().backward()
            x.grad = None
            if dtype != torch.float32:
                x_fp = torch.zeros((1, 8), device=device, dtype=dtype, requires_grad=True)
                _LogitSoftcapFp32.apply(x_fp, 30.0).sum().backward()
            x_ce = torch.zeros((1, _CE_MAX_BLOCK), device=device, dtype=dtype, requires_grad=True)
            for num_items in (None, 1):
                for ret_acc in (False, True):
                    loss, _ = softcap_cross_entropy(
                        x_ce, targets, 30.0, num_items_in_batch=num_items, return_token_accuracy=ret_acc
                    )
                    loss.backward()
                    x_ce.grad = None
                    with torch.no_grad():
                        softcap_cross_entropy(
                            x_ce, targets, 30.0, num_items_in_batch=num_items, return_token_accuracy=ret_acc
                        )
