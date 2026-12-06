"""Fused logit softcapping ``tanh(x / softcap) * softcap`` in Triton, bit-identical to PyTorch forward and
backward across bf16, fp16, and fp32 while avoiding multi-gigabyte intermediate logit tensors at long context."""

from __future__ import annotations

import math
import struct

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_BLOCK = 512
_NUM_WARPS = 4
MIN_SOFTCAP_ELEMENTS = 32 * 1024 * 1024
_FP32_SMALLEST_NORMAL = tl.constexpr(1.1754943508222875e-38)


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
    _softcap_fwd_kernel[(n_rows * blocks_per_row,)](
        x2d,
        out,
        n_rows,
        width,
        blocks_per_row,
        x2d.stride(0),
        out.stride(0),
        cap,
        inv_cap,
        BLOCK=_BLOCK,
        ROUND_MID=(x2d.dtype != torch.float32),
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
        _softcap_bwd_kernel[(n_rows * blocks_per_row,)](
            x2d,
            g2d,
            dx,
            n_rows,
            width,
            blocks_per_row,
            x2d.stride(0),
            g2d.stride(0),
            dx.stride(0),
            cap,
            inv_cap,
            BLOCK=_BLOCK,
            ROUND_MID=(x2d.dtype != torch.float32),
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


def warm_logit_softcap_kernels(
    device: torch.device, dtypes: tuple[torch.dtype, ...] = (torch.float32, torch.bfloat16)
) -> None:
    """Compile forward and backward logit-softcap kernels for ``dtypes`` on ``device`` at load time."""
    if device.type != "cuda":
        return
    with torch.inference_mode(False), torch.enable_grad():
        for dtype in dtypes:
            x = torch.zeros((1, 8), device=device, dtype=dtype, requires_grad=True)
            out = _LogitSoftcap.apply(x, 30.0)
            out.sum().backward()
            x.grad = None
