"""Fused CUDA ``(x.float() * sigmoid(gate.float())).to(x.dtype)`` forward and backward kernels, matching PyTorch
element-by-element (fp32 contraction off, exact ATen ``sigmoid`` and ``sigmoid_backward`` rounding) while saving only
the uncast inputs."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda import libdevice

BLOCK = 1024
NUM_WARPS = 4
_FLOATS = (torch.bfloat16, torch.float32)
# Below 16M elements (e.g. [1, 1024, 6144] = 6.29M) PyTorch's small pointwise launches beat Triton launch overhead.
MIN_SIGMOID_GATE_ELEMENTS = 16 * 1024 * 1024


@triton.jit(do_not_specialize=["n_elts"])
def _sigmoid_gate_fwd_kernel(x_ptr, gate_ptr, out_ptr, n_elts, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elts
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    g = tl.load(gate_ptr + offs, mask=mask).to(tl.float32)
    s = tl.div_rn(1.0, 1.0 + libdevice.exp(-g))
    tl.store(out_ptr + offs, (x * s).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elts", "need_x", "need_gate"])
def _sigmoid_gate_bwd_kernel(
    grad_out_ptr, x_ptr, gate_ptr, dx_ptr, dg_ptr, n_elts, need_x, need_gate, BLOCK: tl.constexpr
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elts
    dy = tl.load(grad_out_ptr + offs, mask=mask).to(tl.float32)
    g = tl.load(gate_ptr + offs, mask=mask).to(tl.float32)
    s = tl.div_rn(1.0, 1.0 + libdevice.exp(-g))
    if need_x:
        tl.store(dx_ptr + offs, (dy * s).to(dx_ptr.dtype.element_ty), mask=mask)
    if need_gate:
        x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
        d_sig = dy * x
        # Match ATen CUDA ``sigmoid_backward`` left-to-right rounding: ``(grad * (1 - s)) * s``.
        dg = (d_sig * (1.0 - s)) * s
        tl.store(dg_ptr + offs, dg.to(dg_ptr.dtype.element_ty), mask=mask)


def _gradient_buffer(shape: torch.Size, dtype: torch.dtype, device: torch.device, needed: bool) -> torch.Tensor:
    return torch.empty(shape if needed else (1,), dtype=dtype, device=device)


def _launch_fwd(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n_elts = x.numel()
    _sigmoid_gate_fwd_kernel[(triton.cdiv(n_elts, BLOCK),)](
        x, gate, out, n_elts, BLOCK=BLOCK, num_warps=NUM_WARPS, enable_fp_fusion=False
    )
    return out


class _SigmoidGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        xc, gc_t = x.contiguous(), gate.contiguous()
        out = _launch_fwd(xc, gc_t)
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(xc, gc_t)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, gate = ctx.saved_tensors
        need_x, need_gate = ctx.needs_input_grad[:2]
        dy = grad_out.contiguous()
        dx = _gradient_buffer(x.shape, x.dtype, x.device, need_x)
        dg = _gradient_buffer(gate.shape, gate.dtype, gate.device, need_gate)
        _sigmoid_gate_bwd_kernel[(triton.cdiv(x.numel(), BLOCK),)](
            dy, x, gate, dx, dg, x.numel(), int(need_x), int(need_gate),
            BLOCK=BLOCK, num_warps=NUM_WARPS, enable_fp_fusion=False,
        )  # fmt: skip
        return dx if need_x else None, dg if need_gate else None


def supports_sigmoid_gate(x: torch.Tensor, gate: torch.Tensor) -> bool:
    """Whether ``sigmoid_gate`` runs the fused CUDA kernels: matching-shape CUDA bf16 / fp32 inputs at or above
    ``MIN_SIGMOID_GATE_ELEMENTS``, outside ``torch.compile``."""
    return (
        not torch.compiler.is_compiling()
        and x.is_cuda
        and gate.is_cuda
        and x.dtype in _FLOATS
        and gate.dtype in _FLOATS
        and x.shape == gate.shape
        and x.numel() >= MIN_SIGMOID_GATE_ELEMENTS
    )


def sigmoid_gate(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``(x.float() * torch.sigmoid(gate.float())).to(x.dtype)``, bit-identical to PyTorch forward and backward."""
    if supports_sigmoid_gate(x, gate):
        if torch.is_grad_enabled() and (x.requires_grad or gate.requires_grad):
            return _SigmoidGate.apply(x, gate)
        return _launch_fwd(x.contiguous(), gate.contiguous())
    return (x.float() * torch.sigmoid(gate.float())).to(x.dtype)


def warm_sigmoid_gate_kernels(device: torch.device, dtype: torch.dtype) -> None:
    """Compile the forward and backward kernels for ``dtype`` directly regardless of ``MIN_SIGMOID_GATE_ELEMENTS``."""
    if device.type != "cuda" or dtype not in _FLOATS:
        return
    x = torch.zeros(1, 8, device=device, dtype=dtype, requires_grad=True)
    gate = torch.zeros(1, 8, device=device, dtype=dtype, requires_grad=True)
    with torch.no_grad():
        _launch_fwd(x, gate)
    _SigmoidGate.apply(x, gate).sum().backward()
