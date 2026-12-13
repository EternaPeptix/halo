"""Fused CUDA ``(x.float() * sigmoid(gate.float())).to(x.dtype)`` forward and backward kernels, matching PyTorch
element-by-element (fp32 contraction off, exact ATen ``sigmoid`` and ``sigmoid_backward`` rounding) while saving only
the uncast inputs."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda import libdevice
from triton.runtime.jit import JITFunction

BLOCK = 1024
NUM_WARPS = 4
_FLOATS = (torch.bfloat16, torch.float32)
# Below 12M elements (e.g. [1, 1024, 6144] = 6.29M) PyTorch's small pointwise launches beat Triton launch overhead;
# from 12M elements up ([1, 2048, 6144] = 12.58M and all >=4096 shapes) cached CompiledKernel dispatch wins cleanly.
MIN_SIGMOID_GATE_ELEMENTS = 12 * 1024 * 1024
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
    _launch_cached(
        _sigmoid_gate_fwd_kernel,
        "sg_fwd",
        (_int_spec(n_elts),),
        (triton.cdiv(n_elts, BLOCK), 1, 1),
        (x, gate, out),
        (x, gate, out, n_elts, BLOCK),
        num_warps=NUM_WARPS,
        enable_fp_fusion=False,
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
        n_elts = x.numel()
        nx_i, ng_i = int(need_x), int(need_gate)
        _launch_cached(
            _sigmoid_gate_bwd_kernel,
            "sg_bwd",
            (_int_spec(n_elts), _int_spec(nx_i), _int_spec(ng_i)),
            (triton.cdiv(n_elts, BLOCK), 1, 1),
            (dy, x, gate, dx, dg),
            (dy, x, gate, dx, dg, n_elts, nx_i, ng_i, BLOCK),
            num_warps=NUM_WARPS,
            enable_fp_fusion=False,
        )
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
