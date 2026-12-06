"""Fused Inkling 2 softcapped SwiGLU, ``tanh(gate / c_g) * c_g * sigmoid(gate) * tanh(up / c_u) * c_u``, as one Triton
kernel pair that reproduces the eager module's forward and its autograd's backward bit for bit. :meth:`packed` reads a
fused ``[gate | up]`` projection in place and returns its gradient as one buffer. At expert-parallel size 1 the kernel is
not warmed at load and compiles on the first step, as the fused GLU does."""

from __future__ import annotations

import functools
import importlib
import logging
import math
import struct
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import exp, tanh

from halo.kernels.fused_glu import fused_glu_enabled

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

# Both saturating tails of each cap, both signs, zero and near-zero.
_PROBE_VALUES = (-64.0, -8.0, -1.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 8.0, 64.0)


# ``tl.constexpr`` because a ``@triton.jit`` body reads only constexpr module globals.
_FP32_SMALLEST_NORMAL = tl.constexpr(1.1754943508222875e-38)
_FP32_SMALLEST_NORMAL_PY = 1.1754943508222875e-38

# The upstream modules the kernel mirrors, as (module, SwiGLU class, softcap class); the loop model has its own copy.
_UPSTREAM = (
    ("transformers.models.inkling2.modeling_inkling2", "Inkling2SoftcappedSwiGLU", "Inkling2Softcap"),
    (
        "transformers.models.inkling2_loop.modeling_inkling2_loop",
        "Inkling2LoopSoftcappedSwiGLU",
        "Inkling2LoopSoftcap",
    ),
)


def softcapped_swiglu_reference(gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    """The upstream module's arithmetic, which the kernel mirrors and the latch probes the module against."""
    input_dtype = gate.dtype
    gate, up = gate.float(), up.float()
    return (torch.tanh(gate / gate_cap) * gate_cap * torch.sigmoid(gate) * (torch.tanh(up / up_cap) * up_cap)).to(
        input_dtype
    )


def _launch(n_rows: int, width: int) -> tuple[tuple[int, int], dict]:
    """Keyed on the width alone, so the EP layer's small-token warmup compiles the binary a full dispatch runs."""
    block_m, rows = (1024, 4) if width <= 1024 else (512, 8)
    return (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m)), {"BLOCK_M": block_m, "ROWS": rows}


@triton.jit
def _softcap_terms(gate, up, gate_inv, up_inv):
    """The three tanh/sigmoid values both directions need. torch divides a CUDA tensor by a Python number as a multiply
    by ``fp32(1 / double(cap))``, the reciprocal taken in Python (``gate_inv``, ``up_inv``), and its sigmoid is
    ``1 / (1 + exp(-x))`` with a correctly rounded division. Triton's libdevice flushes a subnormal ``tanh`` result to
    zero where torch's returns its argument."""
    gate_scaled = gate * gate_inv
    up_scaled = up * up_inv
    tanh_gate = tl.where(tl.abs(gate_scaled) < _FP32_SMALLEST_NORMAL, gate_scaled, tanh(gate_scaled))
    tanh_up = tl.where(tl.abs(up_scaled) < _FP32_SMALLEST_NORMAL, up_scaled, tanh(up_scaled))
    sigmoid = tl.math.div_rn(1.0, 1.0 + exp(-gate))
    return tanh_gate, sigmoid, tanh_up


# ``n_rows`` changes every step; specialized, each class of it (1, a multiple of 16, neither) would compile its own
# binary, an unseen one between an EP dispatch and its combine.
@triton.jit(do_not_specialize=["n_rows"])
def _swiglu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    gate_cap,
    up_cap,
    gate_inv,
    up_inv,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    # int64, as rows * stride can exceed 2**31.
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask).to(tl.float32)
        tanh_gate, sigmoid, tanh_up = _softcap_terms(gate, up, gate_inv, up_inv)
        out = ((tanh_gate * gate_cap) * sigmoid) * (tanh_up * up_cap)
        tl.store(out_ptr + row * width + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _swiglu_bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    stride_dgate,
    stride_dup,
    gate_cap,
    up_cap,
    gate_inv,
    up_inv,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask).to(tl.float32)
        dout = tl.load(dout_ptr + row * width + cols, mask=mask).to(tl.float32)
        tanh_gate, sigmoid, tanh_up = _softcap_terms(gate, up, gate_inv, up_inv)
        capped_gate = tanh_gate * gate_cap
        # Autograd's order: the product's two factors, then each softcap back through its multiply, its tanh
        # (``g * (1 - y * y)``, which torch compiles with a fused multiply-add) and its division.
        d_capped_up = dout * (capped_gate * sigmoid)
        d_gated = dout * (tanh_up * up_cap)
        d_capped_gate = d_gated * sigmoid
        d_sigmoid = d_gated * capped_gate
        d_up = ((d_capped_up * up_cap) * tl.fma(-tanh_up, tanh_up, 1.0)) * up_inv
        d_gate_tanh = ((d_capped_gate * gate_cap) * tl.fma(-tanh_gate, tanh_gate, 1.0)) * gate_inv
        d_gate_sigmoid = (d_sigmoid * (1.0 - sigmoid)) * sigmoid
        tl.store(
            dgate_ptr + row * stride_dgate + cols,
            (d_gate_sigmoid + d_gate_tanh).to(dgate_ptr.dtype.element_ty),
            mask=mask,
        )
        tl.store(dup_ptr + row * stride_dup + cols, d_up.to(dup_ptr.dtype.element_ty), mask=mask)


def _as_rows(t: torch.Tensor) -> torch.Tensor:
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(-1, t.shape[-1])


def _forward_rows(gate: torch.Tensor, up: torch.Tensor, combine: SoftcappedSwiGLU) -> torch.Tensor:
    n_rows, width = gate.shape
    out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
    grid, tile = _launch(n_rows, width)
    _swiglu_fwd_kernel[grid](
        gate,
        up,
        out,
        n_rows,
        width,
        gate.stride(0),
        up.stride(0),
        combine.gate_cap,
        combine.up_cap,
        combine.gate_inv,
        combine.up_inv,
        # A multiply-add contraction would round once where eager rounds twice.
        enable_fp_fusion=False,
        **tile,
    )
    return out


def _backward_rows(
    gate: torch.Tensor,
    up: torch.Tensor,
    grad_out: torch.Tensor,
    dgate: torch.Tensor,
    dup: torch.Tensor,
    combine: SoftcappedSwiGLU,
) -> None:
    n_rows, width = gate.shape
    grid, tile = _launch(n_rows, width)
    _swiglu_bwd_kernel[grid](
        gate,
        up,
        grad_out.contiguous().view(n_rows, width),
        dgate,
        dup,
        n_rows,
        width,
        gate.stride(0),
        up.stride(0),
        dgate.stride(0),
        dup.stride(0),
        combine.gate_cap,
        combine.up_cap,
        combine.gate_inv,
        combine.up_inv,
        enable_fp_fusion=False,
        **tile,
    )


class _FusedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, combine: SoftcappedSwiGLU) -> torch.Tensor:
        shape = gate.shape
        gate2d, up2d = _as_rows(gate), _as_rows(up)
        ctx.save_for_backward(gate2d, up2d)
        ctx.combine, ctx.shape = combine, shape
        return _forward_rows(gate2d, up2d, combine).view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        dgate = torch.empty_like(gate, memory_format=torch.contiguous_format)
        dup = torch.empty_like(up, memory_format=torch.contiguous_format)
        _backward_rows(gate, up, grad_out, dgate, dup, ctx.combine)
        return dgate.view(ctx.shape), dup.view(ctx.shape), None


class _FusedPackedSwiGLU(torch.autograd.Function):
    """Over a ``[..., 2M]`` ``[gate | up]`` output, read in place with the gradient written as one buffer."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, combine: SoftcappedSwiGLU) -> torch.Tensor:
        shape = gate_up.shape
        rows2d = _as_rows(gate_up)
        width = shape[-1] // 2
        ctx.save_for_backward(rows2d)
        ctx.combine, ctx.shape = combine, shape
        return _forward_rows(rows2d[:, :width], rows2d[:, width:], combine).view(*shape[:-1], width)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        (rows2d,) = ctx.saved_tensors
        width = rows2d.shape[-1] // 2
        grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
        _backward_rows(rows2d[:, :width], rows2d[:, width:], grad_out, grad[:, :width], grad[:, width:], ctx.combine)
        return grad.view(ctx.shape), None


def _is_fusable(*tensors: torch.Tensor) -> bool:
    first = tensors[0]
    return (
        fused_glu_enabled()
        and first.is_cuda
        and first.dtype in _SUPPORTED_DTYPES
        and first.dim() >= 1
        and first.numel() > 0
        and all(t.is_cuda and t.dtype == first.dtype and t.shape == first.shape for t in tensors)
    )


def _fp32(value: float) -> float:
    """``value`` rounded to the nearest fp32, infinite where it does not fit."""
    try:
        return struct.unpack("f", struct.pack("f", value))[0]
    except OverflowError:
        return math.inf


def _is_fp32_normal(value: float) -> bool:
    return math.isfinite(value) and abs(value) >= _FP32_SMALLEST_NORMAL_PY


@dataclass(frozen=True)
class SoftcappedSwiGLU:
    """The module's ``(gate, up)`` combine on CUDA; ``eager``, the module's own ``forward``, everywhere else (CPU, a
    dtype or shape the kernel does not take, ``HALO_FUSED_GLU=0``). The caps and their reciprocals are runtime kernel
    arguments, so every layer shares one compilation per dtype. The reciprocal is taken in double precision here and
    rounded to fp32, which is what torch multiplies by where it divides a CUDA tensor by a Python number; a cap whose
    fp32 value or reciprocal is not a normal fp32 number is refused."""

    gate_cap: float
    up_cap: float
    eager: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    gate_inv: float = field(init=False)
    up_inv: float = field(init=False)

    def __post_init__(self):
        for name in ("gate_cap", "up_cap"):
            cap = getattr(self, name)
            if not (math.isfinite(cap) and cap > 0.0):
                raise ValueError(f"SoftcappedSwiGLU: {name} must be a positive finite number, got {cap!r}.")
            if not (_is_fp32_normal(_fp32(cap)) and _is_fp32_normal(_fp32(1.0 / cap))):
                raise ValueError(f"SoftcappedSwiGLU: {name} {cap!r} or its reciprocal is not a normal fp32 number.")
            object.__setattr__(self, name.replace("cap", "inv"), _fp32(1.0 / cap))
        if not callable(self.eager):
            raise ValueError("SoftcappedSwiGLU: eager must be the module's forward, the combine off CUDA.")

    def __call__(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if _is_fusable(gate, up):
            return _FusedSwiGLU.apply(gate, up, self)
        return self.eager(gate, up)

    def packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        if _is_fusable(gate_up) and gate_up.shape[-1] % 2 == 0:
            return _FusedPackedSwiGLU.apply(gate_up, self)
        return self.eager(*gate_up.chunk(2, dim=-1))


@functools.cache
def _upstream_modules() -> tuple[tuple[type, type], ...]:
    """The (SwiGLU, softcap) class pairs of the installed transformers' Inkling 2 models; none where they are absent."""
    pairs = []
    for module_name, swiglu_name, softcap_name in _UPSTREAM:
        try:
            module = importlib.import_module(module_name)
            pairs.append((getattr(module, swiglu_name), getattr(module, softcap_name)))
        except (ImportError, AttributeError):
            continue
    return tuple(pairs)


def _is_upstream_module(act_fn: object) -> bool:
    """Exactly an upstream SwiGLU holding exactly upstream softcaps, no ``forward`` overridden on a class or an instance."""
    for swiglu, softcap in _upstream_modules():
        if type(act_fn) is not swiglu or type(act_fn).forward is not swiglu.forward or "forward" in vars(act_fn):
            continue
        return all(
            type(sub) is softcap and type(sub).forward is softcap.forward and "forward" not in vars(sub)
            for sub in (getattr(act_fn, "gate_softcap", None), getattr(act_fn, "up_softcap", None))
        )
    return False


def resolve_softcapped_swiglu(act_fn: object) -> SoftcappedSwiGLU | None:
    """The fused combine for an upstream ``Inkling2SoftcappedSwiGLU`` (or the loop model's copy), or None where the
    module's own forward runs: any other class or subclass, a ``forward`` overridden anywhere, a cap that is not a
    positive finite Python number (a tensor or buffer divides truly where the kernel multiplies by a reciprocal), or a
    forward that differs from the reference arithmetic on the probe grid (checked on CPU in fp32 and bf16)."""
    if not _is_upstream_module(act_fn):
        return None
    caps = []
    for name in ("gate_softcap", "up_softcap"):
        cap = getattr(getattr(act_fn, name), "softcap", None)
        if type(cap) not in (int, float):
            return None
        caps.append(float(cap))
    forward = act_fn.forward
    try:
        combine = SoftcappedSwiGLU(*caps, forward)
        probe = torch.tensor(_PROBE_VALUES, dtype=torch.float32, device="cpu")
        for dtype in (torch.float32, torch.bfloat16):
            gate, up = probe.repeat_interleave(len(probe)).to(dtype), probe.repeat(len(probe)).to(dtype)
            with torch.no_grad():
                if not torch.equal(forward(gate, up), softcapped_swiglu_reference(gate, up, *caps)):
                    return None
    except ValueError:
        return None
    except Exception:
        logger.warning(f"Activation {act_fn!r} could not be probed as a softcapped SwiGLU; running it eagerly.")
        return None
    return combine
