"""Triton kernels for the elementwise passes of the unscaled RMS norm in Inkling 2's block attention residual, each
element computed with the eager path's operations, order and roundings (fp32 contraction off): the stack of the states
with their squares, the scaling by the reciprocal root, and the norm's backward with the gradients cast to the inputs'
dtypes. Every reduction and both matmuls stay the torch calls of the eager path, so results are bit-identical to it."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# One program's columns, a power of two as ``tl.arange`` takes.
BLOCK = 1024
NUM_WARPS = 4
_FLOATS = (torch.float32, torch.bfloat16)
# Below this many elements in the stacked ``[..., nb + 1, hidden]`` fp32 tensor (``tokens * (nb + 1) < 8192`` at width
# 4608) the eager function runs, with or without gradients: three launches and the autograd Function cost 15-60 us of
# host time per call, which a small input does not win back. Measured at width 4608, wall time of one call, fused /
# eager, as ``tokens * (nb + 1)``: the review's tables have forward with backward above 1.0 up to 3072 and at most 0.88
# (B300) / 0.87 (H100) from 4096 to 8192, and no-grad forwards at most 0.96 there; a second B300 run had one-query
# forwards at 1.12-1.21 for 4096-5120 and 1.00 at 6144 (0.74 at 9216), and a third, on a busy host, forward with
# backward at 4100 (3 queries, 3 blocks, 1,025 tokens) at 1.084. The bound is the one no measurement exceeds 1.0 above.
# Both paths are bit-identical, so the switch changes no result.
MIN_STACKED_ELEMENTS = 8192 * 4608


@triton.jit(do_not_specialize=["nb"])
def _states_kernel(blocks_ptr, partial_ptr, x_ptr, square_ptr, nb, hidden, BLOCK: tl.constexpr):
    state_row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_col = cols < hidden
    n_states = nb + 1
    row = state_row // n_states
    s = state_row - row * n_states
    is_block = s < nb
    block = tl.load(blocks_ptr + (row * nb + s) * hidden + cols, mask=in_col & is_block, other=0.0)
    partial = tl.load(partial_ptr + row * hidden + cols, mask=in_col & (s == nb), other=0.0)
    x = tl.where(is_block, block.to(tl.float32), partial.to(tl.float32))
    tl.store(x_ptr + state_row * hidden + cols, x, mask=in_col)
    tl.store(square_ptr + state_row * hidden + cols, x * x, mask=in_col)


@triton.jit
def _scale_kernel(x_ptr, rstd_ptr, out_ptr, hidden, BLOCK: tl.constexpr):
    state_row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_col = cols < hidden
    x = tl.load(x_ptr + state_row * hidden + cols, mask=in_col, other=0.0)
    tl.store(out_ptr + state_row * hidden + cols, x * tl.load(rstd_ptr + state_row), mask=in_col)


@triton.jit(do_not_specialize=["nb", "need_blocks", "need_partial"])
def _backward_kernel(
    grad_ptr,
    x_ptr,
    rstd_ptr,
    mean_grad_ptr,
    grad_blocks_ptr,
    grad_partial_ptr,
    nb,
    need_blocks,
    need_partial,
    hidden,
    BLOCK: tl.constexpr,
):
    # dx = g * r + (dvar / H) * (2 * x): the eager graph's two paths to x, added; then each state's slice cast to its
    # input's dtype.
    state_row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_col = cols < hidden
    n_states = nb + 1
    row = state_row // n_states
    s = state_row - row * n_states
    g = tl.load(grad_ptr + state_row * hidden + cols, mask=in_col, other=0.0)
    x = tl.load(x_ptr + state_row * hidden + cols, mask=in_col, other=0.0)
    via_scale = g * tl.load(rstd_ptr + state_row)
    via_square = tl.load(mean_grad_ptr + state_row) * (2.0 * x)
    dx = via_scale + via_square
    if need_blocks:
        tl.store(
            grad_blocks_ptr + (row * nb + s) * hidden + cols,
            dx.to(grad_blocks_ptr.dtype.element_ty),
            mask=in_col & (s < nb),
        )
    if need_partial:
        tl.store(
            grad_partial_ptr + row * hidden + cols, dx.to(grad_partial_ptr.dtype.element_ty), mask=in_col & (s == nb)
        )


def supports(block_states: torch.Tensor, partial: torch.Tensor) -> bool:
    """Whether the kernels take these inputs and win on them: CUDA bf16 / fp32 states, ``[..., nb, hidden]`` and
    ``[..., hidden]``, a stacked tensor of at least ``MIN_STACKED_ELEMENTS``, outside ``torch.compile``, where the
    eager function runs."""
    return (
        not torch.compiler.is_compiling()
        and block_states.is_cuda
        and partial.is_cuda
        and block_states.dtype in _FLOATS
        and partial.dtype in _FLOATS
        and block_states.dim() >= 2
        and block_states.shape[-1] == partial.shape[-1]
        and block_states.shape[:-2] == partial.shape[:-1]
        and partial.numel() > 0
        and partial.numel() * (block_states.shape[-2] + 1) >= MIN_STACKED_ELEMENTS
    )


def _launch_shape(partial: torch.Tensor, nb: int) -> tuple[int, int, int]:
    hidden = partial.shape[-1]
    return hidden, (partial.numel() // hidden) * (nb + 1), triton.cdiv(hidden, BLOCK)


def _gradient_buffer(shape: torch.Size, dtype: torch.dtype, device: torch.device, needed: bool) -> torch.Tensor:
    return torch.empty(shape if needed else (1,), dtype=dtype, device=device)


class _NormalizedStates(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states: torch.Tensor, partial: torch.Tensor, eps: float) -> torch.Tensor:
        nb = block_states.shape[-2]
        block_states, partial = block_states.contiguous(), partial.contiguous()
        ctx.block_shape, ctx.block_dtype = block_states.shape, block_states.dtype
        ctx.partial_shape, ctx.partial_dtype, ctx.device = partial.shape, partial.dtype, partial.device
        hidden, rows, tiles = _launch_shape(partial, nb)
        x = torch.empty(*partial.shape[:-1], nb + 1, hidden, device=partial.device, dtype=torch.float32)
        square = torch.empty_like(x)
        _states_kernel[(rows, tiles)](
            block_states, partial, x, square, nb, hidden, BLOCK=BLOCK, num_warps=NUM_WARPS, enable_fp_fusion=False
        )
        rstd = torch.rsqrt(square.mean(-1, keepdim=True) + eps)
        del square
        out = torch.empty_like(x)
        _scale_kernel[(rows, tiles)](x, rstd, out, hidden, BLOCK=BLOCK, num_warps=NUM_WARPS, enable_fp_fusion=False)
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(x, rstd)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):
        x, rstd = ctx.saved_tensors
        need_blocks, need_partial = ctx.needs_input_grad[:2]
        nb = ctx.block_shape[-2]
        hidden = ctx.partial_shape[-1]
        rows, tiles = x.numel() // hidden, triton.cdiv(hidden, BLOCK)
        # The reduction is the eager graph's (the product, then its sum over the last dim), as are the small tensors:
        # the rsqrt's backward (derivatives.yaml's ``-0.5 * grad * result.pow(3)``) and the mean's division by the width.
        rstd_grad = (grad * x).sum(dim=[-1], keepdim=True)
        mean_grad = (-0.5 * rstd_grad * rstd.pow(3)).div(hidden)
        # An input that asks for no gradient gets a one-element buffer of its dtype: the kernel's pointer types, and so
        # its binary, stay those the warm-up compiled.
        grad_blocks = _gradient_buffer(ctx.block_shape, ctx.block_dtype, ctx.device, need_blocks)
        grad_partial = _gradient_buffer(ctx.partial_shape, ctx.partial_dtype, ctx.device, need_partial)
        _backward_kernel[(rows, tiles)](
            grad.contiguous(), x, rstd, mean_grad, grad_blocks, grad_partial, nb, int(need_blocks), int(need_partial),
            hidden, BLOCK=BLOCK, num_warps=NUM_WARPS, enable_fp_fusion=False,
        )  # fmt: skip
        return (grad_blocks if need_blocks else None, grad_partial if need_partial else None, None)


def normalized_states(block_states: torch.Tensor, partial: torch.Tensor, eps: float) -> torch.Tensor:
    """``rms_norm(cat([block_states, partial.unsqueeze(-2)], -2).float())`` without a weight, ``[..., nb + 1, hidden]``
    fp32, bit-identical to the eager form and its gradients (which come back in the inputs' dtypes)."""
    return _NormalizedStates.apply(block_states, partial, eps)


def warm_block_residual_kernels(
    device: torch.device, blocks_dtype: torch.dtype, partial_dtype: torch.dtype, hidden: int
) -> None:
    """Compile the kernels at one dtype pair: one binary each, whatever the block count and row count. ``supports``
    takes the four pairs of ``bf16`` / ``fp32`` states, so a caller warms each of them. The warm-up launches the
    kernels directly, whatever the size rule."""
    blocks = torch.zeros(1, 2, 1, hidden, device=device, dtype=blocks_dtype, requires_grad=True)
    partial = torch.zeros(1, 2, hidden, device=device, dtype=partial_dtype, requires_grad=True)
    with torch.no_grad():
        normalized_states(blocks, partial, 1e-6)
    normalized_states(blocks, partial, 1e-6).sum().backward()
