"""Triton kernels for Inkling 2's block attention residual: the unscaled RMS norm elementwise passes and the single-query
backward stack reduction, each element computed with the eager path's operations, order and roundings (fp32 contraction
off). Every forward matmul and reduction stays the torch calls of the eager path, so results and gradients are
bit-identical to it."""

from __future__ import annotations

import functools
from typing import Any

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.runtime.jit import JITFunction

# One program's columns, a power of two as ``tl.arange`` takes.
BLOCK = 1024
NUM_WARPS = 4
_FLOATS = (torch.float32, torch.bfloat16)
_I32_MAX = 2147483647
_ck_cache: dict[tuple[Any, ...], Any] = {}


def _int_spec(v: int) -> tuple[bool, bool]:
    return (v > _I32_MAX or v < -2147483648, (v & 15) == 0)


def _spec_int(v: int) -> tuple[bool, bool, bool]:
    return (v > _I32_MAX or v < -2147483648, v == 1, (v & 15) == 0)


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


# Below these stacked element counts (at width 4608), the eager function runs: with gradients enabled, fused norm +
# backward reliably beats eager across every query/block shape from ``8192 * 4608`` up; without gradients (or when
# neither input requires grad), the direct in-place ``no_grad`` path skips ``Function.apply`` and ``empty_like`` and
# beats eager from ``4096 * 4608`` up. Both paths are bit-identical.
MIN_STACKED_ELEMENTS = 8192 * 4608
MIN_NO_GRAD_STACKED_ELEMENTS = 4096 * 4608
# Below this many token-state rows (``rows * (nb + 1) < 4096``, e.g. 1,024 tokens with 1-2 finished blocks) the
# fused single-query backward launch does not beat two small PyTorch calls in wall time, so ``supports_single_query_attend``
# keeps eager; from 4,096 rows up (1,024 tokens x 3+ blocks, and all >=2,048 tokens) it wins across all widths.
MIN_SINGLE_QUERY_STATES = 4096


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
    rstd_grad_ptr,
    grad_blocks_ptr,
    grad_partial_ptr,
    nb,
    need_blocks,
    need_partial,
    hidden,
    inv_hidden,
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
    r = tl.load(rstd_ptr + state_row)
    rg = tl.load(rstd_grad_ptr + state_row)
    mean_grad = (-0.5 * rg * ((r * r) * r)) * inv_hidden
    dx = g * r + mean_grad * (2.0 * x)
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
    ``[..., hidden]``, above ``MIN_STACKED_ELEMENTS`` (with gradients) or ``MIN_NO_GRAD_STACKED_ELEMENTS`` (without),
    outside ``torch.compile``, where the eager function runs."""
    min_elements = (
        MIN_STACKED_ELEMENTS
        if torch.is_grad_enabled() and (block_states.requires_grad or partial.requires_grad)
        else MIN_NO_GRAD_STACKED_ELEMENTS
    )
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
        and partial.numel() * (block_states.shape[-2] + 1) >= min_elements
    )


def _launch_shape(partial: torch.Tensor, nb: int) -> tuple[int, int, int]:
    hidden = partial.shape[-1]
    return hidden, (partial.numel() // hidden) * (nb + 1), triton.cdiv(hidden, BLOCK)


def _gradient_buffer(shape: torch.Size, dtype: torch.dtype, device: torch.device, needed: bool) -> torch.Tensor:
    return torch.empty(shape if needed else (1,), dtype=dtype, device=device)


@functools.lru_cache(maxsize=64)
def _inv_hidden(hidden: int) -> float:
    return float(torch.tensor(1.0, dtype=torch.float32) / hidden)


def _states_and_rstd(
    block_states: torch.Tensor, partial: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, int, int, int]:
    nb = block_states.shape[-2]
    block_states, partial = block_states.contiguous(), partial.contiguous()
    hidden, rows, tiles = _launch_shape(partial, nb)
    x = torch.empty(*partial.shape[:-1], nb + 1, hidden, device=partial.device, dtype=torch.float32)
    square = torch.empty_like(x)
    _launch_cached(
        _states_kernel,
        "br_states",
        (_int_spec(nb), _spec_int(hidden)),
        (rows, tiles, 1),
        (block_states, partial, x, square),
        (block_states, partial, x, square, nb, hidden, BLOCK),
        num_warps=NUM_WARPS,
        enable_fp_fusion=False,
    )
    rstd = torch.rsqrt(square.mean(-1, keepdim=True) + eps)
    del square
    return x, rstd, hidden, rows, tiles


def _normalized_states_no_grad(block_states: torch.Tensor, partial: torch.Tensor, eps: float) -> torch.Tensor:
    x, rstd, hidden, rows, tiles = _states_and_rstd(block_states, partial, eps)
    _launch_cached(
        _scale_kernel,
        "br_scale",
        (_spec_int(hidden),),
        (rows, tiles, 1),
        (x, rstd, x),
        (x, rstd, x, hidden, BLOCK),
        num_warps=NUM_WARPS,
        enable_fp_fusion=False,
    )
    return x


class _NormalizedStates(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states: torch.Tensor, partial: torch.Tensor, eps: float) -> torch.Tensor:
        x, rstd, hidden, rows, tiles = _states_and_rstd(block_states, partial, eps)
        ctx.block_shape, ctx.block_dtype = block_states.shape, block_states.dtype
        ctx.partial_shape, ctx.partial_dtype, ctx.device = partial.shape, partial.dtype, partial.device
        out = torch.empty_like(x)
        _launch_cached(
            _scale_kernel,
            "br_scale",
            (_spec_int(hidden),),
            (rows, tiles, 1),
            (x, rstd, out),
            (x, rstd, out, hidden, BLOCK),
            num_warps=NUM_WARPS,
            enable_fp_fusion=False,
        )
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
        # The reduction is the eager graph's (the product, then its sum over the last dim); rstd_grad -> mean_grad
        # runs inside _backward_kernel to avoid four tiny elementwise launches.
        rstd_grad = (grad * x).sum(dim=[-1], keepdim=True)
        # An input that asks for no gradient gets a one-element buffer of its dtype: the kernel's pointer types, and so
        # its binary, stay those the warm-up compiled.
        grad_blocks = _gradient_buffer(ctx.block_shape, ctx.block_dtype, ctx.device, need_blocks)
        grad_partial = _gradient_buffer(ctx.partial_shape, ctx.partial_dtype, ctx.device, need_partial)
        grad_c = grad.contiguous()
        nb_i, np_i = int(need_blocks), int(need_partial)
        _launch_cached(
            _backward_kernel,
            "br_bwd",
            (_int_spec(nb), _int_spec(nb_i), _int_spec(np_i), _spec_int(hidden)),
            (rows, tiles, 1),
            (grad_c, x, rstd, rstd_grad, grad_blocks, grad_partial),
            (
                grad_c,
                x,
                rstd,
                rstd_grad,
                grad_blocks,
                grad_partial,
                nb,
                nb_i,
                np_i,
                hidden,
                _inv_hidden(hidden),
                BLOCK,
            ),
            num_warps=NUM_WARPS,
            enable_fp_fusion=False,
        )
        return (grad_blocks if need_blocks else None, grad_partial if need_partial else None, None)


def normalized_states(block_states: torch.Tensor, partial: torch.Tensor, eps: float) -> torch.Tensor:
    """``rms_norm(cat([block_states, partial.unsqueeze(-2)], -2).float())`` without a weight, ``[..., nb + 1, hidden]``
    fp32, bit-identical to the eager form and its gradients (which come back in the inputs' dtypes)."""
    if torch.is_grad_enabled() and (block_states.requires_grad or partial.requires_grad):
        return _NormalizedStates.apply(block_states, partial, eps)
    return _normalized_states_no_grad(block_states, partial, eps)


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
    stacked = torch.zeros(1, 2, 2, hidden, device=device, dtype=torch.float32, requires_grad=True)
    queries = torch.zeros(1, hidden, device=device, dtype=torch.float32, requires_grad=True)
    with torch.no_grad():
        _AttendSingleQuery.apply(stacked, queries)
    _AttendSingleQuery.apply(stacked, queries).sum().backward()


@triton.jit(do_not_specialize=["rows", "states"])
def _attend_k1_bwd_kernel(
    weights_ptr,
    grad_out_ptr,
    grad_logits_ptr,
    queries_ptr,
    grad_stacked_ptr,
    rows,
    states,
    hidden,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tiles = tl.cdiv(hidden, BLOCK)
    row = pid // tiles
    col_tile = pid - row * tiles
    cols = col_tile * BLOCK + tl.arange(0, BLOCK)
    in_col = cols < hidden

    g = tl.load(grad_out_ptr + row * hidden + cols, mask=in_col, other=0.0)
    q = tl.load(queries_ptr + cols, mask=in_col, other=0.0)
    base_state = row * states

    for s in range(states):
        idx = base_state + s
        w = tl.load(weights_ptr + idx)
        dl = tl.load(grad_logits_ptr + idx)
        # Match cuBLAS K=1 batched GEMM's +0.0 accumulator initialization so -0.0 becomes +0.0.
        ds = tl.fma(w, g, 0.0) + tl.fma(dl, q, 0.0)
        tl.store(grad_stacked_ptr + idx * hidden + cols, ds, mask=in_col)


def supports_single_query_attend(stacked: torch.Tensor, queries: torch.Tensor) -> bool:
    """Whether single-query attention uses the fused backward path: CUDA fp32 inputs outside ``torch.compile`` and
    autocast, with at least two token rows, two block states, and ``MIN_SINGLE_QUERY_STATES`` token-state rows."""
    if (
        torch.compiler.is_compiling()
        or not stacked.is_cuda
        or not queries.is_cuda
        or stacked.dtype != torch.float32
        or queries.dtype != torch.float32
        or torch.is_autocast_enabled(stacked.device.type)
    ):
        return False
    if stacked.ndim < 3 or queries.ndim != 2 or queries.shape[0] != 1:
        return False
    states, hidden = stacked.shape[-2], stacked.shape[-1]
    if hidden == 0 or queries.shape[-1] != hidden or states < 2:
        return False
    rows = stacked.numel() // (states * hidden)
    return rows >= 2 and rows * states >= MIN_SINGLE_QUERY_STATES


class _AttendSingleQuery(torch.autograd.Function):
    @staticmethod
    def forward(ctx, stacked: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        stacked = stacked.contiguous()
        queries = queries.contiguous()
        hidden = stacked.shape[-1]
        scale = hidden**-0.5
        weights = (stacked @ queries.T * scale).softmax(dim=-2)
        out = (weights.transpose(-1, -2) @ stacked).squeeze(-2)
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(stacked, weights, queries)
            ctx.scale = scale
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        stacked, weights, queries = ctx.saved_tensors
        states, hidden = stacked.shape[-2], stacked.shape[-1]
        rows = stacked.numel() // (states * hidden)
        st_m = stacked.reshape(rows, states, hidden)
        w_m = weights.reshape(rows, states, 1)
        go_flat = grad_out.contiguous().reshape(rows, hidden)
        grad_w = torch.bmm(go_flat.unsqueeze(1), st_m.transpose(-1, -2)).transpose(-1, -2)
        grad_logits = torch._softmax_backward_data(grad_w, w_m, -2, w_m.dtype)
        grad_raw = grad_logits * ctx.scale

        grad_queries = None
        if ctx.needs_input_grad[1]:
            grad_queries = (stacked.reshape(rows * states, hidden).T @ grad_raw.reshape(rows * states, 1)).T

        grad_stacked = None
        if ctx.needs_input_grad[0]:
            grad_stacked = torch.empty(stacked.shape, device=stacked.device, dtype=stacked.dtype)
            w_c, gr_c, q_sq = w_m.contiguous(), grad_raw.contiguous(), queries.squeeze(0)
            _launch_cached(
                _attend_k1_bwd_kernel,
                "br_attend_k1_bwd",
                (_int_spec(rows), _int_spec(states), _spec_int(hidden)),
                (rows * triton.cdiv(hidden, BLOCK), 1, 1),
                (w_c, go_flat, gr_c, q_sq, grad_stacked),
                (w_c, go_flat, gr_c, q_sq, grad_stacked, rows, states, hidden, BLOCK),
                num_warps=NUM_WARPS,
                enable_fp_fusion=False,
            )
        return grad_stacked, grad_queries


def attend_single_query(stacked: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
    """Single-query block attention residual with fused backward, ``[..., hidden]`` fp32, bit-identical to
    ``(softmax(stacked @ queries.T * H**-0.5, -2).mT @ stacked).squeeze(-2)`` and its gradients."""
    if (
        supports_single_query_attend(stacked, queries)
        and torch.is_grad_enabled()
        and (stacked.requires_grad or queries.requires_grad)
    ):
        return _AttendSingleQuery.apply(stacked, queries)
    hidden = stacked.shape[-1]
    weights = (stacked @ queries.T * hidden**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked).squeeze(-2)
