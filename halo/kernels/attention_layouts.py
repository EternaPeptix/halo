"""Coalesced CUDA kernels for 4D attention axis transposes and attention-sink scaling, bit-identical to PyTorch's
``contiguous()`` transpose and ``sigmoid(lse - sink)`` float scaling."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda import libdevice
from triton.runtime.jit import JITFunction

# Below 24 MiB (e.g. [1, 48, 1024, 128] bf16 = 12 MiB) PyTorch's native copy beats a Triton launch in wall time.
_TRANSPOSE_MIN_BYTES = 24 * 1024 * 1024
# Below 12M elements (e.g. [1, 48, 1024, 128] = 6.29M) PyTorch's pointwise sigmoid/mul/transpose matches launch cost.
_SINK_MIN_ELEMENTS = 12 * 1024 * 1024
_SINK_DTYPES = (torch.bfloat16, torch.float32)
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


@triton.jit(do_not_specialize=["B", "A", "C", "D"], do_not_specialize_on_alignment=["B", "A", "C"])
def _t12_2d_kernel(
    src_ptr,
    dst_ptr,
    B,
    A,
    C,
    D,
    BLOCK_C: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid0 = tl.program_id(0).to(tl.int64)
    d_tile = tl.program_id(1).to(tl.int64)
    cols = d_tile * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = cols < D
    num_a = tl.cdiv(A, BLOCK_A)
    num_c = tl.cdiv(C, BLOCK_C)
    bc_tiles = pid0 // num_a
    a_tile = pid0 - bc_tiles * num_a
    b = bc_tiles // num_c
    c_tile = bc_tiles - b * num_c

    ca = tl.arange(0, BLOCK_C * BLOCK_A)
    c_idx = c_tile * BLOCK_C + (ca // BLOCK_A)
    a_idx = a_tile * BLOCK_A + (ca % BLOCK_A)
    mask_ca = (c_idx < C) & (a_idx < A)

    src_offs = ((b * C + c_idx[:, None]) * A + a_idx[:, None]) * D + cols[None, :]
    dst_offs = ((b * A + a_idx[:, None]) * C + c_idx[:, None]) * D + cols[None, :]
    val = tl.load(src_ptr + src_offs, mask=mask_ca[:, None] & mask_d[None, :])
    tl.store(dst_ptr + dst_offs, val, mask=mask_ca[:, None] & mask_d[None, :])


@triton.jit(do_not_specialize=["B", "A", "C", "D"])
def _t12_1d_kernel(src_ptr, dst_ptr, B, A, C, D, BLOCK_D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    d_tile = tl.program_id(1).to(tl.int64)
    cols = d_tile * BLOCK_D + tl.arange(0, BLOCK_D)
    ac = A * C
    b = row // ac
    rem = row - b * ac
    a = rem // C
    c = rem - a * C
    val = tl.load(src_ptr + (b * ac + c * A + a) * D + cols, mask=cols < D)
    tl.store(dst_ptr + row * D + cols, val, mask=cols < D)


def _transpose_middle_axes_raw(x_view: torch.Tensor) -> torch.Tensor:
    b_dim, a_dim, c_dim, d_dim = x_view.shape
    src = x_view.transpose(1, 2)
    dst = torch.empty((b_dim, a_dim, c_dim, d_dim), device=x_view.device, dtype=x_view.dtype)
    row_bytes = d_dim * x_view.element_size()
    if row_bytes % 8 == 0 and src.data_ptr() % 8 == 0 and dst.data_ptr() % 8 == 0:
        d_pack, src_p, dst_p = row_bytes // 8, src.view(torch.int64), dst.view(torch.int64)
    elif row_bytes % 4 == 0 and src.data_ptr() % 4 == 0 and dst.data_ptr() % 4 == 0:
        d_pack, src_p, dst_p = row_bytes // 4, src.view(torch.int32), dst.view(torch.int32)
    else:
        d_pack, src_p, dst_p = d_dim, src, dst
    if d_pack <= 64:
        bc, ba = 16, 16
        bd = max(1, triton.next_power_of_2(d_pack))
        grid = (b_dim * triton.cdiv(c_dim, bc) * triton.cdiv(a_dim, ba), 1, 1)
        _launch_cached(
            _t12_2d_kernel,
            "t12_2d",
            (_int_spec(b_dim), _int_spec(a_dim), _int_spec(c_dim), _int_spec(d_pack), bc, ba, bd),
            grid,
            (src_p, dst_p),
            (src_p, dst_p, b_dim, a_dim, c_dim, d_pack, bc, ba, bd),
            num_warps=8,
        )
    elif d_pack % 64 == 0:
        bc, ba, bd = 8, 8, 64
        grid = (b_dim * triton.cdiv(c_dim, bc) * triton.cdiv(a_dim, ba), d_pack // bd, 1)
        _launch_cached(
            _t12_2d_kernel,
            "t12_2d",
            (_int_spec(b_dim), _int_spec(a_dim), _int_spec(c_dim), _int_spec(d_pack), bc, ba, bd),
            grid,
            (src_p, dst_p),
            (src_p, dst_p, b_dim, a_dim, c_dim, d_pack, bc, ba, bd),
            num_warps=8,
        )
    else:
        bd = min(1024, triton.next_power_of_2(d_pack))
        grid = (b_dim * a_dim * c_dim, triton.cdiv(d_pack, bd), 1)
        _launch_cached(
            _t12_1d_kernel,
            "t12_1d",
            (_int_spec(b_dim), _int_spec(a_dim), _int_spec(c_dim), _int_spec(d_pack), bd),
            grid,
            (src_p, dst_p),
            (src_p, dst_p, b_dim, a_dim, c_dim, d_pack, bd),
            num_warps=4,
        )
    return dst


class _TransposeMiddleAxes(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return _transpose_middle_axes_raw(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        if grad_out.is_contiguous():
            return _transpose_middle_axes_raw(grad_out.transpose(1, 2)).transpose(1, 2)
        if grad_out.transpose(1, 2).is_contiguous():
            return grad_out
        return grad_out.contiguous()


def to_contiguous_middle_axes(x: torch.Tensor) -> torch.Tensor:
    """Contiguous copy of ``x``, accelerating 4D middle-axis transposed views ``[B, A, C, D]`` on CUDA at or above
    ``_TRANSPOSE_MIN_BYTES`` with bit-exact packed raw moves."""
    if (
        not torch.compiler.is_compiling()
        and x.is_cuda
        and x.ndim == 4
        and not x.is_contiguous()
        and x.transpose(1, 2).is_contiguous()
        and x.numel() * x.element_size() >= _TRANSPOSE_MIN_BYTES
    ):
        if torch.is_grad_enabled() and x.requires_grad:
            return _TransposeMiddleAxes.apply(x)
        return _transpose_middle_axes_raw(x)
    return x.contiguous()


class _TransposeMiddleAxesBackwardOnly(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return x.view_as(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        if (
            grad_out.is_cuda
            and grad_out.ndim == 4
            and grad_out.is_contiguous()
            and grad_out.numel() * grad_out.element_size() >= _TRANSPOSE_MIN_BYTES
        ):
            return _transpose_middle_axes_raw(grad_out.transpose(1, 2)).transpose(1, 2)
        return grad_out


def coalesce_backward_middle_axes(x: torch.Tensor) -> torch.Tensor:
    """Forward identity preserving exact 4D strides for multi-row (``B > 1``) views; in backward, packs a contiguous
    4D ``grad_out`` into transposed memory order via :func:`_transpose_middle_axes_raw` so an upstream
    ``transpose(1, 2)`` sees a contiguous gradient without PyTorch's strided copy."""
    if (
        not torch.compiler.is_compiling()
        and torch.is_grad_enabled()
        and x.requires_grad
        and x.is_cuda
        and x.ndim == 4
        and x.shape[0] > 1
        and not x.is_contiguous()
        and x.transpose(1, 2).is_contiguous()
        and x.numel() * x.element_size() >= _TRANSPOSE_MIN_BYTES
    ):
        return _TransposeMiddleAxesBackwardOnly.apply(x)
    return x


@triton.jit(do_not_specialize=["B", "H", "T", "D", "stride_sb", "stride_sh", "stride_st"])
def _sink_fwd_kernel(
    out_ptr,
    lse_ptr,
    sinks_ptr,
    dst_ptr,
    share_ptr,
    stride_sb,
    stride_sh,
    stride_st,
    B,
    H,
    T,
    D,
    need_share: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid0 = tl.program_id(0).to(tl.int64)
    d_tile = tl.program_id(1).to(tl.int64)
    cols = d_tile * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = cols < D
    num_t = tl.cdiv(T, BLOCK_T)
    num_h = tl.cdiv(H, BLOCK_H)
    bt_tiles = pid0 // num_h
    h_tile = pid0 - bt_tiles * num_h
    b = bt_tiles // num_t
    t_tile = bt_tiles - b * num_t

    ht = tl.arange(0, BLOCK_H * BLOCK_T)
    h_idx = h_tile * BLOCK_H + (ht // BLOCK_T)
    t_idx = t_tile * BLOCK_T + (ht % BLOCK_T)
    mask_ht = (h_idx < H) & (t_idx < T)
    row_bht = (b * H + h_idx) * T + t_idx

    lse = tl.load(lse_ptr + row_bht, mask=mask_ht, other=0.0)
    sink = tl.load(sinks_ptr + b * stride_sb + h_idx * stride_sh + t_idx * stride_st, mask=mask_ht, other=0.0).to(
        tl.float32
    )
    share = tl.div_rn(1.0, 1.0 + libdevice.exp(-(lse - sink)))
    if need_share and d_tile == 0:
        tl.store(share_ptr + row_bht, share, mask=mask_ht)

    x = tl.load(out_ptr + row_bht[:, None] * D + cols[None, :], mask=mask_ht[:, None] & mask_d[None, :]).to(tl.float32)
    y = (x * share[:, None]).to(dst_ptr.dtype.element_ty)
    dst_row = (b * T + t_idx) * H + h_idx
    tl.store(dst_ptr + dst_row[:, None] * D + cols[None, :], y, mask=mask_ht[:, None] & mask_d[None, :])


@triton.jit(do_not_specialize=["B", "H", "T", "D"])
def _sink_bwd_kernel(
    grad_out_ptr,
    out_ptr,
    share_ptr,
    d_out_ptr,
    prod_ptr,
    B,
    H,
    T,
    D,
    BLOCK_H: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid0 = tl.program_id(0).to(tl.int64)
    d_tile = tl.program_id(1).to(tl.int64)
    cols = d_tile * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = cols < D
    num_t = tl.cdiv(T, BLOCK_T)
    num_h = tl.cdiv(H, BLOCK_H)
    bt_tiles = pid0 // num_h
    h_tile = pid0 - bt_tiles * num_h
    b = bt_tiles // num_t
    t_tile = bt_tiles - b * num_t

    ht = tl.arange(0, BLOCK_H * BLOCK_T)
    h_idx = h_tile * BLOCK_H + (ht // BLOCK_T)
    t_idx = t_tile * BLOCK_T + (ht % BLOCK_T)
    mask_ht = (h_idx < H) & (t_idx < T)
    row_bht = (b * H + h_idx) * T + t_idx
    src_row = (b * T + t_idx) * H + h_idx

    share = tl.load(share_ptr + row_bht, mask=mask_ht, other=0.0)
    go = tl.load(grad_out_ptr + src_row[:, None] * D + cols[None, :], mask=mask_ht[:, None] & mask_d[None, :]).to(
        tl.float32
    )
    x = tl.load(out_ptr + row_bht[:, None] * D + cols[None, :], mask=mask_ht[:, None] & mask_d[None, :]).to(tl.float32)
    tl.store(
        d_out_ptr + row_bht[:, None] * D + cols[None, :],
        (go * share[:, None]).to(d_out_ptr.dtype.element_ty),
        mask=mask_ht[:, None] & mask_d[None, :],
    )
    tl.store(prod_ptr + row_bht[:, None] * D + cols[None, :], go * x, mask=mask_ht[:, None] & mask_d[None, :])


def _launch_sink_fwd(
    out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor, need_share: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    out_c, lse_c = out.contiguous(), lse.contiguous()
    sinks_sq = sinks.squeeze(-1).contiguous()
    b_dim, h_dim, t_dim, d_dim = out_c.shape
    dst = torch.empty((b_dim, t_dim, h_dim, d_dim), device=out_c.device, dtype=out_c.dtype)
    share = torch.empty((b_dim, h_dim, t_dim) if need_share else (1,), device=out_c.device, dtype=torch.float32)
    sb = 0 if sinks_sq.shape[0] == 1 else sinks_sq.stride(0)
    sh = 0 if sinks_sq.shape[1] == 1 else sinks_sq.stride(1)
    st = 0 if sinks_sq.shape[2] == 1 else sinks_sq.stride(2)
    bh, bt, bd = 8, 8, min(128, triton.next_power_of_2(d_dim))
    grid = (b_dim * triton.cdiv(h_dim, bh) * triton.cdiv(t_dim, bt), triton.cdiv(d_dim, bd), 1)
    _launch_cached(
        _sink_fwd_kernel,
        "sink_fwd",
        (
            _int_spec(sb),
            _int_spec(sh),
            _int_spec(st),
            _int_spec(b_dim),
            _int_spec(h_dim),
            _int_spec(t_dim),
            _int_spec(d_dim),
            need_share,
            bh,
            bt,
            bd,
        ),
        grid,
        (out_c, lse_c, sinks_sq, dst, share),
        (out_c, lse_c, sinks_sq, dst, share, sb, sh, st, b_dim, h_dim, t_dim, d_dim, need_share, bh, bt, bd),
        enable_fp_fusion=False,
        num_warps=8,
    )
    return dst, share


class _SinkApply(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
        need_bwd = ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2]
        dst, share = _launch_sink_fwd(out, lse, sinks, need_share=need_bwd)
        if need_bwd:
            ctx.save_for_backward(out.contiguous(), share)
            ctx.sinks_shape = sinks.shape
            ctx.sinks_dtype = sinks.dtype
        return dst

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        out, share = ctx.saved_tensors
        b_dim, h_dim, t_dim, d_dim = out.shape
        go_c = grad_out.contiguous()
        d_out = torch.empty_like(out)
        prod = torch.empty((b_dim, h_dim, t_dim, d_dim), device=out.device, dtype=torch.float32)
        bh, bt, bd = 8, 8, min(128, triton.next_power_of_2(d_dim))
        grid = (b_dim * triton.cdiv(h_dim, bh) * triton.cdiv(t_dim, bt), triton.cdiv(d_dim, bd), 1)
        _launch_cached(
            _sink_bwd_kernel,
            "sink_bwd",
            (_int_spec(b_dim), _int_spec(h_dim), _int_spec(t_dim), _int_spec(d_dim), bh, bt, bd),
            grid,
            (go_c, out, share, d_out, prod),
            (go_c, out, share, d_out, prod, b_dim, h_dim, t_dim, d_dim, bh, bt, bd),
            enable_fp_fusion=False,
            num_warps=8,
        )
        d_share = prod.sum(-1)
        del prod
        d_diff = torch.ops.aten.sigmoid_backward(d_share, share)
        d_sinks = None
        if ctx.needs_input_grad[2]:
            d_sinks_fp32 = -d_diff
            reduce_dims = tuple(i for i in range(3) if ctx.sinks_shape[i] == 1 and d_sinks_fp32.shape[i] > 1)
            if reduce_dims:
                d_sinks_fp32 = d_sinks_fp32.sum(dim=reduce_dims, keepdim=True)
            d_sinks = d_sinks_fp32.to(ctx.sinks_dtype).reshape(ctx.sinks_shape)
        return d_out if ctx.needs_input_grad[0] else None, d_diff if ctx.needs_input_grad[1] else None, d_sinks


def supports_sink_apply(out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> bool:
    """Whether ``apply_attention_sink`` uses fused CUDA kernels: outside ``torch.compile``, CUDA tensors matching
    ``[B, H, T, D]``, ``[B, H, T]`` fp32 ``lse``, broadcastable ``sinks`` ``[..., 1]``, and ``>= _SINK_MIN_ELEMENTS``."""
    if (
        torch.compiler.is_compiling()
        or not out.is_cuda
        or not lse.is_cuda
        or not sinks.is_cuda
        or out.dtype not in _SINK_DTYPES
        or lse.dtype != torch.float32
        or sinks.dtype not in _SINK_DTYPES
    ):
        return False
    if out.ndim != 4 or lse.ndim != 3 or sinks.ndim != 4 or out.shape[:3] != lse.shape or sinks.shape[-1] != 1:
        return False
    if any(s not in (1, o) for s, o in zip(sinks.shape[:3], out.shape[:3], strict=True)):
        return False
    return out.shape[-1] > 0 and out.numel() >= _SINK_MIN_ELEMENTS


def apply_attention_sink(out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
    """Compute ``((out.float() * sigmoid(lse - sinks.squeeze(-1).float()).unsqueeze(-1)).to(out.dtype)).transpose(1, 2).contiguous()``
    bit-identically, fusing cast, scaling, and output transpose when ``supports_sink_apply`` holds."""
    if supports_sink_apply(out, lse, sinks):
        if torch.is_grad_enabled() and (out.requires_grad or lse.requires_grad or sinks.requires_grad):
            return _SinkApply.apply(out, lse, sinks)
        return _launch_sink_fwd(out, lse, sinks, need_share=False)[0]
    sink_share = torch.sigmoid(lse - sinks.squeeze(-1).float())
    return to_contiguous_middle_axes((out.float() * sink_share.unsqueeze(-1)).to(out.dtype).transpose(1, 2))


def warm_attention_layout_kernels(
    device: torch.device, dtype: torch.dtype, head_dim: int = 128, rel_extent: int | None = None
) -> None:
    """Compile the 4D transpose and sink-apply kernels for one ``(device, dtype, head_dim[, rel_extent])`` signature."""
    if device.type != "cuda" or dtype not in _SINK_DTYPES:
        return
    base = torch.zeros(1, 2, 2, head_dim, device=device, dtype=dtype, requires_grad=True)
    _TransposeMiddleAxes.apply(base.transpose(1, 2)).sum().backward()
    if rel_extent is not None and rel_extent > 0 and rel_extent != head_dim:
        rel_base = torch.zeros(1, 2, 2, rel_extent, device=device, dtype=dtype, requires_grad=True)
        _TransposeMiddleAxes.apply(rel_base.transpose(1, 2)).sum().backward()
    out = torch.zeros(1, 2, 2, head_dim, device=device, dtype=dtype, requires_grad=True)
    lse = torch.zeros(1, 2, 2, device=device, dtype=torch.float32, requires_grad=True)
    sinks = torch.zeros(1, 2, 2, 1, device=device, dtype=dtype, requires_grad=True)
    _SinkApply.apply(out, lse, sinks).sum().backward()
