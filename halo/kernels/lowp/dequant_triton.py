"""Fused Triton dequantization of a block-scaled expert bank (NVFP4 or MXFP8) to bf16: one kernel reads the packed
weights and their block scales once and writes the bf16 weights, bit-identical to the eager
:func:`~halo.kernels.lowp.quantization.dequantize`."""

import functools

import torch
import triton
import triton.language as tl

from halo.kernels.lowp.fake_quant_triton import mul_rn, pow2
from halo.kernels.lowp.quantization import E8M0_BIAS, E8M0_NAN

# Columns per chunk: a multiple of both formats' block sizes (16, 32), and the granule of a supported ``K``.
FUSED_DEQUANT_BLOCK = 256
# Rows per program; a program decodes up to this many chunks of its rows in a row (the largest count dividing ``K``).
FUSED_DEQUANT_ROWS = 4
FUSED_DEQUANT_MAX_CHUNKS = 9
FUSED_DEQUANT_WARPS = 2
# A kernel reads a module-level value only as a constexpr.
_E8M0_BIAS = tl.constexpr(E8M0_BIAS)
_E8M0_NAN = tl.constexpr(E8M0_NAN)


@triton.jit
def _e2m1(code):
    """fp32 value of each e2m1 code (bit 3 the sign): 0, 0.5, 1, 1.5, 2, 3, 4, 6, built from its bits; code 8 is -0."""
    magnitude = code & 7
    bits = tl.where(magnitude >= 2, (magnitude + 252) << 22, (magnitude & 1) * 0x3F000000)
    return (bits | ((code & 8) << 28)).to(tl.float32, bitcast=True)


# One binary per ``K``: a one-expert slice hands in a 1-row count or a global scale off 16-byte alignment, and
# neither compiles another.
@triton.jit(do_not_specialize=["rows_per_scale", "total_rows"], do_not_specialize_on_alignment=["global_ptr"])
def _nvfp4_bank_kernel(
    data_ptr,
    scales_ptr,
    global_ptr,
    out_ptr,
    rows_per_scale,
    total_rows,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    CHUNKS: tl.constexpr,
):
    """``ROWS`` rows of ``[E * N, K]``, columns ``[col0, col0 + CHUNKS * BLOCK_K)`` in ``CHUNKS`` steps: low nibble
    first, a fp8 scale per 16 elements times the fp32 global scale of the row's group (``rows_per_scale`` rows each,
    contiguous ``[E, G]``), as eager multiplies them. Rows past ``total_rows`` are masked."""
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    in_bank = rows < total_rows
    rows_in_bank = in_bank[:, None]
    global_scale = tl.load(global_ptr + rows // rows_per_scale, mask=in_bank, other=0.0)
    for chunk in tl.static_range(CHUNKS):
        col0 = tl.program_id(1) * (CHUNKS * BLOCK_K) + chunk * BLOCK_K
        packed = tl.load(
            data_ptr + rows[:, None] * (K // 2) + col0 // 2 + tl.arange(0, BLOCK_K // 2)[None, :],
            mask=rows_in_bank,
            other=0,
        ).to(tl.int32)
        elements = tl.reshape(tl.join(_e2m1(packed & 0x0F), _e2m1(packed >> 4)), [ROWS, BLOCK_K // 16, 16])
        scales = tl.load(
            scales_ptr + rows[:, None] * (K // 16) + col0 // 16 + tl.arange(0, BLOCK_K // 16)[None, :],
            mask=rows_in_bank,
        ).to(tl.float32)
        scales = mul_rn(scales, global_scale[:, None])
        out = tl.reshape(mul_rn(elements, scales[:, :, None]), [ROWS, BLOCK_K])
        tl.store(
            out_ptr + rows[:, None] * K + col0 + tl.arange(0, BLOCK_K)[None, :], out.to(tl.bfloat16), mask=rows_in_bank
        )


# A one-expert slice's scales start at a multiple of 8 bytes, off 16-byte alignment at an odd row count.
@triton.jit(do_not_specialize=["total_rows"], do_not_specialize_on_alignment=["scales_ptr"])
def _mxfp8_bank_kernel(
    data_ptr,
    scales_ptr,
    out_ptr,
    total_rows,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    CHUNKS: tl.constexpr,
):
    """``ROWS`` rows of ``[E * N, K]``, as the NVFP4 kernel walks them: e4m3 elements times an e8m0 power-of-two
    scale per 32, NaN for code 255."""
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    rows_in_bank = (rows < total_rows)[:, None]
    for chunk in tl.static_range(CHUNKS):
        col0 = tl.program_id(1) * (CHUNKS * BLOCK_K) + chunk * BLOCK_K
        data = tl.load(data_ptr + rows[:, None] * K + col0 + tl.arange(0, BLOCK_K)[None, :], mask=rows_in_bank)
        elements = data.to(tl.float32)
        codes = tl.load(
            scales_ptr + rows[:, None] * (K // 32) + col0 // 32 + tl.arange(0, BLOCK_K // 32)[None, :],
            mask=rows_in_bank,
            other=0,
        ).to(tl.int32)
        scales = tl.where(codes == _E8M0_NAN, float("nan"), pow2(codes - _E8M0_BIAS))
        out = tl.reshape(mul_rn(tl.reshape(elements, [ROWS, BLOCK_K // 32, 32]), scales[:, :, None]), [ROWS, BLOCK_K])
        tl.store(
            out_ptr + rows[:, None] * K + col0 + tl.arange(0, BLOCK_K)[None, :], out.to(tl.bfloat16), mask=rows_in_bank
        )


def supports_fused_dequant(data: torch.Tensor, in_features: int) -> bool:
    """Whether :func:`dequantize_bank_triton` takes a bank of packed ``data`` and ``in_features`` (``K``) columns:
    on CUDA, at ``K`` a multiple of :data:`FUSED_DEQUANT_BLOCK`."""
    return data.is_cuda and in_features % FUSED_DEQUANT_BLOCK == 0


@functools.cache
def _chunks_per_program(in_features: int) -> int:
    """Column chunks one program walks: the largest count up to :data:`FUSED_DEQUANT_MAX_CHUNKS` that divides the
    ``in_features // FUSED_DEQUANT_BLOCK`` chunks of a row."""
    row_chunks = in_features // FUSED_DEQUANT_BLOCK
    return max(chunks for chunks in range(1, FUSED_DEQUANT_MAX_CHUNKS + 1) if row_chunks % chunks == 0)


def dequantize_bank_triton(
    data: torch.Tensor, scales: torch.Tensor, global_scale: torch.Tensor | None, quant_format: str
) -> torch.Tensor:
    """bf16 ``[E, N, K]`` of a bank's contiguous CUDA ``data`` (``[E, N, K/2]`` nibbles or ``[E, N, K]`` e4m3) and
    ``scales`` (one per block along ``K``); NVFP4 takes its ``global_scale``, ``[E]`` or ``[E, G]`` over ``G`` equal
    row groups. Raises off :func:`supports_fused_dequant`, and on NVFP4 ``data`` that is not ``uint8``."""
    if quant_format == "nvfp4" and data.dtype != torch.uint8:
        raise ValueError(f"the fused dequant takes NVFP4 `data` as torch.uint8 nibble pairs, got {data.dtype}")
    num_experts, rows_per_expert = data.shape[:2]
    in_features = data.shape[2] * (2 if quant_format == "nvfp4" else 1)
    if not supports_fused_dequant(data, in_features):
        raise ValueError(
            f"the fused dequant takes a CUDA bank at K a multiple of {FUSED_DEQUANT_BLOCK}, got K={in_features} on "
            f"{data.device}"
        )
    out = torch.empty((num_experts, rows_per_expert, in_features), dtype=torch.bfloat16, device=data.device)
    total_rows = num_experts * rows_per_expert
    chunks = _chunks_per_program(in_features)
    grid = (-(-total_rows // FUSED_DEQUANT_ROWS), in_features // (FUSED_DEQUANT_BLOCK * chunks))
    if quant_format == "nvfp4":
        scale_groups = global_scale.shape[1] if global_scale.dim() == 2 else 1
        _nvfp4_bank_kernel[grid](
            data.contiguous(),
            scales.contiguous(),
            global_scale.float().contiguous(),
            out,
            rows_per_expert // scale_groups,
            total_rows,
            in_features,
            FUSED_DEQUANT_ROWS,
            FUSED_DEQUANT_BLOCK,
            chunks,
            num_warps=FUSED_DEQUANT_WARPS,
        )
    else:
        _mxfp8_bank_kernel[grid](
            data.contiguous(),
            scales.contiguous(),
            out,
            total_rows,
            in_features,
            FUSED_DEQUANT_ROWS,
            FUSED_DEQUANT_BLOCK,
            chunks,
            num_warps=FUSED_DEQUANT_WARPS,
        )
    return out
