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
# Wide chunk width when ``K`` is a multiple of 512 so packed NVFP4 loads reach 128 bits per row.
_WIDE_DEQUANT_BLOCK = 512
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


@triton.jit
def _cvt_e2m1x2_to_f32x2(packed_byte):
    """Decode one uint8 (low nibble, high nibble) via Blackwell's hardware ``cvt.rn.f16x2.e2m1x2`` to two fp32
    values, bit-identical to :func:`_e2m1` including ``code == 8 -> -0.0``."""
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b16 h0, h1, u16;
            .reg .b32 h2;
            .reg .b8 b0, bz;
            cvt.u16.u32 u16, $2;
            mov.b16 {b0, bz}, u16;
            cvt.rn.f16x2.e2m1x2 h2, b0;
            mov.b32 {h0, h1}, h2;
            cvt.f32.f16 $0, h0;
            cvt.f32.f16 $1, h1;
        }
        """,
        "=r,=r,r",
        [packed_byte],
        dtype=(tl.float32, tl.float32),
        is_pure=True,
        pack=1,
    )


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
    USE_HW_E2M1: tl.constexpr,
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
        )
        if USE_HW_E2M1:
            lo, hi = _cvt_e2m1x2_to_f32x2(packed.to(tl.uint32))
        else:
            packed_i32 = packed.to(tl.int32)
            lo = _e2m1(packed_i32 & 0x0F)
            hi = _e2m1(packed_i32 >> 4)
        elements = tl.reshape(tl.join(lo, hi), [ROWS, BLOCK_K // 16, 16])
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
def _launch_plan(quant_format: str, in_features: int, device_index: int) -> tuple[int, int, int, int, bool]:
    """``(rows, block_k, chunks, num_warps, use_hw_e2m1)`` cached per ``(format, K, device)``."""
    block_k = _WIDE_DEQUANT_BLOCK if in_features % _WIDE_DEQUANT_BLOCK == 0 else FUSED_DEQUANT_BLOCK
    row_chunks = in_features // block_k
    chunks = max(c for c in range(1, FUSED_DEQUANT_MAX_CHUNKS + 1) if row_chunks % c == 0)
    use_hw_e2m1 = (
        device_index != -2 and torch.cuda.get_device_capability(None if device_index < 0 else device_index)[0] >= 10
    )
    if quant_format == "nvfp4" and block_k == _WIDE_DEQUANT_BLOCK:
        return 2, block_k, chunks, 2, use_hw_e2m1
    if quant_format == "mxfp8" and block_k == _WIDE_DEQUANT_BLOCK:
        return FUSED_DEQUANT_ROWS, block_k, chunks, 4, False
    return FUSED_DEQUANT_ROWS, block_k, chunks, FUSED_DEQUANT_WARPS, use_hw_e2m1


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
    device_index = (
        -2
        if not (quant_format == "nvfp4" and data.is_cuda)
        else (-1 if data.device.index is None else data.device.index)
    )
    rows, block_k, chunks, num_warps, use_hw_e2m1 = _launch_plan(quant_format, in_features, device_index)
    grid = (-(-total_rows // rows), in_features // (block_k * chunks))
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
            rows,
            block_k,
            chunks,
            use_hw_e2m1,
            num_warps=num_warps,
        )
    else:
        _mxfp8_bank_kernel[grid](
            data.contiguous(),
            scales.contiguous(),
            out,
            total_rows,
            in_features,
            rows,
            block_k,
            chunks,
            num_warps=num_warps,
        )
    return out
