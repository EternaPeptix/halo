#!/usr/bin/env python
"""Benchmark of the fused bank dequant (NVFP4 / MXFP8 -> bf16): sizes, production path, BLOCK_K, num_warps, references."""

import itertools
import json
import statistics
import sys
import time
import traceback
from functools import partial

import torch
import triton
import triton.language as tl

from halo.kernels.lowp import dequant_triton as lib
from halo.kernels.lowp.dequant_triton import _E8M0_BIAS, _E8M0_NAN, dequantize_bank_triton
from halo.kernels.lowp.fake_quant_triton import mul_rn, pow2
from halo.kernels.lowp.frozen_bank import _DEQUANT_EXPERT_CHUNK, FrozenExpertBank
from halo.kernels.lowp.quantization import FORMAT_BLOCK_SIZE, BlockScaledTensor, dequantize


# ---- the kernels as shipped before the row-tiled rewrite, kept verbatim as the bit-exact reference and the baseline ----
@triton.jit
def _e2m1_arith(code):
    magnitude = code & 7
    exponent = magnitude >> 1
    mantissa = (magnitude & 1).to(tl.float32)
    value = tl.where(exponent == 0, mantissa * 0.5, (1.0 + mantissa * 0.5) * pow2(exponent - 1))
    return value * tl.where(code >= 8, -1.0, 1.0)


@triton.jit(do_not_specialize=["rows_per_scale"], do_not_specialize_on_alignment=["global_ptr"])
def _nvfp4_bank_kernel(
    data_ptr, scales_ptr, global_ptr, out_ptr, rows_per_scale, K: tl.constexpr, BLOCK_K: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    col0 = tl.program_id(1) * BLOCK_K
    packed = tl.load(data_ptr + row * (K // 2) + col0 // 2 + tl.arange(0, BLOCK_K // 2)).to(tl.int32)
    elements = tl.reshape(tl.join(_e2m1_arith(packed & 0x0F), _e2m1_arith(packed >> 4)), [BLOCK_K // 16, 16])
    scales = tl.load(scales_ptr + row * (K // 16) + col0 // 16 + tl.arange(0, BLOCK_K // 16)).to(tl.float32)
    scales = mul_rn(scales, tl.load(global_ptr + row // rows_per_scale))
    out = tl.reshape(mul_rn(elements, scales[:, None]), [BLOCK_K])
    tl.store(out_ptr + row * K + col0 + tl.arange(0, BLOCK_K), out.to(tl.bfloat16))


@triton.jit(do_not_specialize_on_alignment=["scales_ptr"])
def _mxfp8_bank_kernel(data_ptr, scales_ptr, out_ptr, K: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col0 = tl.program_id(1) * BLOCK_K
    elements = tl.load(data_ptr + row * K + col0 + tl.arange(0, BLOCK_K)).to(tl.float32)
    codes = tl.load(scales_ptr + row * (K // 32) + col0 // 32 + tl.arange(0, BLOCK_K // 32)).to(tl.int32)
    scales = tl.where(codes == _E8M0_NAN, float("nan"), pow2(codes - _E8M0_BIAS))
    out = tl.reshape(mul_rn(tl.reshape(elements, [BLOCK_K // 32, 32]), scales[:, None]), [BLOCK_K])
    tl.store(out_ptr + row * K + col0 + tl.arange(0, BLOCK_K), out.to(tl.bfloat16))


DEV = "cuda"
FUSED_DEQUANT_BLOCK = 256
REPS = 30
EXPERTS = (16, 96)
SHAPES = ((4608, 4608), (4608, 2304))
BLOCKS = (256, 512, 768, 1152, 2304, "K")
WARPS = (1, 2, 4, 8)
ROWS: list[dict] = []


def say(*parts) -> None:
    """One line of the report on stdout, flushed so a long run streams."""
    sys.stdout.write(" ".join(str(part) for part in parts) + "\n")
    sys.stdout.flush()


def timeit(fn, reps=REPS, warm=3):
    """(median ms, min ms) of ``reps`` synchronized runs."""
    for _ in range(warm):
        fn()
    times = []
    for _ in range(reps):
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times), min(times)


def record(case, fn, out_gb, reps=REPS, note=""):
    """Time ``fn`` and append a row; an exception becomes the row's error text."""
    row = {"case": case, "note": note}
    try:
        med, mn = timeit(fn, reps)
        row.update(median_ms=round(med, 4), min_ms=round(mn, 4), gbps=round(out_gb / med * 1e3, 1))
    except Exception as exc:  # noqa: BLE001 - the result of a rejected launch is the record
        row["error"] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:150] if str(exc) else ''}"
    ROWS.append(row)
    say(
        f"{case:58s} "
        + (
            f"{row['median_ms']:9.4f} {row['min_ms']:9.4f} {row['gbps']:8.1f}  {note}"
            if "error" not in row
            else row["error"]
        ),
    )
    return row


def build(fmt, e, n, k, gen):
    """Random packed bank in the release's layout; NVFP4 gets a positive global scale per expert."""
    block = FORMAT_BLOCK_SIZE[fmt]
    if fmt == "nvfp4":
        data = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device=DEV, generator=gen)
        scales = (torch.rand((e, n, k // block), device=DEV, generator=gen) * 4 + 0.25).to(torch.float8_e4m3fn)
        glob = torch.rand((e,), device=DEV, generator=gen) * 1e-3 + 1e-6
        return data, scales, glob
    values = (torch.randn((e, n, k), device=DEV, generator=gen) * 100).clamp(-448, 448)
    scales = torch.randint(100, 140, (e, n, k // block), dtype=torch.uint8, device=DEV, generator=gen)
    return values.to(torch.float8_e4m3fn), scales, None


def raw(fmt, data, scales, glob, block_k, num_warps=None):
    """The kernel launched directly on the whole tensor at ``block_k`` columns per program."""
    e, n = data.shape[:2]
    k = data.shape[2] * (2 if fmt == "nvfp4" else 1)
    out = torch.empty((e, n, k), dtype=torch.bfloat16, device=DEV)
    grid = (e * n, k // block_k)
    opts = {} if num_warps is None else {"num_warps": num_warps}
    if fmt == "nvfp4":
        _nvfp4_bank_kernel[grid](data, scales, glob, out, n, K=k, BLOCK_K=block_k, **opts)
    else:
        _mxfp8_bank_kernel[grid](data, scales, out, K=k, BLOCK_K=block_k, **opts)
    return out


def eager(bank):
    """The non-fused path of ``FrozenExpertBank.dequantize_linear``, in its expert chunks."""
    packed = bank.quant_format == "nvfp4"
    out = torch.empty((bank.num_experts, bank.out_features, bank.in_features), dtype=torch.bfloat16, device=DEV)
    for lo in range(0, bank.num_experts, _DEQUANT_EXPERT_CHUNK):
        hi = min(lo + _DEQUANT_EXPERT_CHUNK, bank.num_experts)
        out[lo:hi] = dequantize(
            BlockScaledTensor(
                data=bank.data[lo:hi],
                scales=bank.scales[lo:hi],
                block_size=FORMAT_BLOCK_SIZE[bank.quant_format],
                axis=-1,
                packed=packed,
                pow2_scale=not packed,
                global_scale=None if bank.global_scale is None else bank._row_global_scale(lo, hi),
            )
        )
    return out


def same(a, b):
    return bool(torch.equal(a.view(torch.int16), b.view(torch.int16)))


def sweep(tag, fmt, bank, out_gb, e, n, k):
    """BLOCK_K sweep, then num_warps at the default and best block; equality against the default block first."""
    ref = raw(fmt, bank.data, bank.scales, bank.global_scale, FUSED_DEQUANT_BLOCK)
    assert same(ref, dequantize_bank_triton(bank.data, bank.scales, bank.global_scale, fmt)), "raw != production"
    best = (float("inf"), FUSED_DEQUANT_BLOCK)
    for b in BLOCKS:
        bk = k if b == "K" else b
        case = f"{tag} BLOCK_K={bk}" + (" (=K)" if b == "K" else "")
        try:
            if k % bk or bk % 32:
                raise ValueError("does not divide K / not a multiple of 32")
            out = raw(fmt, bank.data, bank.scales, bank.global_scale, bk)
            eq = same(out, ref)
            del out
            assert eq, "BITS DIFFER from the default block"
        except Exception as exc:  # noqa: BLE001
            msg = f"{type(exc).__name__}: {str(exc).splitlines()[0][:150] if str(exc) else ''}"
            ROWS.append({"case": case, "error": msg})
            say(f"{case:58s} {msg}")
            continue
        row = record(case, partial(raw, fmt, bank.data, bank.scales, bank.global_scale, bk), out_gb, note="equal")
        row["equal"] = True
        if "median_ms" in row and row["median_ms"] < best[0]:
            best = (row["median_ms"], bk)
    for bk in sorted({FUSED_DEQUANT_BLOCK, best[1]}):
        for w in WARPS:
            case = f"{tag} BLOCK_K={bk} num_warps={w}"
            try:
                assert same(raw(fmt, bank.data, bank.scales, bank.global_scale, bk, w), ref), "BITS DIFFER"
            except Exception as exc:  # noqa: BLE001
                ROWS.append({"case": case, "error": f"{type(exc).__name__}: {str(exc).splitlines()[0][:150]}"})
                say(f"{case:58s} {ROWS[-1]['error']}")
                continue
            record(
                case,
                partial(raw, fmt, bank.data, bank.scales, bank.global_scale, bk, w),
                out_gb,
                note="equal",
            )
    del ref


def run_case(fmt, e, n, k):
    tag = f"{fmt} E={e} [{n},{k}]"
    gen = torch.Generator(device=DEV).manual_seed(0)
    out_gb = e * n * k * 2 / 1e9
    data, scales, glob = build(fmt, e, n, k, gen)
    bank = FrozenExpertBank(fmt, data, scales, glob)
    record(f"{tag} raw kernel, whole tensor", partial(raw, fmt, data, scales, glob, FUSED_DEQUANT_BLOCK), out_gb)
    record(f"{tag} production dequantize_linear()", partial(bank.dequantize_linear), out_gb)
    record(f"{tag} eager (chunks of {_DEQUANT_EXPERT_CHUNK})", partial(eager, bank), out_gb, reps=5, note="reference")
    sweep(tag, fmt, bank, out_gb, e, n, k)
    del bank, data, scales, glob
    torch.cuda.empty_cache()


def run_references(e, n, k):
    out_gb = e * n * k * 2 / 1e9
    src = torch.randn((e, n, k), dtype=torch.bfloat16, device=DEV)
    dst = torch.empty_like(src)
    record(f"REF bf16 copy_ E={e} [{n},{k}]", partial(dst.copy_, src), out_gb, note="moves 2x the written bytes")
    record(f"REF bf16 fill_ E={e} [{n},{k}]", partial(dst.fill_, 1.0), out_gb)
    del src, dst
    torch.cuda.empty_cache()


def end_to_end():
    """16 experts, 64 tokens each, gate/up [4608, 4608]: the layer's own dequantize-then-grouped_mm entry."""
    from halo.kernels.lowp.frozen_bank import frozen_bank_grouped_mm  # noqa: PLC0415

    e, n, k, tokens = 16, 4608, 4608, 64
    gen = torch.Generator(device=DEV).manual_seed(0)
    for fmt in ("nvfp4", "mxfp8"):
        bank = FrozenExpertBank(fmt, *build(fmt, e, n, k, gen))
        x = torch.randn((e * tokens, k), dtype=torch.bfloat16, device=DEV)
        offs = torch.arange(1, e + 1, device=DEV, dtype=torch.int32) * tokens
        weight = bank.dequantize_linear().transpose(1, 2)
        tag = f"e2e {fmt} E=16 64tok/expert"
        with torch.no_grad():
            record(
                f"{tag} frozen_bank_grouped_mm (dequant+mm)",
                partial(frozen_bank_grouped_mm, x, bank, offs=offs),
                e * n * k * 2 / 1e9,
            )
            record(f"{tag} dequantize_linear only", partial(bank.dequantize_linear), e * n * k * 2 / 1e9)
            record(
                f"{tag} grouped_mm only (bf16 weight ready)",
                partial(torch.nn.functional.grouped_mm, x, weight, offs=offs),
                e * n * k * 2 / 1e9,
            )


# ---- variants: R rows x (BC columns x NC sequential chunks) per program ------------------------------------------------
@triton.jit
def _e2m1_bits(code):
    """The same fp32 as ``_e2m1``, assembled from bits: sign, then exponent/mantissa of magnitude 2..7 as (m + 252) << 22."""
    magnitude = code & 7
    bits = tl.where(magnitude >= 2, (magnitude + 252) << 22, (magnitude & 1) * 0x3F000000)
    return (bits | ((code & 8) << 28)).to(tl.float32, bitcast=True)


@triton.jit(do_not_specialize=["rows_per_scale", "total_rows"], do_not_specialize_on_alignment=["global_ptr"])
def _v_nvfp4(
    data_ptr,
    scales_ptr,
    global_ptr,
    out_ptr,
    rows_per_scale,
    total_rows,
    K: tl.constexpr,
    R: tl.constexpr,
    BC: tl.constexpr,
    NC: tl.constexpr,
    FAST: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    rmask = (rows < total_rows)[:, None]
    glob = tl.load(global_ptr + rows // rows_per_scale, mask=rows < total_rows, other=0.0)
    for c in tl.static_range(NC):
        col0 = tl.program_id(1) * (BC * NC) + c * BC
        packed = tl.load(
            data_ptr + rows[:, None] * (K // 2) + col0 // 2 + tl.arange(0, BC // 2)[None, :], mask=rmask, other=0
        ).to(tl.int32)
        if FAST:
            elements = tl.reshape(tl.join(_e2m1_bits(packed & 0x0F), _e2m1_bits(packed >> 4)), [R, BC // 16, 16])
        else:
            elements = tl.reshape(tl.join(_e2m1_arith(packed & 0x0F), _e2m1_arith(packed >> 4)), [R, BC // 16, 16])
        scales = tl.load(
            scales_ptr + rows[:, None] * (K // 16) + col0 // 16 + tl.arange(0, BC // 16)[None, :], mask=rmask
        ).to(tl.float32)
        scales = mul_rn(scales, glob[:, None])
        out = tl.reshape(mul_rn(elements, scales[:, :, None]), [R, BC])
        tl.store(out_ptr + rows[:, None] * K + col0 + tl.arange(0, BC)[None, :], out.to(tl.bfloat16), mask=rmask)


@triton.jit(do_not_specialize=["total_rows"], do_not_specialize_on_alignment=["scales_ptr"])
def _v_mxfp8(
    data_ptr, scales_ptr, out_ptr, total_rows, K: tl.constexpr, R: tl.constexpr, BC: tl.constexpr, NC: tl.constexpr
):
    rows = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    rmask = (rows < total_rows)[:, None]
    for c in tl.static_range(NC):
        col0 = tl.program_id(1) * (BC * NC) + c * BC
        elements = tl.load(data_ptr + rows[:, None] * K + col0 + tl.arange(0, BC)[None, :], mask=rmask).to(tl.float32)
        codes = tl.load(
            scales_ptr + rows[:, None] * (K // 32) + col0 // 32 + tl.arange(0, BC // 32)[None, :], mask=rmask, other=0
        ).to(tl.int32)
        scales = tl.where(codes == _E8M0_NAN, float("nan"), pow2(codes - _E8M0_BIAS))
        out = tl.reshape(mul_rn(tl.reshape(elements, [R, BC // 32, 32]), scales[:, :, None]), [R, BC])
        tl.store(out_ptr + rows[:, None] * K + col0 + tl.arange(0, BC)[None, :], out.to(tl.bfloat16), mask=rmask)


def variant(fmt, data, scales, glob, r, bc, nc, warps=4, fast=0):
    e, n = data.shape[:2]
    k = data.shape[2] * (2 if fmt == "nvfp4" else 1)
    out = torch.empty((e, n, k), dtype=torch.bfloat16, device=DEV)
    grid = (triton.cdiv(e * n, r), k // (bc * nc))
    if fmt == "nvfp4":
        _v_nvfp4[grid](data, scales, glob, out, n, e * n, K=k, R=r, BC=bc, NC=nc, FAST=fast, num_warps=warps)
    else:
        _v_mxfp8[grid](data, scales, out, e * n, K=k, R=r, BC=bc, NC=nc, num_warps=warps)
    return out


def special_banks(fmt, gen):
    """Banks of uniformly random bytes (every e2m1 pair, fp8 value, NaN and e8m0 code) at K 2304 and 4608, odd and
    single-row counts, and an NVFP4 global holding 0, inf, NaN, the extremes."""
    out = []
    for e, n, k in ((3, 5, 2304), (1, 1, 4608), (2, 7, 4608), (5, 3, 256), (1, 33, 2304)):
        block = FORMAT_BLOCK_SIZE[fmt]
        byt = lambda *shape: torch.randint(0, 256, shape, dtype=torch.uint8, device=DEV, generator=gen)  # noqa: E731
        if fmt == "nvfp4":
            vals = torch.tensor([0.0, float("inf"), float("nan"), 3.4e38, 1e-45, 1e-30, -2.5], device=DEV)
            glob = vals[torch.randint(0, len(vals), (e,), device=DEV, generator=gen)].float()
            out.append((byt(e, n, k // 2), byt(e, n, k // block).view(torch.float8_e4m3fn), glob))
        else:
            out.append((byt(e, n, k).view(torch.float8_e4m3fn), byt(e, n, k // block), None))
    return out


def check_variant_equal(fmt, args):
    gen = torch.Generator(device=DEV).manual_seed(7)
    for data, scales, glob in special_banks(fmt, gen):
        k = data.shape[2] * (2 if fmt == "nvfp4" else 1)
        ref = raw(fmt, data, scales, glob, 256)
        for r, bc, nc, w, f in args:
            if k % (bc * nc):
                continue
            assert same(variant(fmt, data, scales, glob, r, bc, nc, w, f), ref), f"{fmt} {args} K={k} differs"


def variants_main(stage):
    props = torch.cuda.get_device_properties(0)
    say({"gpu": props.name, "triton": triton.__version__})
    full = stage != "sweep"
    for fmt in ("nvfp4", "mxfp8"):
        check_variant_equal(
            fmt, [(r, 256, nc, w, f) for r, nc, w, f in itertools.product((1, 2, 8), (1, 9), (1, 4), (0, 1))]
        )
    for e in (16,) if not full else (16, 96):
        for n, k in SHAPES:
            out_gb = e * n * k * 2 / 1e9
            gen = torch.Generator(device=DEV).manual_seed(0)
            for fmt in ("nvfp4", "mxfp8"):
                data, scales, glob = build(fmt, e, n, k, gen)
                ref = raw(fmt, data, scales, glob, 256)
                tag = f"{fmt} E={e} [{n},{k}]"
                record(f"{tag} SHIPPED", partial(raw, fmt, data, scales, glob, 256), out_gb, reps=20)
                grid = {
                    "sweep": itertools.product((1, 2, 4, 8), (256, 512), (1, 2, 3, 4, 9, 18), (4,), (0,)),
                    "warps": itertools.product((2, 4, 8, 16), (256,), (3, 9), (2, 4, 8), (0, 1)),
                }.get(stage, [])
                if stage == "final":
                    grid = [tuple(map(int, c.split(","))) for c in sys.argv[2:]]  # R,BC,NC,warps,fast
                for r, bc, nc, w, f in grid:
                    if k % (bc * nc) or (fmt == "mxfp8" and f):
                        continue
                    try:
                        assert same(variant(fmt, data, scales, glob, r, bc, nc, w, f), ref), "BITS DIFFER"
                    except AssertionError:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        say(f"{tag} R={r} BC={bc} NC={nc} w={w} f={f}: {type(exc).__name__}")
                        continue
                    record(
                        f"{tag} R={r} BC={bc} NC={nc} w={w} fast={f}",
                        partial(variant, fmt, data, scales, glob, r, bc, nc, w, f),
                        out_gb,
                        reps=15,
                        note="equal",
                    )
                del data, scales, glob, ref
                torch.cuda.empty_cache()
    say("JSON " + json.dumps({"rows": ROWS}))


def production_main():
    """The library's ``dequantize_bank_triton`` against the shipped kernel: bits on random and special banks, then time."""
    props = torch.cuda.get_device_properties(0)
    say({"gpu": props.name, "triton": triton.__version__})
    for fmt in ("nvfp4", "mxfp8"):
        gen = torch.Generator(device=DEV).manual_seed(11)
        for data, scales, glob in special_banks(fmt, gen):
            k = data.shape[2] * (2 if fmt == "nvfp4" else 1)
            assert same(dequantize_bank_triton(data, scales, glob, fmt), raw(fmt, data, scales, glob, 256)), (
                f"{fmt} K={k}"
            )
        say(f"{fmt}: production == shipped on {len(special_banks(fmt, gen))} special banks")
    for e in EXPERTS:
        for n, k in SHAPES:
            out_gb = e * n * k * 2 / 1e9
            gen = torch.Generator(device=DEV).manual_seed(0)
            for fmt in ("nvfp4", "mxfp8"):
                data, scales, glob = build(fmt, e, n, k, gen)
                tag = f"{fmt} E={e} [{n},{k}]"
                assert same(dequantize_bank_triton(data, scales, glob, fmt), raw(fmt, data, scales, glob, 256)), tag
                a = record(f"{tag} SHIPPED", partial(raw, fmt, data, scales, glob, 256), out_gb, reps=30)
                b = record(
                    f"{tag} PRODUCTION",
                    partial(dequantize_bank_triton, data, scales, glob, fmt),
                    out_gb,
                    reps=30,
                    note="equal",
                )
                say(f"    speedup {a['median_ms'] / b['median_ms']:.2f}x")
                del data, scales, glob
                torch.cuda.empty_cache()
    say("JSON " + json.dumps({"rows": ROWS}))


def small_main():
    """Tiny banks, where launch latency dominates: shipped against production, median over 300 runs."""
    for fmt in ("nvfp4", "mxfp8"):
        gen = torch.Generator(device=DEV).manual_seed(0)
        for e, n, k in ((8, 2, 4608), (1, 2304, 4608), (1, 2304, 2304), (1, 64, 4608), (16, 16, 2304)):
            data, scales, glob = build(fmt, e, n, k, gen)
            a = record(
                f"{fmt} E={e} [{n},{k}] SHIPPED",
                partial(raw, fmt, data, scales, glob, 256),
                e * n * k * 2 / 1e9,
                reps=300,
            )
            b = record(
                f"{fmt} E={e} [{n},{k}] PRODUCTION",
                partial(dequantize_bank_triton, data, scales, glob, fmt),
                e * n * k * 2 / 1e9,
                reps=300,
            )
            say(f"    ratio shipped/production {a['median_ms'] / b['median_ms']:.2f}")


def shipped_launcher(data, scales, global_scale, quant_format):
    """The launcher as shipped: one program per row and 256 columns, ``num_warps`` at Triton's default."""
    num_experts, rows_per_expert = data.shape[:2]
    in_features = data.shape[2] * (2 if quant_format == "nvfp4" else 1)
    if not (data.is_cuda and in_features % 256 == 0):
        raise ValueError("unsupported")
    out = torch.empty((num_experts, rows_per_expert, in_features), dtype=torch.bfloat16, device=data.device)
    grid = (num_experts * rows_per_expert, in_features // 256)
    if quant_format == "nvfp4":
        scale_groups = global_scale.shape[1] if global_scale.dim() == 2 else 1
        _nvfp4_bank_kernel[grid](
            data.contiguous(),
            scales.contiguous(),
            global_scale.float().contiguous(),
            out,
            rows_per_expert // scale_groups,
            K=in_features,
            BLOCK_K=256,
        )
    else:
        _mxfp8_bank_kernel[grid](data.contiguous(), scales.contiguous(), out, K=in_features, BLOCK_K=256)
    return out


def host_ns(fn, calls=3000, batch=250):
    """Mean and median nanoseconds of the Python call alone: no synchronise inside a batch of ``batch`` launches."""
    for _ in range(200):
        fn()
    torch.cuda.synchronize()
    per_batch = []
    for _ in range(calls // batch):
        start = time.perf_counter_ns()
        for _ in range(batch):
            fn()
        per_batch.append((time.perf_counter_ns() - start) / batch)
        torch.cuda.synchronize()
    return statistics.mean(per_batch), statistics.median(per_batch)


def graph_us(fn, calls=50, reps=20):
    """GPU-only microseconds per call: ``calls`` launches captured in one CUDA graph, replayed back to back."""
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            fn()
    graph.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1e3 / calls)
    return statistics.median(times)


def wall_us(fn, reps=300):
    """Microseconds of one synchronous call timed with CUDA events around the launch (the launch included)."""
    return timeit(fn, reps, warm=20)[0] * 1e3


def host_bare():
    """Triton's own launch cost on NVFP4 ``[1, 4608, 4608]``: shipped kernel, library kernel by keyword, by position."""
    gen = torch.Generator(device=DEV).manual_seed(0)
    data, scales, glob = build("nvfp4", 1, 4608, 4608, gen)
    out = torch.empty((1, 4608, 4608), dtype=torch.bfloat16, device=DEV)
    old = partial(_nvfp4_bank_kernel[(4608, 18)], data, scales, glob, out, 4608, K=4608, BLOCK_K=256)
    kw = partial(
        lib._nvfp4_bank_kernel[(1152, 2)],
        data,
        scales,
        glob,
        out,
        4608,
        4608,
        K=4608,
        ROWS=4,
        BLOCK_K=256,
        CHUNKS=9,
        num_warps=2,
    )
    pos = partial(lib._nvfp4_bank_kernel[(1152, 2)], data, scales, glob, out, 4608, 4608, 4608, 4, 256, 9, num_warps=2)
    for name, fn in (("shipped bare", old), ("library bare, keywords", kw), ("library bare, positional", pos)):
        say(f"{name}: {host_ns(fn)[1] / 1e3:.2f} us per launch")


def host_main():
    """One-expert banks: launcher host cost, GPU-only time and event wall time, shipped against production."""
    props = torch.cuda.get_device_properties(0)
    say({"gpu": props.name, "triton": triton.__version__})
    table = []
    for fmt, n, k, groups in (
        ("nvfp4", 4608, 4608, 1),
        ("mxfp8", 4608, 4608, 1),
        ("nvfp4", 4608, 2304, 1),
        ("mxfp8", 4608, 2304, 1),
        ("nvfp4", 8192, 4096, 2),
        ("nvfp4", 4096, 4096, 1),
    ):
        gen = torch.Generator(device=DEV).manual_seed(0)
        data, scales, glob = build(fmt, 1, n, k, gen)
        if groups > 1:
            glob = torch.rand((1, groups), device=DEV, generator=gen) * 1e-3 + 1e-6
        old = partial(shipped_launcher, data, scales, glob, fmt)
        new = partial(dequantize_bank_triton, data, scales, glob, fmt)
        assert same(old(), new())
        row = {"case": f"{fmt} E=1 [{n},{k}] x{groups}"}
        for name, fn in (("shipped", old), ("new", new)):
            row[name] = {
                "host_mean_us": host_ns(fn)[0] / 1e3,
                "host_median_us": host_ns(fn)[1] / 1e3,
                "gpu_us": graph_us(fn),
                "wall_us": wall_us(fn),
            }
        table.append(row)
        say(json.dumps(row))
    host_bare()
    say("JSON " + json.dumps(table))


def main():
    props = torch.cuda.get_device_properties(0)
    env = {
        "gpu": props.name,
        "mem_gb": round(props.total_memory / 1e9, 1),
        "torch": torch.__version__,
        "triton": triton.__version__,
    }
    say(env)
    say(
        f"production fused path: one launch over all experts (no chunking); eager chunk = {_DEQUANT_EXPERT_CHUNK} experts"
    )
    say(f"{'case':58s} {'median_ms':>9s} {'min_ms':>9s} {'GB/s':>8s}")
    for e in EXPERTS:
        for n, k in SHAPES:
            run_references(e, n, k)
            for fmt in ("nvfp4", "mxfp8"):
                try:
                    run_case(fmt, e, n, k)
                except Exception:  # noqa: BLE001
                    err = traceback.format_exc().splitlines()[-1]
                    ROWS.append({"case": f"{fmt} E={e} [{n},{k}] whole case", "error": err})
                    say("CASE FAILED", fmt, e, n, k, err)
                    torch.cuda.empty_cache()
    try:
        end_to_end()
    except Exception:  # noqa: BLE001
        ROWS.append({"case": "e2e", "error": traceback.format_exc().splitlines()[-1]})
        say("E2E FAILED", ROWS[-1]["error"])
    say("JSON " + json.dumps({"env": env, "rows": ROWS}))


if __name__ == "__main__":
    if sys.argv[1:] == ["host"]:
        host_main()
    elif sys.argv[1:] == ["small"]:
        small_main()
    elif sys.argv[1:] == ["prod"]:
        production_main()
    elif len(sys.argv) > 1:
        variants_main(sys.argv[1])
    else:
        main()
