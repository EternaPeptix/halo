"""Inference-only expert-parallel Small. Keep the original packed expert banks resident.
Each rank computes only the assignments to its contiguous 48-expert slice. The two matrix
multiplications in a LoRA branch round through BF16 before addition, as in the Halo trainer.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@triton.jit
def _fp4(nibble):
    # E2M1 codes. Preserve the sign of zero.
    mag = nibble & 7
    exp = mag >> 1
    value = tl.where(exp == 0, mag * 0x3F000000, ((exp + 126) << 23) | ((mag & 1) << 22))
    return (value | ((nibble & 8) << 28)).to(tl.float32, bitcast=True)


@triton.jit
def _decode(
    data,
    scales,
    factor,
    g,
    nidx,
    k0,
    WIDTH: tl.constexpr,
    OUT: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    FP4: tl.constexpr,
):
    row = g.to(tl.int64) * OUT + nidx.to(tl.int64)
    if FP4:
        byte = tl.load(data + row[:, None] * (WIDTH // 2) + (k0 // 2 + tl.arange(0, BK // 2))[None, :]).to(tl.int32)
        lo = _fp4(byte & 15)
        hi = _fp4(byte >> 4)
        values = tl.reshape(tl.join(lo, hi), (BN, BK // 16, 16))
        scale = tl.load(scales + row[:, None] * (WIDTH // 16) + (k0 // 16 + tl.arange(0, BK // 16))[None, :]).to(
            tl.float32
        )
        outer = tl.load(factor + g).to(tl.float32)
        scaled = values * (scale * outer)[:, :, None]
    else:
        vec = tl.load(data + row[:, None] * WIDTH + (k0 + tl.arange(0, BK))[None, :])
        values = tl.reshape(vec.to(tl.float32), (BN, BK // 32, 32))
        codes = tl.load(scales + row[:, None] * (WIDTH // 32) + (k0 // 32 + tl.arange(0, BK // 32))[None, :]).to(
            tl.int32
        )
        exponent = tl.where(codes == 0, 0x00400000, codes << 23).to(tl.float32, bitcast=True)
        exponent = tl.where(codes == 255, float("nan"), exponent)
        scaled = values * exponent[:, :, None]
    return tl.reshape(scaled, (BN, BK)).to(tl.bfloat16)


@triton.jit
def _first(
    x,
    a,
    permutation,
    banks,
    begins,
    tiles,
    out,
    WIDTH: tl.constexpr,
    EXPERTS: tl.constexpr,
    KTOP: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    FIRST: tl.constexpr,
):
    pid = tl.program_id(0)
    g = tl.load(banks + pid)
    if g >= EXPERTS:
        return
    lo = tl.load(begins + g) + (pid - tl.load(tiles + g)) * BM
    hi = tl.load(begins + g + 1)
    pos = lo + tl.arange(0, BM)
    mask = pos < hi
    if FIRST:  # noqa: SIM108 - preserve the Triton constexpr branch
        rows = tl.load(permutation + pos, mask, 0) // KTOP
    else:
        rows = pos
    cols = tl.arange(0, 16)
    acc = tl.zeros([BM, 16], dtype=tl.float32)
    for step in range(0, WIDTH // BK):
        inner = step * BK + tl.arange(0, BK)
        lhs = tl.load(x + rows[:, None] * WIDTH + inner[None, :], mask[:, None], 0.0)
        right = tl.load(a + (g * WIDTH + inner[:, None]) * 16 + cols[None, :])
        acc = tl.dot(lhs, right, acc=acc)
    tl.store(out + pos[:, None] * 16 + cols[None, :], acc.to(tl.bfloat16), mask[:, None])


@triton.jit
def _projection(
    x,
    data,
    scales,
    factor,
    low,
    b,
    permutation,
    banks,
    begins,
    tiles,
    result,
    WIDTH: tl.constexpr,
    OUT: tl.constexpr,
    EXPERTS: tl.constexpr,
    KTOP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    FP4: tl.constexpr,
    FIRST: tl.constexpr,
):
    pid = tl.program_id(1)
    g = tl.load(banks + pid)
    if g >= EXPERTS:
        return
    lo = tl.load(begins + g) + (pid - tl.load(tiles + g)) * BM
    hi = tl.load(begins + g + 1)
    pos = lo + tl.arange(0, BM)
    mask = pos < hi
    assignment = tl.load(permutation + pos, mask, 0)
    col = tl.program_id(0) * BN + tl.arange(0, BN)
    if FIRST:
        rows = assignment // KTOP
        # The stock file interleaves g0,u0,g1,u1,..., the learned residual uses contiguous halves.
        actual = (col % (OUT // 2)) * 2 + col // (OUT // 2)
        target = pos
    else:
        rows = pos
        actual = col
        target = assignment
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for j in range(0, WIDTH // BK):
        inner = j * BK + tl.arange(0, BK)
        left = tl.load(x + rows[:, None] * WIDTH + inner[None, :], mask[:, None], 0.0)
        w = _decode(data, scales, factor, g, actual, j * BK, WIDTH, OUT, BN, BK, FP4)
        acc = tl.dot(left, tl.trans(w), acc=acc)
    ix = tl.arange(0, 16)
    side = tl.load(low + pos[:, None] * 16 + ix[None, :], mask[:, None], 0.0)
    right = tl.load(b + (g * 16 + ix[:, None]) * OUT + col[None, :])
    change = tl.dot(side, right)
    y = acc.to(tl.bfloat16).to(tl.float32) + 2.0 * change.to(tl.bfloat16).to(tl.float32)
    tl.store(result + target[:, None] * OUT + col[None, :], y.to(tl.bfloat16), mask[:, None])


@dataclass
class Bank:
    data: torch.Tensor
    scale: torch.Tensor
    outer: torch.Tensor | None
    a: torch.Tensor
    b: torch.Tensor

    def validate(self):
        e, k, r = self.a.shape
        n = self.b.shape[2]
        fp4 = self.outer is not None
        if not (
            self.a.dtype == self.b.dtype == torch.bfloat16
            and self.b.shape == (e, 16, n)
            and r == 16
            and k % 64 == 0
            and n % 64 == 0
            and self.data.shape == (e, n, k // (2 if fp4 else 1))
            and self.scale.shape == (e, n, k // (16 if fp4 else 32))
            and (self.data.dtype, self.scale.dtype)
            == ((torch.uint8, torch.float8_e4m3fn) if fp4 else (torch.float8_e4m3fn, torch.uint8))
        ):
            raise ValueError("Unsupported bank")
        if fp4 and (self.outer.dtype != torch.float32 or self.outer.shape != (e,)):
            raise ValueError("Outer scale")
        if not all(
            x.device == self.a.device and x.is_contiguous()
            for x in (self.data, self.scale, self.a, self.b, self.outer)
            if x is not None
        ):
            raise ValueError("Bank locality")
        return self


@dataclass
class Routes:
    permutation: torch.Tensor
    banks: torch.Tensor
    begins: torch.Tensor
    tiles: torch.Tensor
    ktop: int
    block: int


def plan(ids, rank, e, block=16):
    # Contains no host synchronization. Inactive assignments share the sentinel e.
    flat = ids.contiguous().view(-1).to(torch.int32) - rank * e
    selected = torch.where((flat >= 0) & (flat < e), flat, e)
    sort, perm = torch.sort(selected, stable=True)
    q = torch.arange(e + 1, dtype=torch.int32, device=ids.device)
    begins = torch.searchsorted(sort, q, out_int32=True)
    count = (begins[1:] - begins[:-1] + block - 1) // block
    ends = count.cumsum(0, dtype=torch.int32)
    offsets = torch.cat((begins[:1], ends))
    upper = min(ids.numel(), e + (ids.numel() - 1) // block)
    banks = torch.searchsorted(
        ends, torch.arange(upper, dtype=torch.int32, device=ids.device), right=True, out_int32=True
    )
    return Routes(perm.int(), banks, begins, offsets, ids.shape[1], block)


def project(x, bank: Bank, p: Routes, first):
    e, k, _ = bank.a.shape
    n = bank.b.shape[-1]
    if x.dtype != torch.bfloat16 or x.shape[-1] != k or not x.is_contiguous():
        raise ValueError("Input layout")
    length = p.permutation.numel()
    blocks = p.banks.numel()
    a = torch.empty((length, 16), dtype=x.dtype, device=x.device)
    out = torch.zeros((length, n), dtype=x.dtype, device=x.device)
    _first[(blocks,)](
        x,
        bank.a,
        p.permutation,
        p.banks,
        p.begins,
        p.tiles,
        a,
        k,
        e,
        p.ktop,
        p.block,
        64,
        first,
        num_warps=2,
        num_stages=2,
    )
    fp4 = bank.outer is not None
    _projection[(n // 64, blocks)](
        x,
        bank.data,
        bank.scale,
        bank.outer if fp4 else bank.scale,
        a,
        bank.b,
        p.permutation,
        p.banks,
        p.begins,
        p.tiles,
        out,
        k,
        n,
        e,
        p.ktop,
        p.block,
        64,
        64,
        fp4,
        first,
        num_warps=4,
        num_stages=2,
    )
    return out


def routed(x, ids, probs, first, second, act, rank):
    p = plan(ids, rank, first.data.shape[0], 16 if x.shape[0] < 700 else 32)
    gate_up = project(x.contiguous(), first, p, True)
    hidden = act(*gate_up.chunk(2, dim=-1))
    partial = project(hidden.contiguous(), second, p, False)
    return (partial.view(ids.shape[0], ids.shape[1], -1).float() * probs.float().unsqueeze(-1)).sum(dim=1)


class LocalExperts(torch.nn.Module):
    def __init__(self, first, second, act, rank, world):
        super().__init__()
        self.first = first.validate()
        self.second = second.validate()
        self.act = act
        self.rank = rank
        self.world = world

    def forward(self, hidden_states, top_k_index, top_k_weights):
        if top_k_index.shape[0] * top_k_index.shape[1] > 65536:
            raise ValueError("Reference length limit")
        # Halo casts router coefficients to the input dtype, weights and sums local
        # assignments in FP32, stores one BF16 partial per rank, then combines in FP32.
        # Preserve both rounding points, including on ranks receiving no local routes.
        y = (
            routed(
                hidden_states,
                top_k_index,
                top_k_weights.to(hidden_states.dtype),
                self.first,
                self.second,
                self.act,
                self.rank,
            )
            .to(hidden_states.dtype)
            .float()
        )
        if self.world > 1:
            torch.distributed.all_reduce(y)
        return y.to(hidden_states.dtype)
