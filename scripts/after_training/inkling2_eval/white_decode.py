"""Shared deterministic generation loop. CPU tests use a scripted next-logit function."""

from __future__ import annotations

import hashlib

import torch

LIMIT = {"omn": 96, "long": 128}


def ensure(test, reason):
    if not test:
        raise ValueError(reason)


def group(data):
    factual = sorted([k for k in data if data[k][0] == "omn"], key=lambda k: (len(data[k][1]), k))
    rows = []
    for key in factual:
        width = len(data[key][1])
        if rows and ((len(rows) + 1) * width > 3980 or width - len(data[rows[0]][1]) > 18):
            yield rows
            rows = []
        rows.append(key)
    if rows:
        yield rows
    for key in sorted(k for k in data if data[k][0] == "long"):
        yield [key]


def uniform(key, idx):
    buf = hashlib.sha256(("white-halo-eval-v1/" + key + "/" + str(idx)).encode("ascii")).digest()
    return ((int.from_bytes(buf[:8], "big") >> 12) + 0.5) / (1 << 52)


def choose(y, keys, pos, widths):
    vals, ids = torch.topk(y, 32, dim=1, sorted=True)
    cdf = (vals.double() * 5.0).softmax(-1).cumsum(-1)
    u = torch.tensor(
        [uniform(k, max(0, pos - w)) for k, w in zip(keys, widths, strict=True)],
        device=y.device,
        dtype=torch.float64,
    )
    idx = (cdf < (u * cdf[:, -1])[:, None]).sum(-1, keepdim=True).clamp(max=31)
    return ids.gather(1, idx).flatten()


def decode(data, keys, depth, step, vote, clock, device="cuda", vocab=200058):
    task = data[keys[0]][0]
    ensure(len(keys) >= 1 and len(set(keys)) == len(keys) and all(data[k][0] == task for k in keys), "keys")
    seq = [data[k][1] for k in keys]
    n = len(seq)
    cap = LIMIT[task]
    widths = [len(q) for q in seq]
    cut = min(widths)
    maxw = max(widths)
    ensure(cut > 0 and maxw * n <= 4096 and maxw - cut <= 18 and depth in (1, 4), "bounds")
    cache = None
    result = {k: {"ids": [], "stop": None, "terminal": None} for k in keys}
    x = torch.tensor([v[:cut] for v in seq], device=device, dtype=torch.long)
    calls = 0
    for pos in range(cut, maxw + cap):
        if calls % 8 == 0 and not clock():
            return None
        z, cache = step(x, cache)
        calls += 1
        ensure(
            z.shape == (n, 1, vocab) and cache.get_seq_length() == pos and len(cache.layers) == 48 + 24 * (depth - 1),
            "positions",
        )
        y = z[:, 0].float()
        proposal = choose(y, keys, pos, widths)
        proposal = torch.where(torch.isfinite(y).all(-1), proposal, torch.full_like(proposal, -1))
        ensure(vote(proposal), "choice disagreement")
        values = proposal.tolist()
        ensure(all(0 <= v < vocab for v in values), "non-finite distribution")
        tail = []
        for k, w, seq_i, token in zip(keys, widths, seq, values, strict=True):
            r = result[k]
            if pos < w:
                ensure(r["stop"] is None and len(r["ids"]) == 0, "early prediction")
                tail.append(seq_i[pos])
            elif r["stop"] is not None:
                tail.append(200006)
            else:
                ensure(pos == w + len(r["ids"]), "missed token")
                if token >= 199999:
                    r["terminal"] = token
                    r["stop"] = "end" if token in (199999, 200006, 200010) else "format_boundary"
                    tail.append(200006)
                else:
                    r["ids"].append(token)
                    if len(r["ids"]) == cap:
                        r["stop"] = "cap"
                    tail.append(token)
        if all(r["stop"] is not None for r in result.values()):
            break
        x = torch.tensor(tail, dtype=torch.long, device=device).unsqueeze(-1)
    ensure(
        all(r["stop"] in ("end", "cap", "format_boundary") and 0 <= len(r["ids"]) <= cap for r in result.values()),
        "incomplete",
    )
    return {"values": result, "calls": calls, "initial": cut, "slots": n * (cut + calls - 1)}
