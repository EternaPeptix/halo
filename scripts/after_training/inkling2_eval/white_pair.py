"""Validate each installed EP8 component and recover stock in the same worker."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch
from layout import read, require
from reader import digest, shard_reader

KIT = Path(__file__).resolve().parent
RAW_FOLD = "3e8869ac13b99adf1b1406e497bb1427a06684fb272bf1ce582bd9b19b384e42"


def root_digest(hashes):
    b = (json.dumps(hashes, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n").encode(
        "ascii"
    )
    return hashlib.sha256(b).hexdigest()


def shapes():
    """Infer zero-delta shapes for Base without opening or loading any learned weights."""
    result = {}
    for item in read(KIT / "layers.json")["loop"].values():
        dims = item["shape"]
        keys = item["source"]
        if item["kind"] == "messages":
            result[keys] = dims
        elif item["kind"] == "attention":
            out, width = dims
            result[keys[0]] = [16, width]
            result[keys[1]] = [out, 16]
        else:
            e, out, width = dims
            require(e == 384 and item["kind"] == "factors", "Unexpected expert type")
            result[keys[0]] = [48, width, 16]
            result[keys[1]] = [48, 16, out]
    require(len(result) == 961, "Wrong number of component shapes")
    return result


def bindings(m, layout):
    values = {}
    for name, key in layout["messages"].items():
        stem, attr = name.rsplit(".", 1)
        values[key] = getattr(m.get_submodule(stem), attr)
    for name, (a, b) in layout["attention"].items():
        layer = m.get_submodule(name.removesuffix(".weight"))
        values[a], values[b] = layer.a, layer.b
    for name, (a, b) in layout["factors"].items():
        stem, block = name.rsplit(".", 1)
        require(block in {"gate_up_proj", "down_proj"}, "Unknown projection")
        bank = getattr(m.get_submodule(stem), "first" if block == "gate_up_proj" else "second")
        values[a], values[b] = bank.a, bank.b
    require(len(values) == 961, "Incomplete native tensor table")
    return values


@torch.no_grad()
def check_installation(m, rank, *, is_next):
    start = time.monotonic()
    layers = read(KIT / "layers.json")
    layout = read(KIT / "layout.json")
    actual = {}
    for name, ref in layers["fold"].items():
        value = m.get_submodule(name.removesuffix(".weight")).weight
        require(value.dtype == torch.bfloat16 and list(value.shape) == ref["shape"], "Unexpected parent shape")
        actual[name] = digest(value.detach().cpu().contiguous())
        require(actual[name] == ref["runtime" if is_next else "raw"], "Wrong loaded matrix at " + name)
    fingerprint = root_digest(actual)
    expected = read(KIT / "expected.json")["effective_fold"] if is_next else RAW_FOLD
    require(fingerprint == expected and len(actual) == 288, "Wrong installed parent")
    values = bindings(m, layout)
    if is_next:
        ref = read(KIT / "readback.json")
        groups = [{}, {}]
        for name, v in values.items():
            groups[int(".mlp.experts." in name)][name] = digest(v.detach().cpu().contiguous())
        ids = [root_digest(g) for g in groups]
        require(
            [len(g) for g in groups] == [769, 192] and ids == [ref["common"], ref["ranks"][rank]],
            "Native tensor readback differs from the verified merge",
        )
    else:
        require(
            not torch.stack([torch.any(v != 0) for v in values.values()]).any().item(),
            "Learned values present in Base",
        )
        ids = []
    return {"parent": fingerprint, "learned": ids, "rank": rank, "seconds": round(time.monotonic() - start, 3)}


@torch.no_grad()
def restore_base(m, base, rank):
    """Replace all changed matrices from stock, never by subtracting a delta from a rounded weight."""
    start = time.monotonic()
    layout = read(KIT / "layout.json")
    entries = read(KIT / "layers.json")["fold"]
    idx = read(base / "model.safetensors.index.json")["weight_map"]
    size = 0
    for name, meta in sorted(entries.items(), key=lambda pair: (idx[pair[1]["stock"]], pair[1]["stock"])):
        value = shard_reader(base, meta["stock"], 1, rank, idx)
        dst = m.get_submodule(name.removesuffix(".weight")).weight
        require(
            value.dtype == dst.dtype == torch.bfloat16 and value.shape == dst.shape and digest(value) == meta["raw"],
            "Unexpected stock projection",
        )
        dst.copy_(value)
        size += value.numel() * value.element_size()
    require(len(entries) == 288 and size == 9399435264, "Incomplete raw restore")
    for tensor in bindings(m, layout).values():
        tensor.zero_()
    m.config.loop_num_passes = m.model.config.loop_num_passes = 1
    return {"reloaded": len(entries), "bytes": size, "seconds": round(time.monotonic() - start, 3)}


def guard_base(m):
    def wrong_depth(*_):
        raise RuntimeError("Cross-pass message used in Base")

    gates = [
        getattr(m.model.layers[i], stem + "_message_gate") for i in range(12, 36) for stem in ("q", "k", "v", "mlp")
    ]
    require(len(set(map(id, gates))) == 96, "Expected 96 message gates")
    return [g.register_forward_pre_hook(wrong_depth) for g in gates]


@torch.inference_mode()
def check_cache(m, depth, step, agreed, forward):
    ids = read(KIT / "readback.json")["cache_reference"]
    cache = None
    checks = []
    for pos in range(3):
        x = torch.tensor([ids], dtype=torch.long, device="cuda")
        direct, _ = forward(m, x)
        cached, cache = step(x if not pos else x[:, -1:].contiguous(), cache)
        require(
            cache.get_seq_length() == len(ids) and len(cache.layers) == 48 + 24 * (depth - 1),
            "Cache geometry",
        )
        y = direct[0, -1].float().log_softmax(-1)
        z = cached[0, -1].float().log_softmax(-1)
        winner = z.argmax()
        require(agreed(winner.view(1)), "Rank disagreement in cache check")
        tv = float((z.exp() - y.exp()).abs().sum() * 0.5)
        regret = float(y.max() - y[winner])
        require(0 <= tv < 0.035 and 0 <= regret < 0.08, "Cache diverged from full forward")
        checks.append({"tv": tv, "regret": regret, "top_match": bool(y.argmax() == winner)})
        ids.append(int(winner))
    return checks
