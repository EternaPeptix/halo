"""Read packed expert slices and verify each base and effective parent matrix."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from layout import RAW, read, require, sha
from safetensors import safe_open


def digest(v):
    require(v.device.type == "cpu" and v.is_contiguous(), "Expected contiguous CPU storage")
    return hashlib.sha256(v.detach().view(torch.uint8).numpy()).hexdigest()


def shard_reader(root, k, n, rank, files):
    f = root / files[k]
    require(f.is_file() and Path(files[k]).name == files[k], "Missing or invalid weight shard")
    with safe_open(str(f), framework="pt", device="cpu") as store:
        if n == 8:
            t = store.get_slice(k)
            require(t.get_shape()[0] == 384, "Expert count")
            x = t[rank * 48 : (rank + 1) * 48]
        else:
            x = store.get_tensor(k)
    require(x.is_contiguous(), "Noncontiguous source")
    return x


def fold(w, a, b):
    require(
        w.dtype == torch.bfloat16 and a.shape[0] == b.shape[1] == 64 and (b.shape[0], a.shape[1]) == w.shape,
        "Wrong scale or shape",
    )
    return (w.float() + 0.5 * (b.float() @ a.float())).to(w.dtype).contiguous()


class Source:
    def __init__(self, root, rank, meta, prior, use_next):
        require(0 <= rank < 8, "Bad rank")
        self.base = Path(root)
        self.rank = rank
        self.layout = read(meta / "layout.json")
        self.refs = read(meta / "mt2-digests.json")
        self.prior = prior
        self.use_next = use_next
        self.fold_map = read(meta / "layers.json")["fold"]
        self.replacements = prior.parent.parent / "wsp-parent.safetensors"
        require(self.layout["config"] == self.refs["config"] == sha(meta / "config.json"), "Config mismatch")
        require(not use_next or self.layout["prior_sha"] == sha(prior), "Parent adapter identity mismatch")
        self.index = read(self.base / "model.safetensors.index.json")["weight_map"]
        require(
            set(self.refs["tensors"]) == {k for k in self.index if k.startswith(RAW)},
            "Base index mismatch",
        )
        self.read = set()
        self.bytes = 0
        self.prior_table = {self.layout["base"][k]: v for k, v in self.layout["prior"].items()}
        self.raw_to_name = {self.layout["base"][k]: k for k in self.layout["prior"]}
        self.corrected = 0
        self.errors = []

    def source(self, k):
        require(k not in self.read, "Repeated tensor request")
        ref = self.refs["tensors"][k]
        hashes = ref["hashes"]
        require(len(hashes) in (1, 8), "Invalid partition")
        x = shard_reader(self.base, k, len(hashes), self.rank, self.index)
        self.read.add(k)
        self.bytes += x.numel() * x.element_size()
        expected = hashes[self.rank if len(hashes) == 8 else 0]
        if k in self.prior_table:
            require(digest(x) == ref["raw"], "Stock parent differs at " + k)
            name = self.raw_to_name[k]
            info = self.fold_map[name]
            require(info["stock"] == k and info["raw"] == ref["raw"], "Fold map changed")
            if not self.use_next:
                expected = ref["raw"]
            elif info["component"] == "common":
                a, b = self.prior_table[k]
                with safe_open(str(self.prior), framework="pt", device="cpu") as f:
                    x = fold(x, f.get_tensor(a), f.get_tensor(b))
                expected = info["runtime"]
            else:
                with safe_open(str(self.replacements), framework="pt", device="cpu") as f:
                    x = f.get_tensor(name)
                expected = info["runtime"]
                self.corrected += 1
        if digest(x) != expected:
            self.errors.append(k)
        return x

    def result(self):
        require(set(self.refs["tensors"]) == self.read, "Incomplete source read")
        return {
            "rank": self.rank,
            "checked": len(self.read),
            "bytes": self.bytes,
            "corrections": self.corrected,
            "wrong": len(self.errors),
            "fold_differences": sum(k in self.prior_table for k in self.errors),
            "names": self.errors,
        }
