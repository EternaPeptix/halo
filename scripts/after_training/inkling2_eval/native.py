"""Four-pass text inference or an isolated one-pass base, with 48 experts per rank."""

from __future__ import annotations

import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from kernel import Bank, LocalExperts
from layout import read, require
from reader import Source
from safetensors import safe_open
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM
from white_pair import shapes


class AttentionDelta(nn.Module):
    def __init__(self, base, a, b):
        super().__init__()
        require(
            a.dtype == b.dtype == torch.bfloat16
            and (b.shape[0], a.shape[1]) == base.weight.shape
            and b.shape[1] == a.shape[0] == 16,
            "Attention geometry",
        )
        self.base = base
        self.register_buffer("a", a, persistent=False)
        self.register_buffer("b", b, persistent=False)

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        y = self.base(x)
        return y + 2.0 * F.linear(F.linear(x.to(self.a.dtype), self.a), self.b).to(y.dtype)


class Stable(nn.Module):
    def __init__(self, gate):
        super().__init__()
        self.base = gate

    def forward(self, x):
        b = self.base
        logits = F.linear(x.float().view(-1, b.hidden_dim), b.weight.float())
        p = b.score_fn(logits)
        ids = torch.argsort(p + b.e_score_correction_bias, dim=-1, descending=True, stable=True)[
            :, : b.top_k
        ].contiguous()
        probs = p.gather(1, ids)
        return logits, probs / (probs.sum(dim=1, keepdim=True) + 1e-20) * b.routed_scaling_factor, ids


class Slices:
    def __init__(self, folder, rank, use_next):
        self.path = folder / "native" / "adapter_model.safetensors"
        self.rank = rank
        self.seen = set()
        self.use_next = use_next
        if not use_next:
            self.shapes = shapes()

    def read(self, key, device):
        require(key not in self.seen, "Duplicate learned tensor")
        if not self.use_next:
            self.seen.add(key)
            return torch.zeros(self.shapes[key], device=device, dtype=torch.bfloat16)
        with safe_open(str(self.path), framework="pt", device="cpu") as f:
            sl = f.get_slice(key)
            if ".mlp.experts." in key:
                require(sl.get_shape()[0] == 384, "Wrong expert axis")
                v = sl[self.rank * 48 : (self.rank + 1) * 48]
            else:
                v = f.get_tensor(key)
            require(v.dtype == torch.bfloat16 and v.is_contiguous(), "Native tensor layout")
            self.seen.add(key)
            return v.to(device)


def instantiate(config, passes):
    require(passes in range(1, 5), "Pass count must be 1..4")
    cfg = Inkling2LoopTextConfig.from_dict(config["text_config"])
    require(
        (
            cfg.num_hidden_layers,
            cfg.loop_layer_index_start,
            cfg.loop_layer_index_end,
            cfg.num_experts_per_tok,
            cfg.n_routed_experts,
            cfg.moe_intermediate_size,
        )
        == (48, 12, 36, 8, 384, 2304),
        "Incompatible checkpoint",
    )
    cfg.loop_num_passes = passes
    cfg._attn_implementation = "eager"
    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("meta"):
            m = Inkling2LoopForCausalLM(cfg)
    finally:
        torch.set_default_dtype(old)
    return m.eval()


def install(m, key, value, device):
    name, leaf = key.rsplit(".", 1)
    layer = m.get_submodule(name)
    old = getattr(layer, leaf)
    if key == "lm_head.weight":
        value = value[: old.shape[0]]
    require(old.is_meta and old.shape == value.shape, "Incompatible weight " + key)
    v = value.to(device=device, dtype=old.dtype).contiguous()
    if leaf in layer._parameters:
        setattr(layer, leaf, nn.Parameter(v, requires_grad=False))
    elif leaf in layer._buffers:
        layer._buffers[leaf] = v
    else:
        raise ValueError("Unbound weight")


def expert(src, ckpt, name, device):
    table = src.layout
    k, fmt = table["experts"][name]
    q = src.source(k).to(device)
    scale = src.source(k + "_scale").to(device)
    outer = None
    if fmt == "nvfp4":
        outer = (src.source(k + "_amax").float() / src.source(k + "_outer_scale_denominator").float()).to(device)
    a, b = (ckpt.read(n, device) for n in table["factors"][name])
    return Bank(q, scale, outer, a, b).validate()


@torch.no_grad()
def load(rank, world, root, assets, kit, use_next=True, device="cuda"):
    start = time.monotonic()
    require(world == 8 and 0 <= rank < 8, "Eight ranks required")
    passes = 4 if use_next else 1
    ckpt = Slices(assets, rank, use_next)
    src = Source(root, rank, kit, assets / "common" / "adapter_model.safetensors", use_next)
    table = src.layout
    m = instantiate(read(kit / "config.json"), passes)
    require(
        {k: [str(v.dtype), list(v.shape)] for k, v in m.state_dict().items()} == table["template"],
        "Model or dtype changed",
    )
    for key, raw in sorted(table["base"].items(), key=lambda row: (src.index[row[1]], row[1])):
        install(m, key, src.source(raw), device)
    for key, k in table["messages"].items():
        install(m, key, ckpt.read(k, device), device)
    for key, pair in table["attention"].items():
        linear = key.removesuffix(".weight")
        mod = m.get_submodule(linear)
        a, b = [ckpt.read(x, device) for x in pair]
        m.set_submodule(linear, AttentionDelta(mod, a, b), strict=True)
    print("Dense materialized", rank, round(time.monotonic() - start, 2), flush=True)
    for i, layer in enumerate(m.model.layers):
        prefix = f"model.layers.{i}.mlp.experts."
        first = expert(src, ckpt, prefix + "gate_up_proj", device)
        second = expert(src, ckpt, prefix + "down_proj", device)
        layer.mlp.gate = Stable(layer.mlp.gate)
        layer.mlp.experts = LocalExperts(first, second, layer.mlp.experts.act_fn, rank, world)
        if (i + 1) % 12 == 0:
            print("Bound", rank, i + 1, round(time.monotonic() - start, 2), flush=True)
    status = src.result()
    require(status["corrections"] == (8 if use_next else 0), "Bad parent replacement count")
    require(status["wrong"] == 0 and len(ckpt.seen) == 961, "Weight verification failed")
    require(
        not any(x.is_meta or x.device.type != "cuda" for x in [*m.parameters(), *m.buffers()]),
        "Uninitialized tensor",
    )
    require(
        sum(isinstance(x, AttentionDelta) for x in m.modules()) == 240
        and sum(isinstance(x, LocalExperts) for x in m.modules()) == 48,
        "Not all learned paths were bound",
    )
    report = {
        "rank": rank,
        "raw": status["checked"],
        "bytes": status["bytes"],
        "learned": len(ckpt.seen),
        "load_seconds": round(time.monotonic() - start, 3),
        "allocated": torch.cuda.memory_allocated(),
        "reserved": torch.cuda.memory_reserved(),
        "gpu": torch.cuda.get_device_name(),
    }
    return m.eval(), report


@torch.inference_mode()
def forward(m, ids, cache=None, keep=1, cache_on=False):
    require(ids.ndim == 2 and ids.size(1) > 0 and ids.numel() <= 4096, "Reference forward size")
    require(cache is None or cache_on, "Cache contract")
    result = m(input_ids=ids, cache=cache, use_cache=cache_on, logits_to_keep=keep, return_dict=True)
    return result.logits, result.cache
