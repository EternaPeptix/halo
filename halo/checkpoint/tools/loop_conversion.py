"""Turn an Inkling 2 release into Inkling-2-Mini's looped layout for continued training: the looped config, the source
shards hard-linked, and one new shard holding the message gates and queries at identity (gate projections and queries
zero), so every later pass reproduces the first and the one-pass logits are unchanged. Their names, shapes and dtypes
are read off a ``save_pretrained`` of the looped class, never spelled here."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration

from halo.checkpoint.format import SAFETENSORS_INDEX_FILE, SAFETENSORS_METADATA

logger = logging.getLogger(__name__)

SOURCE_MODEL_TYPE = "inkling2"
MESSAGES_SHARD_FILE = "model-loop-messages.safetensors"
CONVERSION_RECORD_FILE = "loop_conversion.json"
CONFIG_FILE = "config.json"
LOOP_ARCHITECTURE = "Inkling2LoopForConditionalGeneration"
# Copied from the source config exactly as written: the converted class reads none of them, and the load, the lazy
# planner and a later merge do.
VERBATIM_CONFIG_KEYS = ("quantization_config", "mtp_config", "eos_token_id")
_NOT_PASSED_TO_LOOP_CONFIG = frozenset({"model_type", "architectures", "text_config", "vision_config"})
_HASH_CHUNK = 1 << 24
_TORCH_DTYPES = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}
# A layer's four message gates carry three tensors each; the two queries are the release's merged halves.
_GATES_PER_LOOP_LAYER = 4
_TENSORS_PER_LOOP_LAYER = 3 * _GATES_PER_LOOP_LAYER
DOWN_PROJECTION_SUFFIX = "down_weight"
_QUERY_TENSORS = 2

# The layout model keeps the source's hidden size and layer count, which fix every message tensor's name and shape,
# and shrinks everything else so building it costs a fraction of the real model.
_LAYOUT_TEXT_OVERRIDES = {
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 8,
    "swa_num_attention_heads": 2,
    "swa_num_key_value_heads": 1,
    "swa_head_dim": 8,
    "n_routed_experts": 2,
    "num_experts_per_tok": 1,
    "moe_intermediate_size": 8,
    "vocab_size": 16,
    "unpadded_vocab_size": 16,
    "d_rel": 2,
    "rel_extent": 4,
    "sliding_window_size": 4,
}
_LAYOUT_VISION_OVERRIDES = {
    "hidden_size": 16,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "intermediate_size": 32,
    "projection_hidden_dim": 8,
}


@dataclass(frozen=True)
class LoopSpan:
    start: int
    end: int
    passes: int
    gate_rank: int


@dataclass(frozen=True)
class MessageTensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype


def read_json(path: str) -> dict:
    with open(path) as handle:
        return json.load(handle)


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(_HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def reject_unconvertible_source(source_dir: str, output_dir: str, span: LoopSpan) -> None:
    """Raises ``ValueError`` for a source or span the looped class cannot take, and ``FileExistsError`` for an output
    that exists. Reads only the config and the index."""
    config_path = os.path.join(source_dir, CONFIG_FILE)
    if not os.path.isfile(config_path):
        raise ValueError(f"{source_dir} has no {CONFIG_FILE}: point --source at an Inkling 2 release directory.")
    model_type = read_json(config_path).get("model_type")
    if model_type != SOURCE_MODEL_TYPE:
        raise ValueError(
            f"{source_dir} is model_type {model_type!r}; only {SOURCE_MODEL_TYPE!r} releases convert (a looped "
            f"checkpoint already carries its message gates)."
        )
    if not os.path.isfile(os.path.join(source_dir, SAFETENSORS_INDEX_FILE)):
        raise ValueError(
            f"{source_dir} has no {SAFETENSORS_INDEX_FILE}: the converter extends the index and links the shards it "
            f"names, so a single-file checkpoint must be resharded first."
        )
    text = read_json(config_path).get("text_config", {})
    block, depth = text["n_layers_per_attn_res_block"], text["num_hidden_layers"]
    if span.start <= 0:
        raise ValueError(
            f"--start {span.start} must be above 0: layer 0 feeds the first block state every pass reuses."
        )
    if span.start % block or span.end % block:
        raise ValueError(f"--start {span.start} and --end {span.end} must be multiples of the block size {block}.")
    if span.end <= span.start:
        raise ValueError(f"--end {span.end} must be above --start {span.start}.")
    if span.end > depth - block:
        raise ValueError(
            f"--end {span.end} leaves less than one block after the span ({depth} layers, blocks of {block}): "
            f"use --end {depth - block} or lower."
        )
    if span.passes < 1 or span.gate_rank < 1:
        raise ValueError(f"--passes ({span.passes}) and --gate-rank ({span.gate_rank}) must be at least 1.")
    if os.path.exists(output_dir):
        raise FileExistsError(f"{output_dir} exists: the converter writes a new directory and never overwrites one.")


def build_loop_config(source_dir: str, span: LoopSpan) -> dict:
    """The looped ``config.json``: the source's text and vision fields with the loop fields set, and the keys the loop
    class does not model copied back from the source file as written."""
    raw = read_json(os.path.join(source_dir, CONFIG_FILE))
    source = AutoConfig.from_pretrained(source_dir)
    text = source.text_config.to_dict()
    vision = source.vision_config.to_dict()
    text.pop("model_type", None)
    vision.pop("model_type", None)
    text.update(
        loop_layer_index_start=span.start,
        loop_layer_index_end=span.end,
        loop_num_passes=span.passes,
        loop_gate_rank=span.gate_rank,
    )
    vision["text_hidden_size"] = text["hidden_size"]
    passed = {
        key: value for key, value in raw.items() if key not in _NOT_PASSED_TO_LOOP_CONFIG | set(VERBATIM_CONFIG_KEYS)
    }
    passed.pop("transformers_version", None)
    config = Inkling2LoopConfig(text_config=text, vision_config=vision, **passed)
    converted = json.loads(config.to_json_string(use_diff=False))
    converted["architectures"] = [LOOP_ARCHITECTURE]
    for key in VERBATIM_CONFIG_KEYS:
        if key in raw:
            converted[key] = raw[key]
    return converted


def read_message_layout(source_dir: str, span: LoopSpan, source_keys: set[str]) -> list[MessageTensorSpec]:
    """The tensors a looped save holds beyond the source's keys, read from the headers of ``save_pretrained`` of a
    small looped model with the source's hidden size, layer count and span, at the source's dtype."""
    source = AutoConfig.from_pretrained(source_dir)
    text = {
        **source.text_config.to_dict(),
        **_LAYOUT_TEXT_OVERRIDES,
        "loop_layer_index_start": span.start,
        "loop_layer_index_end": span.end,
        "loop_num_passes": span.passes,
        "loop_gate_rank": span.gate_rank,
    }
    vision = {**source.vision_config.to_dict(), **_LAYOUT_VISION_OVERRIDES, "text_hidden_size": text["hidden_size"]}
    text.pop("model_type", None)
    vision.pop("model_type", None)
    dtype = source.dtype if isinstance(source.dtype, torch.dtype) else torch.bfloat16
    model = Inkling2LoopForConditionalGeneration._from_config(
        Inkling2LoopConfig(text_config=text, vision_config=vision), dtype=dtype
    )
    with tempfile.TemporaryDirectory(prefix="loop-layout-") as scratch:
        model.save_pretrained(scratch)
        del model
        specs = []
        for name in sorted(os.listdir(scratch)):
            if not name.endswith(".safetensors"):
                continue
            with safe_open(os.path.join(scratch, name), framework="pt") as handle:
                for key in handle.keys():  # noqa: SIM118 - not a mapping
                    if key in source_keys:
                        continue
                    piece = handle.get_slice(key)
                    specs.append(MessageTensorSpec(key, tuple(piece.get_shape()), _TORCH_DTYPES[piece.get_dtype()]))
    expected = _TENSORS_PER_LOOP_LAYER * (span.end - span.start) + _QUERY_TENSORS
    if len(specs) != expected:
        raise RuntimeError(
            f"A looped save of this span holds {len(specs)} tensors beyond the source's keys, not {expected} "
            f"({_TENSORS_PER_LOOP_LAYER} per looped layer and {_QUERY_TENSORS} queries): the source's key names "
            f"differ from the looped class's, so the layout cannot be read off its save."
        )
    return sorted(specs, key=lambda spec: spec.name)


def build_identity_messages(specs: list[MessageTensorSpec], seed: int, init_std: float) -> dict[str, torch.Tensor]:
    """Zero for every message tensor except the ``down`` projections, which draw from ``N(0, init_std^2)`` on CPU with
    ``Generator.manual_seed(seed + i)`` for the tensor's ``i`` in sorted name order. The forget and message gate
    projections and the queries at zero make each gate's output its hidden input and leave no message in later passes."""
    tensors = {}
    for index, spec in enumerate(specs):
        if spec.name.endswith(DOWN_PROJECTION_SUFFIX):
            generator = torch.Generator().manual_seed(seed + index)
            tensors[spec.name] = (torch.randn(spec.shape, generator=generator) * init_std).to(spec.dtype)
        else:
            tensors[spec.name] = torch.zeros(spec.shape, dtype=spec.dtype)
    drawn = sum(name.endswith(DOWN_PROJECTION_SUFFIX) for name in tensors)
    if drawn != _GATES_PER_LOOP_LAYER * ((len(specs) - _QUERY_TENSORS) // _TENSORS_PER_LOOP_LAYER):
        raise RuntimeError(
            f"{drawn} of the message tensors are down projections, not one per gate: a zero down projection would "
            f"pass no gradient to its gate, so the looped class's key names no longer match {DOWN_PROJECTION_SUFFIX!r}."
        )
    return tensors


def link_file(source: str, destination: str) -> None:
    """Hard link; a symlink only across filesystems. Never a copy."""
    try:
        os.link(source, destination)
    except OSError as error:
        if error.errno != 18:  # EXDEV
            raise
        os.symlink(os.path.abspath(source), destination)


def carry_source_files(source_dir: str, output_dir: str) -> list[str]:
    """Link every weight file, copy every other file but the config and the index; returns the linked names."""
    linked = []
    for name in sorted(os.listdir(source_dir)):
        path = os.path.join(source_dir, name)
        if not os.path.isfile(path) or name in (CONFIG_FILE, SAFETENSORS_INDEX_FILE):
            continue
        if name.endswith(".safetensors"):
            link_file(path, os.path.join(output_dir, name))
            linked.append(name)
        else:
            shutil.copy2(path, os.path.join(output_dir, name))
    return linked


def convert_inkling2_to_loop(source_dir: str, output_dir: str, span: LoopSpan, *, seed: int) -> dict:
    """Write the looped checkpoint to the new ``output_dir`` and return its provenance record (also written as
    ``loop_conversion.json``). Raises on a source the looped class cannot take or an output that exists."""
    reject_unconvertible_source(source_dir, output_dir, span)
    index = read_json(os.path.join(source_dir, SAFETENSORS_INDEX_FILE))
    specs = read_message_layout(source_dir, span, set(index["weight_map"]))
    init_std = AutoConfig.from_pretrained(source_dir).text_config.initializer_range
    messages = build_identity_messages(specs, seed, init_std)

    os.makedirs(output_dir)
    linked = carry_source_files(source_dir, output_dir)
    save_file(messages, os.path.join(output_dir, MESSAGES_SHARD_FILE), metadata=SAFETENSORS_METADATA)

    merged_map = {**index["weight_map"], **dict.fromkeys(messages, MESSAGES_SHARD_FILE)}
    new_bytes = sum(tensor.numel() * tensor.element_size() for tensor in messages.values())
    merged = {
        "metadata": {
            **index.get("metadata", {}),
            "total_size": index.get("metadata", {}).get("total_size", 0) + new_bytes,
        },
        "weight_map": merged_map,
    }
    with open(os.path.join(output_dir, SAFETENSORS_INDEX_FILE), "w") as handle:
        json.dump(merged, handle, indent=2)
    with open(os.path.join(output_dir, CONFIG_FILE), "w") as handle:
        json.dump(build_loop_config(source_dir, span), handle, indent=2)

    record = {
        "source": os.path.abspath(source_dir),
        "source_config_sha256": file_sha256(os.path.join(source_dir, CONFIG_FILE)),
        "source_index_sha256": file_sha256(os.path.join(source_dir, SAFETENSORS_INDEX_FILE)),
        "loop_layer_index_start": span.start,
        "loop_layer_index_end": span.end,
        "loop_num_passes": span.passes,
        "loop_gate_rank": span.gate_rank,
        "seed": seed,
        "linked_files": linked,
        "message_shard": MESSAGES_SHARD_FILE,
        "tensors": {
            name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "sha256": tensor_sha256(tensor)}
            for name, tensor in messages.items()
        },
    }
    with open(os.path.join(output_dir, CONVERSION_RECORD_FILE), "w") as handle:
        json.dump(record, handle, indent=2)
    logger.info(f"Wrote {len(messages)} message tensors and linked {len(linked)} source files into {output_dir}")
    return record
