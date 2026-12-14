#!/usr/bin/env python3
"""Parallel multi-server on-policy RAFT trajectory harvester for Inkling-2 on Cobalt CTF."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import logging
import os
import random
import re
import signal
import statistics
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from halo.data.conversation import parse_tool_call_arguments
from halo.environments.registry import build_environment
from halo.environments.rollout_config import VALID_REASONING_EFFORTS
from halo.environments.tasks.cobalt_ctf import (
    ENV_SEED_RANGES,
    SEALED_MCC_HOLDOUT_ENVS,
    scrub_host_paths,
)
from scripts.before_training.trajectory_files import save_text_atomic
from scripts.before_training.trajectory_red_flags import hard_flags, reasoning_style, reference_mention

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HOLDOUT_PATHS = (
    "competition/data/cobalt_mcc_eval_holdout.jsonl",
    "competition/data/cobalt_heldout_factors_eval.jsonl",
)

_TOK_WORD_RE = re.compile(r"[a-z0-9_]+")
_THOUGHT_TAG_RE = re.compile(r"<\|thought\|>(.*?)(?:</\|thought\|>|<\|end_thought\|>|<\|end_message\|>)", re.S)
_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.S)
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_SPECIAL_TAG_LEAK_RE = re.compile(r"<\|[^>]+?\|>|<think>|</think>|<tool_call>|</tool_call>", re.I)
_CJK_LEAK_RE = re.compile(
    r"[\u2e80-\u2eff\u2f00-\u2fdf\u3000-\u303f\u3040-\u30ff\u3100-\u312f"
    r"\u3200-\u32ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff01-\uff60\uffe0-\uffe6]"
)
_HOST_PATH_LEAK_RE = re.compile(r"(?:/Users/|(?:/private)?/var/folders/)")
_PHANTOM_NUDGE_LEAK_RE = re.compile(
    r"(?:the\s+)?user\s+(?:explicitly\s+)?(?:says|asks(?:\s+to)?)\s*[\"']?call\s+a\s+tool",
    re.I,
)
_PERSONA_LEAK_RE = re.compile(
    r"\b(?:kimi|moonshot|glm-5(?:\.4)?|zhipu|ergo-1(?:\.0)?|amazon\s+ergo|deepseek|"
    r"qwen4?(?:-max)?|alibaba\s+cloud|tongyi|step-5|stepfun|nemotron|nvidia|muse\s+spark|"
    r"claude|anthropic|chatgpt|gpt-4)\b",
    re.I,
)
_V44_V49_RE = re.compile(r"(?:^|_)v4[4-9](?:_|$)")
_V42_V43_RE = re.compile(r"(?:^|_)v4[23](?:_|$)")
_RETRYABLE_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})

_SEED_SCHEME = "base+prompt_idx*1000000+attempt_idx*1000+turn"
_SEED_PROMPT_LIMIT = 1_000_000
_SEED_ATTEMPT_LIMIT = 1_000  # also the per-attempt turn limit: the stride between consecutive attempts
_INT63_MAX = 2**63 - 1

_JOURNAL_VERSION = 1
DEFAULT_REQUEST_TIMEOUT = 300.0
SELECTION_MODES = ("median", "shortest", "efficient", "reasoned")
_ROW_HEADER = "header"
_ROW_ATTEMPT = "attempt"
_STATUS_COMPLETED = "completed"
_REASON_EPISODE_TOKEN_BUDGET = "episode_token_budget"
_REASON_EPISODE_PROMPT_BUDGET = "episode_prompt_budget"
_LENGTH_PADS = ("\n", "\n\n", " \n", "\n \n", "\n\n\n")
_LENGTH_CHECK_MAX_CONSECUTIVE_ERRORS = 3
_LENGTH_STAT_NAMES = ("length_checks", "length_pads", "length_pad_failed", "length_pad_skipped", "length_check_errors")
CACHE_SALT_MODES = ("none", "request", "retry", "episode")
_REASON_REPETITION_STOP = "repetition_stop"
_FINISH_REPETITION = "repetition"
_RESUME_UNCHECKED_HEADER_FIELDS = (
    "request_timeout",
    "max_episode_completion_tokens",
    "max_episode_prompt_tokens",
    "repetition_min_count",
    "repetition_max_pattern_size",
    "cache_salt_mode",
    "repetition_retries",
    "avoid_prompt_token_multiple",
    "red_flag_gates",
    "hints_file",
    "history_reasoning",
)
HISTORY_REASONING_MODES = ("strip", "keep")
_HISTORY_REASONING_FIELD = "reasoning"
_STATUS_SERVER_ERROR = "server_error"
_ACCEPTED_CANDIDATE = "accepted_candidate"
_REASON_REFERENCE_MENTION = "reference_mention"
_HINTED_SOURCE = "inkling_hinted_resolve"
_ATTEMPT_KEY_FIELDS = ("env_name", "seed", "attempt_idx", "model_name")
_SELECTION_HEADER_FIELDS = ("version", "seed_scheme", "selected_prompts_sha256", "served_model_names")

_TRAIN_DOMAIN_BY_ENV: dict[str, str] = {
    "elf_re_exploit_v40_lab": "cybersecurity",
    "arvo_patch_verify_lab": "cybersecurity",
    "evm_foundry_poc_and_patch_lab": "cybersecurity",
    "evm_multifile_repo_triage_and_poc_v41": "cybersecurity",
    "zk_circuit_witness_forge_lab": "cryptography",
    "crypto_real_attack_python_lab": "cryptography",
    "lean4_real_proof_v40_lab": "mathematics",
    "protocol_fiat_shamir_and_merkle_soundness_v41": "cryptography",
    "causal_consistency_lifetime_v42_lab": "firmware_systems",
    "effect_contract_prereq_planner_v42_lab": "firmware_systems",
    "causal_probe_instrument_diagnosis_v42_lab": "firmware_systems",
    "representation_discovery_cert_v43_lab": "cryptography",
    "noise_information_transport_v43_lab": "cryptography",
    "recursive_decomp_parameter_tradeoff_v43_lab": "cryptography",
    "relational_quantity_invariant_v44_lab": "firmware_systems",
    "partition_equivalence_metamorphic_v44_lab": "firmware_systems",
    "cross_layer_contract_reachability_v44_lab": "cybersecurity",
    "error_path_state_ownership_v44_lab": "firmware_systems",
    "harness_oracle_complete_repair_v44_lab": "cybersecurity",
    "net_service_pwn_chain_v45_lab": "cybersecurity",
    "probability_stochastic_exact_v45_lab": "mathematics",
    "threshold_mpc_secret_sharing_v45_lab": "cryptography",
    "symbolic_protocol_dolev_yao_v45_lab": "cryptography",
    "numerical_error_certification_v46_lab": "mathematics",
    "fhe_noise_budget_parameters_v46_lab": "cryptography",
    "cache_sidechannel_spy_schedule_v46_lab": "cybersecurity",
    "container_isolation_escape_v46_lab": "cybersecurity",
    "sat_smt_certificate_v46_lab": "mathematics",
    "pake_password_auth_v47_lab": "cryptography",
    "secure_messaging_ratchet_v47_lab": "cryptography",
    "complex_analysis_residues_v47_lab": "mathematics",
    "simplicial_homology_v47_lab": "mathematics",
    "logic_contract_witness_v49_lab": "firmware_systems",
    "composed_contract_variation_v49_lab": "firmware_systems",
    "invariant_metamorphic_dsl_v49_lab": "mathematics",
    "causal_minimal_counterfactual_v49_lab": "cybersecurity",
}


def sha256_norm(text: str) -> str:
    """Return a whitespace-normalized, lowercased SHA-256 hex digest."""
    norm = re.sub(r"\s+", " ", (text or "").strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def iter_13gram_hashes(text: str) -> set[str]:
    """Return 16-hex-char SHA-256 prefixes for every word 13-gram in ``text``."""
    words = _TOK_WORD_RE.findall((text or "").lower())
    if len(words) < 13:
        return set()
    return {
        hashlib.sha256(" ".join(words[i : i + 13]).encode("utf-8")).hexdigest()[:16] for i in range(len(words) - 12)
    }


def strip_tool_interface(prompt_text: str) -> str:
    """Extract the task body preceding Cobalt's appended tool interface block."""
    return (prompt_text or "").split("\n\n--- LAB TOOL INTERFACE ---")[0]


def row_text(row: dict[str, Any]) -> str:
    """Flatten prompt, assistant reasoning/content, tool calls, and tool responses into one text blob."""
    chunks: list[str] = []
    if isinstance(row.get("prompt"), str):
        chunks.append(row["prompt"])
    for msg in row.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        for key in ("reasoning_content", "thinking", "content"):
            if msg.get(key):
                chunks.append(str(msg[key]))
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {}) if isinstance(tc, dict) else {}
            if fn.get("arguments"):
                chunks.append(str(fn["arguments"]))
    return "\n".join(chunks)


def message_dedup_hash(row: dict[str, Any]) -> str:
    """Compute a canonical deduplication hash from the prompt body and full assistant/tool trajectory."""
    msgs = row.get("messages") or []
    prompt_body = ""
    if isinstance(row.get("prompt"), str) and row["prompt"].strip():
        prompt_body = strip_tool_interface(row["prompt"])
    else:
        for msg in msgs:
            if isinstance(msg, dict) and msg.get("role") == "user":
                prompt_body = strip_tool_interface(str(msg.get("content") or ""))
                break

    action_parts: list[str] = []
    for msg in msgs:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "")
        if role not in ("assistant", "tool"):
            continue
        action_parts.append(role)
        action_parts.append(str(msg.get("content") or ""))
        rc = msg.get("reasoning_content") or msg.get("thinking") or ""
        if rc:
            action_parts.append(str(rc))
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {}) if isinstance(tc, dict) else {}
            action_parts.append(f"{fn.get('name', '')}:{fn.get('arguments', '')}")
    return sha256_norm(f"{prompt_body}\n||\n" + "\n".join(action_parts))


def resolve_holdout_path(raw_path: str) -> Path:
    """Resolve a holdout path from cwd or relative to the Halo repository root."""
    cand = Path(raw_path).expanduser()
    if cand.is_file():
        return cand
    repo_cand = _REPO_ROOT / raw_path
    if repo_cand.is_file():
        return repo_cand
    raise FileNotFoundError(f"Holdout file not found: {raw_path}")


@dataclass
class HoldoutIndex:
    """Decontamination index across sealed holdout environments and +9000 held-out factor evals."""

    strict_13grams: set[str] = field(default_factory=set)
    factor_non_boiler_13grams: set[str] = field(default_factory=set)
    exact_prompt_sha256: set[str] = field(default_factory=set)
    holdout_pairs: set[tuple[str, int]] = field(default_factory=set)
    sealed_envs: set[str] = field(default_factory=lambda: set(SEALED_MCC_HOLDOUT_ENVS))

    @classmethod
    def from_paths(cls, paths: list[Path]) -> HoldoutIndex:
        """Build a decontamination index from one or more holdout JSONL files."""
        strict_grams: set[str] = set()
        exact_hashes: set[str] = set()
        holdout_pairs: set[tuple[str, int]] = set()
        sealed_envs = set(SEALED_MCC_HOLDOUT_ENVS)
        factor_counts_by_env: dict[str, Counter[str]] = defaultdict(Counter)

        for path in paths:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                env_name = str(row.get("env_name") or "").strip()
                seed_raw = row.get("seed")
                seed_int = _parse_seed_int(seed_raw)
                if env_name and seed_int is not None:
                    holdout_pairs.add((env_name, seed_int))

                body = strip_tool_interface(str(row.get("prompt") or ""))
                if body.strip():
                    exact_hashes.add(sha256_norm(body))
                full_text = body
                if row.get("messages"):
                    full_text = f"{body}\n{row_text(row)}"

                grams = iter_13gram_hashes(full_text)
                is_factor_split = bool(env_name and seed_int is not None and (seed_int % 10000) >= 9000)
                if is_factor_split and env_name not in sealed_envs:
                    # For same-env +9000 factor splits, shared env.reset() instructions repeat across seeds,
                    # whereas instance-specific 13-grams occur only in individual items (< 2 occurrences).
                    for g in grams:
                        factor_counts_by_env[env_name][g] += 1
                else:
                    if env_name:
                        sealed_envs.add(env_name)
                    strict_grams.update(grams)

        factor_non_boiler: set[str] = set()
        for counts in factor_counts_by_env.values():
            factor_non_boiler.update(g for g, count in counts.items() if count < 2)

        return cls(
            strict_13grams=strict_grams,
            factor_non_boiler_13grams=factor_non_boiler,
            exact_prompt_sha256=exact_hashes,
            holdout_pairs=holdout_pairs,
            sealed_envs=sealed_envs,
        )

    def is_prompt_contaminated(self, item: dict[str, Any]) -> str | None:
        """Return a rejection reason if a prompt item violates seed or holdout decontamination, else None."""
        env_name = str(item.get("env_name") or "").strip()
        if not env_name:
            return "missing_env_name"
        if env_name in self.sealed_envs:
            return "sealed_holdout_env"
        seed_int = _parse_seed_int(item.get("seed"))
        if seed_int is None:
            return "invalid_or_missing_seed"
        if (seed_int % 10000) >= 9000:
            return "seed_mod_10000_ge_9000"
        if env_name in ENV_SEED_RANGES:
            lo, _ = ENV_SEED_RANGES[env_name]
            if seed_int >= lo + 9000:
                return "seed_in_9000_holdout_band"
        if (env_name, seed_int) in self.holdout_pairs:
            return "exact_holdout_env_seed"

        body = strip_tool_interface(str(item.get("prompt") or ""))
        if body.strip() and sha256_norm(body) in self.exact_prompt_sha256:
            return "exact_holdout_prompt_match"
        grams = iter_13gram_hashes(body)
        if grams & (self.strict_13grams | self.factor_non_boiler_13grams):
            return "holdout_13gram_overlap"
        return None

    def is_text_contaminated(self, text: str) -> bool:
        """Return True if candidate trajectory text has any holdout 13-gram or exact body overlap."""
        if not text:
            return False
        if sha256_norm(strip_tool_interface(text)) in self.exact_prompt_sha256:
            return True
        grams = iter_13gram_hashes(text)
        return bool(grams & (self.strict_13grams | self.factor_non_boiler_13grams))


def _parse_seed_int(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    s = str(raw).strip()
    if s.lstrip("-").isdigit():
        return int(s)
    return None


def env_priority_tier(env_name: str) -> int:
    """Rank environments: 0 for v44-v49, 1 for v42-v43, 2 for earlier/other labs."""
    if _V44_V49_RE.search(env_name):
        return 0
    if _V42_V43_RE.search(env_name):
        return 1
    return 2


def select_prompts(
    prompts: list[dict[str, Any]],
    holdout_index: HoldoutIndex,
    *,
    max_prompts: int = 120,
    seed: int = 20261203,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Filter decontaminated prompts and perform stratified selection prioritizing v44-v49 & v42-v43."""
    rejected: Counter[str] = Counter()
    by_tier_env: dict[int, dict[str, list[dict[str, Any]]]] = {
        0: defaultdict(list),
        1: defaultdict(list),
        2: defaultdict(list),
    }
    seen_pairs: set[tuple[str, int]] = set()

    for item in prompts:
        reason = holdout_index.is_prompt_contaminated(item)
        if reason is not None:
            rejected[reason] += 1
            continue
        blob = json.dumps(item, ensure_ascii=False)
        if _CJK_LEAK_RE.search(blob):
            rejected["prompt_cjk_leak"] += 1
            continue
        if _HOST_PATH_LEAK_RE.search(blob):
            rejected["prompt_host_path_leak"] += 1
            continue
        env_name = str(item["env_name"])
        seed_int = int(_parse_seed_int(item["seed"]))  # type: ignore[arg-type]
        if (env_name, seed_int) in seen_pairs:
            rejected["duplicate_prompt_env_seed"] += 1
            continue
        seen_pairs.add((env_name, seed_int))
        tier = env_priority_tier(env_name)
        by_tier_env[tier][env_name].append(item)

    rng = random.Random(seed)
    tier_streams: dict[int, list[dict[str, Any]]] = {}
    for tier in (0, 1, 2):
        env_map = by_tier_env[tier]
        env_names = sorted(env_map.keys())
        for name in env_names:
            rng.shuffle(env_map[name])
        stream: list[dict[str, Any]] = []
        idx_map = dict.fromkeys(env_names, 0)
        while True:
            progressed = False
            for name in env_names:
                pos = idx_map[name]
                if pos < len(env_map[name]):
                    stream.append(env_map[name][pos])
                    idx_map[name] = pos + 1
                    progressed = True
            if not progressed:
                break
        tier_streams[tier] = stream

    total_eligible = sum(len(s) for s in tier_streams.values())
    if max_prompts <= 0 or max_prompts >= total_eligible:
        selected = [*tier_streams[0], *tier_streams[1], *tier_streams[2]]
        return selected, rejected

    # Target ~65% v44-v49 (tier 0), ~25% v42-v43 (tier 1), ~10% others (tier 2), spilling surplus in tier order.
    q0 = min(len(tier_streams[0]), round(max_prompts * 0.65))
    q1 = min(len(tier_streams[1]), round(max_prompts * 0.25))
    q2 = min(len(tier_streams[2]), max(0, max_prompts - q0 - q1))
    quotas = {0: q0, 1: q1, 2: q2}
    remaining = max_prompts - sum(quotas.values())
    for tier in (0, 1, 2):
        if remaining <= 0:
            break
        avail = len(tier_streams[tier]) - quotas[tier]
        take = min(avail, remaining)
        quotas[tier] += take
        remaining -= take

    selected = [*tier_streams[0][: quotas[0]], *tier_streams[1][: quotas[1]], *tier_streams[2][: quotas[2]]]
    return selected, rejected


def chat_completion_vllm(
    vllm_url: str,
    model_name: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
    reasoning_effort: str | None = None,
    timeout: float = DEFAULT_REQUEST_TIMEOUT,
    max_retries: int = 3,
    repetition_detection: dict[str, int] | None = None,
    cache_salt_mode: str = "none",
    cache_salt: str | None = None,
) -> dict[str, Any]:
    """Call a vLLM OpenAI-compatible ``/v1/chat/completions`` endpoint with transient-error retries.

    With ``cache_salt_mode="request"`` every HTTP request, retries included, carries a fresh ``cache_salt``. The
    ``retry`` and ``episode`` modes are resolved by the caller: ``retry`` sends ``request`` for a repetition re-send
    and ``none`` otherwise; ``episode`` passes the episode's ``cache_salt``, which every HTTP try reuses.
    """
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "tools": tools,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if repetition_detection:
        payload["repetition_detection"] = repetition_detection
    if cache_salt:
        payload["cache_salt"] = cache_salt
    body = json.dumps(payload).encode("utf-8")
    url = f"{vllm_url.rstrip('/')}/v1/chat/completions"

    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        if cache_salt_mode == "request":
            body = json.dumps({**payload, "cache_salt": uuid.uuid4().hex}).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError(f"vLLM returned empty choices from {url}")
            return data
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code not in _RETRYABLE_HTTP_CODES or attempt == max_retries:
                raise
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, RuntimeError) as exc:
            last_exc = exc
            if attempt == max_retries:
                raise
        time.sleep(min(8.0, 1.0 * (2**attempt)))
    raise RuntimeError(f"Unreachable retry failure: {last_exc}")


def _extract_thought_and_content(raw_content: str, explicit_reasoning: str) -> tuple[str, str]:
    """Split ``<|thought|>`` or ``<think>`` blocks from visible content while preserving explicit reasoning."""
    content = raw_content or ""
    extracted: list[str] = []
    for pat in (_THOUGHT_TAG_RE, _THINK_TAG_RE):
        chunks = [m.strip() for m in pat.findall(content) if m.strip()]
        if chunks:
            extracted.extend(chunks)
            content = pat.sub("", content)
    reasoning = (explicit_reasoning or "").strip() or "\n".join(extracted).strip()
    return reasoning, content.strip()


def _parse_tool_calls_from_reply(
    raw_calls: list[Any],
    content: str,
    turn_idx: int,
) -> tuple[list[dict[str, Any]], str, bool]:
    """Canonicalize OpenAI ``tool_calls`` or ``<tool_call>`` fallback blocks; flag malformed JSON calls."""
    calls: list[dict[str, Any]] = []
    malformed = False
    for idx, tc in enumerate(raw_calls or []):
        if not isinstance(tc, dict):
            malformed = True
            continue
        fn = tc.get("function")
        if not isinstance(fn, dict):
            malformed = True
            continue
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            malformed = True
            continue
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, dict):
            parsed_args: dict[str, Any] | None = raw_args
        elif isinstance(raw_args, str):
            try:
                decoded = json.loads(raw_args) if raw_args.strip() else {}
                parsed_args = decoded if isinstance(decoded, dict) else None
            except ValueError:
                parsed_args = None
        else:
            parsed_args = None
        if parsed_args is None:
            malformed = True
            continue
        calls.append(
            {
                "id": str(tc.get("id") or f"call_{turn_idx}_{idx}"),
                "type": "function",
                "function": {
                    "name": name.strip(),
                    "arguments": json.dumps(parsed_args, separators=(",", ":")),
                },
            }
        )

    cleaned_content = content
    if not calls and not malformed:
        tag_matches = _TOOL_CALL_TAG_RE.findall(cleaned_content or "")
        if tag_matches:
            for idx, raw_json in enumerate(tag_matches):
                try:
                    obj = json.loads(raw_json)
                except ValueError:
                    malformed = True
                    continue
                if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not obj["name"].strip():
                    malformed = True
                    continue
                args_raw = obj.get("arguments", {})
                if isinstance(args_raw, dict):
                    args_obj = args_raw
                elif isinstance(args_raw, str):
                    try:
                        decoded = json.loads(args_raw) if args_raw.strip() else {}
                    except ValueError:
                        malformed = True
                        continue
                    if not isinstance(decoded, dict):
                        malformed = True
                        continue
                    args_obj = decoded
                else:
                    malformed = True
                    continue
                calls.append(
                    {
                        "id": f"call_{turn_idx}_{idx}",
                        "type": "function",
                        "function": {
                            "name": obj["name"].strip(),
                            "arguments": json.dumps(args_obj, separators=(",", ":")),
                        },
                    }
                )
            if calls:
                cleaned_content = _TOOL_CALL_TAG_RE.sub("", cleaned_content).strip()

    return calls, cleaned_content, malformed


def count_prompt_tokens_vllm(
    vllm_url: str,
    model_name: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    timeout: float = DEFAULT_REQUEST_TIMEOUT,
) -> int:
    """Prompt length in tokens as the server will count it for the chat request (``/tokenize``, no retries)."""
    payload = {"model": model_name, "messages": messages, "tools": tools, "add_generation_prompt": True}
    req = urllib.request.Request(
        f"{vllm_url.rstrip('/')}/tokenize",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        count = json.loads(resp.read().decode("utf-8"))["count"]
    if not isinstance(count, int):
        raise ValueError(f"/tokenize returned a non-integer count {count!r}")
    return count


@dataclass
class _LengthGuard:
    """One episode's pads and counters for keeping the prompt length off multiples of ``multiple``."""

    multiple: int
    count_tokens: Callable[[list[dict[str, Any]]], int]
    pads: dict[int, str] = field(default_factory=dict)
    stats: Counter[str] = field(default_factory=Counter)
    consecutive_errors: int = 0

    def _count(self, messages: list[dict[str, Any]]) -> int | None:
        try:
            count = self.count_tokens(messages)
        except Exception:
            self.stats["length_check_errors"] += 1
            self.consecutive_errors += 1
            return None
        self.consecutive_errors = 0
        self.stats["length_checks"] += 1
        return count

    def messages_to_send(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """A padded copy of ``messages``; the episode's own messages are never modified."""
        sent = [{**m, "content": m["content"] + self.pads[i]} if i in self.pads else m for i, m in enumerate(messages)]
        if self.consecutive_errors >= _LENGTH_CHECK_MAX_CONSECUTIVE_ERRORS:
            return sent
        count = self._count(sent)
        if count is None or count % self.multiple:
            return sent
        last = sent[-1]
        if last["role"] == "assistant" or not isinstance(last.get("content"), str):
            self.stats["length_pad_skipped"] += 1
            return sent
        for pad in _LENGTH_PADS:
            candidate = [*sent[:-1], {**last, "content": last["content"] + pad}]
            count = self._count(candidate)
            if count is None:
                return sent
            if count % self.multiple:
                self.pads[len(sent) - 1] = self.pads.get(len(sent) - 1, "") + pad
                self.stats["length_pads"] += 1
                return candidate
        self.stats["length_pad_failed"] += 1
        return sent


def _with_hint(messages: list[dict[str, Any]], hint: str | None) -> list[dict[str, Any]]:
    """A copy of ``messages`` whose first user message ends with ``hint``; the episode's own messages never change."""
    if not hint:
        return messages
    first = next(i for i, m in enumerate(messages) if m["role"] == "user")
    return [{**m, "content": f"{m['content']}\n\n{hint}"} if i == first else m for i, m in enumerate(messages)]


def _with_history_reasoning(messages: list[dict[str, Any]], reasoning: list[str]) -> list[dict[str, Any]]:
    """A copy of ``messages`` whose k-th assistant message carries ``reasoning[k]`` when that is non-empty."""
    turns = iter(reasoning)
    out = []
    for message in messages:
        if message["role"] == "assistant":
            text = next(turns, "")
            if text:
                message = {**message, _HISTORY_REASONING_FIELD: text}
        out.append(message)
    return out


def _returned_reasoning(data: dict[str, Any], parsed_reasoning: str) -> str:
    """The reasoning of a response exactly as the server sent it; the parsed text when it sent none explicitly."""
    msg = ((data.get("choices") or [{}])[0].get("message")) or {}
    explicit = msg.get("reasoning_content") or msg.get("reasoning")
    return explicit if isinstance(explicit, str) and explicit else parsed_reasoning


def _request_metrics(mode: str, calls: list[tuple[float, dict[str, Any]]]) -> dict[str, Any]:
    """Per-attempt request numbers from ``(seconds, usage)`` of every chat call that returned."""

    def cached(items: list[tuple[float, dict[str, Any]]]) -> int | None:
        values = [(u.get("prompt_tokens_details") or {}).get("cached_tokens") for _, u in items]
        values = [v for v in values if isinstance(v, int)]
        return sum(values) if values else None

    def total(items: list[tuple[float, dict[str, Any]]], name: str) -> int:
        return sum(u[name] for _, u in items if isinstance(u.get(name), int))

    return {
        "mode": mode,
        "requests": len(calls),
        "request_seconds": round(sum(sec for sec, _ in calls), 3),
        "prompt_tokens_first": total(calls[:1], "prompt_tokens"),
        "prompt_tokens_later": total(calls[1:], "prompt_tokens"),
        "cached_tokens_first": cached(calls[:1]),
        "cached_tokens_later": cached(calls[1:]),
        "completion_tokens": total(calls, "completion_tokens"),
    }


def read_hints(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Hint rows keyed by ``(env_name, seed)``; raises on a row without those fields and a hint, or a repeated pair."""
    hints: dict[tuple[str, int], dict[str, Any]] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        seed = _parse_seed_int(record.get("seed"))
        if not record.get("env_name") or seed is None or not str(record.get("hint") or "").strip():
            raise ValueError(f"{path}:{number}: a hint row needs env_name, seed and a non-empty hint")
        key = (str(record["env_name"]), seed)
        if key in hints:
            raise ValueError(f"{path}:{number}: duplicate hint for {key[0]} seed {key[1]}")
        hints[key] = record
    return hints


def _finish_reason(data: dict[str, Any]) -> str:
    choice = (data.get("choices") or [{}])[0]
    return str(choice.get("finish_reason") or choice.get("stop_reason") or "")


def _completion_tokens(data: dict[str, Any]) -> int:
    value = (data.get("usage") or {}).get("completion_tokens")
    return value if isinstance(value, int) else 0


def _parse_vllm_choice(data: dict[str, Any], turn_idx: int, max_new_tokens: int) -> dict[str, Any]:
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    if not msg and "text" in choice:
        msg = {"content": choice.get("text") or ""}
    raw_content = str(msg.get("content") or "")
    explicit_reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    reasoning, content = _extract_thought_and_content(raw_content, explicit_reasoning)
    raw_calls = msg.get("tool_calls") or []
    tool_calls, content, malformed_tc = _parse_tool_calls_from_reply(list(raw_calls), content, turn_idx)

    usage = data.get("usage") or {}
    comp_tokens = usage.get("completion_tokens")
    finish_reason = str(choice.get("finish_reason") or choice.get("stop_reason") or "")
    is_cut = finish_reason in ("length", "abort") or (
        isinstance(comp_tokens, int) and max_new_tokens > 0 and comp_tokens >= max_new_tokens
    )
    return {
        "content": content,
        "reasoning": reasoning,
        "tool_calls": tool_calls,
        "malformed_tool_call": malformed_tc,
        "finish_reason": "length" if is_cut and finish_reason not in ("length", "abort") else finish_reason,
        "is_cut": is_cut,
    }


def _has_phrase_loop(text: str, *, ngram: int = 8, min_consecutive: int = 6) -> bool:
    words = _TOK_WORD_RE.findall((text or "").lower())
    if len(words) < ngram * min_consecutive:
        return False
    prev = None
    streak = 1
    for i in range(0, len(words) - ngram + 1, ngram):
        chunk = tuple(words[i : i + ngram])
        if chunk == prev:
            streak += 1
            if streak >= min_consecutive:
                return True
        else:
            prev = chunk
            streak = 1
    return False


def _matches_json_type(val: object, expected: object) -> bool:
    if expected is None:
        return True
    if isinstance(expected, list):
        return any(_matches_json_type(val, item) for item in expected)
    if expected == "string":
        return isinstance(val, str)
    if expected == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected == "boolean":
        return isinstance(val, bool)
    if expected == "array":
        return isinstance(val, list)
    if expected == "object":
        return isinstance(val, dict)
    if expected == "null":
        return val is None
    return True


def _validate_tool_call_against_spec(tc: dict[str, Any], tool_map: dict[str, dict[str, Any]]) -> bool:
    fn = tc.get("function") or {}
    name = str(fn.get("name") or "")
    if name not in tool_map:
        return False
    raw_args = fn.get("arguments", "{}")
    if isinstance(raw_args, dict):
        parsed = raw_args
    elif isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args) if raw_args.strip() else {}
        except ValueError:
            return False
    else:
        return False
    if not isinstance(parsed, dict):
        return False
    spec = tool_map[name]
    req = spec.get("required") or []
    if any(k not in parsed for k in req):
        return False
    props = spec.get("properties")
    if isinstance(props, dict) and props:
        if spec.get("additionalProperties") is not True and any(k not in props for k in parsed):
            return False
        for k, v in parsed.items():
            if k in props and isinstance(props[k], dict) and not _matches_json_type(v, props[k].get("type")):
                return False
    return True


def _is_real_tool_error(content: str) -> bool:
    low = content.lower()
    if content.startswith("Error:") or '"ok": false' in low or '"invalid_tool_args"' in low:
        return True
    return '"error": "' in low and '"error": ""' not in low


def trajectory_to_sft_messages(traj: Any) -> list[dict[str, Any]]:
    """Convert a Halo ``Trajectory`` into SFT chat messages with ``reasoning_content`` and scrubbed tool outputs."""
    out: list[dict[str, Any]] = []
    for msg in traj.messages:
        role = str(msg.role)
        content = str(msg.content or "")
        if role == "tool":
            content = scrub_host_paths(content)
        d: dict[str, Any] = {"role": role, "content": content}
        if msg.name and role != "assistant":
            d["name"] = str(msg.name)
        if role == "assistant":
            rc = str(getattr(msg, "thinking", None) or "").strip()
            if rc:
                d["reasoning_content"] = rc
            if msg.tool_calls:
                d["tool_calls"] = [dict(tc) for tc in msg.tool_calls]
        if msg.tool_call_id:
            d["tool_call_id"] = str(msg.tool_call_id)
        out.append(d)
    return out


def audit_and_build_sft_row(
    *,
    env_name: str,
    seed: int,
    domain: str,
    served_model_name: str,
    attempt_idx: int,
    raw_messages: list[dict[str, Any]],
    tools_schema: list[dict[str, Any]],
    holdout_index: HoldoutIndex,
    tokenizer: Any | None,
    max_seq_tokens: int,
    passed: bool,
    episode_invalid: bool,
    had_cut_turn: bool,
    had_malformed_tool_call: bool,
    cobalt_result: dict[str, Any] | None = None,
    max_tool_errors: int = 2,
    min_pre_submit_probes: int = 1,
    reasoning_effort: str | None = None,
    red_flag_gates: bool = True,
    hinted: bool = False,
    reference_task_id: str | None = None,
) -> tuple[dict[str, Any] | None, str | None, dict[str, int]]:
    """Apply strict RAFT quality, safety, probe, token-budget, and decontamination gates to one rollout.

    ``reasoning_effort`` is the effort the rollout was sampled with and becomes the row's label; without it the
    label is ``medium`` for a rollout with reasoning turns and ``none`` otherwise. A ``hinted`` rollout becomes a
    ``hinted:`` row and is rejected as ``reference_mention`` when it talks about its reference.
    """
    if episode_invalid:
        return None, "episode_invalid", {}
    if isinstance(cobalt_result, dict):
        outcome_cls = str(cobalt_result.get("outcome_class") or "").strip()
        if outcome_cls.startswith("infra") or cobalt_result.get("infra_error") or cobalt_result.get("infra_timeout"):
            return None, "episode_invalid", {}
        if outcome_cls and outcome_cls != "task_success":
            return None, f"outcome_class:{outcome_cls}", {}
        if cobalt_result.get("passed") is False:
            return None, "failed_objective", {}
    if not passed:
        return None, "failed_objective", {}
    if had_cut_turn:
        return None, "length_cut_turn", {}
    if had_malformed_tool_call:
        return None, "malformed_tool_call", {}

    # Check raw messages (including terminal tool output) for host paths, CJK, or holdout overlap before trimming.
    full_blob_parts: list[str] = []
    for msg in raw_messages:
        for key in ("content", "reasoning_content"):
            if msg.get(key):
                full_blob_parts.append(str(msg[key]))
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if fn.get("arguments"):
                full_blob_parts.append(str(fn["arguments"]))
    full_blob = "\n".join(full_blob_parts)
    if _CJK_LEAK_RE.search(full_blob):
        return None, "cjk_leak", {}
    if _HOST_PATH_LEAK_RE.search(full_blob):
        return None, "host_path_leak", {}
    if holdout_index.is_text_contaminated(full_blob):
        return None, "holdout_13gram_overlap", {}

    msgs = [dict(m) for m in raw_messages]
    while msgs and msgs[-1].get("role") == "tool":
        msgs.pop()
    if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
        return None, "malformed_or_empty_turn", {}

    tool_map: dict[str, dict[str, Any]] = {}
    for entry in tools_schema:
        fn = entry.get("function") if isinstance(entry, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"]:
            params = fn.get("parameters")
            tool_map[fn["name"]] = params if isinstance(params, dict) else {}

    first_asst_idx = next((idx for idx, m in enumerate(msgs) if m.get("role") == "assistant"), len(msgs))
    asst_turns = 0
    reasoning_turns = 0
    tool_errors = 0
    pre_submit_probes = 0
    i = 0
    while i < len(msgs):
        m = msgs[i]
        role = str(m.get("role") or "")
        content = str(m.get("content") or "")
        rc = str(m.get("reasoning_content") or "")
        if _SPECIAL_TAG_LEAK_RE.search(content) or _SPECIAL_TAG_LEAK_RE.search(rc):
            return None, "special_tag_leak", {}
        if role == "user":
            if i > first_asst_idx:
                return None, "recovery_nudge_user_turn", {}
            i += 1
        elif role == "assistant":
            asst_turns += 1
            if rc.strip():
                reasoning_turns += 1
            if _PERSONA_LEAK_RE.search(content) or _PERSONA_LEAK_RE.search(rc):
                return None, "persona_leak", {}
            if _PHANTOM_NUDGE_LEAK_RE.search(content) or _PHANTOM_NUDGE_LEAK_RE.search(rc):
                return None, "phantom_nudge_leak", {}
            if _has_phrase_loop(content) or _has_phrase_loop(rc):
                return None, "degenerate_loop", {}
            tcs = m.get("tool_calls") or []
            if not content.strip() and not tcs:
                return None, "malformed_or_empty_turn", {}
            for tc in tcs:
                if tool_map and not _validate_tool_call_against_spec(tc, tool_map):
                    return None, "invalid_tool_call_schema", {}
                fn = tc.get("function") or {}
                if fn.get("name") == "run_python":
                    raw_args = fn.get("arguments", "{}")
                    try:
                        parsed_py = raw_args if isinstance(raw_args, dict) else json.loads(raw_args or "{}")
                    except ValueError:
                        return None, "invalid_tool_call_schema", {}
                    if not isinstance(parsed_py, dict) or str(parsed_py.get("code") or "").strip() in {
                        "",
                        "code",
                        "pass",
                        "...",
                    }:
                        return None, "placeholder_run_python", {}
            if tcs:
                tc_ids = [tc.get("id") for tc in tcs]
                j = i + 1
                reps: list[dict[str, Any]] = []
                while j < len(msgs) and msgs[j].get("role") == "tool":
                    rep_txt = str(msgs[j].get("content") or "")
                    if "run_python unavailable" in rep_txt.lower():
                        return None, "run_python_unavailable", {}
                    if '"invalid_tool_args"' in rep_txt:
                        return None, "invalid_tool_args", {}
                    if _is_real_tool_error(rep_txt):
                        tool_errors += 1
                    reps.append(msgs[j])
                    j += 1
                if i == len(msgs) - 1:
                    if reps or len(tcs) > 8:
                        return None, "malformed_or_empty_turn", {}
                else:
                    rep_ids = [r.get("tool_call_id") for r in reps]
                    if not reps or rep_ids != tc_ids[: len(rep_ids)]:
                        return None, "tool_call_id_mismatch", {}
                    m["tool_calls"] = tcs[: len(rep_ids)]
                    for tc, rep in zip(m["tool_calls"], reps, strict=True):
                        tname = str((tc.get("function") or {}).get("name") or "")
                        if tname != "submit" and not _is_real_tool_error(str(rep.get("content") or "")):
                            pre_submit_probes += 1
                i = j
            else:
                i += 1
        elif role == "tool":
            return None, "orphan_tool_message", {}
        else:
            i += 1

    if asst_turns == 0:
        return None, "malformed_or_empty_turn", {}
    if max_tool_errors >= 0 and tool_errors > max_tool_errors:
        return None, "too_many_tool_errors", {}
    if min_pre_submit_probes > 0 and pre_submit_probes < min_pre_submit_probes:
        return None, "no_probe_before_submit", {}

    row_effort = reasoning_effort or ("medium" if reasoning_turns > 0 else "none")
    tools_str = json.dumps(tools_schema, separators=(",", ":"))
    row: dict[str, Any] = {
        "task_id": f"{'hinted' if hinted else 'raft'}:{env_name}:{seed}:{served_model_name}:{attempt_idx}",
        "family": env_name,
        "env_name": env_name,
        "domain": domain,
        "source": _HINTED_SOURCE if hinted else f"raft_onpolicy:{served_model_name}",
        "reasoning_effort": row_effort,
        "messages": msgs,
        "tools": tools_str,
    }

    if red_flag_gates and (flags := hard_flags(row)):
        return None, f"red_flag:{flags[0]}", {}
    if hinted:
        if reference_mention(row):
            return None, _REASON_REFERENCE_MENTION, {}
        if reference_task_id:
            row["reference_task_id"] = reference_task_id

    seq_tokens = count_sequence_tokens(row, tools_schema, tokenizer)
    if max_seq_tokens > 0 and seq_tokens > max_seq_tokens:
        return None, "exceeds_max_seq_tokens", {}

    stats = {
        "asst_turns": asst_turns,
        "reasoning_turns": reasoning_turns,
        "tool_errors": tool_errors,
        "seq_tokens": seq_tokens,
        "char_len": len(full_blob),
    }
    return row, None, stats


def count_sequence_tokens(row: dict[str, Any], tools_schema: list[dict[str, Any]], tokenizer: Any | None) -> int:
    """Count exact rendered chat-template tokens when ``tokenizer`` is available, else estimate conservatively."""
    if tokenizer is None:
        return max(1, len(row_text(row)) // 3)
    parsed_msgs = parse_tool_call_arguments(row["messages"])
    try:
        rendered = tokenizer.apply_chat_template(
            parsed_msgs,
            tools=tools_schema,
            reasoning_effort=row.get("reasoning_effort", "medium"),
            tokenize=False,
            add_generation_prompt=False,
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(
            parsed_msgs,
            tools=tools_schema,
            tokenize=False,
            add_generation_prompt=False,
        )
    encoded = tokenizer(rendered, add_special_tokens=False)
    return len(encoded["input_ids"])


def _candidate_rank_key(cand: dict[str, Any]) -> tuple[int, int, int, int, int]:
    """Prefer multi-turn (>=2) solves over 1-turn anomalies, fewer errors, CoT presence, and shorter sequences."""
    stats = cand["stats"]
    asst_turns = stats["asst_turns"]
    is_one_turn = 0 if asst_turns >= 2 else 1
    no_reasoning = 0 if stats["reasoning_turns"] * 2 >= max(1, asst_turns) else 1
    return (
        is_one_turn,
        stats["tool_errors"],
        no_reasoning,
        stats["seq_tokens"],
        asst_turns,
    )


def _order_candidates(cands: list[dict[str, Any]], selection_mode: str) -> list[dict[str, Any]]:
    """Order distinct candidates: multi-turn (>=2) first, then median-length, shortest or least excess over the quartile.

    ``reasoned`` ignores the multi-turn split: fewest tool-calling turns without reasoning, then the reasoning length
    closest to the prompt's median, then the rank key.
    """
    if selection_mode == "reasoned":
        styles = {id(c): reasoning_style(c["row"]) for c in cands}
        median_chars = statistics.median(styles[id(c)]["reasoning_chars"] for c in cands) if cands else 0
        return sorted(
            cands,
            key=lambda c: (
                styles[id(c)]["tool_turns_without_reasoning"],
                abs(styles[id(c)]["reasoning_chars"] - median_chars),
                _candidate_rank_key(c),
            ),
        )
    multi = [c for c in cands if c["stats"]["asst_turns"] >= 2]
    one_turn = [c for c in cands if c["stats"]["asst_turns"] < 2]
    if selection_mode == "efficient":
        excess = _efficiency_excess(cands)
        multi.sort(key=lambda c: (excess[id(c)], _candidate_rank_key(c)))
        one_turn.sort(key=_candidate_rank_key)
        return [*multi, *one_turn]

    def _sort_bucket(bucket: list[dict[str, Any]]) -> list[dict[str, Any]]:
        bucket.sort(key=_candidate_rank_key)
        if selection_mode != "median" or len(bucket) <= 2:
            return bucket
        # Pick outward from the median index to avoid shortest-turn guessing bias.
        mid = (len(bucket) - 1) // 2
        ordered = [bucket[mid]]
        left, right = mid - 1, mid + 1
        while left >= 0 or right < len(bucket):
            if right < len(bucket):
                ordered.append(bucket[right])
                right += 1
            if left >= 0:
                ordered.append(bucket[left])
                left -= 1
        return ordered

    return [*_sort_bucket(multi), *_sort_bucket(one_turn)]


def _mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def _lower_quartile(values: list[int]) -> float:
    return statistics.quantiles(values, n=4, method="inclusive")[0] if len(values) > 1 else float(values[0])


def _efficiency_excess(cands: list[dict[str, Any]]) -> dict[int, float]:
    """Relative excess of each win's sequence tokens and assistant turns over the lower quartile of its prompt's wins.

    Keyed by ``id(candidate)``.
    """
    q_tokens = _lower_quartile([c["stats"]["seq_tokens"] for c in cands])
    q_turns = _lower_quartile([c["stats"]["asst_turns"] for c in cands])
    return {
        id(c): max(0.0, c["stats"]["seq_tokens"] - q_tokens) / max(q_tokens, 1)
        + max(0.0, c["stats"]["asst_turns"] - q_turns) / max(q_turns, 1)
        for c in cands
    }


def request_seed(base_seed: int, prompt_idx: int, attempt_idx: int, turn: int) -> int:
    """Return the per-request sampling seed, unique per (prompt, attempt, turn) inside the validated ranges."""
    return base_seed + (prompt_idx * _SEED_ATTEMPT_LIMIT + attempt_idx) * _SEED_ATTEMPT_LIMIT + turn


def validate_seed_ranges(*, base_seed: int, num_prompts: int, k_per_prompt: int, max_turns: int) -> None:
    """Raise if ``request_seed`` could collide between requests or leave the signed 63-bit range."""
    for name, value, limit in (
        ("selected prompts", num_prompts, _SEED_PROMPT_LIMIT),
        ("k_per_prompt", k_per_prompt, _SEED_ATTEMPT_LIMIT),
        ("max_turns", max_turns, _SEED_ATTEMPT_LIMIT),
    ):
        if value > limit:
            raise ValueError(
                f"{name}={value} exceeds {limit}; request seeds stay collision-free only up to that bound, "
                "so split the run (fewer prompts per run) or lower the flag."
            )
    largest = request_seed(base_seed, _SEED_PROMPT_LIMIT - 1, _SEED_ATTEMPT_LIMIT - 1, _SEED_ATTEMPT_LIMIT - 1)
    if base_seed < 0 or largest > _INT63_MAX:
        raise ValueError(f"--seed={base_seed} must satisfy 0 <= seed and seed + 10**12 <= 2**63 - 1.")


def _attempt_key(ident: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(ident[name] for name in _ATTEMPT_KEY_FIELDS)


def restore_journal(path: Path) -> tuple[dict[str, Any] | None, list[dict[str, Any]], int]:
    """Read a journal back as ``(header, attempt records, byte length of the valid prefix)``.

    A corrupt final line (a partial write from a kill) is dropped with a warning; a corrupt line anywhere
    else, a missing header or an unknown row type raises.
    """
    if not path.exists():
        return None, [], 0
    lines = path.read_bytes().splitlines(keepends=True)
    header: dict[str, Any] | None = None
    records: list[dict[str, Any]] = []
    valid_size = 0
    for line_no, line in enumerate(lines, start=1):
        try:
            row = json.loads(line)
        except ValueError as exc:
            if line_no == len(lines):
                logger.warning(
                    "Journal %s line %d is a partial write and is ignored; that attempt re-runs.", path, line_no
                )
                break
            raise ValueError(f"Journal {path} line {line_no} is corrupt ({exc}); repair or remove the file.") from exc
        if line_no == 1:
            if not isinstance(row, dict) or row.get("type") != _ROW_HEADER:
                raise ValueError(f"Journal {path} does not start with a header line; it is not a harvest journal.")
            header = row
        elif isinstance(row, dict) and row.get("type") == _ROW_ATTEMPT:
            records.append(row)
        else:
            raise ValueError(f"Journal {path} line {line_no} has an unknown row type.")
        valid_size += len(line)
    return header, records, valid_size


def verify_journal_header(journal_header: dict[str, Any], run_header: dict[str, Any], path: Path) -> None:
    """Raise naming every setting on which the journal and this run disagree about sampling semantics."""
    differing = [
        f"{name} (journal={journal_header.get(name)!r}, run={value!r})"
        for name, value in run_header.items()
        if journal_header.get(name) != value
    ]
    if differing:
        raise ValueError(
            f"Journal {path} was written with different settings: {'; '.join(differing)}. "
            "Restore those flags to resume, or point --journal_jsonl at a new file."
        )


class _AttemptJournal:
    """Append-only, thread-safe, fsynced JSONL journal of finished attempts."""

    def __init__(self, path: Path, header: dict[str, Any], valid_size: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > valid_size:
            os.truncate(path, valid_size)
        self._lock = threading.Lock()
        self._file = path.open("ab+")
        if valid_size == 0:
            self.append(header)
            return
        self._file.seek(-1, os.SEEK_END)
        if self._file.read(1) != b"\n":
            self._file.write(b"\n")

    def append(self, row: dict[str, Any]) -> None:
        """Write one row durably; concurrent callers are serialized."""
        data = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
        with self._lock:
            self._file.write(data)
            self._file.flush()
            os.fsync(self._file.fileno())

    def close(self) -> None:
        self._file.close()


class _SamplingProgress:
    """Logs one progress line every ``every`` finished attempts."""

    def __init__(self, *, total: int, already_done: int, every: int) -> None:
        self._total = total
        self._already_done = already_done
        self._every = every
        self._start = time.monotonic()
        self._lock = threading.Lock()
        self._finished = 0
        self._passed = 0
        self._server_errors = 0
        self._completion_tokens = 0
        self._saw_usage = False

    def note_finished(self, record: dict[str, Any]) -> None:
        """Count one journaled attempt and log when the interval is reached."""
        with self._lock:
            self._finished += 1
            self._passed += bool(record["passed"])
            self._server_errors += record["status"] == _STATUS_SERVER_ERROR
            completion = (record.get("usage") or {}).get("completion_tokens")
            if completion is not None:
                self._saw_usage = True
                self._completion_tokens += completion
            if self._every > 0 and self._finished % self._every == 0:
                self._log()

    def _log(self) -> None:
        elapsed = max(time.monotonic() - self._start, 1e-9)
        line = (
            f"progress: {self._already_done + self._finished}/{self._total} attempts done, "
            f"{self._passed} passed, {self._server_errors} server errors (this session), "
            f"{elapsed:.0f}s elapsed, {60.0 * self._finished / elapsed:.1f} attempts/min"
        )
        if self._saw_usage:
            line += f", {self._completion_tokens / elapsed:.1f} completion tok/s"
        logger.info(line)


def _build_attempt_tasks(
    selected_prompts: list[dict[str, Any]], k_per_prompt: int, vllm_urls: list[str], served_model_names: list[str]
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for p_idx, item in enumerate(selected_prompts):
        for a_idx in range(k_per_prompt):
            tasks.append(
                {
                    "env_name": str(item["env_name"]),
                    "seed": int(_parse_seed_int(item["seed"])),  # type: ignore[arg-type]
                    "attempt_idx": a_idx,
                    "model_name": served_model_names[a_idx % len(served_model_names)],
                    "prompt_idx": p_idx,
                    "item": item,
                    "url": vllm_urls[(p_idx * k_per_prompt + a_idx) % len(vllm_urls)] if vllm_urls else None,
                }
            )
    return tasks


def sample_attempts(
    *,
    tasks: list[dict[str, Any]],
    journal: _AttemptJournal,
    stop_event: threading.Event,
    progress: _SamplingProgress,
    holdout_index: HoldoutIndex,
    tokenizer: Any | None,
    make_env: Callable[[str, int, str | None], Any],
    call_vllm: Callable[..., dict[str, Any]],
    slate: str,
    pipe_dir: str | None,
    max_turns: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    concurrency: int,
    max_seq_tokens: int,
    max_tool_errors: int,
    min_pre_submit_probes: int,
    seed: int,
    reasoning_effort: str | None,
    request_timeout: float,
    max_episode_completion_tokens: int,
    max_episode_prompt_tokens: int,
    repetition_min_count: int,
    repetition_max_pattern_size: int,
    cache_salt_mode: str,
    repetition_retries: int,
    count_tokens: Callable[..., int],
    avoid_prompt_token_multiple: int,
    red_flag_gates: bool,
    hints: dict[tuple[str, int], dict[str, Any]] | None = None,
    history_reasoning: str = "strip",
) -> None:
    """Run ``tasks`` on a thread pool, journaling every finished attempt as soon as it ends.

    Once ``stop_event`` is set no attempt starts and a running one is abandoned between turns without being
    journaled, so it re-runs on resume. A non-server exception stops the pool and is re-raised.
    """
    repetition_detection = (
        {"min_pattern_size": 1, "max_pattern_size": repetition_max_pattern_size, "min_count": repetition_min_count}
        if repetition_min_count
        else None
    )
    thread_local = threading.local()
    envs_lock = threading.Lock()
    created_envs: list[Any] = []

    def _get_thread_env() -> Any:
        env = getattr(thread_local, "env", None)
        if env is None:
            env = make_env(slate, max_turns, pipe_dir)
            thread_local.env = env
            with envs_lock:
                created_envs.append(env)
        return env

    def _request_turn(
        task: dict[str, Any],
        model_name: str,
        msgs: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        p_idx: int,
        a_idx: int,
        turn: int,
        *,
        resend: bool = False,
        cache_salt: str | None = None,
    ) -> dict[str, Any]:
        salt_mode = ("request" if resend else "none") if cache_salt_mode == "retry" else cache_salt_mode
        return call_vllm(
            task["url"],
            model_name,
            msgs,
            tools,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_new_tokens,
            seed=request_seed(seed, p_idx, a_idx, turn),
            reasoning_effort=reasoning_effort,
            timeout=request_timeout,
            repetition_detection=repetition_detection,
            cache_salt_mode=salt_mode,
            cache_salt=cache_salt,
        )

    def _run_one(task: dict[str, Any]) -> dict[str, Any] | None:
        p_idx = task["prompt_idx"]
        a_idx = task["attempt_idx"]
        item = task["item"]
        model_name = task["model_name"]
        env_name = task["env_name"]
        item_seed = task["seed"]
        hint_row = (hints or {}).get((env_name, item_seed))
        hint = str(hint_row["hint"]) if hint_row else None
        reference_task_id = (
            str(hint_row["reference_task_id"]) if hint_row and hint_row.get("reference_task_id") else None
        )
        domain = str(item.get("domain") or _TRAIN_DOMAIN_BY_ENV.get(env_name, "cybersecurity"))
        started = time.monotonic()
        env = _get_thread_env()
        tools = env.get_tools_schema()
        ep_ids, steps = env.reset(
            [item.get("prompt", "Solve the verification/security lab cleanly using tools.")],
            contexts=[
                {
                    "env_name": env_name,
                    "seed": item_seed,
                    "use_cobalt_prompt": bool(item.get("use_cobalt_prompt", True)),
                }
            ],
        )
        ep_id = ep_ids[0]
        traj = steps[0].trajectory
        had_cut_turn = False
        had_malformed_tc = False
        infra_error: str | None = None
        aborted = False
        budget_stopped = False
        prompt_budget_stopped = False
        repetition_stopped = False
        episode_retries = 0
        repetition_turns = 0
        salt_changes = 0
        episode_salt = uuid.uuid4().hex if cache_salt_mode == "episode" else None
        discarded_tokens = 0
        turns = 0
        usage: Counter[str] = Counter()
        call_log: list[tuple[float, dict[str, Any]]] = []
        turn_reasoning: list[str] = []

        def _timed_turn(*args: Any, **kwargs: Any) -> dict[str, Any]:
            began = time.monotonic()
            reply = _request_turn(*args, **kwargs)
            call_log.append((time.monotonic() - began, dict(reply.get("usage") or {})))
            return reply

        guard = (
            _LengthGuard(
                avoid_prompt_token_multiple,
                lambda sent: count_tokens(task["url"], model_name, sent, tools, timeout=request_timeout),
            )
            if avoid_prompt_token_multiple > 1
            else None
        )

        try:
            for turn in range(max_turns):
                if stop_event.is_set():
                    aborted = True
                    break
                msgs = _with_hint([m.to_dict(include_thinking=False) for m in traj.messages], hint)
                if history_reasoning == "keep":
                    msgs = _with_history_reasoning(msgs, turn_reasoning)
                try:
                    sent = guard.messages_to_send(msgs) if guard else msgs
                    data = _timed_turn(task, model_name, sent, tools, p_idx, a_idx, turn, cache_salt=episode_salt)
                    resends = 0
                    repetition_turns += bool(repetition_retries and _finish_reason(data) == _FINISH_REPETITION)
                    while resends < repetition_retries and _finish_reason(data) == _FINISH_REPETITION:
                        discarded_tokens += _completion_tokens(data)
                        episode_retries += 1
                        resends += 1
                        if episode_salt:
                            episode_salt = uuid.uuid4().hex
                            salt_changes += 1
                        sent = guard.messages_to_send(msgs) if guard else msgs
                        data = _timed_turn(
                            task, model_name, sent, tools, p_idx, a_idx, turn, resend=True, cache_salt=episode_salt
                        )
                except Exception as exc:
                    infra_error = f"vllm_error:{type(exc).__name__}"
                    break
                turns += 1
                for name in ("prompt_tokens", "completion_tokens"):
                    value = (data.get("usage") or {}).get(name)
                    if isinstance(value, int):
                        usage[name] += value
                if _finish_reason(data) == _FINISH_REPETITION:
                    repetition_stopped = True
                    break
                parsed = _parse_vllm_choice(data, turn, max_new_tokens)
                if parsed["is_cut"]:
                    had_cut_turn = True
                if parsed["malformed_tool_call"]:
                    had_malformed_tc = True
                    break
                step_ctx: dict[str, Any] = {"tool_calls": parsed["tool_calls"]}
                if parsed["reasoning"]:
                    step_ctx["reasoning"] = parsed["reasoning"]
                if parsed["finish_reason"] in ("length", "abort"):
                    step_ctx["finish_reason"] = parsed["finish_reason"]
                step_out = env.step([ep_id], [parsed["content"]], contexts=[step_ctx])[0]
                turn_reasoning.append(_returned_reasoning(data, parsed["reasoning"]))
                traj = step_out.trajectory
                if step_out.done:
                    break
                if max_episode_completion_tokens and usage["completion_tokens"] >= max_episode_completion_tokens:
                    budget_stopped = True
                    break
                prompt_tokens = (data.get("usage") or {}).get("prompt_tokens")
                if (
                    max_episode_prompt_tokens
                    and isinstance(prompt_tokens, int)
                    and prompt_tokens >= max_episode_prompt_tokens
                ):
                    prompt_budget_stopped = True
                    break

            if aborted:
                return None

            row: dict[str, Any] | None = None
            stats: dict[str, int] = {}
            raw_passed = False
            outcome_class: str | None = None
            if infra_error is not None:
                reason: str | None = infra_error
            elif repetition_stopped:
                reason = _REASON_REPETITION_STOP
            elif budget_stopped:
                reason = _REASON_EPISODE_TOKEN_BUDGET
            elif prompt_budget_stopped:
                reason = _REASON_EPISODE_PROMPT_BUDGET
            else:
                grade = env._grade_episode(traj, None)
                raw_passed = (not traj.episode_invalid) and (grade.objective >= 0.999)
                cobalt_result = traj.info.get("cobalt_result") if isinstance(traj.info, dict) else None
                if isinstance(cobalt_result, dict):
                    outcome_class = str(cobalt_result.get("outcome_class") or "") or None
                row, reason, stats = audit_and_build_sft_row(
                    env_name=env_name,
                    seed=item_seed,
                    domain=domain,
                    served_model_name=model_name,
                    attempt_idx=a_idx,
                    raw_messages=trajectory_to_sft_messages(traj),
                    tools_schema=tools,
                    holdout_index=holdout_index,
                    tokenizer=tokenizer,
                    max_seq_tokens=max_seq_tokens,
                    passed=raw_passed,
                    episode_invalid=bool(traj.episode_invalid),
                    had_cut_turn=had_cut_turn,
                    had_malformed_tool_call=had_malformed_tc,
                    cobalt_result=cobalt_result if isinstance(cobalt_result, dict) else None,
                    max_tool_errors=max_tool_errors,
                    min_pre_submit_probes=min_pre_submit_probes,
                    reasoning_effort=reasoning_effort,
                    red_flag_gates=red_flag_gates,
                    hinted=hint is not None,
                    reference_task_id=reference_task_id,
                )
        finally:
            env._release_episode(ep_id)

        return {
            "type": _ROW_ATTEMPT,
            **{name: task[name] for name in _ATTEMPT_KEY_FIELDS},
            "prompt_idx": p_idx,
            "reasoning_effort": reasoning_effort,
            "status": _STATUS_SERVER_ERROR if infra_error is not None else _STATUS_COMPLETED,
            "passed": raw_passed,
            "outcome_class": outcome_class,
            "reason": _ACCEPTED_CANDIDATE if row is not None else reason,
            "row": row,
            "stats": stats,
            "turns": turns,
            "usage": dict(usage) or None,
            "request_metrics": _request_metrics(history_reasoning, call_log),
            "elapsed_s": round(time.monotonic() - started, 3),
            **(
                {"hinted": True, **({"reference_task_id": reference_task_id} if reference_task_id else {})}
                if hint
                else {}
            ),
            **(
                {
                    "repetition_retries": episode_retries,
                    "repetition_turns": repetition_turns,
                    "salt_changes": salt_changes,
                    "discarded_completion_tokens": discarded_tokens,
                }
                if repetition_retries
                else {}
            ),
            **({name: guard.stats[name] for name in _LENGTH_STAT_NAMES} if guard else {}),
        }

    def _run_and_journal(task: dict[str, Any]) -> None:
        if stop_event.is_set():
            return
        try:
            record = _run_one(task)
            if record is not None:
                journal.append(record)
                progress.note_finished(record)
        except BaseException:
            stop_event.set()
            raise

    try:
        workers = max(1, min(int(concurrency), len(tasks) or 1))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run_and_journal, t) for t in tasks]
            for future in futures:
                future.result()
    finally:
        for env in created_envs:
            env.close()


def validate_reasoning_effort(value: str | None) -> None:
    """Raise unless ``value`` is ``None`` or one of the effort names the chat template renders."""
    if value is not None and value not in VALID_REASONING_EFFORTS:
        raise ValueError(f"reasoning_effort must be one of {list(VALID_REASONING_EFFORTS)}, got {value!r}")


def _journaled_row(record: dict[str, Any], fallback_effort: str | None) -> dict[str, Any]:
    """The record's SFT row labelled with the effort the journal line was sampled with.

    A line without the field (an old journal) takes ``fallback_effort``; with neither the row keeps its label.
    """
    effort = record.get("reasoning_effort", fallback_effort)
    return {**record["row"], "reasoning_effort": effort} if effort else record["row"]


def _request_metrics_report(lines: list[dict[str, Any]]) -> dict[str, Any]:
    """Totals of the journal lines' ``request_metrics``; cached counts stay null unless some server sent them."""
    out: dict[str, Any] = {"modes": sorted({str(m["mode"]) for m in lines}), "attempts": len(lines)}
    for name in ("requests", "request_seconds", "prompt_tokens_first", "prompt_tokens_later", "completion_tokens"):
        out[name] = round(sum(m[name] for m in lines), 3)
    for name in ("cached_tokens_first", "cached_tokens_later"):
        seen = [m[name] for m in lines if m.get(name) is not None]
        out[name] = sum(seen) if seen else None
    if out["cached_tokens_later"] is not None and out["prompt_tokens_later"]:
        out["cached_share_later"] = round(out["cached_tokens_later"] / out["prompt_tokens_later"], 4)
    return out


def select_from_journal(
    *,
    records: list[dict[str, Any]],
    tasks: list[dict[str, Any]],
    selected_prompts: list[dict[str, Any]],
    prompt_rejections: Counter[str],
    num_prompts_input: int,
    existing_rows: list[dict[str, Any]],
    k_per_prompt: int,
    max_per_prompt_keep: int,
    max_per_env_keep: int,
    selection_mode: str,
    vllm_urls: list[str],
    served_model_names: list[str],
    reasoning_effort: str | None = None,
    red_flag_gates: bool = True,
    skip_always_solved: bool = False,
    always_solved_min_attempts: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select, dedup and merge SFT rows and build the report from journal records alone.

    Row labels come from the journal lines; ``reasoning_effort`` only labels lines that predate the field.

    With ``red_flag_gates`` a journaled row with a hard red flag is rejected as ``red_flag:<detector>``.

    A prompt is always solved when it has at least ``always_solved_min_attempts`` completed attempts and all passed;
    with ``skip_always_solved`` its candidates are rejected as ``always_solved_prompt``.

    Attempts are visited in task order (prompt, attempt) whatever order they finished in; the last record for a
    key wins, so a retried server error is superseded by its rerun.
    """
    latest = {_attempt_key(rec): rec for rec in records}
    results = [latest[key] for key in map(_attempt_key, tasks) if key in latest]
    pending = sum(1 for key in map(_attempt_key, tasks) if latest.get(key, {}).get("status") != _STATUS_COMPLETED)

    rejection_reasons: Counter[str] = Counter()
    raw_passed_prompts: set[int] = set()
    completed_attempts: Counter[int] = Counter()
    passed_attempts: Counter[int] = Counter()
    accepted_prompts: set[int] = set()
    raw_passed_per_env: Counter[str] = Counter()
    passed_prompts_by_env: dict[str, set[int]] = defaultdict(set)
    prompts_per_env: Counter[str] = Counter(str(p["env_name"]) for p in selected_prompts)
    model_attempts: Counter[str] = Counter()
    model_raw_passes: Counter[str] = Counter()
    candidates_by_prompt: dict[int, list[dict[str, Any]]] = defaultdict(list)
    usage_totals: Counter[str] = Counter()
    retried: list[dict[str, Any]] = [res for res in results if res.get("repetition_retries")]

    for res in results:
        model_attempts[res["model_name"]] += 1
        usage_totals.update(res.get("usage") or {})
        if res["status"] == _STATUS_COMPLETED:
            completed_attempts[res["prompt_idx"]] += 1
            passed_attempts[res["prompt_idx"]] += bool(res["passed"])
        if res["passed"]:
            raw_passed_prompts.add(res["prompt_idx"])
            raw_passed_per_env[res["env_name"]] += 1
            passed_prompts_by_env[res["env_name"]].add(res["prompt_idx"])
            model_raw_passes[res["model_name"]] += 1
        flags = hard_flags(res["row"]) if red_flag_gates and res["row"] is not None else []
        if flags:
            rejection_reasons[f"red_flag:{flags[0]}"] += 1
        elif res["row"] is not None and res.get("hinted") and reference_mention(res["row"]):
            rejection_reasons[_REASON_REFERENCE_MENTION] += 1
        elif res["row"] is not None:
            candidates_by_prompt[res["prompt_idx"]].append(res)
        elif res["reason"]:
            rejection_reasons[res["reason"]] += 1

    always_solved_prompts = {
        p_idx
        for p_idx, finished in completed_attempts.items()
        if finished >= always_solved_min_attempts and passed_attempts[p_idx] == finished
    }
    seen_hashes: set[str] = set()
    seen_task_ids: set[str] = set()
    for ex in existing_rows:
        seen_hashes.add(message_dedup_hash(ex))
        tid = str(ex.get("task_id") or "").strip()
        if tid:
            seen_task_ids.add(tid)

    accepted_raft_rows: list[dict[str, Any]] = []
    accepted_per_env: Counter[str] = Counter()
    efficiency: dict[str, list[float]] = defaultdict(list)
    for p_idx in sorted(candidates_by_prompt.keys()):
        if skip_always_solved and p_idx in always_solved_prompts:
            rejection_reasons["always_solved_prompt"] += len(candidates_by_prompt[p_idx])
            continue
        cands = _order_candidates(candidates_by_prompt[p_idx], selection_mode)
        excess = _efficiency_excess(cands) if selection_mode == "efficient" else {}
        kept_for_prompt = 0
        kept_ids: set[int] = set()
        for cand in cands:
            row = _journaled_row(cand, reasoning_effort)
            env_name = cand["env_name"]
            h = message_dedup_hash(row)
            tid = str(row.get("task_id") or "").strip()
            if h in seen_hashes or (tid and tid in seen_task_ids):
                rejection_reasons["duplicate_trajectory"] += 1
                continue
            if kept_for_prompt >= max_per_prompt_keep:
                rejection_reasons["per_prompt_cap"] += 1
                continue
            if max_per_env_keep > 0 and accepted_per_env[env_name] >= max_per_env_keep:
                rejection_reasons["per_env_cap"] += 1
                continue
            seen_hashes.add(h)
            if tid:
                seen_task_ids.add(tid)
            accepted_raft_rows.append(row)
            accepted_per_env[env_name] += 1
            accepted_prompts.add(p_idx)
            kept_for_prompt += 1
            kept_ids.add(id(cand))
            if excess:
                efficiency["kept_excess"].append(excess[id(cand)])
                efficiency["kept_turns"].append(cand["stats"]["asst_turns"])
                efficiency["kept_tokens"].append(cand["stats"]["seq_tokens"])
        if excess:
            efficiency["dropped_excess"].extend(excess[id(c)] for c in cands if id(c) not in kept_ids)

    merged_rows = [*existing_rows, *accepted_raft_rows]
    num_eval_prompts = len(selected_prompts)
    pass_at_k = round(len(raw_passed_prompts) / num_eval_prompts, 4) if num_eval_prompts else 0.0
    accepted_pass_at_k = round(len(accepted_prompts) / num_eval_prompts, 4) if num_eval_prompts else 0.0
    total_rollouts = len(results)
    total_raw_passed = sum(raw_passed_per_env.values())

    report = {
        "metrics/pass@k": pass_at_k,
        "metrics/pass@k_pct": round(100.0 * pass_at_k, 2),
        "metrics/accepted_pass@k": accepted_pass_at_k,
        "metrics/attempt_pass_rate": round(total_raw_passed / total_rollouts, 4) if total_rollouts else 0.0,
        "metrics/pass_rate_by_model": {
            m: round(model_raw_passes[m] / model_attempts[m], 4) for m in sorted(model_attempts)
        },
        "accepted_per_env": dict(sorted(accepted_per_env.items())),
        "raw_passed_per_env": dict(sorted(raw_passed_per_env.items())),
        "prompts_per_env": dict(sorted(prompts_per_env.items())),
        "pass_at_k_per_env": {
            env_name: round(len(passed_prompts_by_env[env_name]) / count, 4)
            for env_name, count in sorted(prompts_per_env.items())
        },
        "rejection_reasons": dict(sorted(rejection_reasons.items())),
        "prompt_filter_rejections": dict(sorted(prompt_rejections.items())),
        "num_prompts_input": num_prompts_input,
        "num_prompts_selected": num_eval_prompts,
        "k_per_prompt": k_per_prompt,
        "max_per_prompt_keep": max_per_prompt_keep,
        "prompts_always_solved": len(always_solved_prompts),
        "prompts_sometimes_solved": len(raw_passed_prompts - always_solved_prompts),
        "prompts_never_solved": num_eval_prompts - len(raw_passed_prompts),
        "total_rollouts": total_rollouts,
        "total_raw_passed": total_raw_passed,
        "total_accepted_raft": len(accepted_raft_rows),
        "existing_sft_rows": len(existing_rows),
        "merged_total_rows": len(merged_rows),
        "attempts_total": len(tasks),
        "attempts_pending": pending,
        "server_error_attempts": sum(1 for res in results if res["status"] == _STATUS_SERVER_ERROR),
        "usage_tokens": dict(sorted(usage_totals.items())),
        "vllm_urls": vllm_urls,
        "served_model_names": served_model_names,
    }
    metric_lines = [res["request_metrics"] for res in results if res.get("request_metrics")]
    if metric_lines:
        report["request_metrics"] = _request_metrics_report(metric_lines)
    hinted_results = [res for res in results if res.get("hinted")]
    if hinted_results:
        report["hinted_resolve"] = {
            "hinted_attempts": len(hinted_results),
            "unhinted_attempts": len(results) - len(hinted_results),
            "hinted_wins": sum(bool(res["passed"]) for res in hinted_results),
            "hinted_wins_rejected_reference_mention": rejection_reasons[_REASON_REFERENCE_MENTION],
            "accepted_hinted_per_env": dict(
                sorted(Counter(r["env_name"] for r in accepted_raft_rows if r["source"] == _HINTED_SOURCE).items())
            ),
        }
    if any("repetition_retries" in res for res in results):
        report["repetition_retries"] = {
            "retries": sum(res.get("repetition_retries", 0) for res in results),
            "repetition_turns": sum(res.get("repetition_turns", 0) for res in results),
            "salt_changes": sum(res.get("salt_changes", 0) for res in results),
            "discarded_completion_tokens": sum(res.get("discarded_completion_tokens", 0) for res in results),
            "attempts_with_retry": len(retried),
            "attempts_with_retry_passed": sum(1 for res in retried if res["passed"]),
        }
    if any("length_checks" in res for res in results):
        report["prompt_length_avoidance"] = {
            name: sum(res.get(name, 0) for res in results) for name in _LENGTH_STAT_NAMES
        }
    if selection_mode == "efficient":
        report["efficiency"] = {
            "kept_mean_excess": _mean(efficiency["kept_excess"]),
            "dropped_mean_excess": _mean(efficiency["dropped_excess"]),
            "kept_mean_turns": _mean(efficiency["kept_turns"]),
            "kept_mean_tokens": _mean(efficiency["kept_tokens"]),
        }
    return merged_rows, report


def harvest_trajectories(
    *,
    prompts: list[dict[str, Any]],
    vllm_urls: list[str],
    served_model_names: list[str],
    holdout_index: HoldoutIndex,
    journal_path: Path,
    existing_sft_rows: list[dict[str, Any]] | None = None,
    tokenizer: Any | None = None,
    max_prompts: int = 120,
    k_per_prompt: int = 4,
    max_turns: int = 18,
    max_new_tokens: int = 2048,
    temperature: float = 0.7,
    top_p: float = 0.95,
    concurrency: int = 48,
    max_per_prompt_keep: int = 2,
    max_per_env_keep: int = 24,
    max_seq_tokens: int = 28672,
    max_tool_errors: int = 2,
    min_pre_submit_probes: int = 1,
    selection_mode: str = "median",
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
    max_episode_completion_tokens: int = 0,
    max_episode_prompt_tokens: int = 0,
    repetition_min_count: int = 0,
    repetition_max_pattern_size: int = 32,
    cache_salt_mode: str = "none",
    repetition_retries: int = 0,
    avoid_prompt_token_multiple: int = 0,
    seed: int = 20261203,
    reasoning_effort: str | None = None,
    pipe_dir: str | None = None,
    env_factory: Callable[[str, int, str | None], Any] | None = None,
    completion_fn: Callable[..., dict[str, Any]] | None = None,
    count_tokens_fn: Callable[..., int] | None = None,
    select_only: bool = False,
    red_flag_gates: bool = True,
    skip_always_solved: bool = False,
    always_solved_min_attempts: int = 2,
    hints: dict[tuple[str, int], dict[str, Any]] | None = None,
    allow_unhinted: bool = False,
    history_reasoning: str = "strip",
    stop_event: threading.Event | None = None,
    progress_every: int = 50,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sample the attempts missing from ``journal_path``, then select and merge from the journal alone.

    ``select_only`` skips sampling and checks the journal only against the settings that decide which attempts
    exist. Raises ``ValueError`` if an existing journal was written with different sampling settings.
    ``report["attempts_pending"]`` counts attempts without a completed journal record.
    """
    validate_reasoning_effort(reasoning_effort)
    if history_reasoning not in HISTORY_REASONING_MODES and not select_only:
        raise ValueError(
            f"history_reasoning must be one of {list(HISTORY_REASONING_MODES)}, got {history_reasoning!r}"
        )
    if max_episode_completion_tokens < 0 and not select_only:
        raise ValueError(f"max_episode_completion_tokens must be >= 0, got {max_episode_completion_tokens}")
    if max_episode_prompt_tokens < 0 and not select_only:
        raise ValueError(f"max_episode_prompt_tokens must be >= 0, got {max_episode_prompt_tokens}")
    if not select_only:
        if repetition_min_count < 0:
            raise ValueError(f"repetition_min_count must be >= 0, got {repetition_min_count}")
        if avoid_prompt_token_multiple < 0 or avoid_prompt_token_multiple == 1:
            raise ValueError(f"avoid_prompt_token_multiple must be 0 or at least 2, got {avoid_prompt_token_multiple}")
        if repetition_retries < 0:
            raise ValueError(f"repetition_retries must be >= 0, got {repetition_retries}")
        if cache_salt_mode not in CACHE_SALT_MODES:
            raise ValueError(f"cache_salt_mode must be one of {list(CACHE_SALT_MODES)}, got {cache_salt_mode!r}")
        if repetition_max_pattern_size < 1:
            raise ValueError(f"repetition_max_pattern_size must be >= 1, got {repetition_max_pattern_size}")
    if reasoning_effort is None:
        logger.warning(
            "No --reasoning_effort: rows are labelled by the legacy rule (medium or none), but the chat template "
            "default equals high, so those labels do not describe the sampling condition."
        )
    selected_prompts, prompt_rejections = select_prompts(prompts, holdout_index, max_prompts=max_prompts, seed=seed)
    unique_envs = sorted({str(p["env_name"]) for p in selected_prompts if p.get("env_name")})
    slate = ",".join(unique_envs) if unique_envs else "calibrated_mcc"

    def _default_env_factory(slate_arg: str, turns: int, pdir: str | None) -> Any:
        cfg: dict[str, Any] = {"slate": slate_arg, "enable_edit_to_diff": True, "max_turns": turns}
        if pdir:
            cfg["pipe_dir"] = pdir
        return build_environment("cobalt_ctf", cfg)

    run_header = {
        "type": _ROW_HEADER,
        "version": _JOURNAL_VERSION,
        "seed_scheme": _SEED_SCHEME,
        "selected_prompts_sha256": hashlib.sha256(
            json.dumps(selected_prompts, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
        "temperature": temperature,
        "top_p": top_p,
        "max_turns": max_turns,
        "max_new_tokens": max_new_tokens,
        "seed": seed,
        "served_model_names": served_model_names,
        "reasoning_effort": reasoning_effort,
        "max_seq_tokens": max_seq_tokens,
        "max_tool_errors": max_tool_errors,
        "min_pre_submit_probes": min_pre_submit_probes,
        "request_timeout": request_timeout,
        "max_episode_completion_tokens": max_episode_completion_tokens,
        "max_episode_prompt_tokens": max_episode_prompt_tokens,
        "repetition_min_count": repetition_min_count,
        "repetition_max_pattern_size": repetition_max_pattern_size,
        "cache_salt_mode": cache_salt_mode,
        "repetition_retries": repetition_retries,
        "avoid_prompt_token_multiple": avoid_prompt_token_multiple,
        "red_flag_gates": red_flag_gates,
        "hints_file": hints is not None,
        "history_reasoning": history_reasoning,
    }
    journal_header, records, valid_size = restore_journal(journal_path)
    if journal_header is not None:
        compared = (
            {name: run_header[name] for name in _SELECTION_HEADER_FIELDS}
            if select_only
            else {name: value for name, value in run_header.items() if name not in _RESUME_UNCHECKED_HEADER_FIELDS}
        )
        verify_journal_header(journal_header, compared, journal_path)
    elif select_only:
        raise FileNotFoundError(f"--select_only needs an existing journal at {journal_path}.")

    tasks = _build_attempt_tasks(selected_prompts, k_per_prompt, vllm_urls, served_model_names)
    if hints is not None and not select_only:
        unhinted = {(t["env_name"], t["seed"]) for t in tasks} - hints.keys()
        if unhinted and not allow_unhinted:
            raise ValueError(
                f"{len(unhinted)} of {len(selected_prompts)} selected prompts have no hint; "
                "add them to --hints_jsonl or pass --allow_unhinted."
            )
    if not select_only:
        validate_seed_ranges(
            base_seed=seed, num_prompts=len(selected_prompts), k_per_prompt=k_per_prompt, max_turns=max_turns
        )
        completed = {_attempt_key(r) for r in records if r["status"] == _STATUS_COMPLETED}
        pending = [t for t in tasks if _attempt_key(t) not in completed]
        logger.info(
            "Journal %s: %d of %d attempts already completed, %d to run.",
            journal_path,
            len(tasks) - len(pending),
            len(tasks),
            len(pending),
        )
        journal = _AttemptJournal(journal_path, run_header, valid_size)
        try:
            sample_attempts(
                tasks=pending,
                journal=journal,
                stop_event=stop_event or threading.Event(),
                progress=_SamplingProgress(
                    total=len(tasks), already_done=len(tasks) - len(pending), every=progress_every
                ),
                holdout_index=holdout_index,
                tokenizer=tokenizer,
                make_env=env_factory or _default_env_factory,
                call_vllm=completion_fn or chat_completion_vllm,
                slate=slate,
                pipe_dir=pipe_dir,
                max_turns=max_turns,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                concurrency=concurrency,
                max_seq_tokens=max_seq_tokens,
                max_tool_errors=max_tool_errors,
                min_pre_submit_probes=min_pre_submit_probes,
                seed=seed,
                reasoning_effort=reasoning_effort,
                request_timeout=request_timeout,
                max_episode_completion_tokens=max_episode_completion_tokens,
                max_episode_prompt_tokens=max_episode_prompt_tokens,
                repetition_min_count=repetition_min_count,
                repetition_max_pattern_size=repetition_max_pattern_size,
                cache_salt_mode=cache_salt_mode,
                repetition_retries=repetition_retries,
                count_tokens=count_tokens_fn or count_prompt_tokens_vllm,
                avoid_prompt_token_multiple=avoid_prompt_token_multiple,
                red_flag_gates=red_flag_gates,
                hints=hints,
                history_reasoning=history_reasoning,
            )
        finally:
            journal.close()
        _, records, _ = restore_journal(journal_path)

    rows, report = select_from_journal(
        records=records,
        tasks=tasks,
        selected_prompts=selected_prompts,
        prompt_rejections=prompt_rejections,
        num_prompts_input=len(prompts),
        existing_rows=list(existing_sft_rows or []),
        k_per_prompt=k_per_prompt,
        max_per_prompt_keep=max_per_prompt_keep,
        max_per_env_keep=max_per_env_keep,
        selection_mode=selection_mode,
        vllm_urls=vllm_urls,
        served_model_names=served_model_names,
        reasoning_effort=reasoning_effort,
        red_flag_gates=red_flag_gates,
        skip_always_solved=skip_always_solved,
        always_solved_min_attempts=always_solved_min_attempts,
    )
    if "prompt_length_avoidance" in report:
        report["prompt_length_avoidance"]["multiple"] = (journal_header or run_header).get(
            "avoid_prompt_token_multiple"
        )
    return rows, report


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_tokenizer(tokenizer_path: str | None) -> Any | None:
    if tokenizer_path:
        return AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=False)
    try:
        tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Small", local_files_only=True)
        tok.pad_token = "<|endoftext|>"
        return tok
    except Exception:
        logger.warning("Local Inkling-2 tokenizer unavailable and --tokenizer_path omitted; estimating token lengths.")
        return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Cobalt CTF RAFT harvester."""
    parser = argparse.ArgumentParser(description="Parallel multi-server on-policy RAFT harvester for Cobalt CTF.")
    parser.add_argument(
        "--vllm_url", type=str, default=None, help="Comma-separated vLLM base URLs (required unless --select_only)."
    )
    parser.add_argument(
        "--served_model_names",
        type=str,
        default="stage1-sft,stage2-final",
        help="Comma-separated served model/adapter names spanned across k attempts.",
    )
    parser.add_argument("--prompts_jsonl", type=str, required=True)
    parser.add_argument("--existing_sft_jsonl", type=str, default=None)
    parser.add_argument(
        "--holdout_paths",
        type=str,
        default=",".join(DEFAULT_HOLDOUT_PATHS),
        help="Comma-separated holdout JSONL paths for strict 13-gram & seed decontamination.",
    )
    parser.add_argument("--output_sft_jsonl", type=str, required=True)
    parser.add_argument("--report_json", type=str, default=None)
    parser.add_argument("--max_prompts", type=int, default=120)
    parser.add_argument("--k_per_prompt", type=int, default=4)
    parser.add_argument("--max_turns", type=int, default=18)
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--concurrency", type=int, default=48)
    parser.add_argument("--max_per_prompt_keep", type=int, default=2)
    parser.add_argument("--max_per_env_keep", type=int, default=24)
    parser.add_argument("--max_seq_tokens", type=int, default=28672)
    parser.add_argument("--max_tool_errors", type=int, default=2)
    parser.add_argument("--min_pre_submit_probes", type=int, default=1)
    parser.add_argument("--selection_mode", type=str, choices=SELECTION_MODES, default="median")
    parser.add_argument(
        "--request_timeout",
        type=float,
        default=DEFAULT_REQUEST_TIMEOUT,
        help="Seconds one chat-completion request may take before it counts as a server error.",
    )
    parser.add_argument(
        "--max_episode_completion_tokens",
        type=int,
        default=0,
        help="Stop a still-running episode once its turns' reported completion tokens reach this (0 = off).",
    )
    parser.add_argument(
        "--max_episode_prompt_tokens",
        type=int,
        default=0,
        help="Stop a still-running episode once a turn's reported prompt tokens reach this (0 = off).",
    )
    parser.add_argument(
        "--repetition_min_count",
        type=int,
        default=0,
        help="Ask the server to end a turn that repeats a pattern this many times (0 = off); such an episode stops.",
    )
    parser.add_argument("--repetition_max_pattern_size", type=int, default=32)
    parser.add_argument(
        "--avoid_prompt_token_multiple",
        type=int,
        default=0,
        help="Pad a request whose prompt token count (server /tokenize) is a multiple of this (0 = off).",
    )
    parser.add_argument(
        "--repetition_retries",
        type=int,
        default=0,
        help="Re-send a turn the server ended with finish reason repetition up to this many times (0 = off).",
    )
    parser.add_argument(
        "--cache_salt_mode",
        choices=CACHE_SALT_MODES,
        default="none",
        help="'request' sends a fresh random cache_salt with every HTTP request.",
    )
    parser.add_argument("--tokenizer_path", type=str, default=None)
    parser.add_argument("--reasoning_effort", type=str, default=None)
    parser.add_argument("--pipe_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument(
        "--journal_jsonl",
        type=str,
        default=None,
        help="Append-only attempt journal for resume and selection (default: --output_sft_jsonl with .journal.jsonl).",
    )
    parser.add_argument(
        "--select_only",
        action="store_true",
        help="Skip sampling; rebuild --output_sft_jsonl and --report_json from the journal with the current caps.",
    )
    parser.add_argument(
        "--no_red_flag_gates",
        action="store_true",
        help="Accept rollouts the trajectory red-flag detectors reject (leaked tool markup, loops, grader talk, ...).",
    )
    parser.add_argument(
        "--skip_always_solved",
        action="store_true",
        help="Select no rows from a prompt whose completed attempts all passed (selection time only).",
    )
    parser.add_argument(
        "--always_solved_min_attempts",
        type=int,
        default=2,
        help="Completed attempts a prompt needs before --skip_always_solved treats it as always solved.",
    )
    parser.add_argument(
        "--hints_jsonl",
        type=str,
        default=None,
        help="Hinted re-solve: rows with env_name, seed, hint appended to the sent first user message only.",
    )
    parser.add_argument(
        "--allow_unhinted", action="store_true", help="With --hints_jsonl, run prompts without a hint unhinted."
    )
    parser.add_argument(
        "--history_reasoning",
        choices=HISTORY_REASONING_MODES,
        default="strip",
        help="'keep' re-sends earlier assistant turns of an episode with the reasoning the server returned.",
    )
    parser.add_argument(
        "--progress_every", type=int, default=50, help="Log a progress line every N finished attempts."
    )
    return parser.parse_args(argv)


@contextmanager
def _stop_on_signals(stop_event: threading.Event) -> Iterator[None]:
    """Set ``stop_event`` on the first SIGINT/SIGTERM; a second signal takes the default action."""

    def _handler(signum: int, _frame: Any) -> None:
        logger.warning(
            "Signal %d received: finishing in-flight work, then writing outputs. Signal again to abort.", signum
        )
        stop_event.set()
        signal.signal(signum, signal.SIG_DFL)

    previous = {sig: signal.signal(sig, _handler) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for harvesting and merging RAFT trajectories."""
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)

    vllm_urls = [u.strip() for u in (args.vllm_url or "").split(",") if u.strip()]
    served_models = [m.strip() for m in args.served_model_names.split(",") if m.strip()]
    if not vllm_urls and not args.select_only:
        raise ValueError("At least one --vllm_url must be specified")
    if not served_models:
        raise ValueError("At least one --served_model_names entry must be specified")

    if args.allow_unhinted and not args.hints_jsonl:
        raise ValueError("--allow_unhinted needs --hints_jsonl")
    hints = read_hints(Path(args.hints_jsonl)) if args.hints_jsonl else None
    holdout_files = [resolve_holdout_path(p.strip()) for p in args.holdout_paths.split(",") if p.strip()]
    holdout_index = HoldoutIndex.from_paths(holdout_files)
    prompts = _load_jsonl(Path(args.prompts_jsonl))
    existing_rows = _load_jsonl(Path(args.existing_sft_jsonl)) if args.existing_sft_jsonl else []
    tokenizer = None if args.select_only else _load_tokenizer(args.tokenizer_path)
    out_path = Path(args.output_sft_jsonl)
    journal_path = Path(args.journal_jsonl) if args.journal_jsonl else out_path.with_suffix(".journal.jsonl")
    stop_event = threading.Event()

    with _stop_on_signals(stop_event):
        merged_rows, report = harvest_trajectories(
            prompts=prompts,
            vllm_urls=vllm_urls,
            served_model_names=served_models,
            holdout_index=holdout_index,
            journal_path=journal_path,
            existing_sft_rows=existing_rows,
            tokenizer=tokenizer,
            max_prompts=args.max_prompts,
            k_per_prompt=args.k_per_prompt,
            max_turns=args.max_turns,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            concurrency=args.concurrency,
            max_per_prompt_keep=args.max_per_prompt_keep,
            max_per_env_keep=args.max_per_env_keep,
            max_seq_tokens=args.max_seq_tokens,
            max_tool_errors=args.max_tool_errors,
            min_pre_submit_probes=args.min_pre_submit_probes,
            selection_mode=args.selection_mode,
            request_timeout=args.request_timeout,
            max_episode_completion_tokens=args.max_episode_completion_tokens,
            max_episode_prompt_tokens=args.max_episode_prompt_tokens,
            repetition_min_count=args.repetition_min_count,
            repetition_max_pattern_size=args.repetition_max_pattern_size,
            cache_salt_mode=args.cache_salt_mode,
            repetition_retries=args.repetition_retries,
            avoid_prompt_token_multiple=args.avoid_prompt_token_multiple,
            seed=args.seed,
            reasoning_effort=args.reasoning_effort,
            pipe_dir=args.pipe_dir,
            select_only=args.select_only,
            red_flag_gates=not args.no_red_flag_gates,
            skip_always_solved=args.skip_always_solved,
            always_solved_min_attempts=args.always_solved_min_attempts,
            hints=hints,
            allow_unhinted=args.allow_unhinted,
            history_reasoning=args.history_reasoning,
            stop_event=stop_event,
            progress_every=args.progress_every,
        )

    save_text_atomic(out_path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in merged_rows))
    report_path = Path(args.report_json) if args.report_json else out_path.with_suffix(".report.json")
    save_text_atomic(report_path, json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

    if stop_event.is_set() and report["attempts_pending"]:
        raise SystemExit(
            f"Stopped early with {report['attempts_pending']} attempts pending. Outputs were written from the "
            f"journal; rerun the same command to resume from {journal_path}."
        )


if __name__ == "__main__":
    main()
