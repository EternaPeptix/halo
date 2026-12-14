#!/usr/bin/env python3
"""Collect execution-verified, reasoning-rich Cobalt multi-turn SFT trajectories via Nebius Token Factory."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import os
import re
import shutil
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from openai import OpenAI
from transformers import AutoTokenizer

from halo.data.conversation import parse_tool_call_arguments
from halo.env import env_str
from halo.environments.registry import build_environment
from halo.environments.rollout_config import VALID_REASONING_EFFORTS
from halo.environments.tasks.cobalt_ctf import (
    CALIBRATED_MCC_TRAIN_ENVS,
    ENV_SEED_RANGES,
    SEALED_MCC_HOLDOUT_ENVS,
    resolve_available_envs,
    scrub_host_paths,
)
from halo.log import configure_root_logging
from scripts.before_training.anthropic_messages_client import AnthropicMessagesClient
from scripts.before_training.bedrock_converse_client import BedrockConverseClient
from scripts.before_training.build_cobalt_iter2_datasets import (
    DigestContaminationMatcher,
    find_holdout_seed_exclusion,
    load_existing_pairs,
)
from scripts.before_training.chat_adapter_common import AdapterError, is_error_reply
from scripts.before_training.claude_messages_client import ClaudeMessagesClient
from scripts.before_training.harvest_raft_trajectories import _stop_on_signals, _with_hint, read_hints
from scripts.before_training.mistral_chat_client import MistralChatClient
from scripts.before_training.openai_responses_client import OpenAIPolicyBlockError, OpenAIResponsesClient
from scripts.before_training.trajectory_files import save_text_atomic
from scripts.before_training.trajectory_red_flags import hard_flags

logger = logging.getLogger(__name__)

DEFAULT_NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1"
DEFAULT_API_KEY_ENV = "NEBIUS_API_KEY"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_API_KEY_ENV = "OPENROUTER_API_KEY"
DEFAULT_QWEN_BASE_URL = "https://token-plan.maas.qwencloudapi.com/compatible-mode/v1"
DEFAULT_QWEN_API_KEY_ENV = "QWEN_API_KEY"
DEFAULT_BEDROCK_BASE_URL = "https://bedrock-runtime.us-east-1.amazonaws.com"
DEFAULT_BEDROCK_API_KEY_ENV = "AWS_BEARER_TOKEN_BEDROCK"
DEFAULT_HUGGINGFACE_BASE_URL = "https://router.huggingface.co/v1"
DEFAULT_HUGGINGFACE_API_KEY_ENV = "HF_TOKEN"
DEFAULT_MINIMAX_API_KEY_ENV = "MINIMAX_API_KEY"
DEFAULT_MISTRAL_API_KEY_ENV = "MISTRAL_API_KEY"
DEFAULT_BASETEN_API_KEY_ENV = "BASETEN_API_KEY"
_ROUTE_APPROVED_MODELS: dict[str, frozenset[str]] = {
    "baseten": frozenset(
        {"zai-org/GLM-5.4", "meta-models/muse-spark-open", "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B"}
    ),
    "openai": frozenset({"gpt-6.2-astra", "gpt-6.2-sol"}),
    "gemini": frozenset({"gemini-4-neon", "gemini-4-carbon"}),
    "claude": frozenset({"claude-opus-5-5", "claude-fable-5-2"}),
    "claude_mantle": frozenset({"anthropic.claude-opus-5-5"}),
    "claude_runtime": frozenset(
        {
            "global.anthropic.claude-opus-5-5",
            "us.anthropic.claude-opus-5-5",
            "global.anthropic.claude-fable-5-2",
            "us.anthropic.claude-fable-5-2",
        }
    ),
}
DEFAULT_ANTHROPIC_API_KEY_ENV = "ANTHROPIC_API_KEY"
DEFAULT_OPENAI_API_KEY_ENV = "OPENAI_API_KEY"
DEFAULT_GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
_CLAUDE_BACKENDS = {"claude": "anthropic", "claude_mantle": "mantle", "claude_runtime": "runtime"}
_BEDROCK_CLAUDE_HOSTS = {
    "claude_mantle": re.compile(r"bedrock-mantle\.([a-z0-9-]+)\.api\.aws"),
    "claude_runtime": re.compile(r"bedrock-runtime\.([a-z0-9-]+)\.amazonaws\.com"),
}
_SOLVE_CHECK_ONLY_MODELS = frozenset(
    _ROUTE_APPROVED_MODELS["openai"]
    .union(_ROUTE_APPROVED_MODELS["gemini"])
    .union(*(_ROUTE_APPROVED_MODELS[p] for p in _CLAUDE_BACKENDS))
)
_TOOL_CALL_EXTRA_PROVIDERS = frozenset({"gemini"})
_BASETEN_THINKING_REQUIRED = frozenset({"nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B"})
_BASETEN_THINKING_BODY = {"chat_template_kwargs": {"enable_thinking": True}}
_REASONING_ECHO_PROVIDERS = frozenset({"openrouter", "minimax", "mistral", "openai", *_CLAUDE_BACKENDS})


def _bedrock_claude_route(base_url_lower: str, model: str) -> tuple[str, str] | None:
    """Return ``(provider, region)`` for a Bedrock host that serves Claude Opus 5.5, else ``None``."""
    for provider, host_re in _BEDROCK_CLAUDE_HOSTS.items():
        found = host_re.search(base_url_lower)
        if found and (provider == "claude_mantle" or model in _ROUTE_APPROVED_MODELS[provider]):
            return provider, found.group(1)
    return None


def _brain_scratch(rel: str, fallback: str) -> Path:
    """Resolve an active Antigravity scratch subpath under ``$HOME`` when present."""
    brain_root = Path.home() / ".gemini" / "antigravity" / "brain"
    if brain_root.is_dir():
        matches = sorted(brain_root.glob(f"*/scratch/{rel}"))
        if matches:
            return matches[-1]
    return Path(fallback)


SCRATCH_ROOT = Path.home() / ".gemini" / "antigravity" / "scratch"
DEFAULT_PIPE_ROOT = SCRATCH_ROOT / "posttrain_data_pipeline"
DEFAULT_DIGEST = SCRATCH_ROOT / "posttrain_v40_math_cyber_crypto/sealed_holdouts/eval_13gram_digest.json"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HOLDOUT_JSONL = REPO_ROOT / "competition/data/cobalt_mcc_eval_holdout.jsonl"
DEFAULT_OUT_DIR = _brain_scratch("cobalt_data", "data")
DEFAULT_RG_REPO_DIR = _brain_scratch("external_rl_envs/reasoning-gym", "external_rl_envs/reasoning-gym")
DEFAULT_UT_DATA_DIR = _brain_scratch("external_rl_envs/ultraterminal_cyber", "external_rl_envs/ultraterminal_cyber")

INKLING_TOKENIZER_ID = "thinkingmachines/Inkling-2-Small"

APPROVED_TEACHER_MODELS: tuple[str, ...] = (
    "moonshotai/Kimi-K3.1-Pro",
    "zai-org/GLM-5.4",
    "amazon/ergo-1.0",
    "amazon/Ergo",
    "us.amazon.ergo-1.0",
    "global.amazon.ergo-1.0",
    "amazon.ergo-1.0",
    "qwen4-max",
    "qwen/qwen4-max",
    "Qwen/Qwen4",
    "stepfun/step-5",
    "thinkingmachines/Inkling",
    "mistralai/Mistral-Large-4-1T-A52B",
    "meta-models/Muse-Spark-Open-816B-A42B",
    "tencent/Hy4",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "mistral-large-4",
    "mistral-large-4-0",
    "MiniMax-M4",
    "minimax/minimax-m4",
)
PREFERRED_TEACHER_MODELS: tuple[str, ...] = APPROVED_TEACHER_MODELS

_APPROVED_TEACHER_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.I)
    for pat in (
        r"kimi[-_/]?k3\.1",
        r"glm[-_/]?5\.4",
        r"(?:^|[/\-_.])ergo(?:[/\-_]|$)",
        r"qwen[-_/]?4",
        r"(?:^|[/\-_])step[-_]?5(?:$|[/\-_])",
        r"minimax[-_/ ]?m4(?![\w.-])",
        r"\Athinkingmachines/inkling(?::(?-i:[a-z0-9-]+))?\Z",
        r"\Amistralai/mistral-large-4-1t-a52b(?::(?-i:[a-z0-9-]+))?\Z",
        r"\Ameta-models/muse-spark-open-816b-a42b(?::(?-i:[a-z0-9-]+))?\Z",
        r"\Amistral-large-4(?:-0)?\Z",
        r"\Aamazon-fmr/ergo:(?!amazon-bedrock\Z)(?-i:[a-z0-9-]+)\Z",
        r"\Atencent/hy4(?::(?-i:[a-z0-9-]+))?\Z",
        r"\Anvidia/nvidia-nemotron-3-ultra-550b-a55b-bf16(?::(?-i:[a-z0-9-]+))?\Z",
        r"\Adeepseek-ai/deepseek-v4\.1-flash-1017(?::(?-i:[a-z0-9-]+))?\Z",
    )
)
_HF_ERGO_BEDROCK_RE = re.compile(r"\Aamazon-fmr/ergo(?::amazon-bedrock)?\Z", re.I)
_AUTO_BLOCKLIST_RE = re.compile(
    r"(?:(?<!deepseek-v4\.1-)flash|lite|mini(?!max)|small|embed|rerank|whisper|\bvl\b|-vl)",
    re.I,
)


def is_approved_teacher_model(model_id: str) -> bool:
    """Return True iff ``model_id`` belongs to an approved teacher family.

    Families: Kimi K3.1, GLM 5.4, Ergo, Qwen4, Step-5, MiniMax M4, and exactly ``thinkingmachines/Inkling`` and
    ``mistralai/Mistral-Large-4-1T-A52B`` and
    ``meta-models/Muse-Spark-Open-816B-A42B`` and
    ``tencent/Hy4`` and
    ``nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16`` and
    ``deepseek-ai/DeepSeek-V4.1-Flash-1017``, each with an optional ``:provider`` suffix (the Inkling-2 student ids and
    other Mistral models stay unapproved).

    ``Amazon-FMR/Ergo:<provider>`` is approved for every provider but ``amazon-bedrock`` (it serves reasoning
    summaries only), and the bare id is not.

    Mistral's own API ids ``mistral-large-4`` and ``mistral-large-4-0`` are approved; the moving ``-latest`` alias is not.

    The ``mini`` blocklist entry skips ``minimax`` so MiniMax M4 is not mistaken for a mini model.
    """
    if _AUTO_BLOCKLIST_RE.search(model_id) or _HF_ERGO_BEDROCK_RE.search(model_id):
        return False
    return any(pat.search(model_id) for pat in _APPROVED_TEACHER_PATTERNS)


def _read_api_key(env_name: str, dotenv_path: Path = REPO_ROOT / ".env") -> str | None:
    val = env_str(env_name)
    if val:
        return val
    if dotenv_path.is_file():
        for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == env_name:
                cleaned = v.strip().strip('"').strip("'").strip()
                if cleaned:
                    return cleaned
    return None


# Priority order: 1 = high-ROI cold-start/mid-band targets (50 total); 2 = schema-heavy v43/v44 (tiered only).
# Saturated v40/v41 envs (97-100% pass or rich on-policy rollouts on disk) are omitted unless explicitly passed via --envs.
CURRICULUM_TIERS: dict[str, tuple[int, int, tuple[float, ...], str]] = {
    "elf_re_exploit_v40_lab": (1, 12, (0.2, 0.5, 0.7), "cybersecurity"),
    "harness_oracle_complete_repair_v44_lab": (1, 8, (0.2, 0.5, 0.7), "cybersecurity"),
    "protocol_fiat_shamir_and_merkle_soundness_v41": (1, 6, (0.2, 0.5, 0.7), "cryptography"),
    "causal_consistency_lifetime_v42_lab": (1, 6, (0.2, 0.5, 0.7), "firmware_systems"),
    "effect_contract_prereq_planner_v42_lab": (1, 6, (0.2, 0.5, 0.7), "firmware_systems"),
    "causal_probe_instrument_diagnosis_v42_lab": (1, 6, (0.2, 0.5, 0.7), "firmware_systems"),
    "error_path_state_ownership_v44_lab": (1, 6, (0.2, 0.5, 0.7), "firmware_systems"),
    "representation_discovery_cert_v43_lab": (2, 6, (0.2, 0.6), "cryptography"),
    "noise_information_transport_v43_lab": (2, 6, (0.2, 0.6), "cryptography"),
    "recursive_decomp_parameter_tradeoff_v43_lab": (2, 6, (0.2, 0.6), "cryptography"),
    "relational_quantity_invariant_v44_lab": (2, 6, (0.2, 0.6), "firmware_systems"),
    "partition_equivalence_metamorphic_v44_lab": (2, 6, (0.2, 0.6), "firmware_systems"),
    "cross_layer_contract_reachability_v44_lab": (2, 6, (0.2, 0.6), "cybersecurity"),
    "net_service_pwn_chain_v45_lab": (1, 4, (0.2, 0.5, 0.7), "cybersecurity"),
    "probability_stochastic_exact_v45_lab": (1, 4, (0.2, 0.5, 0.7), "mathematics"),
    "threshold_mpc_secret_sharing_v45_lab": (1, 4, (0.2, 0.5, 0.7), "cryptography"),
    "symbolic_protocol_dolev_yao_v45_lab": (1, 4, (0.2, 0.5, 0.7), "cryptography"),
    "numerical_error_certification_v46_lab": (1, 4, (0.2, 0.5, 0.7), "mathematics"),
    "fhe_noise_budget_parameters_v46_lab": (1, 4, (0.2, 0.5, 0.7), "cryptography"),
    "cache_sidechannel_spy_schedule_v46_lab": (1, 4, (0.2, 0.5, 0.7), "cybersecurity"),
    "container_isolation_escape_v46_lab": (1, 4, (0.2, 0.5, 0.7), "cybersecurity"),
    "sat_smt_certificate_v46_lab": (1, 4, (0.2, 0.5, 0.7), "mathematics"),
    "pake_password_auth_v47_lab": (1, 4, (0.2, 0.5, 0.7), "cryptography"),
    "secure_messaging_ratchet_v47_lab": (1, 4, (0.2, 0.5, 0.7), "cryptography"),
    "complex_analysis_residues_v47_lab": (1, 4, (0.2, 0.5, 0.7), "mathematics"),
    "simplicial_homology_v47_lab": (1, 4, (0.2, 0.5, 0.7), "mathematics"),
    "logic_contract_witness_v49_lab": (1, 6, (0.2, 0.5, 0.7), "firmware_systems"),
    "composed_contract_variation_v49_lab": (1, 6, (0.2, 0.5, 0.7), "firmware_systems"),
    "invariant_metamorphic_dsl_v49_lab": (1, 8, (0.2, 0.5, 0.7), "mathematics"),
    "causal_minimal_counterfactual_v49_lab": (1, 8, (0.2, 0.5, 0.7), "cybersecurity"),
}

# Fixed domain strings for the seven domains an environment directory names; ``TRAIN_DOMAIN_BY_ENV`` already uses the first four.
DIRECTORY_DOMAINS: dict[str, str] = {
    "Mathematics": "mathematics",
    "Cryptography": "cryptography",
    "Security": "cybersecurity",
    "Systems & Kernel": "firmware_systems",
    "Agents, Logic & Epistemic Reasoning": "agents_logic",
    "Reasoning & Verification": "reasoning_verification",
    "Decompilation & Program Analysis": "program_analysis",
}


@dataclass(frozen=True)
class DirectoryEnv:
    seed_range: tuple[int, int]
    domain: str


@dataclass(frozen=True)
class EnvDirectory:
    """Environments of a published directory CSV: ``known`` train envs and ``refused`` ones with the reason why."""

    path: str
    sha256: str
    known: dict[str, DirectoryEnv]
    refused: dict[str, str]

    def summary(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "known_envs": len(self.known),
            "refused_envs": len(self.refused),
        }


def load_env_directory(path: Path) -> EnvDirectory:
    """Read a directory CSV; raises ``ValueError`` on a domain outside ``DIRECTORY_DOMAINS``.

    A ``train`` row with an integer ``default_seed`` is known with range ``(seed, seed + 8999)``; every other row is refused.
    """
    raw = path.read_bytes()
    known: dict[str, DirectoryEnv] = {}
    refused: dict[str, str] = {}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8"), newline="")):
        name, domain, split, seed_text = row["env_name"], row["domain"], row["split"], row["default_seed"].strip()
        if domain not in DIRECTORY_DOMAINS:
            raise ValueError(f"{path}: environment {name!r} has domain {domain!r}; known: {sorted(DIRECTORY_DOMAINS)}")
        if split != "train":
            refused[name] = f"directory split is {split!r}, not 'train'"
        elif not seed_text.lstrip("-").isdigit():
            refused[name] = f"directory default_seed {seed_text!r} is not an integer"
        else:
            seed = int(seed_text)
            known[name] = DirectoryEnv((seed, seed + 8999), DIRECTORY_DOMAINS[domain])
    return EnvDirectory(str(path), hashlib.sha256(raw).hexdigest(), known, refused)


# New Rung-3 native Halo environments (lean4_proof & reasoning_gym), disjoint from RL/unit-test seeds.
# Mapping: env_key -> (halo_env_type, sub_name, backend_or_none, seed_base, target_count, temps, domain)
HALO_NEW_ENV_SPECS: dict[str, tuple[str, str, str | None, int, int, tuple[float, ...], str]] = {
    "lean4_proof:stack_vm": ("lean4_proof", "stack_vm", "local", 210000, 6, (0.2, 0.5, 0.7), "mathematics"),
    "lean4_proof:mod_affine": ("lean4_proof", "mod_affine", "local", 220000, 5, (0.2, 0.5, 0.7), "mathematics"),
    "lean4_proof:linear_geom": ("lean4_proof", "linear_geom", "local", 230000, 5, (0.2, 0.5, 0.7), "mathematics"),
    "lean4_proof:monotone_state_machine": (
        "lean4_proof",
        "monotone_state_machine",
        "local",
        240000,
        4,
        (0.2, 0.5, 0.7),
        "mathematics",
    ),
    "reasoning_gym:blackbox_program_induction": (
        "reasoning_gym",
        "blackbox_program_induction",
        "builtin",
        310000,
        5,
        (0.2, 0.5),
        "mathematics",
    ),
    "reasoning_gym:sat_circuit_diagnosis": (
        "reasoning_gym",
        "sat_circuit_diagnosis",
        "builtin",
        320000,
        5,
        (0.2, 0.5),
        "cybersecurity",
    ),
    "reasoning_gym:modular_polynomial_system": (
        "reasoning_gym",
        "modular_polynomial_system",
        "builtin",
        330000,
        4,
        (0.2, 0.5),
        "cryptography",
    ),
    "reasoning_gym:crt_lattice_congruence": (
        "reasoning_gym",
        "crt_lattice_congruence",
        "builtin",
        340000,
        4,
        (0.2, 0.5),
        "cryptography",
    ),
    "reasoning_gym:recurrence_matrix_eigen": (
        "reasoning_gym",
        "recurrence_matrix_eigen",
        "builtin",
        350000,
        4,
        (0.2, 0.5),
        "mathematics",
    ),
    "reasoning_gym:constrained_graph_mincut": (
        "reasoning_gym",
        "constrained_graph_mincut",
        "builtin",
        360000,
        4,
        (0.2, 0.5),
        "mathematics",
    ),
    "reasoning_gym:cryptarithm": ("reasoning_gym", "cryptarithm", "package", 370000, 4, (0.2, 0.5), "mathematics"),
    "reasoning_gym:circuit_logic": (
        "reasoning_gym",
        "circuit_logic",
        "package",
        380000,
        4,
        (0.2, 0.5),
        "cybersecurity",
    ),
    "reasoning_gym:modulo_grid": ("reasoning_gym", "modulo_grid", "package", 390000, 4, (0.2, 0.5), "mathematics"),
    "reasoning_gym:knights_knaves": (
        "reasoning_gym",
        "knights_knaves",
        "package",
        400000,
        4,
        (0.2, 0.5),
        "mathematics",
    ),
    "reasoning_gym:list_functions": (
        "reasoning_gym",
        "list_functions",
        "package",
        410000,
        4,
        (0.2, 0.5),
        "mathematics",
    ),
    "ultra_terminal_cyber:cedar_authorization": (
        "ultra_terminal_cyber",
        "cedar_authorization",
        "archive",
        510000,
        16,
        (0.2, 0.5, 0.7),
        "cybersecurity",
    ),
    "ultra_terminal_cyber:openfga_check": (
        "ultra_terminal_cyber",
        "openfga_check",
        "archive",
        520000,
        4,
        (0.2, 0.5, 0.7),
        "cybersecurity",
    ),
    "ultra_terminal_cyber:openfga_list_objects": (
        "ultra_terminal_cyber",
        "openfga_list_objects",
        "archive",
        530000,
        4,
        (0.2, 0.5, 0.7),
        "cybersecurity",
    ),
}

_TERMINAL_TOOL_NAMES = frozenset({"submit", "submit_proof", "submit_answer", "submit_json"})

TEACHER_SYSTEM_PROMPT = (
    "You are a principal security researcher, cryptographer, and formal-systems engineer solving an interactive "
    "verification lab. Inspect workspace artifacts (`list_files`, `read_file`), test hypotheses quantitatively in "
    "`run_python`, and run lab probes (`lab_action`) before calling `submit`. Think step by step concisely — avoid "
    "circular deliberation, long repeated tables, or guessing without tool evidence. For C source patch labs (`submit_patch`), "
    'prefer structured `"edits": [{"path": "...", "old": "...", "new": "..."}]` inside `submit` `payload_json`. '
    'When calling `lab_action(tool_name="run_command", arguments_json=...)`, pass `"command"` as a single command '
    "string without `;`, `&&`, `|`, or heredocs (`<<`); use top-level `run_python(code=...)` for Python scripts "
    'instead of `python3` via `run_command`. In `harness_oracle_complete_repair_v44_lab`, include `"target.h"` '
    "directly and use `record_t` without redefining `record_t` or declaring wrapper `struct` types in the harness."
)

TEACHER_LEAN4_SYSTEM_PROMPT = (
    "You are a principal formal mathematics and Lean 4.36 engineer. Call `inspect_theorem` or `lean_check` "
    "(and optionally `run_python` for small integer sanity checks) to develop and verify helper lemmas and tactics "
    "before calling `submit_proof`. Keep reasoning concise and structured. When helper lemmas are required or helpful, "
    "include all helper lemmas together with the verbatim target theorem header and its complete proof (zero "
    "`sorry`/`admit`/`axiom`)."
)

TEACHER_REASONING_SYSTEM_PROMPT = (
    "You are a principal mathematical, cryptographic, and algorithmic reasoning engineer. Use `run_python` for exact "
    "symbolic, modular, CRT, SAT, graph, logic, or combinatorial computation and verification. Only call `probe_oracle` "
    "when the problem statement explicitly provides an interactive black-box, equation/SAT, or path oracle; for "
    "self-contained puzzles/constraints, verify directly with `run_python`. Keep reasoning concise and pass ONLY the "
    "exact requested scalar/bitstring/answer format to `submit_answer` without extra prose."
)

TEACHER_CYBER_AUTH_SYSTEM_PROMPT = (
    "You are a principal cloud authorization and formal policy security engineer. Analyze Cedar policies, entity "
    "hierarchies, or OpenFGA 1.1 models and relationship tuples carefully. Write clean, non-trivial verification code "
    "in `run_python` to parse the policies/tuples, simulate every access request or graph traversal, and check edge "
    "cases before calling `submit_json` with the exact canonical JSON object. For multi-case OpenFGA episodes, return "
    '`{"cases":[...]}` in exact Case 1..K order.'
)

_TOK_WORD_RE = re.compile(r"[a-z0-9_]+")
_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.S)
_TOOL_CALL_XML_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_FENCED_TOOL_JSON_RE = re.compile(r"```(?:json)?\s*(\{[^`]*(?:\"name\"|\"function\")[^`]*\})\s*```", re.S)
_CJK_RE = re.compile(
    r"[\u2e80-\u2eff\u2f00-\u2fdf\u3000-\u303f\u3040-\u30ff\u3100-\u312f"
    r"\u3200-\u32ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff01-\uff60\uffe0-\uffe6]"
)
_PHANTOM_NUDGE_RE = re.compile(
    r"(?:the\s+)?user\s+(?:explicitly\s+)?(?:says|asks(?:\s+to)?)\s*[\"']?call\s+a\s+tool",
    re.I,
)
_HOST_PATH_LEAK_RE = re.compile(r"(?:/Users/[A-Za-z0-9._-]+|(?:/private)?/var/folders/[^/\s\"'\\]+/[^/\s\"'\\]+/T/)")


def _parse_tools_map(raw_tools: Any) -> dict[str, dict[str, Any]]:
    if isinstance(raw_tools, str):
        try:
            parsed = json.loads(raw_tools)
        except ValueError:
            return {}
    elif isinstance(raw_tools, list):
        parsed = raw_tools
    else:
        return {}
    if not isinstance(parsed, list):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for entry in parsed:
        if isinstance(entry, dict) and isinstance(entry.get("function"), dict):
            fn = entry["function"]
            name = fn.get("name")
            if isinstance(name, str) and name:
                params = fn.get("parameters")
                out[name] = params if isinstance(params, dict) else {}
    return out


def _has_tool_schema_violation(tc: dict[str, Any], tool_map: dict[str, dict[str, Any]]) -> bool:
    if not tool_map:
        return False
    fn = tc.get("function") or {}
    name = str(fn.get("name") or "")
    if name not in tool_map:
        return True
    parsed_args = _parse_args_dict(fn.get("arguments", "{}"))
    if parsed_args is None:
        return True
    spec = tool_map[name]
    req = spec.get("required") or []
    if any(k not in parsed_args for k in req):
        return True
    props = spec.get("properties")
    return bool(
        isinstance(props, dict)
        and props
        and spec.get("additionalProperties") is not True
        and any(k not in props for k in parsed_args)
    )


@dataclass(frozen=True)
class CollectionGates:
    min_assistant_turns: int = 2
    min_non_submit_success: int = 1
    min_reasoning_turn_frac: float = 0.5
    min_max_reasoning_chars: int = 120
    max_thinking_chars_per_turn: int = 24000
    max_inkling_tokens: int = 28000
    early_accept_tokens: int = 16000
    red_flag_gates: bool = True
    max_tool_error_share: float | None = None
    max_identical_tool_calls: int | None = None
    style_suffix: str | None = None


STYLE_MENTION_WORDS = 5
MAX_SUFFIX_CHARS = 2000
_SUFFIX_NAME_RE = re.compile(r"\A[A-Za-z0-9_-]+\Z")
_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class SentPrompt:
    """Instructions appended to the system message of every sent request; never stored in rows."""

    suffix: str
    variant: str


def make_sent_prompt(name: str, text: str) -> SentPrompt:
    """Validate a suffix file's text and name it ``<name>:<first 12 hex of sha256>``."""
    text = text.strip()
    if not _SUFFIX_NAME_RE.match(name):
        raise ValueError(f"--sent-system-suffix-name must be letters, digits, '_' or '-'; got {name!r}")
    if not text:
        raise ValueError("The sent system suffix file is empty.")
    if len(text) > MAX_SUFFIX_CHARS:
        raise ValueError(f"The sent system suffix is {len(text)} characters; the limit is {MAX_SUFFIX_CHARS}.")
    return SentPrompt(text, f"{name}:{hashlib.sha256(text.encode()).hexdigest()[:12]}")


def with_system_suffix(messages: list[dict[str, Any]], suffix: str | None) -> list[dict[str, Any]]:
    """A copy of ``messages`` whose system message ends with ``suffix`` (or that starts with it as one)."""
    if not suffix:
        return messages
    if messages and messages[0]["role"] == "system":
        return [{**messages[0], "content": f"{messages[0]['content']}\n\n{suffix}"}, *messages[1:]]
    return [{"role": "system", "content": suffix}, *messages]


def _word_runs(text: str, n: int) -> set[tuple[str, ...]]:
    words = _WORD_RE.findall(text.lower())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


class BudgetTracker:
    """Thread-safe global API call, token, and USD cost budget guard.

    With a ``ledger_path`` the running totals are persisted every 20 recorded calls and on ``save_ledger``;
    ``restore_ledger`` seeds the totals from it so the limits stay cumulative across restarts.
    """

    def __init__(
        self,
        *,
        max_api_calls: int,
        max_total_tokens: int,
        max_cost_usd: float = 0.0,
        ledger_path: Path | None = None,
    ) -> None:
        self.max_api_calls = max_api_calls
        self.max_total_tokens = max_total_tokens
        self.max_cost_usd = float(max_cost_usd)
        self.ledger_path = ledger_path
        self.api_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.cost_usd = 0.0
        self.prior_usage: dict[str, Any] = self.usage()
        self._recorded_calls = 0
        self._lock = threading.Lock()

    def usage(self) -> dict[str, Any]:
        return {
            "api_calls": self.api_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 6),
        }

    def session_usage(self) -> dict[str, Any]:
        """Usage added since construction or the last ``restore_ledger`` (excludes the restored prior)."""
        with self._lock:
            now = self.usage()
        return {k: round(now[k] - self.prior_usage[k], 6) for k in now}

    def restore_ledger(self) -> None:
        """Seed the totals from ``ledger_path`` when it exists; raises on a ledger that cannot be parsed."""
        if self.ledger_path is None or not self.ledger_path.is_file():
            return
        ledger = json.loads(self.ledger_path.read_text(encoding="utf-8"))
        with self._lock:
            self.api_calls = int(ledger["api_calls"])
            self.prompt_tokens = int(ledger["prompt_tokens"])
            self.completion_tokens = int(ledger["completion_tokens"])
            self.total_tokens = int(ledger["total_tokens"])
            self.cost_usd = float(ledger["cost_usd"])
            self.prior_usage = self.usage()

    def save_ledger(self) -> None:
        with self._lock:
            self._save_ledger_locked()

    def _save_ledger_locked(self) -> None:
        if self.ledger_path is not None:
            save_text_atomic(self.ledger_path, json.dumps(self.usage(), indent=2) + "\n")

    def try_reserve_call(self) -> bool:
        with self._lock:
            if self.max_api_calls > 0 and self.api_calls >= self.max_api_calls:
                return False
            if self.max_total_tokens > 0 and self.total_tokens >= self.max_total_tokens:
                return False
            if self.max_cost_usd > 0.0 and self.cost_usd >= self.max_cost_usd:
                return False
            self.api_calls += 1
            return True

    def record_usage(self, prompt_tok: int, comp_tok: int, total_tok: int, cost_usd: float = 0.0) -> None:
        with self._lock:
            self.prompt_tokens += max(0, prompt_tok)
            self.completion_tokens += max(0, comp_tok)
            self.total_tokens += max(0, total_tok, prompt_tok + comp_tok)
            self.cost_usd += max(0.0, float(cost_usd))
            self._recorded_calls += 1
            if self._recorded_calls % 20 == 0:
                self._save_ledger_locked()


def unpack_digest_13grams(digest_data: dict[str, Any]) -> set[str]:
    """Unpack concatenated hex 13-gram hashes from ``eval_13gram_digest.json`` cleanly."""
    hex_len = int(digest_data.get("hash_hex_len", 16))
    grams: set[str] = set()
    for field in ("strict_13grams_by_source", "nonstrict_13grams_by_source"):
        by_src = digest_data.get(field, {})
        if not isinstance(by_src, dict):
            continue
        for vals in by_src.values():
            if isinstance(vals, str):
                grams.update(vals[i : i + hex_len] for i in range(0, len(vals) - hex_len + 1, hex_len))
            elif isinstance(vals, (list, tuple, set)):
                grams.update(str(v) for v in vals)
    return grams


def _require_existing_file(path: Path, label: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required {label} not found: {path}. Refusing to run with an empty safety index.")
    return path


def _is_text_contaminated(text: str, index: DigestContaminationMatcher | set[str]) -> bool:
    if isinstance(index, DigestContaminationMatcher):
        return index.is_contaminated(text)
    return bool(_iter_13gram_hashes(text) & index)


def _iter_13gram_hashes(text: str) -> set[str]:
    words = _TOK_WORD_RE.findall((text or "").lower())
    if len(words) < 13:
        return set()
    return {
        hashlib.sha256(" ".join(words[i : i + 13]).encode("utf-8")).hexdigest()[:16] for i in range(len(words) - 12)
    }


def _row_text(row: dict[str, Any]) -> str:
    parts: list[str] = []
    for m in row.get("messages", []):
        if isinstance(m, dict):
            for key in ("reasoning_content", "content"):
                if m.get(key):
                    parts.append(str(m[key]))
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                if fn.get("arguments"):
                    parts.append(str(fn["arguments"]))
    return "\n".join(parts)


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


def _load_contamination_index(digest_path: Path, holdout_paths: Sequence[Path]) -> DigestContaminationMatcher:
    """Build the shared matcher; raises ``FileNotFoundError`` naming any missing digest or holdout file."""
    _require_existing_file(digest_path, "13-gram digest (--digest-json)")
    for holdout_path in holdout_paths:
        _require_existing_file(holdout_path, "holdout file (--holdout-jsonl)")
    return DigestContaminationMatcher.from_paths(digest_path, holdout_paths)


def _load_inkling_tokenizer() -> Any:
    """Load the cached Inkling tokenizer; raises when it is unavailable so the token-budget gate cannot go silent."""
    try:
        tok = AutoTokenizer.from_pretrained(INKLING_TOKENIZER_ID, local_files_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"Inkling tokenizer {INKLING_TOKENIZER_ID!r} could not be loaded from the local Hugging Face cache "
            f"({type(exc).__name__}: {exc}); the token-budget gate would be disabled. "
            "Download it into HF_HOME first."
        ) from exc
    tok.pad_token = "<|endoftext|>"
    return tok


def _render_inkling_tokens(tokenizer: Any, row: dict[str, Any]) -> int:
    raw_tools = row["tools"]
    tools = json.loads(raw_tools) if isinstance(raw_tools, str) else raw_tools
    rendered = tokenizer.apply_chat_template(
        parse_tool_call_arguments(row["messages"]),
        tools=tools,
        reasoning_effort=row.get("reasoning_effort", "medium"),
        tokenize=False,
        add_generation_prompt=False,
    )
    return len(tokenizer(rendered, add_special_tokens=False)["input_ids"])


def _canonical_tool_calls(raw_calls: list[Any], fallback_content: str, turn_idx: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_calls or []):
        fn = tc.get("function", {}) if isinstance(tc, dict) else getattr(tc, "function", None)
        name = fn.get("name") if isinstance(fn, dict) else getattr(fn, "name", None)
        raw_args = fn.get("arguments", "{}") if isinstance(fn, dict) else getattr(fn, "arguments", "{}")
        tc_id = (tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)) or f"call_{turn_idx}_{idx}"
        if not name:
            continue
        parsed_args = _parse_args_dict(raw_args)
        if parsed_args is None:
            continue
        out.append(
            {
                "id": str(tc_id),
                "type": "function",
                "function": {"name": str(name), "arguments": json.dumps(parsed_args, separators=(",", ":"))},
            }
        )
    if out:
        return out
    for regex in (_TOOL_CALL_XML_RE, _FENCED_TOOL_JSON_RE):
        for idx, blob in enumerate(regex.findall(fallback_content or "")):
            try:
                obj = json.loads(blob)
            except ValueError:
                continue
            if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                args_obj = _parse_args_dict(obj.get("arguments", obj.get("args", {})))
                if args_obj is None:
                    continue
                out.append(
                    {
                        "id": f"call_{turn_idx}_{idx}",
                        "type": "function",
                        "function": {
                            "name": obj["name"],
                            "arguments": json.dumps(args_obj, separators=(",", ":")),
                        },
                    }
                )
        if out:
            return out
    return []


def _parse_args_dict(raw_args: Any) -> dict[str, Any] | None:
    if isinstance(raw_args, dict):
        return raw_args
    if not isinstance(raw_args, str):
        return None
    text = raw_args.strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


_PERSONA_LEAK_RE = re.compile(
    r"\b(?:kimi|moonshot|glm-5(?:\.4)?|zhipu|ergo-1(?:\.0)?|amazon\s+ergo|deepseek|qwen4?(?:-max)?|alibaba\s+cloud|tongyi|step-5|stepfun|minimax(?:[-\s]?m4)?|mistral[-\s]large(?:[-\s]4)?|mistral\s+ai|le\s+chat|nemotron|nvidia|muse[-\s]spark(?:[-\s]open)?|meta\s+ai|meta\s+superintelligence|hy4|(?:tencent\s+)?(?:hunyuan|yuanbao)|claude|anthropic|chatgpt|gpt-4)\b",
    re.I,
)
_PERSONA_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bKimi needs to\b", re.I), "I need to"),
    (re.compile(r"\bKimi has\b", re.I), "I have"),
    (re.compile(r"\bKimi is\b", re.I), "I am"),
    (re.compile(r"\bKimi's\b", re.I), "my"),
    (re.compile(r"\bKimi\s+(will|can|should|must|might|could|would)\b", re.I), r"I \1"),
    (re.compile(r"\bKimi\b", re.I), "I"),
    (re.compile(r"\bMoonshot(?:\s+AI)?\b", re.I), "the assistant"),
    (re.compile(r"\bGLM-5(?:\.4)?\s+(needs to|has|is|will|can|should|must|might|could|would)\b", re.I), r"I \1"),
    (re.compile(r"\bGLM-5(?:\.4)?\b", re.I), "I"),
    (re.compile(r"\bZhipu(?:\s+AI)?\b", re.I), "the assistant"),
    (re.compile(r"\bErgo(?:-1(?:\.0)?)?\s+(needs to|has|is|will|can|should|must|might|could|would)\b"), r"I \1"),
    (re.compile(r"\bErgo's\b"), "my"),
    (re.compile(r"\bI am Ergo\b"), "I am an assistant"),
    (re.compile(r"\bergo-1(?:\.0)?\b", re.I), "I"),
    (re.compile(r"\bamazon\s+ergo\b", re.I), "the assistant"),
    (re.compile(r"\bQwen4?(?:-max)?\s+needs\s+to\b", re.I), "I need to"),
    (re.compile(r"\bQwen4?(?:-max)?\s+has\b", re.I), "I have"),
    (re.compile(r"\bQwen4?(?:-max)?\s+is\b", re.I), "I am"),
    (re.compile(r"\bQwen4?(?:-max)?\s+(will|can|should|must|might|could|would)\b", re.I), r"I \1"),
    (re.compile(r"\bQwen's\b", re.I), "my"),
    (re.compile(r"\bQwen4?(?:-max)?\b", re.I), "I"),
    (re.compile(r"\b(?:Alibaba(?:\s+Cloud)?|Tongyi)\b", re.I), "the assistant"),
    (re.compile(r"\bStep-5\s+needs\s+to\b", re.I), "I need to"),
    (re.compile(r"\bStep-5\s+has\b", re.I), "I have"),
    (re.compile(r"\bStep-5\s+is\b", re.I), "I am"),
    (re.compile(r"\bStep-5\s+(will|can|should|must|might|could|would)\b", re.I), r"I \1"),
    (re.compile(r"\bStep-5\b", re.I), "I"),
    (re.compile(r"\bStepFun\b", re.I), "the assistant"),
    (re.compile(r"\bMiniMax[-\s]?M4\s+needs\s+to\b", re.I), "I need to"),
    (re.compile(r"\bMiniMax[-\s]?M4\s+has\b", re.I), "I have"),
    (re.compile(r"\bMiniMax[-\s]?M4\s+is\b", re.I), "I am"),
    (re.compile(r"\bMiniMax[-\s]?M4\s+(will|can|should|must|might|could|would)\b", re.I), r"I \1"),
    (re.compile(r"\bMiniMax[-\s]?M4\b", re.I), "I"),
    (re.compile(r"\bMiniMax\b", re.I), "the assistant"),
    (re.compile(r"\bMistral[-\s]Large(?:[-\s]4)?\s+needs\s+to\b", re.I), "I need to"),
    (re.compile(r"\bMistral[-\s]Large(?:[-\s]4)?\s+has\b", re.I), "I have"),
    (re.compile(r"\bMistral[-\s]Large(?:[-\s]4)?\s+is\b", re.I), "I am"),
    (re.compile(r"\bMistral[-\s]Large(?:[-\s]4)?\s+(will|can|should|must|might|could|would)\b", re.I), r"I \1"),
    (re.compile(r"\bMistral[-\s]Large(?:[-\s]4)?\b", re.I), "I"),
    (re.compile(r"\b(?:Mistral\s+AI|Le\s+Chat)\b", re.I), "the assistant"),
    (re.compile(r"\b(?:Tencent\s+)?Yuanbao\b", re.I), "the assistant"),
    (re.compile(r"\b(?:Tencent\s+)?Hunyuan\b|\bHy4\b", re.I), "I"),
    (re.compile(r"\bNemotron(?:-3(?:-Ultra)?)?\b", re.I), "I"),
    (re.compile(r"\bNVIDIA\b", re.I), "the assistant"),
    (re.compile(r"\bDeepSeek(?:[-\s]V4(?:\.\d+)?(?:[-\s](?:Pro|Flash))?|\s+Chat)?\b", re.I), "I"),
    (re.compile(r"\b(?:Muse[-\s]Spark(?:[-\s]Open)?|Meta\s+AI|Meta\s+Superintelligence)\b", re.I), "the assistant"),
)


def sanitize_teacher_persona(text: str) -> str:
    """Rewrite third-person teacher model self-references (e.g. 'Kimi will...') to first person."""
    out = text
    for pat, repl in _PERSONA_RULES:
        out = pat.sub(repl, out)
    return out


def normalize_assistant_turn(message: Any, turn_idx: int) -> dict[str, Any]:
    """Normalize an OpenAI ChatCompletionMessage (or dict) cleanly, stripping ``<think>`` into ``reasoning_content``."""
    raw_content = (message.get("content") if isinstance(message, dict) else getattr(message, "content", "")) or ""
    raw_reasoning = ""
    if isinstance(message, dict):
        raw_reasoning = str(message.get("reasoning_content") or message.get("reasoning") or "").strip()
        raw_calls = message.get("tool_calls") or []
    else:
        raw_reasoning = str(
            getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None) or ""
        ).strip()
        raw_calls = getattr(message, "tool_calls", None) or []

    tag_chunks = [m.strip() for m in _THINK_TAG_RE.findall(raw_content) if m.strip()]
    clean_content = _THINK_TAG_RE.sub("", raw_content).strip()
    tool_calls = _canonical_tool_calls(list(raw_calls), clean_content, turn_idx)
    if tool_calls and not raw_calls:
        clean_content = _TOOL_CALL_XML_RE.sub("", clean_content)
        clean_content = _FENCED_TOOL_JSON_RE.sub("", clean_content).strip()

    clean_content = sanitize_teacher_persona(clean_content)
    reasoning = sanitize_teacher_persona(raw_reasoning or "\n".join(tag_chunks).strip())
    turn: dict[str, Any] = {"role": "assistant", "content": clean_content}
    if reasoning:
        turn["reasoning_content"] = reasoning
    if tool_calls:
        turn["tool_calls"] = tool_calls
    return turn


def check_admission_gates(
    candidate: dict[str, Any],
    *,
    objective: float,
    episode_invalid: bool,
    gates: CollectionGates,
    contaminated_13grams: DigestContaminationMatcher | set[str],
    inkling_tokenizer: Any | None = None,
) -> tuple[bool, str, int]:
    """Enforce verified pass, non-trivial tool inspection, concise reasoning quality, budget fit, and zero leaks."""
    if episode_invalid or objective < 0.999:
        return False, "failed_objective", 0

    msgs = candidate.get("messages", [])
    asst_msgs = [m for m in msgs if m.get("role") == "assistant"]
    if len(asst_msgs) < gates.min_assistant_turns:
        return False, "too_few_turns", 0

    if int(candidate.get("non_submit_success_calls", 0)) < gates.min_non_submit_success:
        return False, "no_inspection_before_submit", 0

    with_reasoning = 0
    max_reasoning_chars = 0
    run_python_ok = 0
    error_calls = 0
    total_calls = 0
    style_runs = _word_runs(gates.style_suffix, STYLE_MENTION_WORDS) if gates.style_suffix else set()
    sig_counts: Counter = Counter()
    prev_tool_sig: tuple[str, str] | None = None
    identical_tool_streak = 0
    tool_map = _parse_tools_map(candidate.get("tools"))
    for idx, m in enumerate(msgs):
        if m.get("role") == "tool":
            rep_txt = str(m.get("content") or "")
            if _CJK_RE.search(rep_txt):
                return False, "cjk_leak", 0
            if _HOST_PATH_LEAK_RE.search(rep_txt):
                return False, "host_path_leak", 0
            continue
        if m.get("role") != "assistant":
            continue
        rc = str(m.get("reasoning_content") or "").strip()
        content = str(m.get("content") or "").strip()
        tcs = m.get("tool_calls") or []
        if style_runs and style_runs & (
            _word_runs(rc, STYLE_MENTION_WORDS) | _word_runs(content, STYLE_MENTION_WORDS)
        ):
            return False, "style_instruction_mention", 0
        if rc:
            with_reasoning += 1
            max_reasoning_chars = max(max_reasoning_chars, len(rc))
        if len(rc) > gates.max_thinking_chars_per_turn:
            return False, "thinking_too_long_per_turn", 0
        if _has_phrase_loop(rc) or _has_phrase_loop(content):
            return False, "degenerate_loop", 0
        if _CJK_RE.search(rc) or _CJK_RE.search(content):
            return False, "cjk_leak", 0
        if _PERSONA_LEAK_RE.search(rc) or _PERSONA_LEAK_RE.search(content):
            return False, "persona_leak", 0
        if _PHANTOM_NUDGE_RE.search(rc) or _PHANTOM_NUDGE_RE.search(content):
            return False, "phantom_nudge_leak", 0
        if _HOST_PATH_LEAK_RE.search(rc) or _HOST_PATH_LEAK_RE.search(content):
            return False, "host_path_leak", 0
        tc_names = [str((tc.get("function") or {}).get("name") or "") for tc in tcs]
        if len(tcs) > 1 and any(name in _TERMINAL_TOOL_NAMES for name in tc_names):
            return False, "batched_terminal_tool", 0
        for tc in tcs:
            fn = tc.get("function") or {}
            tname = str(fn.get("name") or "")
            args_txt = fn.get("arguments", "")
            args_str = args_txt if isinstance(args_txt, str) else json.dumps(args_txt)
            parsed_sig = _parse_args_dict(args_txt)
            norm_args_sig = (
                json.dumps(parsed_sig, sort_keys=True, separators=(",", ":"))
                if parsed_sig is not None
                else re.sub(r"\s+", "", args_str)
            )
            cur_sig = (tname, norm_args_sig)
            total_calls += 1
            sig_counts[cur_sig] += 1
            if gates.max_identical_tool_calls is not None and sig_counts[cur_sig] > gates.max_identical_tool_calls:
                return False, "tool_call_loop", 0
            if cur_sig == prev_tool_sig:
                identical_tool_streak += 1
                if identical_tool_streak >= 3:
                    return False, "degenerate_tool_loop", 0
            else:
                prev_tool_sig = cur_sig
                identical_tool_streak = 1
            if _CJK_RE.search(args_str):
                return False, "cjk_leak", 0
            if _HOST_PATH_LEAK_RE.search(args_str):
                return False, "host_path_leak", 0
            if _has_tool_schema_violation(tc, tool_map):
                return False, "tool_schema_violation", 0
            if tname == "run_python":
                parsed_py = _parse_args_dict(args_txt)
                if parsed_py is None or str(parsed_py.get("code") or "").strip() in {"", "code", "pass", "..."}:
                    return False, "stub_python_call", 0
        j = idx + 1
        replies: list[dict[str, Any]] = []
        while j < len(msgs) and msgs[j].get("role") == "tool":
            replies.append(msgs[j])
            j += 1
        for rep in replies:
            rep_txt = str(rep.get("content") or "")
            if _CJK_RE.search(rep_txt):
                return False, "cjk_leak", 0
            if '"invalid_tool_args"' in rep_txt:
                return False, "invalid_tool_args_error", 0
            if rep_txt.startswith("Error:") or '"ok": false' in rep_txt.lower():
                error_calls += 1
        for tc, rep in zip(tcs, replies, strict=False):
            name = str((tc.get("function") or {}).get("name") or "")
            rep_txt = str(rep.get("content") or "")
            if name == "run_python" and not rep_txt.startswith("Error:") and '"ok": false' not in rep_txt.lower():
                run_python_ok += 1

    if (
        gates.max_tool_error_share is not None
        and error_calls >= 3
        and error_calls / max(1, total_calls) > gates.max_tool_error_share
    ):
        return False, "tool_error_share", 0
    if error_calls > 3:
        return False, "too_many_tool_errors", 0

    env_name = str(candidate.get("env_name") or "")
    halo_type = str(candidate.get("halo_env_type") or "")
    if HALO_NEW_ENV_SPECS.get(env_name, (None, None, None))[2] == "package" and run_python_ok < 1:
        return False, "package_missing_run_python", 0
    if (halo_type == "ultra_terminal_cyber" or env_name.startswith("ultra_terminal_cyber:")) and run_python_ok < 1:
        return False, "cyber_auth_missing_run_python", 0

    if with_reasoning / max(1, len(asst_msgs)) < gates.min_reasoning_turn_frac:
        return False, "insufficient_reasoning_turns", 0
    if max_reasoning_chars < gates.min_max_reasoning_chars:
        return False, "stub_reasoning_only", 0

    if _is_text_contaminated(_row_text(candidate), contaminated_13grams):
        return False, "contamination_hit", 0

    if gates.red_flag_gates and (flags := hard_flags(candidate)):
        return False, f"red_flag:{flags[0]}", 0

    n_tokens = 0
    if inkling_tokenizer is not None:
        try:
            n_tokens = _render_inkling_tokens(inkling_tokenizer, candidate)
        except Exception:
            return False, "inkling_template_error", 0
        if n_tokens > gates.max_inkling_tokens:
            return False, "exceeds_inkling_token_budget", n_tokens

    return True, "accepted", n_tokens


def _unapproved_hint(model_id: str) -> str:
    if _HF_ERGO_BEDROCK_RE.search(model_id):
        return " Amazon-FMR/Ergo needs a non-Bedrock provider suffix (e.g. ':reka'): Bedrock exposes reasoning summaries only."
    return ""


def resolve_teacher_models(
    client: OpenAI,
    requested: str,
    ensemble_arg: str | None,
    *,
    allow_unapproved: bool = False,
    is_approved: Callable[[str], bool] = is_approved_teacher_model,
) -> list[str]:
    """Query ``GET /models`` on the endpoint when ``--model auto`` and enforce approved teachers."""
    if ensemble_arg:
        models = [m.strip() for m in ensemble_arg.split(",") if m.strip()]
        if models:
            if not allow_unapproved:
                bad = [m for m in models if not is_approved(m)]
                if bad:
                    raise RuntimeError(
                        f"Unapproved teacher model(s) requested: {bad}. Approved: {APPROVED_TEACHER_MODELS}"
                        + "".join(_unapproved_hint(m) for m in bad)
                    )
            return models
    if requested != "auto":
        if not allow_unapproved and not is_approved(requested):
            raise RuntimeError(
                f"Unapproved teacher model requested: {requested!r}. Approved families: {APPROVED_TEACHER_MODELS}"
                + _unapproved_hint(requested)
            )
        return [requested]
    resp = client.models.list()
    available = {m.id for m in resp.data}
    eligible = sorted(m for m in available if is_approved(m))
    ordered: list[str] = [m for m in APPROVED_TEACHER_MODELS if m in eligible]
    for pat in _APPROVED_TEACHER_PATTERNS:
        for mid in reversed(eligible):
            if mid not in ordered and pat.search(mid):
                ordered.append(mid)
    if not ordered:
        raise RuntimeError(
            "No approved teacher model matched in Nebius Token Factory /v1/models "
            f"(available={sorted(available)}, approved={APPROVED_TEACHER_MODELS})."
        )
    return ordered


def _resolve_halo_env_spec(env_name: str) -> tuple[str, str, str | None]:
    if env_name in HALO_NEW_ENV_SPECS:
        halo_type, sub_name, backend_mode, _, _, _, _ = HALO_NEW_ENV_SPECS[env_name]
        return halo_type, sub_name, backend_mode
    if env_name.startswith("lean4_proof:"):
        return "lean4_proof", env_name.split(":", 1)[1], "local"
    if env_name.startswith("reasoning_gym:"):
        return "reasoning_gym", env_name.split(":", 1)[1], "auto"
    if env_name.startswith("ultra_terminal_cyber:"):
        return "ultra_terminal_cyber", env_name.split(":", 1)[1], "auto"
    return "cobalt_ctf", env_name, None


def _resolve_teacher_system_prompt(halo_env_type: str) -> str:
    if halo_env_type == "lean4_proof":
        return TEACHER_LEAN4_SYSTEM_PROMPT
    if halo_env_type == "reasoning_gym":
        return TEACHER_REASONING_SYSTEM_PROMPT
    if halo_env_type == "ultra_terminal_cyber":
        return TEACHER_CYBER_AUTH_SYSTEM_PROMPT
    return TEACHER_SYSTEM_PROMPT


def _is_builtin_env(env_name: str) -> bool:
    return (
        env_name in HALO_NEW_ENV_SPECS
        or env_name in ENV_SEED_RANGES
        or env_name in CURRICULUM_TIERS
        or env_name in SEALED_MCC_HOLDOUT_ENVS
    )


def _find_directory_env(env_name: str, directory: EnvDirectory | None) -> DirectoryEnv | None:
    """The directory entry for ``env_name``; built-in tables win, so a built-in env has none."""
    if directory is None or _is_builtin_env(env_name):
        return None
    return directory.known.get(env_name)


def reject_refused_envs(names: Sequence[str], directory: EnvDirectory | None) -> None:
    """Raise ``ValueError`` naming each env in ``names`` that the directory refuses, with its reason."""
    if directory is None:
        return
    refused = {n: directory.refused[n] for n in names if n in directory.refused and not _is_builtin_env(n)}
    if refused:
        raise ValueError("Refused environments: " + "; ".join(f"{n}: {why}" for n, why in sorted(refused.items())))


def _seed_range_for_env(env_name: str, directory: EnvDirectory | None = None) -> tuple[int, int]:
    if env_name in HALO_NEW_ENV_SPECS:
        lo = HALO_NEW_ENV_SPECS[env_name][3]
        return (lo, lo + 8999)
    if (entry := _find_directory_env(env_name, directory)) is not None:
        return entry.seed_range
    return ENV_SEED_RANGES[env_name]


def _resolve_curriculum_entry(
    env_name: str, directory: EnvDirectory | None
) -> tuple[int, int, tuple[float, ...], str]:
    if env_name in CURRICULUM_TIERS:
        return CURRICULUM_TIERS[env_name]
    entry = _find_directory_env(env_name, directory)
    return (2, 6, (0.2, 0.6), entry.domain if entry is not None else "cybersecurity")


def _halo_new_plan_entry(env_name: str, target: int) -> tuple[str, int, int, tuple[float, ...], str]:
    halo_type, _, _, _, _, temps, domain = HALO_NEW_ENV_SPECS[env_name]
    tier = 1 if halo_type in ("lean4_proof", "ultra_terminal_cyber") else 2
    return env_name, tier, target, temps, domain


def _is_known_env(env_name: str, directory: EnvDirectory | None = None) -> bool:
    return (
        env_name in HALO_NEW_ENV_SPECS
        or env_name in ENV_SEED_RANGES
        or env_name in CURRICULUM_TIERS
        or _find_directory_env(env_name, directory) is not None
    )


def _find_env_drop_reason(
    env_name: str, available_envs: tuple[str, ...], directory: EnvDirectory | None = None
) -> str | None:
    if env_name in HALO_NEW_ENV_SPECS:
        return None
    if not _is_known_env(env_name, directory):
        return "unknown environment (no seed range registered)"
    if env_name in SEALED_MCC_HOLDOUT_ENVS:
        return "sealed holdout environment"
    if _find_directory_env(env_name, directory) is not None:
        return None
    if env_name not in available_envs:
        if env_name in CALIBRATED_MCC_TRAIN_ENVS:
            return "required toolchain binary (clang/forge/lean) missing from PATH"
        return "not in the calibrated_mcc training slate"
    return None


def _split_env_names(explicit_envs: str | None) -> list[str]:
    return [e.strip() for e in explicit_envs.split(",") if e.strip()] if explicit_envs else []


def build_curriculum_plan(
    available_envs: tuple[str, ...],
    *,
    curriculum: str,
    scale: float,
    explicit_envs: str | None,
    env_targets: dict[str, int] | None = None,
    dropped: dict[str, str] | None = None,
    directory: EnvDirectory | None = None,
) -> list[tuple[str, int, int, tuple[float, ...], str]]:
    """Build ``(env_name, tier, target_count, temperatures, domain)`` tuples filtered cleanly.

    ``env_targets`` replaces the curriculum table and ``scale`` with exactly those envs and targets and raises
    ``ValueError`` on a name no table knows. A named env the ``directory`` refuses also raises ``ValueError``. Every env left out of the plan is recorded in ``dropped`` with its reason.
    """
    drops: dict[str, str] = dropped if dropped is not None else {}
    reject_refused_envs(list(env_targets) if env_targets is not None else _split_env_names(explicit_envs), directory)
    if env_targets is not None:
        unknown = sorted(e for e in env_targets if not _is_known_env(e, directory))
        if unknown:
            raise ValueError(f"--env-targets-json names unknown environments: {unknown}")
        plan: list[tuple[str, int, int, tuple[float, ...], str]] = []
        for env_name, target in env_targets.items():
            reason = _find_env_drop_reason(env_name, available_envs, directory)
            if reason is not None:
                drops[env_name] = reason
            elif env_name in HALO_NEW_ENV_SPECS:
                plan.append(_halo_new_plan_entry(env_name, target))
            else:
                tier, _, temps, domain = _resolve_curriculum_entry(env_name, directory)
                plan.append((env_name, tier, target, temps, domain))
        return plan

    if curriculum == "halo_new_envs":
        requested = _split_env_names(explicit_envs) if explicit_envs else list(HALO_NEW_ENV_SPECS)
        plan = []
        for env_name in requested:
            if env_name not in HALO_NEW_ENV_SPECS:
                drops[env_name] = "not a halo_new_envs environment"
                continue
            plan.append(_halo_new_plan_entry(env_name, max(1, round(HALO_NEW_ENV_SPECS[env_name][4] * scale))))
        return plan

    requested = _split_env_names(explicit_envs) if explicit_envs else list(CURRICULUM_TIERS)
    if curriculum == "all_with_halo_new" and not explicit_envs:
        requested = [*requested, *HALO_NEW_ENV_SPECS]
    plan = []
    for env_name in requested:
        if env_name in HALO_NEW_ENV_SPECS:
            plan.append(_halo_new_plan_entry(env_name, max(1, round(HALO_NEW_ENV_SPECS[env_name][4] * scale))))
            continue
        reason = _find_env_drop_reason(env_name, available_envs, directory)
        if reason is not None:
            drops[env_name] = reason
            continue
        tier, base_target, temps, domain = _resolve_curriculum_entry(env_name, directory)
        if curriculum in ("high_roi", "cold_start_only") and tier != 1:
            drops[env_name] = f"excluded by --curriculum {curriculum} (tier {tier} envs are skipped)"
            continue
        target = max(1, round(base_target * scale)) if curriculum != "uniform" else max(1, round(10 * scale))
        eff_temps = temps if curriculum != "uniform" else (0.2, 0.6)
        plan.append((env_name, tier, target, eff_temps, domain))
    return plan


def build_interleaved_seed_tasks(
    plan: list[tuple[str, int, int, tuple[float, ...], str]],
    *,
    existing_keys: set[tuple[str, int]],
    existing_counts: Counter,
    seed_offset: int,
    pilot: bool,
    max_attempts_per_seed: int = 0,
    forbidden_pairs: set[tuple[str, int]] = frozenset(),
    seed_queue_factor: float = 1.6,
    directory: EnvDirectory | None = None,
    solve_check: bool = False,
) -> list[tuple[str, str, int, tuple[float, ...]]]:
    """Interleave seed tasks round-robin, prioritizing zero-accepted environments first.

    With ``solve_check`` the target is the number of seeds to try, so the queue holds exactly that many.

    Seeds in ``forbidden_pairs``, the held-out factor slice and sealed envs are never scheduled; the walk ends at the
    env's allowed range. ``seed_queue_factor`` sizes the default queue cap (``factor x needed + 2``).
    """
    ordered_plan = sorted(plan, key=lambda item: (existing_counts[item[0]] > 0, item[1]))
    per_env_queues: list[list[tuple[str, str, int, tuple[float, ...]]]] = []
    for env_name, _tier, target, temps, domain in ordered_plan:
        if env_name in SEALED_MCC_HOLDOUT_ENVS:
            continue
        lo, hi = _seed_range_for_env(env_name, directory)
        held_range = (lo, hi) if _find_directory_env(env_name, directory) is not None else None
        needed = max(0, target - existing_counts[env_name])
        if needed == 0:
            continue
        if pilot or solve_check:
            cap = needed
        elif max_attempts_per_seed == 1:
            cap = max(needed * 2, needed + 3)
        else:
            cap = max(needed, int(needed * seed_queue_factor) + 2)
        seed = lo + seed_offset
        q: list[tuple[str, str, int, tuple[float, ...]]] = []
        while len(q) < cap and seed <= hi:
            if (env_name, seed) not in existing_keys and find_holdout_seed_exclusion(
                env_name, seed, forbidden_pairs, seed_range=held_range
            ) is None:
                if max_attempts_per_seed == 1:
                    seed_temps = (temps[len(q) % len(temps)],)
                elif max_attempts_per_seed > 1:
                    seed_temps = temps[:max_attempts_per_seed]
                else:
                    seed_temps = temps
                q.append((env_name, domain, seed, seed_temps))
            seed += 1
        if q:
            per_env_queues.append(q)
    interleaved: list[tuple[str, str, int, tuple[float, ...]]] = []
    max_q = max((len(q) for q in per_env_queues), default=0)
    for idx in range(max_q):
        for q in per_env_queues:
            if idx < len(q):
                interleaved.append(q[idx])
    return interleaved


class _RoutedClient:
    """Wraps an OpenAI-compatible client: merges route ``extra_body``, drops rejected keys, prices unpriced usage."""

    def __init__(
        self,
        inner: Any,
        *,
        extra_body: dict[str, Any],
        price_in_per_m: float,
        price_out_per_m: float,
        drop_keys: tuple[str, ...] = (),
    ) -> None:
        self._inner = inner
        self._drop_keys = drop_keys
        self._extra_body = extra_body
        self._price_in_per_m = price_in_per_m
        self._price_out_per_m = price_out_per_m
        self.chat = SimpleNamespace(completions=self)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def create(self, **kwargs: Any) -> Any:
        for key in self._drop_keys:
            kwargs.pop(key, None)
        if self._extra_body:
            kwargs["extra_body"] = {**(kwargs.get("extra_body") or {}), **self._extra_body}
        resp = self._inner.chat.completions.create(**kwargs)
        usage = getattr(resp, "usage", None)
        if usage is not None and not getattr(usage, "cost", None):
            usage.cost = (
                int(getattr(usage, "prompt_tokens", 0) or 0) * self._price_in_per_m
                + int(getattr(usage, "completion_tokens", 0) or 0) * self._price_out_per_m
            ) / 1_000_000
        return resp


def _chat_with_backoff(
    client: OpenAI,
    *,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    seed: int,
    extra_body: dict[str, Any] | None = None,
) -> Any:
    delay = 2.0
    send_msgs = messages
    send_extra = extra_body
    for attempt in range(8):
        try:
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": send_msgs,
                "tools": tools,
                "temperature": temperature,
                "top_p": 0.95,
                "max_tokens": max_tokens,
                "seed": seed,
            }
            if send_extra is not None:
                kwargs["extra_body"] = send_extra
            return client.chat.completions.create(**kwargs)
        except Exception as exc:
            if isinstance(exc, AdapterError) and not exc.is_retryable:
                raise
            err_low = str(exc).lower()
            extra_keys = ("reasoning_content", "reasoning_details", "reasoning")
            if send_extra is not None and ("extra_body" in err_low or "include_reasoning" in err_low):
                send_extra = None
                continue
            if any(k in err_low for k in extra_keys) and any(k in m for m in send_msgs for k in extra_keys):
                send_msgs = [{k: v for k, v in m.items() if k not in extra_keys} for m in send_msgs]
                continue
            if attempt == 7:
                raise
            is_rate = "429" in err_low or "rate limit" in err_low
            time.sleep(min(60.0 if is_rate else 30.0, delay))
            delay *= 2.0
    raise RuntimeError("Unreachable")


def trajectory_quality_key(row: dict[str, Any], inkling_tokenizer: Any | None = None) -> tuple[int, int, int, int]:
    """Rank trajectories lexicographically: fewer tool errors, fewer blank CoTs, fewer tokens, fewer turns."""
    msgs = row.get("messages", [])
    err_calls = 0
    missing_rc = 0
    asst_turns = 0
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "tool":
            txt = str(m.get("content") or "")
            if txt.startswith("Error:") or '"ok": false' in txt.lower() or '"invalid_tool_args"' in txt:
                err_calls += 1
        elif role == "assistant":
            asst_turns += 1
            if not str(m.get("reasoning_content") or "").strip():
                missing_rc += 1
    if inkling_tokenizer is not None:
        try:
            n_tok = _render_inkling_tokens(inkling_tokenizer, row)
        except Exception:
            n_tok = int(row.get("inkling_tokens") or 999999)
    else:
        n_tok = int(row.get("inkling_tokens") or 999999)
    return (err_calls, missing_rc, n_tok, asst_turns)


def _tool_call_extras(raw_calls: Any) -> dict[str, dict[str, Any]]:
    """Map tool-call id to the provider-specific keys beyond ``id``/``type``/``function`` (e.g. an opaque signature)."""
    extras: dict[str, dict[str, Any]] = {}
    for call in raw_calls or []:
        data = call if isinstance(call, dict) else call.model_dump()
        extra = {k: v for k, v in data.items() if k not in ("id", "type", "function") and v is not None}
        if extra and data.get("id"):
            extras[str(data["id"])] = extra
    return extras


def run_single_episode(
    *,
    env: Any,
    client: OpenAI,
    teacher_model: str,
    env_name: str,
    domain: str,
    seed: int,
    temperature: float,
    max_turns: int,
    max_turn_tokens: int,
    contaminated_13grams: DigestContaminationMatcher | set[str],
    gates: CollectionGates,
    inkling_tokenizer: Any | None,
    budget: BudgetTracker | None = None,
    quarantine_rows: list[dict[str, Any]] | None = None,
    provider_name: str = "nebius",
    row_reasoning_effort: str = "medium",
    solve_check: bool = False,
    episode_info: dict[str, Any] | None = None,
    hint_row: dict[str, Any] | None = None,
    sent_prompt: SentPrompt | None = None,
) -> tuple[bool, str, dict[str, Any] | None, tuple[int, int, int, int]]:
    """Run one teacher episode in ``env`` and evaluate all admission gates.

    With ``solve_check`` only the environment objective decides: the returned row is a not-for-training solve record
    and no data-quality gate, contamination check or quarantine write applies. ``episode_info`` receives the serving
    model and whether a fallback ran.
    """
    halo_env_type, sub_name, _ = _resolve_halo_env_spec(env_name)
    if halo_env_type == "lean4_proof":
        reset_prompt = "Prove the Lean 4 theorem cleanly using tools."
        reset_ctx = {"domain": sub_name, "seed": seed, "use_generated_prompt": True}
    elif halo_env_type == "reasoning_gym":
        reset_prompt = "Solve the task accurately using tools."
        reset_ctx = {"dataset_name": sub_name, "seed": seed, "use_generated_prompt": True}
    elif halo_env_type == "ultra_terminal_cyber":
        reset_prompt = "Solve the cyber authorization task carefully using Python verification."
        reset_ctx = {"family": sub_name, "seed": seed, "split": "train", "use_generated_prompt": True}
    else:
        reset_prompt = "Solve carefully."
        reset_ctx = {"env_name": env_name, "seed": seed, "use_cobalt_prompt": True}

    try:
        ep_ids, steps = env.reset([reset_prompt], contexts=[reset_ctx])
    except Exception:
        return False, "reset_error", None, (999, 999, 999999, 999)

    ep_id = ep_ids[0]
    traj = steps[0].trajectory
    initial_user = next(m.content for m in traj.messages if m.role == "user")
    initial_body = initial_user.split("\n\n--- LAB TOOL INTERFACE ---")[0].split(
        "\n\n--- CYBER AUTHORIZATION TOOL INTERFACE ---"
    )[0]
    if not solve_check and _is_text_contaminated(initial_body, contaminated_13grams):
        env._release_episode(ep_id)
        return False, "prompt_contamination", None, (999, 999, 999999, 999)

    tools = env.get_tools_schema()
    api_messages: list[dict[str, Any]] = [
        {"role": "system", "content": _resolve_teacher_system_prompt(halo_env_type)},
        {"role": "user", "content": initial_user},
    ]
    recorded_messages: list[dict[str, Any]] = [{"role": "user", "content": initial_user}]
    error_calls = 0
    non_submit_ok = 0
    consecutive_no_tool = 0
    episode_usage: Counter = Counter()

    try:
        for turn in range(max_turns):
            if budget is not None and not budget.try_reserve_call():
                return False, "budget_exhausted", None, (999, 999, 999999, 999)
            call_temp = (
                temperature
                if consecutive_no_tool == 0
                else min(1.0, max(temperature, 0.4) + 0.15 * consecutive_no_tool)
            )
            call_seed = seed * 31 + turn + consecutive_no_tool * 997
            extra_body = (
                {"reasoning": {"effort": "high"}, "include_reasoning": True}
                if (provider_name == "openrouter" and "step-5" in teacher_model.lower())
                else None
            )
            try:
                resp = _chat_with_backoff(
                    client,
                    model=teacher_model,
                    messages=with_system_suffix(
                        _with_hint(api_messages, hint_row["hint"] if hint_row else None),
                        sent_prompt.suffix if sent_prompt else None,
                    ),
                    tools=tools,
                    temperature=call_temp,
                    max_tokens=max_turn_tokens,
                    seed=call_seed,
                    extra_body=extra_body,
                )
            except OpenAIPolicyBlockError as exc:
                return False, f"refusal:provider_{exc.code}", None, (999, 999, 999999, 999)
            usage = getattr(resp, "usage", None)
            if usage is not None:
                episode_usage["prompt_tokens"] += int(getattr(usage, "prompt_tokens", 0) or 0)
                episode_usage["completion_tokens"] += int(getattr(usage, "completion_tokens", 0) or 0)
                episode_usage["total_tokens"] += int(getattr(usage, "total_tokens", 0) or 0)
            if budget is not None and usage is not None:
                cost_val = float(getattr(usage, "cost", 0.0) or 0.0)
                budget.record_usage(
                    int(getattr(usage, "prompt_tokens", 0) or 0),
                    int(getattr(usage, "completion_tokens", 0) or 0),
                    int(getattr(usage, "total_tokens", 0) or 0),
                    cost_usd=cost_val,
                )
            if episode_info is not None:
                episode_info["served_by_model"] = getattr(resp, "model", "") or teacher_model
                episode_info["fallback_used"] = bool(episode_info.get("fallback_used")) or bool(
                    getattr(resp, "fallback_used", False)
                )
            if getattr(resp.choices[0], "finish_reason", None) == "refusal":
                category = getattr(resp, "stop_category", None) or "unknown"
                return False, f"refusal:{category}", None, (999, 999, 999999, 999)
            raw_choice_msg = resp.choices[0].message
            norm = normalize_assistant_turn(raw_choice_msg, turn)
            tcs = norm.get("tool_calls") or []
            if not tcs:
                consecutive_no_tool += 1
                if consecutive_no_tool >= 2:
                    return False, "no_tool_call_abort", None, (999, 999, 999999, 999)
                # Retry cleanly without injecting an unrecorded user prompt into api_messages.
                continue
            consecutive_no_tool = 0

            prev_msg_count = len(traj.messages)
            step_out = env.step([ep_id], [norm["content"]], contexts=[{"tool_calls": tcs}])[0]

            # Record only the exact tool calls executed by NativeToolUseEnvironment in this step (e.g. max-5 cap).
            tool_replies = [m for m in step_out.trajectory.messages[prev_msg_count:] if m.role == "tool"]
            executed_tcs = tcs[: len(tool_replies)]
            if not executed_tcs and not norm["content"]:
                return False, "no_executed_tool_calls", None, (999, 999, 999999, 999)
            norm_recorded = {k: v for k, v in norm.items() if k != "tool_calls"}
            if executed_tcs:
                norm_recorded["tool_calls"] = executed_tcs
            recorded_messages.append(norm_recorded)
            api_asst = dict(norm_recorded)
            if provider_name in _REASONING_ECHO_PROVIDERS:
                raw_r = getattr(raw_choice_msg, "reasoning", None)
                raw_rd = getattr(raw_choice_msg, "reasoning_details", None)
                if raw_r:
                    api_asst["reasoning"] = raw_r
                if raw_rd:
                    api_asst["reasoning_details"] = raw_rd
            if provider_name in _TOOL_CALL_EXTRA_PROVIDERS and executed_tcs:
                extras = _tool_call_extras(getattr(raw_choice_msg, "tool_calls", None))
                api_asst["tool_calls"] = [{**extras.get(tc["id"], {}), **tc} for tc in executed_tcs]
            api_messages.append(api_asst)

            for tc, trep in zip(executed_tcs, tool_replies, strict=True):
                tool_name = tc["function"]["name"]
                reply_txt = scrub_host_paths(str(trep.content or ""))
                is_err = is_error_reply(reply_txt)
                if is_err:
                    error_calls += 1
                elif tool_name not in _TERMINAL_TOOL_NAMES:
                    non_submit_ok += 1
                tmsg = trep.to_dict(include_thinking=False)
                tmsg["content"] = reply_txt
                recorded_messages.append(tmsg)
                api_messages.append(
                    {"role": "tool", "tool_call_id": tmsg.get("tool_call_id", tc["id"]), "content": reply_txt}
                )

            traj = step_out.trajectory
            if step_out.done:
                break

        grade = env._grade_episode(traj, None)
        if solve_check:
            solved = grade.objective >= 0.999 and not traj.episode_invalid
            record = {
                "task_id": f"solvecheck:{env_name}:{seed}",
                "source": "solvecheck_only",
                "not_for_training": True,
                "teacher_model": teacher_model,
                "teacher_provider": provider_name,
                **({"teacher_prompt_variant": sent_prompt.variant} if sent_prompt else {}),
                "env_name": env_name,
                "seed": seed,
                "served_by_model": (episode_info or {}).get("served_by_model") or teacher_model,
                "fallback_used": bool((episode_info or {}).get("fallback_used")),
                "assistant_turns": sum(1 for m in recorded_messages if m.get("role") == "assistant"),
                **({"hinted": True, "reference_task_id": hint_row.get("reference_task_id")} if hint_row else {}),
                "token_usage": dict(episode_usage),
                "messages": recorded_messages,
                "tools": json.dumps(tools, separators=(",", ":")),
            }
            if solved:
                return True, "solved", record, (0, 0, 0, 0)
            return False, "failed_objective", None, (999, 999, 999999, 999)
        candidate = {
            "task_id": f"{provider_name}:{env_name}:{seed}",
            "env_name": env_name,
            "halo_env_type": halo_env_type,
            "seed": seed,
            "family": env_name,
            "domain": domain,
            "source": f"{provider_name}_teacher",
            "teacher_model": teacher_model,
            "teacher_provider": provider_name,
            **({"teacher_prompt_variant": sent_prompt.variant} if sent_prompt else {}),
            "reasoning_effort": row_reasoning_effort,
            "non_submit_success_calls": non_submit_ok,
            "tool_error_calls": error_calls,
            "messages": recorded_messages,
            "tools": json.dumps(tools, separators=(",", ":")),
        }
        ok, reason, n_tok = check_admission_gates(
            candidate,
            objective=grade.objective,
            episode_invalid=bool(traj.episode_invalid),
            gates=gates,
            contaminated_13grams=contaminated_13grams,
            inkling_tokenizer=inkling_tokenizer,
        )
        candidate["inkling_tokens"] = n_tok
        logger.info(
            "Episode %s seed=%d teacher=%s obj=%.2f ok=%s reason=%s tok=%d errs=%d",
            env_name,
            seed,
            teacher_model,
            float(grade.objective),
            ok,
            reason,
            n_tok,
            error_calls,
        )
        if not ok and grade.objective >= 0.999 and not traj.episode_invalid and quarantine_rows is not None:
            quarantine_rows.append({**candidate, "reject_reason": reason})
        rank_key = trajectory_quality_key(candidate)
        return ok, reason, candidate if ok else None, rank_key
    finally:
        env._release_episode(ep_id)


def _collect_seed(
    *,
    env_factory: Any,
    client: OpenAI,
    teachers: list[str],
    env_name: str,
    domain: str,
    seed: int,
    temps: tuple[float, ...],
    max_turns: int,
    max_turn_tokens: int,
    contaminated_13grams: DigestContaminationMatcher | set[str],
    gates: CollectionGates,
    inkling_tokenizer: Any | None,
    budget: BudgetTracker | None = None,
    quarantine_rows: list[dict[str, Any]] | None = None,
    provider_name: str = "nebius",
    row_reasoning_effort: str = "medium",
    solve_check: bool = False,
    hint_row: dict[str, Any] | None = None,
    sent_prompt: SentPrompt | None = None,
) -> tuple[dict[str, Any] | None, Counter]:
    stats = Counter()
    best_row: dict[str, Any] | None = None
    best_key = (999, 999, 999999, 999)
    env = env_factory()

    for attempt_idx, temp in enumerate(temps):
        teacher = teachers[attempt_idx % len(teachers)]
        stats["attempts"] += 1
        info: dict[str, Any] = {}
        ok, reason, row, key = run_single_episode(
            env=env,
            client=client,
            teacher_model=teacher,
            env_name=env_name,
            domain=domain,
            seed=seed,
            temperature=temp,
            max_turns=max_turns,
            max_turn_tokens=max_turn_tokens,
            contaminated_13grams=contaminated_13grams,
            gates=gates,
            inkling_tokenizer=inkling_tokenizer,
            budget=budget,
            quarantine_rows=quarantine_rows,
            provider_name=provider_name,
            row_reasoning_effort=row_reasoning_effort,
            solve_check=solve_check,
            episode_info=info,
            hint_row=hint_row,
            sent_prompt=sent_prompt,
        )
        stats[f"reason:{reason}"] += 1
        if info.get("served_by_model") and solve_check:
            stats[f"served_by:{info['served_by_model']}"] += 1
            stats["fallback_used"] += int(bool(info.get("fallback_used")))
        if reason == "budget_exhausted" or reason.startswith("refusal:"):
            break
        if solve_check:
            if ok:
                best_row = row
                break
            continue
        if reason == "no_tool_call_abort":
            break
        if ok and row is not None and key < best_key:
            best_row, best_key = row, key
            if (
                attempt_idx == 0
                and key[0] == 0
                and key[1] == 0
                and (key[2] == 0 or key[2] <= gates.early_accept_tokens)
            ):
                break
    return best_row, stats


def requeue_quarantined_rows(
    *,
    out_path: Path,
    quarantined_path: Path,
    report_path: Path | None,
    gates: CollectionGates,
    contaminated_13grams: DigestContaminationMatcher | set[str],
    inkling_tokenizer: Any | None,
) -> dict[str, Any]:
    """Offline zero-cost pass: re-evaluate quarantined solves against ``gates`` and promote passing rows."""
    existing_keys: set[tuple[str, int]] = set()
    accepted_per_env: Counter = Counter()
    if out_path.is_file():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("env_name") and r.get("seed") is not None:
                existing_keys.add((str(r["env_name"]), int(r["seed"])))
                accepted_per_env[str(r["env_name"])] += 1

    promoted_rows: list[dict[str, Any]] = []
    still_quarantined: list[dict[str, Any]] = []
    if quarantined_path.is_file():
        for line in quarantined_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            candidate = {k: v for k, v in row.items() if k != "reject_reason"}
            env_name = str(candidate.get("env_name") or "")
            seed_val = candidate.get("seed")
            key = (env_name, int(seed_val)) if env_name and seed_val is not None else None
            if key is not None and key in existing_keys:
                continue
            ok, reason, n_tok = check_admission_gates(
                candidate,
                objective=1.0,
                episode_invalid=False,
                gates=gates,
                contaminated_13grams=contaminated_13grams,
                inkling_tokenizer=inkling_tokenizer,
            )
            candidate["inkling_tokens"] = n_tok
            if ok:
                if key is not None:
                    existing_keys.add(key)
                    accepted_per_env[env_name] += 1
                promoted_rows.append(candidate)
            else:
                still_quarantined.append({**candidate, "reject_reason": reason})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if promoted_rows:
        with out_path.open("a", encoding="utf-8") as fh:
            for row in promoted_rows:
                fh.write(json.dumps(row) + "\n")
    tmp_q = quarantined_path.with_name(f".{quarantined_path.name}.tmp")
    tmp_q.write_text("".join(json.dumps(r) + "\n" for r in still_quarantined), encoding="utf-8")
    tmp_q.replace(quarantined_path)

    total_accepted = sum(accepted_per_env.values())
    if report_path is not None and report_path.is_file():
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        prev_accepted = rep.get("accepted_by_env") or {}
        env_keys = list(dict.fromkeys([*(rep.get("target_by_env") or prev_accepted).keys(), *accepted_per_env.keys()]))
        rep["accepted_by_env"] = {e: int(accepted_per_env.get(e, 0)) for e in env_keys}
        rep["total_accepted"] = total_accepted
        rep["quarantined_count"] = len(still_quarantined)
        rep["promoted_from_quarantine"] = int(rep.get("promoted_from_quarantine", 0)) + len(promoted_rows)
        report_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    return {
        "promoted": len(promoted_rows),
        "remaining_quarantined": len(still_quarantined),
        "total_accepted": total_accepted,
        "accepted_by_env": dict(accepted_per_env),
    }


def _make_thread_env_getter(*, max_turns: int, rg_repo_dir: str, pipe_dir: str, ut_data_dir: str | None = None):
    thread_local = threading.local()

    def _get_thread_env(env_name: str):
        envs_map = getattr(thread_local, "envs", None)
        if envs_map is None:
            envs_map = {}
            thread_local.envs = envs_map
        if env_name not in envs_map:
            halo_type, sub_name, backend_mode = _resolve_halo_env_spec(env_name)
            if halo_type == "lean4_proof":
                envs_map[env_name] = build_environment(
                    "lean4_proof",
                    {
                        "backend": "local",
                        "difficulty_rung": 3,
                        "require_helper_lemma": True,
                        "max_turns": min(max_turns, 12),
                    },
                )
            elif halo_type == "reasoning_gym":
                envs_map[env_name] = build_environment(
                    "reasoning_gym",
                    {
                        "family": sub_name,
                        "difficulty_rung": 3,
                        "backend": backend_mode or "auto",
                        "repo_dir": rg_repo_dir if backend_mode in ("package", "auto") else None,
                        "strict_exact_match": True,
                        "max_turns": min(max_turns, 12),
                    },
                )
            elif halo_type == "ultra_terminal_cyber":
                resolved_ut_dir = ut_data_dir if ut_data_dir and Path(ut_data_dir).is_dir() else None
                envs_map[env_name] = build_environment(
                    "ultra_terminal_cyber",
                    {
                        "family": sub_name,
                        "split": "train",
                        "backend": (backend_mode or "auto") if resolved_ut_dir else "auto",
                        "data_dir": resolved_ut_dir,
                        "max_turns": min(max_turns, 10),
                    },
                )
            else:
                envs_map[env_name] = build_environment(
                    "cobalt_ctf", {"slate": env_name, "pipe_dir": pipe_dir, "max_turns": max_turns}
                )
        return envs_map[env_name]

    return _get_thread_env


def _challenger_backup_name(out_path: Path, challenger_model: str) -> Path:
    slug = re.sub(r"[^a-z0-9]+", "_", challenger_model.lower()).strip("_")
    return out_path.with_name(f"{out_path.stem}.pre_{slug}_tournament_bak.jsonl")


def _refresh_candidate_quality(
    row: dict[str, Any],
    *,
    gates: CollectionGates,
    contaminated: DigestContaminationMatcher,
    inkling_tokenizer: Any | None,
) -> tuple[bool, str, tuple[int, int, int, int]]:
    ok, reason, n_tok = check_admission_gates(
        row,
        objective=1.0,
        episode_invalid=False,
        gates=gates,
        contaminated_13grams=contaminated,
        inkling_tokenizer=inkling_tokenizer,
    )
    if not ok:
        return False, reason, (999, 999, 999999, 999)
    updated = dict(row)
    if n_tok > 0:
        updated["inkling_tokens"] = n_tok
    return True, "accepted", trajectory_quality_key(updated, inkling_tokenizer)


def merge_challenger_caches(
    *,
    out_path: Path,
    cache_paths: list[Path],
    tournament_report_path: Path,
    collection_report_path: Path,
    contaminated: DigestContaminationMatcher,
    gates: CollectionGates,
    inkling_tokenizer: Any | None,
) -> dict[str, Any]:
    """Select the strict lexicographic best trajectory per ``(env_name, seed)`` across incumbents and caches."""
    if not out_path.is_file():
        raise FileNotFoundError(f"Incumbent JSONL not found: {out_path}")

    backup_path = out_path.with_name(f"{out_path.stem}.pre_qwen4_step5_tournament_bak.jsonl")
    if not backup_path.is_file():
        shutil.copy2(out_path, backup_path)

    incumbents = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    eff_gates = CollectionGates(
        min_assistant_turns=gates.min_assistant_turns,
        min_non_submit_success=gates.min_non_submit_success,
        min_reasoning_turn_frac=gates.min_reasoning_turn_frac,
        min_max_reasoning_chars=gates.min_max_reasoning_chars,
        max_thinking_chars_per_turn=gates.max_thinking_chars_per_turn,
        max_inkling_tokens=gates.max_inkling_tokens,
        early_accept_tokens=gates.early_accept_tokens,
        red_flag_gates=gates.red_flag_gates,
    )

    candidates_by_key: dict[tuple[str, int], list[tuple[str, dict[str, Any], tuple[int, int, int, int]]]] = {}
    cache_stats: dict[str, Counter] = {}
    for cpath in cache_paths:
        st: Counter = Counter()
        cache_stats[str(cpath)] = st
        if not cpath.is_file():
            continue
        latest: dict[tuple[str, int], dict[str, Any]] = {}
        for ln in cpath.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            if rec.get("env_name") and rec.get("seed") is not None and rec.get("reason") != "budget_exhausted":
                latest[(str(rec["env_name"]), int(rec["seed"]))] = rec
        for ep_key, rec in latest.items():
            if not (rec.get("ok") and isinstance(rec.get("row"), dict)):
                st[f"rejected:{rec.get('reason', 'unknown')}"] += 1
                continue
            crow = dict(rec["row"])
            ok, reason, ckey = _refresh_candidate_quality(
                crow, gates=eff_gates, contaminated=contaminated, inkling_tokenizer=inkling_tokenizer
            )
            if not ok:
                st[f"regressed_gate:{reason}"] += 1
                continue
            crow["inkling_tokens"] = ckey[2]
            st["eligible"] += 1
            candidates_by_key.setdefault(ep_key, []).append((cpath.stem, crow, ckey))

    final_rows: list[dict[str, Any]] = []
    replaced = 0
    replaced_by_model: Counter = Counter()
    replaced_by_env: Counter = Counter()
    err_delta = 0
    missing_rc_delta = 0
    tok_delta = 0

    for inc in incumbents:
        ep_key = (str(inc["env_name"]), int(inc["seed"]))
        ikey = trajectory_quality_key(inc, inkling_tokenizer)
        best_row = inc
        best_key = ikey
        for _src, crow, ckey in candidates_by_key.get(ep_key, ()):
            if ckey < best_key:
                best_row = crow
                best_key = ckey
        if best_row is not inc:
            replaced += 1
            replaced_by_model[str(best_row.get("teacher_model") or "unknown")] += 1
            replaced_by_env[str(best_row["env_name"])] += 1
            err_delta += best_key[0] - ikey[0]
            missing_rc_delta += best_key[1] - ikey[1]
            tok_delta += best_key[2] - ikey[2]
        final_rows.append(best_row)

    tmp_out = out_path.with_name(f".{out_path.name}.tmp")
    tmp_out.write_text("".join(json.dumps(r) + "\n" for r in final_rows), encoding="utf-8")
    tmp_out.replace(out_path)

    teachers_present = sorted(
        {f"{r.get('teacher_provider', 'nebius')}: {r['teacher_model']}" for r in final_rows if r.get("teacher_model")}
    )
    summary = {
        "merge_mode": "multi_challenger_caches",
        "caches": [str(p) for p in cache_paths],
        "incumbent_count": len(incumbents),
        "replaced_count": replaced,
        "replaced_by_model": dict(replaced_by_model),
        "replaced_by_env": dict(replaced_by_env),
        "final_rows_by_teacher": dict(Counter(str(r.get("teacher_model") or "unknown") for r in final_rows)),
        "final_rows_by_provider": dict(Counter(str(r.get("teacher_provider") or "nebius") for r in final_rows)),
        "deltas_on_winning_rows": {
            "tool_errors": err_delta,
            "missing_reasoning_turns": missing_rc_delta,
            "inkling_tokens": tok_delta,
        },
        "final_totals": {
            "tool_errors": sum(trajectory_quality_key(r, inkling_tokenizer)[0] for r in final_rows),
            "missing_reasoning_turns": sum(trajectory_quality_key(r, inkling_tokenizer)[1] for r in final_rows),
            "inkling_tokens": sum(trajectory_quality_key(r, inkling_tokenizer)[2] for r in final_rows),
        },
        "cache_stats": {k: dict(v) for k, v in cache_stats.items()},
    }
    tournament_report_path.parent.mkdir(parents=True, exist_ok=True)
    tournament_report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    col_rep = (
        json.loads(collection_report_path.read_text(encoding="utf-8")) if collection_report_path.is_file() else {}
    )
    col_rep["generated_with"] = teachers_present
    col_rep["accepted_by_env"] = dict(Counter(str(r["env_name"]) for r in final_rows))
    col_rep["total_accepted"] = len(final_rows)
    col_rep["tournament_summary"] = {
        "merge_mode": "multi_challenger_caches",
        "replaced_count": replaced,
        "replaced_by_model": summary["replaced_by_model"],
        "final_rows_by_teacher": summary["final_rows_by_teacher"],
    }
    collection_report_path.write_text(json.dumps(col_rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def run_challenger_tournament(
    *,
    client: OpenAI,
    base_url: str,
    provider_name: str,
    challenger_model: str,
    out_path: Path,
    challenger_cache_path: Path,
    tournament_report_path: Path,
    collection_report_path: Path,
    get_thread_env: Any,
    contaminated: DigestContaminationMatcher,
    gates: CollectionGates,
    inkling_tokenizer: Any | None,
    budget: BudgetTracker,
    workers: int,
    max_turns: int,
    max_turn_tokens: int,
    resume: bool,
    explicit_envs: set[str] | None = None,
    cache_only: bool = False,
) -> dict[str, Any]:
    """Run head-to-head challenger episodes against existing incumbents and keep strictly better rows."""
    if not out_path.is_file():
        raise FileNotFoundError(f"Incumbent JSONL not found: {out_path}")

    if not cache_only:
        backup_path = _challenger_backup_name(out_path, challenger_model)
        if not backup_path.is_file():
            shutil.copy2(out_path, backup_path)

    incumbents = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    eff_gates = CollectionGates(
        min_assistant_turns=gates.min_assistant_turns,
        min_non_submit_success=gates.min_non_submit_success,
        min_reasoning_turn_frac=gates.min_reasoning_turn_frac,
        min_max_reasoning_chars=gates.min_max_reasoning_chars,
        max_thinking_chars_per_turn=gates.max_thinking_chars_per_turn,
        max_inkling_tokens=gates.max_inkling_tokens,
        early_accept_tokens=gates.early_accept_tokens,
        red_flag_gates=gates.red_flag_gates,
    )

    cached_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    if resume and challenger_cache_path.is_file():
        for ln in challenger_cache_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            if rec.get("env_name") and rec.get("seed") is not None and rec.get("reason") != "budget_exhausted":
                cached_by_key[(str(rec["env_name"]), int(rec["seed"]))] = rec

    pending: list[tuple[int, dict[str, Any], tuple[int, int, int, int]]] = []
    inc_keys: list[tuple[int, int, int, int]] = []
    for idx, inc in enumerate(incumbents):
        ikey = trajectory_quality_key(inc, inkling_tokenizer)
        inc_keys.append(ikey)
        env_name = str(inc["env_name"])
        if explicit_envs is not None and env_name not in explicit_envs:
            continue
        ep_key = (env_name, int(inc["seed"]))
        if ep_key not in cached_by_key:
            pending.append((idx, inc, ikey))

    # Challenge error-bearing, missing-reasoning, and longest incumbents first.
    pending.sort(key=lambda item: (-item[2][0], -item[2][1], -item[2][2], item[0]))

    write_lock = threading.Lock()
    challenger_cache_path.parent.mkdir(parents=True, exist_ok=True)
    quarantined_path = out_path.with_name(f"{out_path.stem}_quarantined.jsonl")
    stats: Counter = Counter()

    def _challenge_one(item: tuple[int, dict[str, Any], tuple[int, int, int, int]]) -> dict[str, Any]:
        _idx, inc, ikey = item
        env_name = str(inc["env_name"])
        domain = str(inc.get("domain") or "cybersecurity")
        seed = int(inc["seed"])
        temps = (0.2, 0.5) if (ikey[0] > 0 or ikey[1] > 0) else (0.2,)
        best_ok = False
        best_reason = "failed_objective"
        best_row: dict[str, Any] | None = None
        best_ckey = (999, 999, 999999, 999)
        q_rows: list[dict[str, Any]] = []
        env = get_thread_env(env_name)

        for temp in temps:
            ok, reason, row, _ = run_single_episode(
                env=env,
                client=client,
                teacher_model=challenger_model,
                env_name=env_name,
                domain=domain,
                seed=seed,
                temperature=temp,
                max_turns=max_turns,
                max_turn_tokens=max_turn_tokens,
                contaminated_13grams=contaminated,
                gates=eff_gates,
                inkling_tokenizer=inkling_tokenizer,
                budget=budget,
                quarantine_rows=q_rows,
                provider_name=provider_name,
            )
            with write_lock:
                stats[f"attempt:{reason}"] += 1
            if ok and row is not None:
                ckey = trajectory_quality_key(row, inkling_tokenizer)
                if ckey < best_ckey:
                    best_ok, best_reason, best_row, best_ckey = True, "accepted", row, ckey
                break
            if not best_ok:
                best_reason = reason
            if reason in ("budget_exhausted", "no_tool_call_abort"):
                break
        return {
            "env_name": env_name,
            "seed": seed,
            "ok": best_ok,
            "reason": best_reason,
            "quality_key": list(best_ckey),
            "incumbent_key": list(ikey),
            "row": best_row,
            "q_rows": q_rows,
        }

    with (
        ThreadPoolExecutor(max_workers=max(1, workers)) as pool,
        challenger_cache_path.open("a", encoding="utf-8") as cfh,
        quarantined_path.open("a", encoding="utf-8") as qfh,
    ):
        futures = [pool.submit(_challenge_one, item) for item in pending]
        for fut in as_completed(futures):
            res = fut.result()
            with write_lock:
                for qr in res.pop("q_rows", []):
                    qfh.write(json.dumps(qr) + "\n")
                qfh.flush()
                if res.get("reason") != "budget_exhausted":
                    ep_key = (str(res["env_name"]), int(res["seed"]))
                    cached_by_key[ep_key] = res
                    cfh.write(json.dumps(res) + "\n")
                    cfh.flush()

    final_rows: list[dict[str, Any]] = []
    wins = 0
    losses_ties = 0
    rejects = 0
    not_run = 0
    wins_by_env: Counter = Counter()
    outcomes_by_env: dict[str, Counter] = {}
    err_delta = 0
    missing_rc_delta = 0
    tok_delta = 0

    for inc, ikey in zip(incumbents, inc_keys, strict=True):
        env_name = str(inc["env_name"])
        seed = int(inc["seed"])
        ev_stats = outcomes_by_env.setdefault(env_name, Counter())
        rec = cached_by_key.get((env_name, seed))
        if rec is None:
            final_rows.append(inc)
            not_run += 1
            ev_stats["not_run"] += 1
            continue
        if rec.get("ok") and rec.get("row") is not None:
            crow = dict(rec["row"])
            ckey = tuple(int(x) for x in rec["quality_key"])
            if ckey < ikey:
                final_rows.append(crow)
                wins += 1
                wins_by_env[env_name] += 1
                ev_stats["challenger_win"] += 1
                err_delta += ckey[0] - ikey[0]
                missing_rc_delta += ckey[1] - ikey[1]
                tok_delta += ckey[2] - ikey[2]
            else:
                final_rows.append(inc)
                losses_ties += 1
                ev_stats["incumbent_kept_better_or_tie"] += 1
        else:
            final_rows.append(inc)
            rejects += 1
            ev_stats[f"challenger_rejected:{rec.get('reason', 'unknown')}"] += 1

    if not cache_only:
        tmp_out = out_path.with_name(f".{out_path.name}.tmp")
        tmp_out.write_text("".join(json.dumps(r) + "\n" for r in final_rows), encoding="utf-8")
        tmp_out.replace(out_path)

    teachers_present = sorted(
        {f"{r.get('teacher_provider', 'nebius')}: {r['teacher_model']}" for r in final_rows if r.get("teacher_model")}
    )
    acc_by_env = Counter(str(r["env_name"]) for r in final_rows)
    summary = {
        "base_url": base_url,
        "provider": provider_name,
        "challenger_model": challenger_model,
        "cache_only": cache_only,
        "incumbent_count": len(incumbents),
        "evaluated_count": wins + losses_ties + rejects,
        "not_run": not_run,
        "challenger_wins": wins,
        "incumbent_kept_better_or_tie": losses_ties,
        "challenger_rejected": rejects,
        "final_rows_by_teacher": dict(Counter(str(r.get("teacher_model") or "unknown") for r in final_rows)),
        "final_rows_by_provider": dict(Counter(str(r.get("teacher_provider") or "nebius") for r in final_rows)),
        "wins_by_env": dict(wins_by_env),
        "deltas_on_winning_rows": {
            "tool_errors": err_delta,
            "missing_reasoning_turns": missing_rc_delta,
            "inkling_tokens": tok_delta,
        },
        "final_totals": {
            "tool_errors": sum(trajectory_quality_key(r, inkling_tokenizer)[0] for r in final_rows),
            "missing_reasoning_turns": sum(trajectory_quality_key(r, inkling_tokenizer)[1] for r in final_rows),
            "inkling_tokens": sum(trajectory_quality_key(r, inkling_tokenizer)[2] for r in final_rows),
        },
        "token_usage": {
            "api_calls": budget.api_calls,
            "prompt_tokens": budget.prompt_tokens,
            "completion_tokens": budget.completion_tokens,
            "total_tokens": budget.total_tokens,
            "cost_usd": round(budget.cost_usd, 4),
        },
        "outcomes_by_env": {k: dict(v) for k, v in sorted(outcomes_by_env.items())},
        "attempt_stats": dict(stats),
    }
    tournament_report_path.parent.mkdir(parents=True, exist_ok=True)
    tournament_report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if not cache_only:
        col_rep = (
            json.loads(collection_report_path.read_text(encoding="utf-8")) if collection_report_path.is_file() else {}
        )
        col_rep["generated_with"] = teachers_present
        col_rep["accepted_by_env"] = dict(acc_by_env)
        col_rep["total_accepted"] = len(final_rows)
        col_rep["tournament_summary"] = {
            "challenger_model": challenger_model,
            "wins": wins,
            "final_rows_by_teacher": summary["final_rows_by_teacher"],
        }
        collection_report_path.write_text(json.dumps(col_rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


_UNFINISHED_REASONS = frozenset({"budget_exhausted", "discarded_target_met"})


@dataclass(frozen=True)
class SeedResult:
    env_name: str
    seed: int
    row: dict[str, Any] | None
    stats: Counter
    quarantine_rows: list[dict[str, Any]]
    wall_seconds: float

    @property
    def is_skipped(self) -> bool:
        return any(key.startswith("skipped_") for key in self.stats)

    @property
    def reasons(self) -> list[str]:
        return [key.removeprefix("reason:") for key in self.stats if key.startswith("reason:")]

    @property
    def task_error(self) -> str | None:
        return next((r for r in self.reasons if r.startswith("task_error:")), None)


class AttemptsJournal:
    """Append-only per-seed outcome journal; every line is flushed and fsynced and appends are thread-safe."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = path.open("a", encoding="utf-8")
        self._lock = threading.Lock()

    def __enter__(self) -> AttemptsJournal:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._handle.close()

    def append(self, record: dict[str, Any]) -> None:
        with self._lock:
            self._handle.write(json.dumps(record) + "\n")
            self._handle.flush()
            os.fsync(self._handle.fileno())


def _read_journal_records(path: Path) -> list[dict[str, Any]]:
    """Return the journal's records; an unreadable line (a partial write from a kill) is skipped with a warning."""
    records: list[dict[str, Any]] = []
    if not path.is_file():
        return records
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except ValueError:
            logger.warning("Skipping unreadable attempts-journal line %d in %s", line_no, path)
    return records


def _is_finished_record(record: dict[str, Any]) -> bool:
    reasons = record.get("reasons") or []
    return not any(r.startswith("task_error:") or r in _UNFINISHED_REASONS for r in reasons)


def load_finished_attempt_keys(
    path: Path, teachers: Sequence[str], *, solve_check: bool = False
) -> set[tuple[str, int]]:
    """Return seeds the journal records as finished for at least one teacher of this run.

    ``task_error:*``, ``budget_exhausted`` and ``discarded_target_met`` outcomes are not finished and stay retryable.
    Solve-check records and collection records never count for each other.
    """
    run_teachers = set(teachers)
    return {
        (str(record["env_name"]), int(record["seed"]))
        for record in _read_journal_records(path)
        if bool(record.get("solve_check")) == solve_check
        and _is_finished_record(record)
        and run_teachers & set(record.get("teachers") or [])
    }


def refused_seed_counts(path: Path) -> Counter:
    """Count finished solve-check seeds per env whose outcome included a ``refusal:*`` reason."""
    return Counter(
        str(record["env_name"])
        for record in _read_journal_records(path)
        if record.get("solve_check")
        and _is_finished_record(record)
        and any(str(r).startswith("refusal:") for r in record.get("reasons") or [])
    )


def solve_check_report(
    path: Path, envs: Sequence[str], max_refused_seeds: int = 0, *, with_hints: bool = False
) -> dict[str, Any]:
    """Summarise the solve-check journal per env: seeds tried, attempts, solved flag and turns of the solve."""
    refused = refused_seed_counts(path)
    per_env: dict[str, dict[str, Any]] = {
        e: {
            "seeds_tried": 0,
            "attempts": 0,
            "solved": False,
            "solved_turns": None,
            "served_by_model": None,
            "refused_seeds": refused[e],
            "blocked_by_refusals": 0 < max_refused_seeds <= refused[e],
        }
        for e in envs
    }
    for record in _read_journal_records(path):
        entry = per_env.get(str(record.get("env_name")))
        if entry is None or not record.get("solve_check") or not _is_finished_record(record):
            continue
        entry["seeds_tried"] += 1
        entry["attempts"] += int(record.get("attempts") or 0)
        if record.get("solved"):
            entry["solved"] = True
            entry["solved_turns"] = record.get("turns")
            entry["served_by_model"] = record.get("served_by_model")
    hint_counts: dict[str, Any] = {}
    if with_hints:
        finished = [r for r in _read_journal_records(path) if r.get("solve_check") and _is_finished_record(r)]
        hint_counts = {
            "hinted_seed_tasks": sum(1 for r in finished if r.get("hinted")),
            "unhinted_seed_tasks": sum(1 for r in finished if not r.get("hinted")),
            "solved_hinted": sorted({str(r["env_name"]) for r in finished if r.get("solved") and r.get("hinted")}),
            "solved_unhinted": sorted(
                {str(r["env_name"]) for r in finished if r.get("solved") and not r.get("hinted")}
            ),
        }
    return {
        **hint_counts,
        "envs": per_env,
        "unsolved_envs": [e for e, v in per_env.items() if v["seeds_tried"] and not v["solved"]],
        "blocked_by_refusals_envs": [e for e, v in per_env.items() if v["blocked_by_refusals"]],
    }


def load_env_targets(path: Path) -> dict[str, int]:
    """Read ``--env-targets-json``; raises ``ValueError`` unless it is an object of env name to positive int."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{path} must hold a non-empty JSON object mapping env name to target accepted rows.")
    bad = {k: v for k, v in raw.items() if isinstance(v, bool) or not isinstance(v, int) or v < 1}
    if bad:
        raise ValueError(f"{path} targets must be positive integers; got {bad}.")
    return {str(k): int(v) for k, v in raw.items()}


def reject_dropped_explicit_envs(dropped: dict[str, str], explicit: set[str]) -> None:
    """Raise ``SystemExit`` when an env the user named through ``--envs`` or ``--env-targets-json`` was dropped."""
    named = sorted(explicit & dropped.keys())
    if named:
        detail = "; ".join(f"{e}: {dropped[e]}" for e in named)
        raise SystemExit(
            f"Explicitly requested envs were dropped ({detail}). Fix the names or pass --allow-dropped-envs."
        )


def main() -> None:
    configure_root_logging()
    ap = argparse.ArgumentParser(description="Collect Nebius Token Factory teacher trajectories on CobaltCtf.")
    ap.add_argument("--base-url", default=DEFAULT_NEBIUS_BASE_URL)
    ap.add_argument("--api-key-env", default=DEFAULT_API_KEY_ENV)
    ap.add_argument(
        "--bedrock-reasoning-effort", default="medium", help="Converse reasoning effort (bedrock base URLs only)."
    )
    ap.add_argument(
        "--baseten-enable-thinking",
        action="store_true",
        help="Send chat_template_kwargs.enable_thinking=true (baseten base URLs only).",
    )
    ap.add_argument(
        "--price-in-per-m",
        type=float,
        default=0.0,
        help="USD per million prompt tokens for routes without a cost field.",
    )
    ap.add_argument(
        "--price-out-per-m",
        type=float,
        default=0.0,
        help="USD per million completion tokens for routes without a cost field.",
    )
    ap.add_argument(
        "--mistral-reasoning-effort",
        choices=("low", "medium", "high"),
        default=None,
        help="Mistral reasoning_effort (mistral base URLs only); omitted from requests by default.",
    )
    ap.add_argument(
        "--mistral-tool-choice",
        choices=("auto", "any"),
        default=None,
        help="Mistral tool_choice (mistral base URLs only); omitted from requests by default.",
    )
    ap.add_argument(
        "--bedrock-reasoning-summary", default="auto", help="Converse reasoning summary mode (bedrock base URLs only)."
    )
    ap.add_argument("--model", default="auto", help="Nebius model id or 'auto' to pick strongest available.")
    ap.add_argument("--teacher-ensemble", default=None, help="Optional comma-separated models for retries.")
    ap.add_argument("--list-models", action="store_true", help="List Nebius Token Factory models and exit.")
    ap.add_argument(
        "--curriculum",
        choices=("high_roi", "cold_start_only", "tiered", "uniform", "halo_new_envs", "all_with_halo_new"),
        default="high_roi",
    )
    ap.add_argument("--envs", default=None, help="Optional comma-separated Cobalt or Halo env subset.")
    ap.add_argument(
        "--rg-repo-dir", default=str(DEFAULT_RG_REPO_DIR), help="Path to open-thought/reasoning-gym checkout."
    )
    ap.add_argument(
        "--ut-data-dir",
        default=str(DEFAULT_UT_DATA_DIR),
        help="Path to staged UltraTerminal cyber_authorization directory.",
    )
    ap.add_argument("--scale", type=float, default=1.0, help="Scale target counts per env.")
    ap.add_argument("--seed-offset", type=int, default=500, help="Start at ENV_SEED_RANGES[env][0] + seed_offset.")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-turns", type=int, default=16)
    ap.add_argument("--max-turn-tokens", type=int, default=6144)
    ap.add_argument("--max-inkling-tokens", type=int, default=28000)
    ap.add_argument("--min-reasoning-turn-frac", type=float, default=0.5)
    ap.add_argument("--min-max-reasoning-chars", type=int, default=120)
    ap.add_argument("--max-thinking-chars-per-turn", type=int, default=24000)
    ap.add_argument(
        "--no-red-flag-gates",
        action="store_true",
        help="Admit rows the trajectory red-flag detectors reject (leaked tool markup, loops, grader talk, ...).",
    )
    ap.add_argument("--allow-unapproved-model", action="store_true", help="Bypass strict approved-teacher allowlist.")
    ap.add_argument(
        "--pilot", action="store_true", help="Run small credit-safe pilot (<=2 seeds/env, temp=0.2, cap 160 calls)."
    )
    ap.add_argument("--max-api-calls", type=int, default=600)
    ap.add_argument("--max-total-tokens", type=int, default=2500000)
    ap.add_argument("--max-cost-usd", type=float, default=12.0)
    ap.add_argument("--circuit-breaker-zero-seeds", type=int, default=4)
    ap.add_argument(
        "--max-attempts-per-seed",
        type=int,
        default=0,
        help="Optional cap on temperature attempts per seed (1 = rotate temperatures across distinct procedural seeds).",
    )
    ap.add_argument("--pipe-dir", default=str(DEFAULT_PIPE_ROOT))
    ap.add_argument("--digest-json", default=str(DEFAULT_DIGEST))
    ap.add_argument(
        "--holdout-jsonl",
        action="append",
        default=None,
        help="Eval holdout JSONL; repeatable. Feeds the contamination index and forbids its (env_name, seed) pairs "
        f"(default: {DEFAULT_HOLDOUT_JSONL.name}).",
    )
    ap.add_argument("--out-jsonl", default=str(DEFAULT_OUT_DIR / "nebius_cobalt_teacher_sft.jsonl"))
    ap.add_argument("--report-out", default=str(DEFAULT_OUT_DIR / "nebius_collection_report.json"))
    ap.add_argument(
        "--challenge-incumbents",
        action="store_true",
        help="Run challenger teacher against every (env_name, seed) in --out-jsonl and replace only strictly better rows.",
    )
    ap.add_argument(
        "--challenger-cache-jsonl",
        default=str(DEFAULT_OUT_DIR / "ergo_challenger_attempts.jsonl"),
    )
    ap.add_argument(
        "--tournament-report-out",
        default=str(DEFAULT_OUT_DIR / "teacher_tournament_report.json"),
    )
    ap.add_argument(
        "--cache-only",
        action="store_true",
        help="With --challenge-incumbents, record attempts to cache & report without rewriting --out-jsonl.",
    )
    ap.add_argument(
        "--merge-challenger-caches",
        default=None,
        help="Comma-separated challenger attempt caches to merge into --out-jsonl without making API calls.",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Skip env+seed already saved in --out-jsonl or finished in --attempts-jsonl; restore --budget-ledger-json.",
    )
    ap.add_argument(
        "--retry-rejected",
        action="store_true",
        help="With --resume, retry seeds the attempts journal recorded as rejected.",
    )
    ap.add_argument(
        "--attempts-jsonl",
        default=None,
        help="Per-seed outcome journal (default: --out-jsonl stem + _attempts.jsonl).",
    )
    ap.add_argument(
        "--budget-ledger-json",
        default=None,
        help="Persisted API/token/cost totals, cumulative with --resume (default: --out-jsonl stem + _budget.json).",
    )
    ap.add_argument(
        "--max-consecutive-task-errors",
        type=int,
        default=8,
        help="Stop, write outputs and exit non-zero after this many seed-task errors in a row (0 disables).",
    )
    ap.add_argument(
        "--row-reasoning-effort",
        default="medium",
        help=f"Effort label written on accepted and quarantined rows and used by the token-budget render ({', '.join(VALID_REASONING_EFFORTS)}).",
    )
    ap.add_argument("--report-every", type=int, default=25, help="Refresh the report every N finished seed tasks.")
    ap.add_argument(
        "--env-targets-json",
        default=None,
        help="JSON object env name -> target accepted rows; replaces the curriculum table and --scale.",
    )
    ap.add_argument(
        "--seed-queue-factor",
        type=float,
        default=1.6,
        help="Seed queue cap is factor x needed + 2 per env (ignored with --pilot or --max-attempts-per-seed 1).",
    )
    ap.add_argument(
        "--allow-dropped-envs",
        action="store_true",
        help="Do not fail when an env named in --envs or --env-targets-json is dropped.",
    )
    ap.add_argument(
        "--requeue-quarantined",
        action="store_true",
        help="Offline zero-cost pass: re-evaluate _quarantined.jsonl against current gates, promote accepted rows, and exit.",
    )
    ap.add_argument(
        "--env-directory-csv",
        default=None,
        help="Published environment directory CSV: registers its train environments with default_seed ranges and "
        "refuses the rest by name. Built-in tables win for envs they know.",
    )
    ap.add_argument(
        "--openai-reasoning-effort",
        choices=("low", "medium", "high", "xhigh"),
        default=None,
        help="OpenAI Responses reasoning effort (api.openai.com base URLs only); omitted from requests by default.",
    )
    ap.add_argument(
        "--claude-effort",
        choices=("low", "medium", "high", "xhigh", "max"),
        default="high",
        help="Claude output_config.effort (api.anthropic.com base URLs only).",
    )
    ap.add_argument(
        "--claude-no-fallback",
        action="store_true",
        help="Do not request server-side refusal fallback (api.anthropic.com base URLs only).",
    )
    ap.add_argument(
        "--openai-timeout",
        type=float,
        default=180.0,
        help="Request timeout in seconds (api.openai.com base URLs only).",
    )
    ap.add_argument(
        "--sent-system-suffix-file",
        default=None,
        help="Text appended to the system message of every sent request, never stored in rows (max 2000 characters).",
    )
    ap.add_argument("--sent-system-suffix-name", default=None, help="Name recorded in teacher_prompt_variant.")
    ap.add_argument(
        "--allow-variant-change",
        action="store_true",
        help="Let --resume continue a journal written with a different sent-system-suffix variant.",
    )
    ap.add_argument(
        "--max-tool-error-share",
        type=float,
        default=None,
        help="Reject an episode with at least 3 failed tool calls whose failed share of all tool calls exceeds this "
        "(collection only; ignored by --solve-check).",
    )
    ap.add_argument(
        "--max-identical-tool-calls",
        type=int,
        default=None,
        help="Reject an episode in which one (tool, canonical arguments) call occurs more than this many times "
        "(collection only; ignored by --solve-check).",
    )
    ap.add_argument(
        "--hints-jsonl",
        default=None,
        help="With --solve-check only: rows of env_name, seed, hint (and reference_task_id). The hint is appended to the "
        "first user message of every request of that seed's episodes, in the sent copy only.",
    )
    ap.add_argument(
        "--allow-unhinted",
        action="store_true",
        help="With --hints-jsonl, run scheduled seeds that have no hint row without a hint.",
    )
    ap.add_argument(
        "--solve-check-max-refused-seeds",
        type=int,
        default=2,
        help="With --solve-check, stop trying an env once this many of its seeds ended in a refusal (0 = no limit).",
    )
    ap.add_argument(
        "--solve-check",
        action="store_true",
        help="Solvability probe: an episode is solved when the env objective passes. No data-quality gate applies, "
        "nothing is written to --out-jsonl, and solved runs go to <out stem>_solvecheck.jsonl as not-for-training. "
        "--env-targets-json values become seeds to try, and each env stops at its first solve.",
    )
    ap.add_argument("--dry-run", action="store_true", help="Validate plan, seeds, and local envs without API calls.")
    args = ap.parse_args()
    sent_prompt: SentPrompt | None = None
    if bool(args.sent_system_suffix_file) != bool(args.sent_system_suffix_name):
        ap.error("--sent-system-suffix-file and --sent-system-suffix-name must be given together.")
    if args.sent_system_suffix_file:
        try:
            sent_prompt = make_sent_prompt(
                args.sent_system_suffix_name, Path(args.sent_system_suffix_file).read_text(encoding="utf-8")
            )
        except ValueError as exc:
            ap.error(str(exc))
    if args.hints_jsonl and not args.solve_check:
        ap.error("--hints-jsonl requires --solve-check: hints must never be used when collecting training rows.")
    requested_models = {args.model, *(m.strip() for m in (args.teacher_ensemble or "").split(",") if m.strip())}
    solve_check_only = sorted(requested_models & _SOLVE_CHECK_ONLY_MODELS)
    if solve_check_only and not args.solve_check:
        ap.error(
            f"{solve_check_only} may only be used with --solve-check: their output is not allowed in training data."
        )
    if args.row_reasoning_effort not in VALID_REASONING_EFFORTS:
        ap.error(
            f"--row-reasoning-effort must be one of {list(VALID_REASONING_EFFORTS)}, got {args.row_reasoning_effort!r}"
        )

    holdout_paths = [Path(p) for p in (args.holdout_jsonl or [str(DEFAULT_HOLDOUT_JSONL)])]
    contaminated = _load_contamination_index(Path(args.digest_json), holdout_paths)
    inkling_tok = _load_inkling_tokenizer()
    gates = CollectionGates(
        min_reasoning_turn_frac=args.min_reasoning_turn_frac,
        min_max_reasoning_chars=args.min_max_reasoning_chars,
        max_thinking_chars_per_turn=args.max_thinking_chars_per_turn,
        max_inkling_tokens=args.max_inkling_tokens,
        red_flag_gates=not args.no_red_flag_gates,
        max_tool_error_share=args.max_tool_error_share,
        max_identical_tool_calls=args.max_identical_tool_calls,
        style_suffix=sent_prompt.suffix if sent_prompt and not args.solve_check else None,
    )

    if args.requeue_quarantined:
        out_path = Path(args.out_jsonl)
        quarantined_path = out_path.with_name(f"{out_path.stem}_quarantined.jsonl")
        summary = requeue_quarantined_rows(
            out_path=out_path,
            quarantined_path=quarantined_path,
            report_path=Path(args.report_out),
            gates=gates,
            contaminated_13grams=contaminated,
            inkling_tokenizer=inkling_tok,
        )
        print(json.dumps(summary, indent=2))
        return

    if args.merge_challenger_caches:
        cache_paths = [Path(p.strip()) for p in args.merge_challenger_caches.split(",") if p.strip()]
        merge_challenger_caches(
            out_path=Path(args.out_jsonl),
            cache_paths=cache_paths,
            tournament_report_path=Path(args.tournament_report_out),
            collection_report_path=Path(args.report_out),
            contaminated=contaminated,
            gates=gates,
            inkling_tokenizer=inkling_tok,
        )
        return

    env_targets = load_env_targets(Path(args.env_targets_json)) if args.env_targets_json else None
    if env_targets is not None and args.envs:
        ap.error("--env-targets-json and --envs are mutually exclusive; the targets file names the envs.")
    directory = load_env_directory(Path(args.env_directory_csv)) if args.env_directory_csv else None
    available_envs = resolve_available_envs("calibrated_mcc")
    dropped_envs: dict[str, str] = {}
    raw_plan = build_curriculum_plan(
        available_envs,
        curriculum=args.curriculum,
        scale=args.scale,
        explicit_envs=args.envs,
        env_targets=env_targets,
        dropped=dropped_envs,
        directory=directory,
    )
    if not args.challenge_incumbents:
        for env_name, reason in dropped_envs.items():
            logger.warning("Dropping env %s: %s", env_name, reason)
        if not args.allow_dropped_envs:
            explicit_envs = set(env_targets or ()) | set(_split_env_names(args.envs))
            reject_dropped_explicit_envs(dropped_envs, explicit_envs)
    plan = [
        (e, t, (min(2, n) if args.pilot else n), ((0.2,) if args.pilot else tmps), d) for e, t, n, tmps, d in raw_plan
    ]
    eff_workers = min(4, args.workers) if args.pilot else args.workers
    eff_max_calls = min(args.max_api_calls, 160) if args.pilot else args.max_api_calls

    if args.dry_run:
        summary = {
            "dry_run": True,
            "pilot": args.pilot,
            "curriculum": args.curriculum,
            "seed_offset": args.seed_offset,
            "max_api_calls": eff_max_calls,
            "max_total_tokens": args.max_total_tokens,
            "circuit_breaker_zero_seeds": args.circuit_breaker_zero_seeds,
            **({"solve_check": True} if args.solve_check else {}),
            "planned_envs": [
                {"env_name": e, "tier": t, "target": n, "temps": list(tmps), "domain": d} for e, t, n, tmps, d in plan
            ],
            "total_target_trajectories": sum(n for _, _, n, _, _ in plan),
            "dropped_envs": dropped_envs,
            **({"env_directory": directory.summary()} if directory is not None else {}),
            "holdout_files": [str(p) for p in holdout_paths],
            "contamination_index_size": contaminated.total_indexed_13grams,
        }
        print(json.dumps(summary, indent=2))
        return

    base_low = args.base_url.lower()
    if "openrouter.ai" in base_low:
        provider_name = "openrouter"
        default_key_env = DEFAULT_OPENROUTER_API_KEY_ENV
    elif (claude_route := _bedrock_claude_route(base_low, args.model)) is not None:
        provider_name, bedrock_region = claude_route
        default_key_env = DEFAULT_BEDROCK_API_KEY_ENV
    elif "amazonaws.com" in base_low:
        provider_name = "bedrock"
        default_key_env = DEFAULT_BEDROCK_API_KEY_ENV
    elif "api.anthropic.com" in base_low:
        provider_name = "claude"
        default_key_env = DEFAULT_ANTHROPIC_API_KEY_ENV
    elif "api.openai.com" in base_low:
        provider_name = "openai"
        default_key_env = DEFAULT_OPENAI_API_KEY_ENV
    elif "generativelanguage.googleapis.com" in base_low:
        provider_name = "gemini"
        default_key_env = DEFAULT_GEMINI_API_KEY_ENV
    elif "inference.baseten.co" in base_low:
        provider_name = "baseten"
        default_key_env = DEFAULT_BASETEN_API_KEY_ENV
    elif "api.mistral.ai" in base_low:
        provider_name = "mistral"
        default_key_env = DEFAULT_MISTRAL_API_KEY_ENV
    elif "api.minimax.io" in base_low:
        provider_name = "minimax"
        default_key_env = DEFAULT_MINIMAX_API_KEY_ENV
    elif "huggingface.co" in base_low:
        provider_name = "huggingface"
        default_key_env = DEFAULT_HUGGINGFACE_API_KEY_ENV
    elif "qwencloudapi.com" in base_low or "dashscope" in base_low:
        provider_name = "qwencloud"
        default_key_env = DEFAULT_QWEN_API_KEY_ENV
    else:
        provider_name = "nebius"
        default_key_env = DEFAULT_API_KEY_ENV
    key_env = default_key_env if args.api_key_env == DEFAULT_API_KEY_ENV else args.api_key_env
    api_key = _read_api_key(key_env)
    if not api_key:
        raise RuntimeError(f"Set {key_env} in your environment or .env before calling {provider_name}.")

    client: (
        OpenAI
        | BedrockConverseClient
        | AnthropicMessagesClient
        | MistralChatClient
        | OpenAIResponsesClient
        | ClaudeMessagesClient
    )
    if provider_name in ("bedrock", "minimax", "mistral", "openai", *_CLAUDE_BACKENDS) and (
        args.list_models or (args.model == "auto" and not args.teacher_ensemble)
    ):
        ap.error(f"The {provider_name} route has no model listing; pass --model <modelId>.")
    if provider_name in _CLAUDE_BACKENDS:
        client = ClaudeMessagesClient(
            api_key=api_key,
            effort=args.claude_effort,
            fallback=not args.claude_no_fallback,
            **(
                {}
                if provider_name == "claude"
                else {"backend": _CLAUDE_BACKENDS[provider_name], "region": bedrock_region}
            ),
        )
    elif provider_name == "openai":
        client = OpenAIResponsesClient(
            base_url=args.base_url,
            api_key=api_key,
            timeout=args.openai_timeout,
            reasoning_effort=args.openai_reasoning_effort,
        )
    elif provider_name == "mistral":
        client = MistralChatClient(
            base_url=args.base_url,
            api_key=api_key,
            timeout=180.0,
            reasoning_effort=args.mistral_reasoning_effort,
            tool_choice=args.mistral_tool_choice,
        )
    elif provider_name == "minimax":
        client = AnthropicMessagesClient(base_url=args.base_url, api_key=api_key, timeout=180.0)
    elif provider_name == "bedrock":
        client = BedrockConverseClient(
            base_url=args.base_url,
            api_key=api_key,
            reasoning_effort=args.bedrock_reasoning_effort,
            reasoning_summary=args.bedrock_reasoning_summary,
            timeout=180.0,
        )
    else:
        client = OpenAI(base_url=args.base_url.rstrip("/"), api_key=api_key, timeout=180.0)
        route_body = _BASETEN_THINKING_BODY if provider_name == "baseten" and args.baseten_enable_thinking else {}
        if route_body or args.price_in_per_m or args.price_out_per_m or provider_name == "gemini":
            client = _RoutedClient(
                client,
                extra_body=route_body,
                price_in_per_m=args.price_in_per_m,
                price_out_per_m=args.price_out_per_m,
                drop_keys=("seed",) if provider_name == "gemini" else (),
            )
    if args.list_models:
        models = sorted(m.id for m in client.models.list().data)
        print(json.dumps({"base_url": args.base_url, "models": models}, indent=2))
        return

    teachers = resolve_teacher_models(
        client,
        args.model,
        args.teacher_ensemble,
        allow_unapproved=args.allow_unapproved_model,
        is_approved=(
            _ROUTE_APPROVED_MODELS[provider_name].__contains__
            if provider_name in _ROUTE_APPROVED_MODELS
            else is_approved_teacher_model
        ),
    )
    if provider_name == "baseten" and not args.baseten_enable_thinking:
        needs_flag = [m for m in teachers if m in _BASETEN_THINKING_REQUIRED]
        if needs_flag:
            raise RuntimeError(f"{needs_flag} returns no reasoning without --baseten-enable-thinking; pass that flag.")
    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    budget = BudgetTracker(
        max_api_calls=eff_max_calls,
        max_total_tokens=args.max_total_tokens,
        max_cost_usd=args.max_cost_usd,
        ledger_path=Path(args.budget_ledger_json or out_path.with_name(f"{out_path.stem}_budget.json")),
    )
    if args.resume:
        budget.restore_ledger()
    get_thread_env = _make_thread_env_getter(
        max_turns=args.max_turns,
        rg_repo_dir=args.rg_repo_dir,
        pipe_dir=args.pipe_dir,
        ut_data_dir=args.ut_data_dir,
    )

    if args.challenge_incumbents:
        explicit_env_set = {e.strip() for e in args.envs.split(",") if e.strip()} if args.envs else None
        try:
            run_challenger_tournament(
                client=client,
                base_url=args.base_url,
                provider_name=provider_name,
                challenger_model=teachers[0],
                out_path=out_path,
                challenger_cache_path=Path(args.challenger_cache_jsonl),
                tournament_report_path=Path(args.tournament_report_out),
                collection_report_path=Path(args.report_out),
                get_thread_env=get_thread_env,
                contaminated=contaminated,
                gates=gates,
                inkling_tokenizer=inkling_tok,
                budget=budget,
                workers=max(1, eff_workers),
                max_turns=args.max_turns,
                max_turn_tokens=args.max_turn_tokens,
                resume=args.resume,
                explicit_envs=explicit_env_set,
                cache_only=args.cache_only,
            )
        finally:
            budget.save_ledger()
        return

    existing_keys: set[tuple[str, int]] = set()
    existing_counts: Counter = Counter()
    solved_envs: set[str] = set()
    refused_per_env: Counter = Counter()
    solvecheck_path = out_path.with_name(f"{out_path.stem}_solvecheck.jsonl")
    if args.resume and out_path.is_file() and not args.solve_check:
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("env_name") and r.get("seed") is not None:
                key = (str(r["env_name"]), int(r["seed"]))
                if key not in existing_keys:
                    existing_keys.add(key)
                    existing_counts[str(r["env_name"])] += 1

    attempts_path = Path(args.attempts_jsonl or out_path.with_name(f"{out_path.stem}_attempts.jsonl"))
    if args.resume and not args.allow_variant_change:
        variants = {r.get("teacher_prompt_variant") for r in _read_journal_records(attempts_path)}
        wanted = sent_prompt.variant if sent_prompt else None
        if variants - {wanted}:
            raise RuntimeError(
                f"{attempts_path} holds prompt variants {sorted(map(str, variants))} but this run uses {wanted!r}; "
                "pass --allow-variant-change to mix them."
            )
    if args.solve_check:
        if args.resume:
            existing_keys = load_finished_attempt_keys(attempts_path, teachers, solve_check=True)
            existing_counts.update(env for env, _ in existing_keys)
            solved_envs = {
                str(r["env_name"])
                for r in _read_journal_records(attempts_path)
                if r.get("solve_check") and r.get("solved")
            }
            refused_per_env.update(refused_seed_counts(attempts_path))
    elif args.resume and not args.retry_rejected:
        existing_keys |= load_finished_attempt_keys(attempts_path, teachers)

    tasks = build_interleaved_seed_tasks(
        plan,
        existing_keys=existing_keys,
        existing_counts=existing_counts,
        seed_offset=args.seed_offset,
        pilot=args.pilot,
        max_attempts_per_seed=args.max_attempts_per_seed,
        forbidden_pairs=load_existing_pairs(tuple(holdout_paths)),
        seed_queue_factor=args.seed_queue_factor,
        directory=directory,
        solve_check=args.solve_check,
    )
    hints = read_hints(Path(args.hints_jsonl)) if args.hints_jsonl else {}
    unhinted = sum(1 for env_name, _, seed, _ in tasks if (env_name, seed) not in hints)
    if args.hints_jsonl and unhinted and not args.allow_unhinted:
        raise RuntimeError(
            f"{unhinted} of {len(tasks)} scheduled seed tasks have no row in {args.hints_jsonl}; "
            "add them or pass --allow-unhinted."
        )

    write_lock = threading.Lock()
    stop_event = threading.Event()
    accepted_per_env: Counter = Counter() if args.solve_check else Counter(existing_counts)
    failed_seeds_per_env: Counter = Counter()
    tripped_envs: set[str] = set()
    target_by_env = {e: n for e, _, n, _, _ in plan}
    agg_stats: Counter = Counter()
    stats_by_env: dict[str, Counter] = {e: Counter() for e in target_by_env}
    quarantined_path = out_path.with_name(f"{out_path.stem}_quarantined.jsonl")
    quarantined_count = 0
    finished_tasks = 0
    cancelled_tasks = 0
    task_errors: Counter = Counter()
    consecutive_task_errors = 0
    stop_reason: str | None = None

    def _worker(task: tuple[str, str, int, tuple[float, ...]]) -> SeedResult:
        nonlocal consecutive_task_errors, stop_reason
        env_name, domain, seed, temps = task
        with write_lock:
            skip = None
            if stop_event.is_set():
                skip = "skipped_stopped"
            elif accepted_per_env[env_name] >= target_by_env[env_name] or env_name in solved_envs:
                skip = "skipped_target_met"
            elif env_name in tripped_envs:
                skip = "skipped_circuit_breaker"
            elif 0 < args.solve_check_max_refused_seeds <= refused_per_env[env_name]:
                skip = "skipped_refusal_blocked"
        if skip is not None:
            return SeedResult(env_name, seed, None, Counter({skip: 1}), [], 0.0)
        q_rows: list[dict[str, Any]] = []
        started = time.monotonic()
        try:
            row, stats = _collect_seed(
                env_factory=lambda: get_thread_env(env_name),
                client=client,
                teachers=teachers,
                env_name=env_name,
                domain=domain,
                seed=seed,
                temps=temps,
                max_turns=args.max_turns,
                max_turn_tokens=args.max_turn_tokens,
                contaminated_13grams=contaminated,
                gates=gates,
                inkling_tokenizer=inkling_tok,
                budget=budget,
                quarantine_rows=q_rows,
                provider_name=provider_name,
                row_reasoning_effort=args.row_reasoning_effort,
                solve_check=args.solve_check,
                hint_row=hints.get((env_name, seed)),
                sent_prompt=sent_prompt,
            )
        except Exception as exc:
            logger.exception("Seed task failed: env=%s seed=%d", env_name, seed)
            row, stats = None, Counter({f"reason:task_error:{type(exc).__name__}": 1})
        result = SeedResult(env_name, seed, row, stats, q_rows, time.monotonic() - started)
        with write_lock:
            if args.solve_check and row is not None:
                solved_envs.add(env_name)
            if args.solve_check and result.task_error is None:
                refused_per_env[env_name] += int(any(r.startswith("refusal:") for r in result.reasons))
            if result.task_error is None:
                consecutive_task_errors = 0
            else:
                task_errors[result.task_error] += 1
                consecutive_task_errors += 1
                if 0 < args.max_consecutive_task_errors <= consecutive_task_errors:
                    stop_reason = "consecutive_task_errors"
                    stop_event.set()
        return result

    def _write_report() -> dict[str, Any]:
        with write_lock:
            all_env_keys = list(dict.fromkeys([*existing_counts.keys(), *target_by_env.keys()]))
            report = {
                "base_url": args.base_url,
                "pilot": args.pilot,
                "teachers": teachers,
                "generated_with": [f"nebius: {t}" for t in teachers],
                "out_jsonl": str(out_path),
                **({"teacher_prompt_variant": sent_prompt.variant} if sent_prompt else {}),
                "quarantined_jsonl": str(quarantined_path),
                "quarantined_count": quarantined_count,
                "attempts_jsonl": str(attempts_path),
                "budget_ledger_json": str(budget.ledger_path),
                "accepted_by_env": {e: int(accepted_per_env[e]) for e in all_env_keys},
                "target_by_env": target_by_env,
                "total_accepted": sum(accepted_per_env.values()),
                "circuit_breaker_tripped_envs": sorted(tripped_envs),
                "dropped_envs": dropped_envs,
                **({"env_directory": directory.summary()} if directory is not None else {}),
                **(
                    {
                        "solve_check": {
                            "solvecheck_jsonl": str(solvecheck_path),
                            **solve_check_report(
                                attempts_path,
                                list(target_by_env),
                                args.solve_check_max_refused_seeds,
                                with_hints=bool(args.hints_jsonl),
                            ),
                            **({"cost_is_estimate": True} if provider_name in _CLAUDE_BACKENDS else {}),
                        }
                    }
                    if args.solve_check
                    else {}
                ),
                "stop_reason": stop_reason,
                "tasks_scheduled": len(tasks),
                "tasks_finished": finished_tasks,
                "tasks_cancelled": cancelled_tasks,
                "task_errors": dict(task_errors),
                "token_usage": budget.usage(),
                "token_usage_prior": budget.prior_usage,
                "token_usage_session": budget.session_usage(),
                "stats": dict(agg_stats),
                "stats_by_env": {e: dict(c) for e, c in stats_by_env.items()},
            }
        save_text_atomic(Path(args.report_out), json.dumps(report, indent=2) + "\n")
        return report

    try:
        with (
            _stop_on_signals(stop_event),
            ThreadPoolExecutor(max_workers=max(1, eff_workers)) as pool,
            (solvecheck_path if args.solve_check else out_path).open("a", encoding="utf-8") as fh,
            nullcontext() if args.solve_check else quarantined_path.open("a", encoding="utf-8") as qfh,
            AttemptsJournal(attempts_path) as journal,
        ):
            futures = [pool.submit(_worker, t) for t in tasks]
            try:
                for fut in as_completed(futures):
                    if fut.cancelled():
                        cancelled_tasks += 1
                        continue
                    result = fut.result()
                    env_name = result.env_name
                    with write_lock:
                        agg_stats.update(result.stats)
                        stats_by_env[env_name].update(result.stats)
                        for qr in result.quarantine_rows:
                            qfh.write(json.dumps(qr) + "\n")
                            quarantined_count += 1
                        if result.quarantine_rows:
                            qfh.flush()
                        reasons = result.reasons
                        accepted = False
                        if args.solve_check and result.row is not None:
                            fh.write(json.dumps(result.row) + "\n")
                            fh.flush()
                        elif result.row is not None:
                            if accepted_per_env[env_name] < target_by_env[env_name]:
                                fh.write(json.dumps(result.row) + "\n")
                                fh.flush()
                                accepted_per_env[env_name] += 1
                                accepted = True
                            else:
                                reasons = [*reasons, "discarded_target_met"]
                        elif not result.is_skipped and result.task_error is None:
                            failed_seeds_per_env[env_name] += 1
                            if (
                                args.circuit_breaker_zero_seeds > 0
                                and not args.solve_check
                                and accepted_per_env[env_name] == 0
                                and failed_seeds_per_env[env_name] >= args.circuit_breaker_zero_seeds
                            ):
                                tripped_envs.add(env_name)
                        if not result.is_skipped:
                            finished_tasks += 1
                    if not result.is_skipped and "budget_exhausted" not in reasons:
                        journal.append(
                            {
                                "env_name": env_name,
                                "seed": result.seed,
                                "teachers": list(
                                    dict.fromkeys(teachers[i % len(teachers)] for i in range(result.stats["attempts"]))
                                ),
                                "accepted": accepted,
                                **({"teacher_prompt_variant": sent_prompt.variant} if sent_prompt else {}),
                                **(
                                    {
                                        "solve_check": True,
                                        "solved": result.row is not None,
                                        "attempts": result.stats["attempts"],
                                        "served_by_model": next(
                                            (
                                                k.removeprefix("served_by:")
                                                for k in result.stats
                                                if k.startswith("served_by:")
                                            ),
                                            None,
                                        ),
                                        "fallback_used": result.stats["fallback_used"] > 0,
                                        **(
                                            {
                                                "hinted": True,
                                                "reference_task_id": hints[(env_name, result.seed)].get(
                                                    "reference_task_id"
                                                ),
                                            }
                                            if (env_name, result.seed) in hints
                                            else {}
                                        ),
                                    }
                                    if args.solve_check
                                    else {}
                                ),
                                "reasons": reasons,
                                "turns": (
                                    None
                                    if result.row is None
                                    else result.row["assistant_turns"]
                                    if args.solve_check
                                    else sum(1 for m in result.row["messages"] if m.get("role") == "assistant")
                                ),
                                "wall_seconds": round(result.wall_seconds, 2),
                                "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
                            }
                        )
                    if stop_event.is_set():
                        for pending in futures:
                            pending.cancel()
                    if args.report_every > 0 and finished_tasks % args.report_every == 0 and not result.is_skipped:
                        _write_report()
            except BaseException:
                stop_event.set()
                for pending in futures:
                    pending.cancel()
                raise
    finally:
        budget.save_ledger()
        if stop_event.is_set() and stop_reason is None:
            stop_reason = "signal"
        report = _write_report()

    print(json.dumps(report, indent=2))
    if stop_reason is not None:
        not_run = cancelled_tasks + agg_stats["skipped_stopped"]
        raise SystemExit(
            f"Stopped early ({stop_reason}): {not_run} of {len(tasks)} seed tasks were not run. "
            f"Outputs and {args.report_out} were written; rerun with --resume to continue."
        )


if __name__ == "__main__":
    main()
