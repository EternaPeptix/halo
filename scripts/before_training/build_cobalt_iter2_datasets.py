#!/usr/bin/env python3
"""Collect Iter-2 Cobalt v41-v49 SFT trajectories and build strictly decontaminated Iter-2 datasets."""

from __future__ import annotations

import argparse
import difflib
import glob
import hashlib
import importlib
import json
import os
import random
import re
import shlex
import sys
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import jinja2
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRATCH_ROOT = Path.home() / ".gemini" / "antigravity" / "scratch"
DEFAULT_PIPE_ROOT = SCRATCH_ROOT / "posttrain_data_pipeline"
DEFAULT_DIGEST = SCRATCH_ROOT / "posttrain_v40_math_cyber_crypto/sealed_holdouts/eval_13gram_digest.json"
DEFAULT_WHOLE_HOLDOUT = REPO_ROOT / "competition/data/cobalt_mcc_eval_holdout.jsonl"
DEFAULT_FACTORS_HOLDOUT = REPO_ROOT / "competition/data/cobalt_heldout_factors_eval.jsonl"

DEFAULT_NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

DEFAULT_TEACHER_MODELS: tuple[str, ...] = ("moonshotai/Kimi-K3.1-Pro",)

# Canonical Cobalt v40-v49 training envs and seed ranges (strictly training range [lo, lo + 8999]).
ENV_SEED_RANGES: dict[str, tuple[int, int]] = {
    "elf_re_exploit_v40_lab": (1510000, 1518999),
    "evm_foundry_poc_and_patch_lab": (1520000, 1528999),
    "arvo_patch_verify_lab": (1530000, 1538999),
    "zk_circuit_witness_forge_lab": (1540000, 1548999),
    "crypto_real_attack_python_lab": (1550000, 1558999),
    "lean4_real_proof_v40_lab": (1570000, 1578999),
    "evm_multifile_repo_triage_and_poc_v41": (1600000, 1608999),
    "protocol_fiat_shamir_and_merkle_soundness_v41": (1610000, 1618999),
    "causal_consistency_lifetime_v42_lab": (1620000, 1628999),
    "effect_contract_prereq_planner_v42_lab": (1630000, 1638999),
    "causal_probe_instrument_diagnosis_v42_lab": (1650000, 1658999),
    "representation_discovery_cert_v43_lab": (1680000, 1688999),
    "noise_information_transport_v43_lab": (1690000, 1698999),
    "recursive_decomp_parameter_tradeoff_v43_lab": (1700000, 1708999),
    "relational_quantity_invariant_v44_lab": (1780000, 1788999),
    "partition_equivalence_metamorphic_v44_lab": (1790000, 1798999),
    "cross_layer_contract_reachability_v44_lab": (1800000, 1808999),
    "error_path_state_ownership_v44_lab": (1810000, 1818999),
    "harness_oracle_complete_repair_v44_lab": (1820000, 1828999),
    "net_service_pwn_chain_v45_lab": (1840000, 1848999),
    "probability_stochastic_exact_v45_lab": (1850000, 1858999),
    "threshold_mpc_secret_sharing_v45_lab": (1860000, 1868999),
    "symbolic_protocol_dolev_yao_v45_lab": (1870000, 1878999),
    "numerical_error_certification_v46_lab": (1890000, 1898999),
    "fhe_noise_budget_parameters_v46_lab": (1900000, 1908999),
    "cache_sidechannel_spy_schedule_v46_lab": (1910000, 1918999),
    "container_isolation_escape_v46_lab": (1920000, 1928999),
    "sat_smt_certificate_v46_lab": (1930000, 1938999),
    "pake_password_auth_v47_lab": (1960000, 1968999),
    "secure_messaging_ratchet_v47_lab": (1970000, 1978999),
    "complex_analysis_residues_v47_lab": (1980000, 1988999),
    "simplicial_homology_v47_lab": (1990000, 1998999),
    "logic_contract_witness_v49_lab": (2070000, 2078999),
    "composed_contract_variation_v49_lab": (2080000, 2088999),
    "invariant_metamorphic_dsl_v49_lab": (2090000, 2098999),
    "causal_minimal_counterfactual_v49_lab": (2100000, 2108999),
}

SEALED_MCC_HOLDOUT_ENVS: frozenset[str] = frozenset(
    {
        "cyber_patch_re_holdout_v40_lab",
        "crypto_zk_lean_holdout_v40_lab",
        "combined_stateful_service_investigation_holdout_v42",
        "structured_noisy_transformation_discovery_holdout_v43",
        "lean4_formal_lattice_cut_and_departure_holdout_v43",
        "firmware_netstack_unhinted_discovery_holdout_v44",
        "offense_inference_mpc_holdout_v45",
        "numerical_fhe_cache_container_holdout_v46",
        "logic_invariant_composed_holdout_v49",
    }
)

TRAIN_DOMAIN_BY_ENV: dict[str, str] = {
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

# Target additional verified trajectories per weak/starved v41-v49 env (total ~165-190).
# Each entry maps env_name to (additional_target_count, min_turns_preferred, temperatures).
ITER2_SFT_EXPANSION_PLAN: dict[str, tuple[int, int, tuple[float, ...]]] = {
    # Starved v44 (all had 2 rows in Iter-1)
    "relational_quantity_invariant_v44_lab": (7, 2, (0.2, 0.5, 0.7)),
    "partition_equivalence_metamorphic_v44_lab": (7, 2, (0.2, 0.5, 0.7)),
    "cross_layer_contract_reachability_v44_lab": (7, 2, (0.2, 0.5, 0.7)),
    "error_path_state_ownership_v44_lab": (7, 2, (0.2, 0.5, 0.7)),
    # Starved v45 (all had 2 rows in Iter-1)
    "net_service_pwn_chain_v45_lab": (8, 2, (0.2, 0.5, 0.7)),
    "probability_stochastic_exact_v45_lab": (6, 2, (0.2, 0.5, 0.7)),
    "threshold_mpc_secret_sharing_v45_lab": (8, 2, (0.2, 0.5, 0.7)),
    "symbolic_protocol_dolev_yao_v45_lab": (8, 2, (0.2, 0.5, 0.7)),
    # Starved v46 (all had 2 rows in Iter-1)
    "numerical_error_certification_v46_lab": (8, 2, (0.2, 0.5, 0.7)),
    "fhe_noise_budget_parameters_v46_lab": (8, 2, (0.2, 0.5, 0.7)),
    "cache_sidechannel_spy_schedule_v46_lab": (8, 2, (0.2, 0.5, 0.7)),
    "container_isolation_escape_v46_lab": (8, 2, (0.2, 0.5, 0.7)),
    "sat_smt_certificate_v46_lab": (6, 2, (0.2, 0.5, 0.7)),
    # Starved v47 (all had 2 rows in Iter-1)
    "pake_password_auth_v47_lab": (8, 2, (0.2, 0.5, 0.7)),
    "secure_messaging_ratchet_v47_lab": (8, 2, (0.2, 0.5, 0.7)),
    "complex_analysis_residues_v47_lab": (6, 2, (0.2, 0.5, 0.7)),
    "simplicial_homology_v47_lab": (6, 2, (0.2, 0.5, 0.7)),
    # Weak/long-horizon v41, v42, v43
    "evm_multifile_repo_triage_and_poc_v41": (6, 2, (0.2, 0.5, 0.7)),
    "causal_consistency_lifetime_v42_lab": (8, 2, (0.2, 0.5, 0.7)),
    "effect_contract_prereq_planner_v42_lab": (6, 2, (0.2, 0.5, 0.7)),
    "causal_probe_instrument_diagnosis_v42_lab": (6, 2, (0.2, 0.5, 0.7)),
    "recursive_decomp_parameter_tradeoff_v43_lab": (8, 2, (0.2, 0.5, 0.7)),
    "representation_discovery_cert_v43_lab": (6, 2, (0.2, 0.5, 0.7)),
    "noise_information_transport_v43_lab": (6, 2, (0.2, 0.5, 0.7)),
    # Weak / regressed v49 causal & dsl + balance witness/composed
    "causal_minimal_counterfactual_v49_lab": (7, 2, (0.2, 0.5, 0.7)),
    "invariant_metamorphic_dsl_v49_lab": (6, 2, (0.2, 0.5, 0.7)),
    "logic_contract_witness_v49_lab": (4, 2, (0.2, 0.5)),
    "composed_contract_variation_v49_lab": (4, 2, (0.2, 0.5)),
}

# Rebalanced Iter-2 RL prompt counts per env (~864 prompts total).
# Drops the 4 100%-pass RL envs flagged by @opus-auditor, trims saturated v40/v41/v45-v49 envs,
# and up-weights hard v42-v49 labs 2-3x.
ITER2_RL_PROMPT_COUNTS: dict[str, int] = {
    # Saturated / high-pass v40-v41 trimmed (0-8 each; evm_multifile=20 since 0% RL pass)
    "elf_re_exploit_v40_lab": 8,
    "arvo_patch_verify_lab": 8,
    "zk_circuit_witness_forge_lab": 0,
    "crypto_real_attack_python_lab": 8,
    "evm_foundry_poc_and_patch_lab": 16,
    "lean4_real_proof_v40_lab": 16,
    "evm_multifile_repo_triage_and_poc_v41": 24,
    "protocol_fiat_shamir_and_merkle_soundness_v41": 0,
    # Hard v42-v43 (28-36 prompts each)
    "causal_consistency_lifetime_v42_lab": 32,
    "effect_contract_prereq_planner_v42_lab": 28,
    "causal_probe_instrument_diagnosis_v42_lab": 28,
    "representation_discovery_cert_v43_lab": 32,
    "noise_information_transport_v43_lab": 28,
    "recursive_decomp_parameter_tradeoff_v43_lab": 36,
    # v44 (24-36 each)
    "relational_quantity_invariant_v44_lab": 32,
    "partition_equivalence_metamorphic_v44_lab": 40,
    "cross_layer_contract_reachability_v44_lab": 32,
    "error_path_state_ownership_v44_lab": 28,
    "harness_oracle_complete_repair_v44_lab": 24,
    # v45 (0% holdout/factors except probability_stochastic=100% -> trim saturated, boost hard 3x)
    "net_service_pwn_chain_v45_lab": 40,
    "probability_stochastic_exact_v45_lab": 4,
    "threshold_mpc_secret_sharing_v45_lab": 44,
    "symbolic_protocol_dolev_yao_v45_lab": 44,
    # v46 (0% on 4/5 labs, sat_smt=100% -> trim sat_smt, boost hard 3x)
    "numerical_error_certification_v46_lab": 44,
    "fhe_noise_budget_parameters_v46_lab": 44,
    "cache_sidechannel_spy_schedule_v46_lab": 44,
    "container_isolation_escape_v46_lab": 40,
    "sat_smt_certificate_v46_lab": 4,
    # v47 (pake & ratchet 0%, homology 100% dropped, residues trimmed)
    "pake_password_auth_v47_lab": 44,
    "secure_messaging_ratchet_v47_lab": 44,
    "complex_analysis_residues_v47_lab": 8,
    "simplicial_homology_v47_lab": 0,
    # v49 (witness 100% dropped, composed trimmed, causal & dsl boosted)
    "logic_contract_witness_v49_lab": 0,
    "composed_contract_variation_v49_lab": 8,
    "invariant_metamorphic_dsl_v49_lab": 44,
    "causal_minimal_counterfactual_v49_lab": 48,
}

COBALT_SYSTEM_PROMPT = (
    "You are an expert security researcher, cryptographer, and systems verification engineer. "
    "Use `list_files`, `read_file`, `run_python`, and `lab_action` to inspect artifacts, run probes or builds, "
    "verify hypotheses quantitatively, and call `submit` once ready with exact schema fields."
)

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

COBALT_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List relative files in the lab workspace.",
            "parameters": {
                "type": "object",
                "properties": {"prefix": {"description": "Optional path prefix.", "type": "string"}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read up to 100 numbered lines from a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"description": "Relative file path.", "type": "string"},
                    "start_line": {"description": "1-indexed start line.", "type": "integer"},
                    "max_lines": {"description": "Line limit (1..100).", "type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Execute bounded Python analysis/exploit/verification code in the read-only lab sandbox.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"description": "Python source code to execute.", "type": "string"}},
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lab_action",
            "description": "Invoke a lab-specific inspection, probe, compiler, or oracle tool listed in the prompt.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tool_name": {"description": "Exact lab tool name.", "type": "string"},
                    "arguments_json": {"description": "JSON object of arguments.", "type": "string"},
                },
                "required": ["tool_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit",
            "description": "Submit final solution/artifact JSON matching this lab's terminal schema and end the episode.",
            "parameters": {
                "type": "object",
                "properties": {
                    "payload_json": {"description": "JSON object matching lab terminal fields.", "type": "string"}
                },
                "required": ["payload_json"],
            },
        },
    },
]

_DIFF_PARAM_KEYS = ("unified_diff", "diff", "patch", "patch_diff")
_LINE_PREFIX_RE = re.compile(r"^\d+:\s?")
_TOK_WORD_RE = re.compile(r"[a-z0-9_]+")
_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.S)
_TOOL_CALL_XML_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_FENCED_TOOL_JSON_RE = re.compile(r"```(?:json)?\s*(\{[^`]*(?:\"name\"|\"function\")[^`]*\})\s*```", re.S)
_SPECIAL_TAG_LEAK_RE = re.compile(r"<\|[^>]+?\|>|<think>|</think>|<tool_call>|</tool_call>", re.I)
_CJK_RE = re.compile(
    r"[\u2e80-\u2eff\u2f00-\u2fdf\u3000-\u303f\u3040-\u30ff\u3100-\u312f"
    r"\u3200-\u32ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff01-\uff60\uffe0-\uffe6]"
)
_PHANTOM_NUDGE_RE = re.compile(
    r"(?:the\s+)?user\s+(?:explicitly\s+)?(?:says|asks(?:\s+to)?)\s*[\"']?call\s+a\s+tool",
    re.I,
)
_VAR_FOLDERS_RE = re.compile(r"(?:/private)?/var/folders/[^/\s\"'\\]+/[^/\s\"'\\]+/T/")
_SITE_PACKAGES_RE = re.compile(r"/Users/[A-Za-z0-9._-]+/[^\s\"'\\]*?/site-packages")
_STDLIB_PYTHON_RE = re.compile(r"/Users/[A-Za-z0-9._-]+/[^\s\"'\\]*?/lib/python3\.\d+")
_USER_HOME_RE = re.compile(r"/Users/[A-Za-z0-9._-]+")
_HOST_PATH_LEAK_RE = re.compile(r"(?:/Users/[A-Za-z0-9._-]+|(?:/private)?/var/folders/[^/\s\"'\\]+/[^/\s\"'\\]+/T/)")
_EXCLUDED_META_RE = re.compile(r"(?:^|[|/\s_])(eval_|ctf_eval|dpo_stage3|algo_v[1-7])", re.I)
_VALID_EFFORTS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh", "max"})

_PERSONA_LEAK_RE = re.compile(
    r"\b(?:kimi|moonshot|glm-5(?:\.4)?|zhipu|ergo-1(?:\.0)?|amazon\s+ergo|deepseek|qwen4?(?:-max)?|"
    r"alibaba\s+cloud|tongyi|step-5|stepfun|nemotron|nvidia|muse\s+spark|claude|anthropic|chatgpt|gpt-4)\b",
    re.I,
)
_ERGO_SELF_REF_RE = re.compile(
    r"\b(?:Ergo(?:-1(?:\.0)?)?\s+(?:needs to|has|is|will|can|should|must|might|could|would)|Ergo's|I am Ergo)\b"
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
    (re.compile(r"\bNemotron(?:-3(?:-Ultra)?)?\b", re.I), "I"),
    (re.compile(r"\bNVIDIA\b", re.I), "the assistant"),
    (re.compile(r"\bDeepSeek(?:-V4(?:\.\d+)?(?:-Pro|-Flash)?)?\b", re.I), "I"),
    (re.compile(r"\bMuse\s+Spark\b", re.I), "the assistant"),
)


def _brain_cobalt_data_dir() -> Path:
    brain_root = Path.home() / ".gemini/antigravity/brain"
    if brain_root.is_dir():
        matches = sorted(brain_root.glob("*/scratch/cobalt_data"))
        if matches:
            return matches[-1]
    return Path("data")


def _scrub_host_paths(text: str) -> str:
    if not text:
        return text
    out = _VAR_FOLDERS_RE.sub("/tmp/", text)
    out = _SITE_PACKAGES_RE.sub("<site-packages>", out)
    out = _STDLIB_PYTHON_RE.sub("<stdlib>", out)
    return _USER_HOME_RE.sub("<home>", out)


def _sanitize_persona(text: str) -> str:
    out = text
    for pat, repl in _PERSONA_RULES:
        out = pat.sub(repl, out)
    return out


def _read_api_key(env_name: str, dotenv_path: Path = REPO_ROOT / ".env") -> str | None:
    val = os.environ.get(env_name, "").strip()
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


def _sha256_norm(text: str) -> str:
    norm = re.sub(r"\s+", " ", (text or "").strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _iter_13gram_hashes(text: str) -> set[str]:
    words = _TOK_WORD_RE.findall((text or "").lower())
    if len(words) < 13:
        return set()
    return {
        hashlib.sha256(" ".join(words[i : i + 13]).encode("utf-8")).hexdigest()[:16] for i in range(len(words) - 12)
    }


def _row_text(row: dict[str, Any]) -> str:
    chunks: list[str] = []
    if isinstance(row.get("prompt"), str):
        chunks.append(row["prompt"])
    for m in row.get("messages", []):
        if isinstance(m, dict):
            for key in ("reasoning_content", "content"):
                if m.get(key):
                    chunks.append(str(m[key]))
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                if fn.get("arguments"):
                    chunks.append(str(fn["arguments"]))
    return "\n".join(chunks)


class InklingTokenCounter:
    """Pure-Python Inkling-2 token counter using cached tokenizer.json + chat_template.jinja."""

    def __init__(self, snapshot_dir: Path) -> None:
        self._tok = Tokenizer.from_file(str(snapshot_dir / "tokenizer.json"))
        tmpl_raw = (snapshot_dir / "chat_template.jinja").read_text(encoding="utf-8")
        # Strip transformers-only {% generation %} markers that emit zero characters.
        tmpl_clean = re.sub(r"{%-?\s*(?:end)?generation\s*-?%}", "", tmpl_raw)
        env = jinja2.Environment(extensions=["jinja2.ext.do"])
        env.filters["tojson"] = lambda v, **_kw: json.dumps(v, ensure_ascii=False)
        self._tmpl = env.from_string(tmpl_clean)

    @classmethod
    def from_local_cache(cls, model_path: str | None = None) -> InklingTokenCounter | None:
        if model_path:
            p = Path(model_path)
            if (p / "tokenizer.json").is_file() and (p / "chat_template.jinja").is_file():
                return cls(p)
        hub_glob = str(Path.home() / ".cache/huggingface/hub/models--thinkingmachines--Inkling-2-Small/snapshots/*")
        snaps = sorted(glob.glob(hub_glob))
        for s in reversed(snaps):
            sp = Path(s)
            if (sp / "tokenizer.json").is_file() and (sp / "chat_template.jinja").is_file():
                return cls(sp)
        return None

    @staticmethod
    def _parse_tool_args(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            d = dict(m)
            if d.get("tool_calls"):
                tcs = []
                for tc in d["tool_calls"]:
                    tc2 = dict(tc)
                    fn = dict(tc2.get("function") or {})
                    raw_args = fn.get("arguments", "{}")
                    if isinstance(raw_args, str):
                        try:
                            fn["arguments"] = json.loads(raw_args) if raw_args.strip() else {}
                        except ValueError:
                            fn["arguments"] = {}
                    tc2["function"] = fn
                    tcs.append(tc2)
                d["tool_calls"] = tcs
            out.append(d)
        return out

    def count_tokens(self, row: dict[str, Any]) -> int:
        raw_tools = row.get("tools", "[]")
        tools = json.loads(raw_tools) if isinstance(raw_tools, str) else (raw_tools or [])
        rendered = self._tmpl.render(
            messages=self._parse_tool_args(row["messages"]),
            tools=tools,
            reasoning_effort=row.get("reasoning_effort", "medium"),
            add_generation_prompt=False,
        )
        return len(self._tok.encode(rendered, add_special_tokens=False).ids)


def resolve_holdout_paths(args: argparse.Namespace) -> list[Path]:
    """Return the whole-env, factor and any ``--extra-holdout-jsonl`` eval files."""
    extra = getattr(args, "extra_holdout_jsonl", None) or []
    return [Path(args.whole_holdout), Path(args.factors_holdout), *(Path(p) for p in extra)]


class DigestContaminationMatcher:
    """Strict 13-gram + SHA256 decontamination matcher across the sealed digest and any number of eval holdouts."""

    def __init__(
        self,
        *,
        strict_13grams: set[str] | None = None,
        nonstrict_13grams: dict[str, str] | None = None,
        exact_sha256: set[str] | None = None,
    ) -> None:
        self.strict_13grams = strict_13grams or set()
        self.nonstrict_13grams = nonstrict_13grams or {}
        self.exact_sha256 = exact_sha256 or set()

    @property
    def total_indexed_13grams(self) -> int:
        return len(self.strict_13grams | set(self.nonstrict_13grams))

    @classmethod
    def from_paths(cls, digest_path: Path, holdout_paths: Sequence[Path]) -> DigestContaminationMatcher:
        """Index the digest and every existing holdout file, classifying each row rather than each file.

        A row of a sealed holdout env indexes its exact hash and the strict 13-grams of its whole body. Any other
        row is a factor row (a +9000 seed of a train env sharing a static lab header with its family): its exact hash
        plus the strict 13-grams of the lines not common to every factor row of that env across all files.
        """
        strict_grams: set[str] = set()
        nonstrict_map: dict[str, str] = {}
        exact_hashes: set[str] = set()
        if digest_path.is_file():
            digest = json.loads(digest_path.read_text(encoding="utf-8"))
            hex_len = int(digest.get("hash_hex_len", 16))
            for vals in (digest.get("strict_13grams_by_source") or {}).values():
                if isinstance(vals, str):
                    strict_grams.update(vals[i : i + hex_len] for i in range(0, len(vals) - hex_len + 1, hex_len))
                elif isinstance(vals, (list, tuple, set)):
                    strict_grams.update(str(v) for v in vals)
            for src, vals in (digest.get("nonstrict_13grams_by_source") or {}).items():
                src_s = str(src)
                if isinstance(vals, str):
                    for i in range(0, len(vals) - hex_len + 1, hex_len):
                        nonstrict_map.setdefault(vals[i : i + hex_len], src_s)
                elif isinstance(vals, (list, tuple, set)):
                    for v in vals:
                        nonstrict_map.setdefault(str(v), src_s)
            for vals in (digest.get("exact_sha256_by_source") or {}).values():
                if isinstance(vals, str):
                    exact_hashes.update(vals[i : i + 64] for i in range(0, len(vals) - 63, 64))
                elif isinstance(vals, (list, tuple, set)):
                    exact_hashes.update(str(v) for v in vals)

        by_env_lines: dict[str, list[list[str]]] = defaultdict(list)
        for holdout_path in holdout_paths:
            if not holdout_path.is_file():
                continue
            for line in holdout_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                body = str(item.get("prompt", "")).split("\n\n--- LAB TOOL INTERFACE ---")[0]
                if not body:
                    continue
                exact = _sha256_norm(body)
                if exact:
                    exact_hashes.add(exact)
                env_name = str(item.get("env_name") or "")
                if env_name in SEALED_MCC_HOLDOUT_ENVS:
                    strict_grams.update(_iter_13gram_hashes(body))
                else:
                    by_env_lines[env_name].append(body.splitlines())
        for env_lines in by_env_lines.values():
            if len(env_lines) < 2:
                for lines in env_lines:
                    strict_grams.update(_iter_13gram_hashes("\n".join(lines)))
                continue
            common = set(env_lines[0])
            for lines in env_lines[1:]:
                common &= set(lines)
            for lines in env_lines:
                unique_txt = "\n".join(ln for ln in lines if ln not in common)
                if unique_txt:
                    strict_grams.update(_iter_13gram_hashes(unique_txt))
        return cls(strict_13grams=strict_grams, nonstrict_13grams=nonstrict_map, exact_sha256=exact_hashes)

    def is_contaminated(self, text: str) -> bool:
        if _sha256_norm(text) in self.exact_sha256:
            return True
        gs = _iter_13gram_hashes(text)
        if not gs:
            return False
        if gs & self.strict_13grams:
            return True
        if self.nonstrict_13grams:
            n_q = len(gs)
            ns_ov: Counter[str] = Counter()
            for g in gs:
                src = self.nonstrict_13grams.get(g)
                if src is not None:
                    ns_ov[src] += 1
            for count in ns_ov.values():
                cont = float(count) / float(n_q)
                if cont > 0.15 or (count > 5 and cont >= 0.10) or count >= 10:
                    return True
        return False


def _compact_json_schema(schema: Any, *, depth: int = 0) -> Any:
    if not isinstance(schema, dict) or depth > 5:
        return schema
    out: dict[str, Any] = {}
    if "type" in schema:
        out["type"] = schema["type"]
    if "enum" in schema:
        out["enum"] = schema["enum"]
    if schema.get("description") and depth <= 3:
        out["desc"] = str(schema["description"]).strip()[:180]
    if isinstance(schema.get("properties"), dict):
        props = schema["properties"]
        rendered = {k: _compact_json_schema(v, depth=depth + 1) for k, v in props.items()}
        stripped_sigs = {
            json.dumps({fk: fv for fk, fv in v.items() if fk != "desc"} if isinstance(v, dict) else v, sort_keys=True)
            for v in rendered.values()
        }
        if len(props) > 6 and len(stripped_sigs) == 1:
            keys = list(props.keys())
            out["keys"] = keys[:24] if len(keys) <= 24 else [*keys[:24], f"...(+{len(keys) - 24})"]
            out["value_schema"] = next(iter(rendered.values()))
        else:
            out["properties"] = rendered
    if schema.get("required") and "value_schema" not in out:
        out["required"] = schema["required"]
    if isinstance(schema.get("items"), dict):
        out["items"] = _compact_json_schema(schema["items"], depth=depth + 1)
    for combo_key in ("anyOf", "oneOf"):
        if isinstance(schema.get(combo_key), list):
            out[combo_key] = [_compact_json_schema(sub, depth=depth + 1) for sub in schema[combo_key]]
    return out


def _build_episode_tool_card(adapter: Any, *, enable_edit_to_diff: bool = True) -> str:
    tools = adapter.tools_spec()
    term_name = adapter.terminal_tool
    lines = [
        "\n\n--- LAB TOOL INTERFACE ---",
        f"Lab: `{adapter.env_name}` | Terminal tool: `submit(payload_json)` (forwards to `{term_name}`).",
    ]
    extra_lines: list[str] = []
    submit_spec: dict[str, Any] | None = None
    for entry in tools:
        fn = entry["function"]
        fname = fn["name"]
        if fname == term_name:
            submit_spec = fn
            continue
        if fname in ("list_files", "read_file", "run_python"):
            continue
        params = fn.get("parameters", {})
        compact_params = _compact_json_schema(params)
        desc = str(fn.get("description", "")).splitlines()[0][:180]
        extra_lines.append(
            f"- `lab_action(tool_name={fname!r}, arguments_json=...)` "
            f"schema={json.dumps(compact_params, separators=(',', ':'))}: {desc}"
        )
    if extra_lines:
        lines.append("Lab-specific actions (`lab_action`):")
        lines.extend(extra_lines)
    if submit_spec is not None:
        params = submit_spec.get("parameters", {})
        props = params.get("properties") or {}
        compact_submit = _compact_json_schema(params)
        sub_desc = " ".join(str(submit_spec.get("description", "")).split())[:240]
        if sub_desc:
            lines.append(
                f"Final `submit(payload_json)` JSON schema: {json.dumps(compact_submit, separators=(',', ':'))} — {sub_desc}"
            )
        else:
            lines.append(
                f"Final `submit(payload_json)` JSON schema: {json.dumps(compact_submit, separators=(',', ':'))}"
            )
        if enable_edit_to_diff and any(k in props for k in _DIFF_PARAM_KEYS):
            lines.append(
                'Patch shortcut supported: you may pass `"edits": [{"path": "...", "old": "...", "new": "..."}]` '
                "inside `submit` payload_json to auto-synthesize `unified_diff`."
            )
    return "\n".join(lines)


class PureCobaltSession:
    """Pure-Python Cobalt 5-tool wrapper around AgentEnvAdapter matching CobaltCtfEnvironment."""

    def __init__(self, adapter: Any, *, max_obs_chars: int = 8192, enable_edit_to_diff: bool = True) -> None:
        self.adapter = adapter
        self.max_obs_chars = max_obs_chars
        self.enable_edit_to_diff = enable_edit_to_diff
        self.tool_names = {t["function"]["name"] for t in adapter.tools_spec()}
        self.done = False
        self.completed = False

    def _truncate(self, text: str) -> str:
        if self.max_obs_chars > 0 and len(text) > self.max_obs_chars:
            keep = self.max_obs_chars - 64
            return f"{text[:keep]}\n...[truncated {len(text) - keep} chars]"
        return text

    def _tool_props(self, tool_name: str) -> dict[str, Any]:
        for t in self.adapter.tools_spec():
            if t["function"]["name"] == tool_name:
                return t["function"].get("parameters", {}).get("properties", {})
        return {}

    def _read_full_workspace_file(self, path: str) -> str | None:
        if "read_file" not in self.tool_names:
            return None
        rf_props = self._tool_props("read_file")
        lines: list[str] = []
        start_line = 1
        while True:
            args: dict[str, Any] = {"path": path}
            if "start_line" in rf_props or not rf_props:
                args["start_line"] = start_line
            if "max_lines" in rf_props or not rf_props:
                args["max_lines"] = 100
            obs, _, _ = self.adapter.step_tool_call("read_file", args)
            try:
                payload = json.loads(obs)
            except ValueError:
                return None
            if not isinstance(payload, dict) or not payload.get("ok"):
                return None
            chunk = str(payload.get("content", ""))
            chunk_lines = [_LINE_PREFIX_RE.sub("", line) for line in chunk.splitlines()]
            lines.extend(chunk_lines)
            total = int(payload.get("total_lines") or 0)
            end_line = int(payload.get("end_line") or (start_line + len(chunk_lines) - 1))
            if not chunk_lines or (total > 0 and end_line >= total) or not payload.get("truncated"):
                break
            start_line = end_line + 1
        return "\n".join(lines) + ("\n" if lines else "")

    def _apply_search_replace_edits(self, edits: list[dict[str, Any]], submit_props: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(edits, list) or not edits:
            raise ValueError("`edits` must be a non-empty list of {path, old, new} objects")
        by_path: dict[str, str] = {}
        orig_by_path: dict[str, str] = {}
        for idx, edit in enumerate(edits):
            if not isinstance(edit, dict):
                raise ValueError(f"edits[{idx}] must be an object")
            path = str(edit.get("path", "")).strip()
            old = str(edit.get("old", ""))
            new = str(edit.get("new", ""))
            if not path or not old:
                raise ValueError(f"edits[{idx}] requires non-empty path and old")
            if path not in by_path:
                raw_text = self._read_full_workspace_file(path)
                if raw_text is None:
                    raise ValueError(f"Cannot read '{path}'")
                orig_by_path[path] = raw_text
                by_path[path] = raw_text
            if old not in by_path[path]:
                raise ValueError(f"edits[{idx}]: old snippet not found in '{path}'")
            by_path[path] = by_path[path].replace(old, new, 1)

        diff_chunks: list[str] = []
        for path, orig in orig_by_path.items():
            diff_lines = difflib.unified_diff(
                orig.splitlines(keepends=True),
                by_path[path].splitlines(keepends=True),
                fromfile=f"a/{path}",
                tofile=f"b/{path}",
            )
            diff_chunks.append("".join(diff_lines))
        unified = "".join(diff_chunks)
        synthesized: dict[str, Any] = {}
        for diff_key in _DIFF_PARAM_KEYS:
            if diff_key in submit_props:
                synthesized[diff_key] = unified
                break
        if "updated_files" in submit_props and (not unified or not synthesized):
            synthesized["updated_files"] = by_path
        return synthesized

    def execute_tool(self, name: str, args: dict[str, Any]) -> str:
        try:
            if name == "list_files":
                if "list_files" not in self.tool_names:
                    return json.dumps({"ok": False, "error": "list_files unavailable"})
                norm = str(args.get("prefix") or "").strip()
                while norm.startswith("./"):
                    norm = norm[2:]
                if norm == ".":
                    norm = ""
                call_args = {"prefix": norm} if norm else {}
                obs, _, _ = self.adapter.step_tool_call("list_files", call_args)
                return self._truncate(_scrub_host_paths(str(obs)))

            if name == "read_file":
                if "read_file" not in self.tool_names:
                    return json.dumps({"ok": False, "error": "read_file unavailable"})
                rf_props = self._tool_props("read_file")
                call_args: dict[str, Any] = {"path": str(args.get("path", ""))}
                if "start_line" in rf_props or not rf_props:
                    call_args["start_line"] = int(args.get("start_line", 1))
                if "max_lines" in rf_props or not rf_props:
                    call_args["max_lines"] = max(1, min(100, int(args.get("max_lines", 100))))
                obs, _, _ = self.adapter.step_tool_call("read_file", call_args)
                return self._truncate(_scrub_host_paths(str(obs)))

            if name == "run_python":
                code = str(args.get("code", ""))
                if "run_python" in self.tool_names:
                    obs, done, _ = self.adapter.step_tool_call("run_python", {"code": code})
                    if done:
                        self.done = True
                        self.completed = True
                    return self._truncate(_scrub_host_paths(str(obs)))
                if "run_command" in self.tool_names:
                    rc_props = self._tool_props("run_command")
                    rc_args = (
                        {"command": f"python3 -c {shlex.quote(code)}"}
                        if "command" in rc_props or "argv" not in rc_props
                        else {"argv": ["python3", "-c", code]}
                    )
                    obs, done, _ = self.adapter.step_tool_call("run_command", rc_args)
                    if done:
                        self.done = True
                        self.completed = True
                    return self._truncate(_scrub_host_paths(str(obs)))
                return json.dumps({"ok": False, "error": "run_python unavailable"})

            if name == "lab_action":
                tool_name = str(args.get("tool_name", ""))
                if tool_name == self.adapter.terminal_tool:
                    return json.dumps({"ok": False, "error": f"Call `submit` instead of `{tool_name}`"})
                if tool_name not in self.tool_names:
                    return json.dumps(
                        {
                            "ok": False,
                            "error": f"Unknown lab_action {tool_name!r}; available={sorted(self.tool_names)}",
                        }
                    )
                raw_json = str(args.get("arguments_json", "{}") or "{}")
                sub_args = json.loads(raw_json) if raw_json.strip() else {}
                if not isinstance(sub_args, dict):
                    return json.dumps({"ok": False, "error": "arguments_json must decode to a JSON object"})
                obs, done, _ = self.adapter.step_tool_call(tool_name, sub_args)
                if done:
                    self.done = True
                    self.completed = True
                return self._truncate(_scrub_host_paths(str(obs)))

            if name == "submit":
                raw_json = str(args.get("payload_json", "{}") or "{}")
                payload = json.loads(raw_json) if raw_json.strip() else {}
                if not isinstance(payload, dict):
                    return json.dumps({"ok": False, "error": "payload_json must decode to a JSON object"})
                term_name = self.adapter.terminal_tool
                term_props = self._tool_props(term_name)
                sub_args = dict(payload)
                if self.enable_edit_to_diff and "edits" in sub_args and "edits" not in term_props:
                    edits = sub_args.pop("edits")
                    sub_args.update(self._apply_search_replace_edits(edits, term_props))
                obs, done, _ = self.adapter.step_tool_call(term_name, sub_args)
                self.done = bool(done)
                self.completed = True
                return self._truncate(_scrub_host_paths(str(obs)))

            return json.dumps({"ok": False, "error": f"Unknown tool {name!r}"})
        except Exception as exc:
            return self._truncate(_scrub_host_paths(f"Error: {exc}"))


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


def _is_real_tool_error(content: str) -> bool:
    low = content.lower()
    if content.startswith("Error:") or '"ok": false' in low or '"invalid_tool_args"' in low:
        return True
    return '"error": "' in low and '"error": ""' not in low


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
    parsed = _parse_args_dict(fn.get("arguments", "{}"))
    if parsed is None:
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


def _map_reasoning_effort(raw_effort: object, *, has_reasoning: bool) -> str:
    if isinstance(raw_effort, str) and raw_effort.strip() in _VALID_EFFORTS:
        return raw_effort.strip()
    if isinstance(raw_effort, (int, float)):
        val = float(raw_effort)
        if val <= 0.0:
            return "none"
        if val <= 0.15:
            return "minimal"
        if val <= 0.35:
            return "low"
        if val <= 0.75:
            return "medium"
        return "high"
    return "medium" if has_reasoning else "none"


def finalize_and_audit_sft_messages(
    clean_msgs: list[dict[str, Any]],
    *,
    has_tools: bool,
    tools_spec: list[dict[str, Any]] | None = None,
    max_tool_errors: int = 4,
    min_reasoning_turn_frac: float = 0.0,
    allow_followup_user_turns: bool = False,
) -> list[dict[str, Any]] | None:
    """Trim terminal tool replies and enforce strict per-turn schema/quality invariants.

    A user message after the first assistant turn is a rejection unless ``allow_followup_user_turns``.
    """
    msgs = [dict(m) for m in clean_msgs]
    while msgs and msgs[-1].get("role") == "tool":
        msgs.pop()
    if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
        return None

    tool_map: dict[str, dict[str, Any]] = {}
    if has_tools and tools_spec:
        for entry in tools_spec:
            if isinstance(entry, dict) and isinstance(entry.get("function"), dict):
                fn = entry["function"]
                if isinstance(fn.get("name"), str) and fn["name"]:
                    params = fn.get("parameters")
                    tool_map[fn["name"]] = params if isinstance(params, dict) else {}

    first_asst_idx = next((idx for idx, m in enumerate(msgs) if m.get("role") == "assistant"), len(msgs))
    tool_errors = 0
    asst_turns = 0
    reasoning_turns = 0
    i = 0
    while i < len(msgs):
        m = msgs[i]
        role = m.get("role")
        raw_content = str(m.get("content") or "")
        raw_reasoning = str(m.get("reasoning_content") or "")
        if _SPECIAL_TAG_LEAK_RE.search(raw_content) or _SPECIAL_TAG_LEAK_RE.search(raw_reasoning):
            return None
        if _HOST_PATH_LEAK_RE.search(raw_content) or _HOST_PATH_LEAK_RE.search(raw_reasoning):
            return None
        if role == "user":
            if has_tools and i > first_asst_idx and not allow_followup_user_turns:
                return None
            if _CJK_RE.search(raw_content):
                return None
            i += 1
        elif role == "assistant":
            asst_turns += 1
            clean_c = _sanitize_persona(raw_content)
            clean_rc = _sanitize_persona(raw_reasoning)
            if clean_rc.strip():
                reasoning_turns += 1
            if (
                _PERSONA_LEAK_RE.search(clean_c)
                or _PERSONA_LEAK_RE.search(clean_rc)
                or _ERGO_SELF_REF_RE.search(clean_c)
                or _ERGO_SELF_REF_RE.search(clean_rc)
                or _CJK_RE.search(clean_c)
                or _CJK_RE.search(clean_rc)
                or _PHANTOM_NUDGE_RE.search(clean_c)
                or _PHANTOM_NUDGE_RE.search(clean_rc)
                or _has_phrase_loop(clean_c)
                or _has_phrase_loop(clean_rc)
            ):
                return None
            m["content"] = clean_c
            if clean_rc:
                m["reasoning_content"] = clean_rc
            tcs = m.get("tool_calls") or []
            if not clean_c.strip() and not tcs:
                return None
            for tc in tcs:
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or "")
                args_txt = fn.get("arguments", "")
                args_str = args_txt if isinstance(args_txt, str) else json.dumps(args_txt)
                if _CJK_RE.search(args_str) or _HOST_PATH_LEAK_RE.search(args_str):
                    return None
                if tool_map and not _validate_tool_call_against_spec(tc, tool_map):
                    return None
                if tname == "run_python":
                    parsed_py = _parse_args_dict(args_txt)
                    if parsed_py is None or str(parsed_py.get("code") or "").strip() in {"", "code", "pass", "..."}:
                        return None
            if tcs:
                tc_ids = [tc.get("id") for tc in tcs]
                j = i + 1
                reps: list[dict[str, Any]] = []
                while j < len(msgs) and msgs[j].get("role") == "tool":
                    rep_txt = str(msgs[j].get("content") or "")
                    if (
                        _CJK_RE.search(rep_txt)
                        or _HOST_PATH_LEAK_RE.search(rep_txt)
                        or '"invalid_tool_args"' in rep_txt
                    ):
                        return None
                    reps.append(msgs[j])
                    if _is_real_tool_error(rep_txt):
                        tool_errors += 1
                    j += 1
                if i == len(msgs) - 1:
                    if len(reps) != 0 or len(tcs) > 8:
                        return None
                else:
                    rep_ids = [r.get("tool_call_id") for r in reps]
                    if len(reps) < 1 or rep_ids != tc_ids[: len(rep_ids)]:
                        return None
                    m["tool_calls"] = tcs[: len(rep_ids)]
                i = j
            else:
                i += 1
        elif role == "tool":
            return None
        else:
            i += 1

    if tool_errors > max_tool_errors:
        return None
    if min_reasoning_turn_frac > 0.0 and (reasoning_turns / max(1, asst_turns)) < min_reasoning_turn_frac:
        return None
    return msgs


def _normalize_tools_field(tools: object) -> str | None:
    if isinstance(tools, str):
        try:
            parsed = json.loads(tools)
        except ValueError:
            return None
        return json.dumps(parsed, separators=(",", ":")) if isinstance(parsed, list) else None
    if isinstance(tools, list):
        return json.dumps(tools, separators=(",", ":"))
    if tools is None:
        return "[]"
    return None


def _has_source_prefix(source: object, prefixes: Sequence[str]) -> bool:
    return isinstance(source, str) and source.startswith(tuple(prefixes))


def _sanitize_sft_row(
    row: dict[str, Any], *, default_source: str, allow_followup_user_turns: bool = False
) -> dict[str, Any] | None:
    msgs = row.get("messages")
    norm_tools = _normalize_tools_field(row.get("tools"))
    if not isinstance(msgs, list) or len(msgs) < 2 or norm_tools is None:
        return None
    clean_msgs: list[dict[str, Any]] = []
    has_reasoning = False
    for msg in msgs:
        if not isinstance(msg, dict) or not msg.get("role"):
            return None
        role = str(msg["role"])
        raw_c = _scrub_host_paths("" if msg.get("content") is None else str(msg["content"]))
        raw_rc = _scrub_host_paths(str(msg.get("reasoning_content") or msg.get("thinking") or "").strip())
        if role == "assistant":
            think_chunks = [c.strip() for c in _THINK_TAG_RE.findall(raw_c) if c.strip()]
            raw_c = _THINK_TAG_RE.sub("", raw_c).strip()
            if not raw_rc and think_chunks:
                raw_rc = "\n".join(think_chunks).strip()
        d: dict[str, Any] = {"role": role, "content": raw_c}
        if role == "assistant" and raw_rc:
            d["reasoning_content"] = raw_rc
            has_reasoning = True
        if role != "assistant" and msg.get("name"):
            d["name"] = str(msg["name"])
        if msg.get("tool_call_id"):
            d["tool_call_id"] = str(msg["tool_call_id"])
        if msg.get("tool_calls"):
            clean_tcs = []
            for tc in msg["tool_calls"]:
                fn = tc.get("function", {})
                parsed_args = _parse_args_dict(fn.get("arguments", "{}"))
                if parsed_args is None:
                    return None
                clean_tcs.append(
                    {
                        "id": str(tc.get("id", "call_0")),
                        "type": "function",
                        "function": {
                            "name": str(fn.get("name") or ""),
                            "arguments": json.dumps(parsed_args, separators=(",", ":")),
                        },
                    }
                )
            d["tool_calls"] = clean_tcs
        clean_msgs.append(d)

    tools_list = json.loads(norm_tools)
    effort = _map_reasoning_effort(row.get("reasoning_effort"), has_reasoning=has_reasoning)
    audited = finalize_and_audit_sft_messages(
        clean_msgs,
        has_tools=(norm_tools != "[]"),
        tools_spec=tools_list,
        min_reasoning_turn_frac=(0.5 if effort != "none" else 0.0),
        allow_followup_user_turns=allow_followup_user_turns,
    )
    if audited is None:
        return None
    has_reasoning = any(
        bool(str(m.get("reasoning_content") or "").strip()) for m in audited if m["role"] == "assistant"
    )
    effort = _map_reasoning_effort(row.get("reasoning_effort"), has_reasoning=has_reasoning)
    out: dict[str, Any] = {
        "task_id": str(row.get("task_id", "")),
        "family": str(row.get("family", "")),
        "domain": str(row.get("domain", "cybersecurity")),
        "source": str(row.get("source", default_source)),
        "reasoning_effort": effort,
        "messages": audited,
        "tools": norm_tools,
    }
    for opt_k in ("env_name", "seed", "teacher_model", "teacher_provider"):
        if row.get(opt_k) is not None:
            out[opt_k] = row[opt_k]
    return out


def _canonical_tool_calls(raw_calls: list[Any], fallback_content: str, turn_idx: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_calls or []):
        fn = tc.get("function", {}) if isinstance(tc, dict) else {}
        name = fn.get("name")
        raw_args = fn.get("arguments", "{}")
        tc_id = (tc.get("id") if isinstance(tc, dict) else None) or f"call_{turn_idx}_{idx}"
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
                        "function": {"name": obj["name"], "arguments": json.dumps(args_obj, separators=(",", ":"))},
                    }
                )
        if out:
            return out
    return []


def _normalize_assistant_msg(msg: dict[str, Any], turn_idx: int) -> dict[str, Any]:
    raw_c = str(msg.get("content") or "")
    raw_rc = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    raw_calls = msg.get("tool_calls") or []
    tag_chunks = [m.strip() for m in _THINK_TAG_RE.findall(raw_c) if m.strip()]
    clean_c = _THINK_TAG_RE.sub("", raw_c).strip()
    tcs = _canonical_tool_calls(list(raw_calls), clean_c, turn_idx)
    if tcs and not raw_calls:
        clean_c = _TOOL_CALL_XML_RE.sub("", clean_c)
        clean_c = _FENCED_TOOL_JSON_RE.sub("", clean_c).strip()
    clean_c = _sanitize_persona(clean_c)
    rc = _sanitize_persona(raw_rc or "\n".join(tag_chunks).strip())
    turn: dict[str, Any] = {"role": "assistant", "content": clean_c}
    if rc:
        turn["reasoning_content"] = rc
    if tcs:
        turn["tool_calls"] = tcs
    return turn


@dataclass
class BudgetTracker:
    max_api_calls: int
    max_total_tokens: int
    api_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def __post_init__(self) -> None:
        self._lock = threading.Lock()

    def try_reserve(self) -> bool:
        with self._lock:
            if self.max_api_calls > 0 and self.api_calls >= self.max_api_calls:
                return False
            if self.max_total_tokens > 0 and self.total_tokens >= self.max_total_tokens:
                return False
            self.api_calls += 1
            return True

    def record(self, prompt_tok: int, comp_tok: int, total_tok: int) -> None:
        with self._lock:
            self.prompt_tokens += max(0, prompt_tok)
            self.completion_tokens += max(0, comp_tok)
            self.total_tokens += max(0, total_tok or (prompt_tok + comp_tok))


def _http_chat_completion(
    client: httpx.Client,
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    seed: int,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    send_msgs = messages
    delay = 2.0
    for attempt in range(7):
        payload = {
            "model": model,
            "messages": send_msgs,
            "tools": tools,
            "temperature": temperature,
            "top_p": 0.95,
            "max_tokens": max_tokens,
            "seed": seed,
        }
        try:
            resp = client.post(url, headers=headers, json=payload, timeout=180.0)
            if resp.status_code == 200:
                return resp.json()
            err_low = resp.text.lower()
            if resp.status_code == 400 and any(k in err_low for k in ("reasoning_content", "reasoning")):
                send_msgs = [
                    {k: v for k, v in m.items() if k not in ("reasoning_content", "reasoning")} for m in send_msgs
                ]
                continue
            if attempt == 6:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            is_rate = resp.status_code == 429 or "rate" in err_low
            time.sleep(min(45.0 if is_rate else 20.0, delay))
            delay *= 2.0
        except httpx.HTTPError:
            if attempt == 6:
                raise
            time.sleep(min(20.0, delay))
            delay *= 2.0
    raise RuntimeError("Unreachable")


def _quality_key(row: dict[str, Any], tok_counter: InklingTokenCounter | None) -> tuple[int, int, int, int]:
    msgs = row.get("messages", [])
    errs = 0
    missing_rc = 0
    asst_turns = 0
    for m in msgs:
        if m.get("role") == "tool" and _is_real_tool_error(str(m.get("content") or "")):
            errs += 1
        elif m.get("role") == "assistant":
            asst_turns += 1
            if not str(m.get("reasoning_content") or "").strip():
                missing_rc += 1
    ntok = tok_counter.count_tokens(row) if tok_counter else int(row.get("inkling_tokens") or 999999)
    return (errs, missing_rc, ntok, asst_turns)


def _run_teacher_episode(
    *,
    ae_mod: Any,
    http_client: httpx.Client,
    base_url: str,
    api_key: str,
    teacher_model: str,
    provider_name: str,
    env_name: str,
    seed: int,
    temperature: float,
    max_turns: int,
    max_turn_tokens: int,
    max_inkling_tokens: int,
    max_obs_chars: int,
    matcher: DigestContaminationMatcher,
    tok_counter: InklingTokenCounter | None,
    budget: BudgetTracker,
) -> tuple[bool, str, dict[str, Any] | None]:
    if seed % 10000 >= 9000:
        return False, "invalid_holdout_seed", None
    try:
        adapter = ae_mod.AgentEnvAdapter(env_name, seed, env_kwargs={"max_turns": max_turns})
    except TypeError:
        adapter = ae_mod.AgentEnvAdapter(env_name, seed)

    try:
        raw_obs = _scrub_host_paths(str(adapter.reset()))
        tool_card = _build_episode_tool_card(adapter, enable_edit_to_diff=True)
        initial_user = f"{raw_obs}{tool_card}"
        body_only = raw_obs
        if matcher.is_contaminated(body_only):
            return False, "prompt_contamination", None

        session = PureCobaltSession(adapter, max_obs_chars=max_obs_chars, enable_edit_to_diff=True)
        api_msgs: list[dict[str, Any]] = [
            {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
            {"role": "user", "content": initial_user},
        ]
        saved_msgs: list[dict[str, Any]] = [
            {"role": "system", "content": COBALT_SYSTEM_PROMPT},
            {"role": "user", "content": initial_user},
        ]
        non_submit_ok = 0
        error_calls = 0
        consecutive_no_tool = 0

        for turn in range(max_turns):
            if not budget.try_reserve():
                return False, "budget_exhausted", None
            call_temp = temperature if consecutive_no_tool == 0 else min(1.0, max(temperature, 0.4) + 0.15)
            data = _http_chat_completion(
                http_client,
                base_url=base_url,
                api_key=api_key,
                model=teacher_model,
                messages=api_msgs,
                tools=COBALT_TOOLS_SCHEMA,
                temperature=call_temp,
                max_tokens=max_turn_tokens,
                seed=seed * 31 + turn + consecutive_no_tool * 997,
            )
            usage = data.get("usage") or {}
            budget.record(
                int(usage.get("prompt_tokens") or 0),
                int(usage.get("completion_tokens") or 0),
                int(usage.get("total_tokens") or 0),
            )
            choices = data.get("choices") or []
            if not choices:
                return False, "empty_choices", None
            raw_msg = choices[0].get("message") or {}
            norm = _normalize_assistant_msg(raw_msg, turn)
            tcs = norm.get("tool_calls") or []
            if not tcs:
                consecutive_no_tool += 1
                if consecutive_no_tool >= 2:
                    return False, "no_tool_call_abort", None
                continue
            consecutive_no_tool = 0

            executed_tcs = tcs[:5]
            norm_rec = {k: v for k, v in norm.items() if k != "tool_calls"}
            norm_rec["tool_calls"] = executed_tcs
            saved_msgs.append(norm_rec)
            api_msgs.append(dict(norm_rec))

            for tc in executed_tcs:
                tname = tc["function"]["name"]
                parsed = _parse_args_dict(tc["function"]["arguments"]) or {}
                reply_txt = session.execute_tool(tname, parsed)
                if _is_real_tool_error(reply_txt):
                    error_calls += 1
                elif tname != "submit":
                    non_submit_ok += 1
                tmsg = {"role": "tool", "content": reply_txt, "name": tname, "tool_call_id": tc["id"]}
                saved_msgs.append(tmsg)
                api_msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": reply_txt})

            if session.done:
                break

        res = adapter.get_result() or {}
        if res.get("infra_timeout") or res.get("infra_error") or not session.completed:
            return False, "incomplete_or_infra", None
        passed = bool(res.get("passed")) or float(res.get("reward") or 0.0) >= 0.999
        if not passed:
            return False, "failed_objective", None
        if non_submit_ok < 1:
            return False, "no_inspection_before_submit", None
        asst_msgs = [m for m in saved_msgs if m["role"] == "assistant"]
        if len(asst_msgs) < 2:
            return False, "too_few_turns", None
        if error_calls > 3:
            return False, "too_many_tool_errors", None
        max_rc = max((len(str(m.get("reasoning_content") or "").strip()) for m in asst_msgs), default=0)
        if max_rc < 120:
            return False, "stub_reasoning_only", None

        row: dict[str, Any] = {
            "task_id": f"{provider_name}_iter2:{env_name}:{seed}",
            "family": env_name,
            "env_name": env_name,
            "domain": TRAIN_DOMAIN_BY_ENV.get(env_name, "cybersecurity"),
            "source": f"{provider_name}_teacher_iter2",
            "teacher_model": teacher_model,
            "teacher_provider": provider_name,
            "reasoning_effort": "medium",
            "messages": saved_msgs,
            "tools": json.dumps(COBALT_TOOLS_SCHEMA, separators=(",", ":")),
            "seed": seed,
        }
        cleaned = _sanitize_sft_row(row, default_source=f"{provider_name}_teacher_iter2")
        if cleaned is None:
            return False, "audit_rejected", None
        if matcher.is_contaminated(_row_text(cleaned)):
            return False, "contamination_hit", None
        if tok_counter is not None:
            ntok = tok_counter.count_tokens(cleaned)
            if ntok > max_inkling_tokens:
                return False, "exceeds_inkling_token_budget", None
            cleaned["inkling_tokens"] = ntok
        return True, "accepted", cleaned
    finally:
        adapter.close()


def find_holdout_seed_exclusion(
    env_name: str,
    seed: int,
    holdout_pairs: set[tuple[str, int]],
    *,
    seed_range: tuple[int, int] | None = None,
) -> str | None:
    """Return why a train-env seed is off limits (held-out factor slice or an eval pair), else ``None``.

    ``seed_range`` is the ``(low, high)`` train range of an env outside ``ENV_SEED_RANGES``; its held-out slice is every
    seed above ``high`` rather than ``seed % 10000 >= 9000``.
    """
    if seed_range is not None:
        if seed > seed_range[1]:
            return "holdout_seed_range"
    elif env_name not in ENV_SEED_RANGES:
        return None
    elif seed % 10000 >= 9000:
        return "holdout_seed_range"
    if (env_name, seed) in holdout_pairs:
        return "holdout_pair_collision"
    return None


def load_existing_pairs(paths: tuple[Path, ...]) -> set[tuple[str, int]]:
    pairs: set[tuple[str, int]] = set()
    for p in paths:
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("env_name") and r.get("seed") is not None:
                pairs.add((str(r["env_name"]), int(r["seed"])))
            for k in ("task_id", "item_id"):
                tid = str(r.get(k) or "")
                if ":" in tid:
                    parts = tid.split(":")
                    if len(parts) >= 2 and parts[-1].isdigit():
                        pairs.add((parts[-2], int(parts[-1])))
    return pairs


def load_agent_envs(pipe_dir: str | Path) -> Any:
    """Import ``posttrain_pipe.agent_envs`` from the data pipeline checkout at ``pipe_dir``."""
    pipe_src = Path(pipe_dir) / "src"
    if str(pipe_src) not in sys.path:
        sys.path.insert(0, str(pipe_src))
    return importlib.import_module("posttrain_pipe.agent_envs")


class LabPromptError(Exception):
    """A lab environment could not be built or reset; ``reason`` is the ``filtered_out`` counter key."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def build_lab_prompt_row(
    ae_mod: Any, env_name: str, seed: int, domain: str, *, max_turns: int = 15
) -> tuple[dict[str, Any], str]:
    """Return the RL prompt row of a lab seed (the environment's own instructions plus the tool card) and the bare
    instructions for contamination matching. Raises ``LabPromptError`` when the environment cannot be built or reset."""
    try:
        adapter = ae_mod.AgentEnvAdapter(env_name, seed, env_kwargs={"max_turns": max_turns})
    except TypeError:
        adapter = ae_mod.AgentEnvAdapter(env_name, seed)
    except Exception as exc:
        raise LabPromptError("rl_seed_error") from exc
    try:
        obs = _scrub_host_paths(str(adapter.reset()))
        card = _build_episode_tool_card(adapter, enable_edit_to_diff=True)
    except Exception as exc:
        raise LabPromptError("rl_reset_error") from exc
    finally:
        adapter.close()
    row = {
        "prompt": _scrub_host_paths(f"{obs}{card}"),
        "env_name": env_name,
        "seed": seed,
        "domain": domain,
        "use_cobalt_prompt": True,
    }
    return row, obs


def collect_iter2_teachers(args: argparse.Namespace) -> dict[str, Any]:
    """Collect verified multi-turn SFT trajectories for weak v41-v49 labs via pure-HTTP API."""
    ae_mod = load_agent_envs(args.pipe_dir)

    matcher = DigestContaminationMatcher.from_paths(Path(args.digest_json), resolve_holdout_paths(args))
    tok_counter = InklingTokenCounter.from_local_cache(args.tokenizer_dir)

    out_path = Path(args.new_sft_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    iter1_sft = Path(args.iter1_sft_jsonl)
    iter1_rl = Path(args.iter1_rl_jsonl)
    used_pairs = load_existing_pairs((iter1_sft, iter1_rl, out_path))

    accepted_by_env: Counter[str] = Counter()
    if out_path.is_file():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("env_name"):
                accepted_by_env[str(r["env_name"])] += 1

    env_list = (
        [e.strip() for e in args.envs.split(",") if e.strip()] if args.envs else list(ITER2_SFT_EXPANSION_PLAN.keys())
    )
    target_by_env = {
        e: int(round(ITER2_SFT_EXPANSION_PLAN.get(e, (6, 2, (0.2, 0.5, 0.7)))[0] * args.scale)) for e in env_list
    }

    # Build round-robin seed tasks starting at lo + seed_offset (default 600), strictly < lo + 9000.
    per_env_tasks: list[list[tuple[str, int, tuple[float, ...]]]] = []
    for e in env_list:
        needed = max(0, target_by_env[e] - accepted_by_env[e])
        if needed == 0:
            continue
        lo, hi = ENV_SEED_RANGES[e]
        _, _, temps = ITER2_SFT_EXPANSION_PLAN.get(e, (6, 2, (0.2, 0.5, 0.7)))
        seed = lo + args.seed_offset
        cap = max(needed * 3, needed + 10)
        q: list[tuple[str, int, tuple[float, ...]]] = []
        while len(q) < cap and seed <= hi and (seed % 10000) < 9000:
            if (e, seed) not in used_pairs:
                q.append((e, seed, temps))
            seed += 1
        if q:
            per_env_tasks.append(q)

    tasks: list[tuple[str, int, tuple[float, ...]]] = []
    max_q = max((len(q) for q in per_env_tasks), default=0)
    for idx in range(max_q):
        for q in per_env_tasks:
            if idx < len(q):
                tasks.append(q[idx])

    if args.dry_run:
        summary = {
            "dry_run": True,
            "existing_new_rows": sum(accepted_by_env.values()),
            "target_by_env": target_by_env,
            "planned_seed_tasks": len(tasks),
            "tokenizer_loaded": tok_counter is not None,
            "contamination_13grams": matcher.total_indexed_13grams,
        }
        print(json.dumps(summary, indent=2))
        return summary

    api_key = _read_api_key(args.api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing API key env var {args.api_key_env}")
    teachers = [t.strip() for t in args.teacher_models.split(",") if t.strip()]
    provider_name = "openrouter" if "openrouter" in args.base_url.lower() else "nebius"
    budget = BudgetTracker(max_api_calls=args.max_api_calls, max_total_tokens=args.max_total_tokens)

    write_lock = threading.Lock()
    stats: Counter[str] = Counter()
    stats_by_env: dict[str, Counter[str]] = {e: Counter() for e in env_list}
    failed_seeds_by_env: Counter[str] = Counter()
    tripped_envs: set[str] = set()
    thread_local = threading.local()

    def _get_client() -> httpx.Client:
        cli = getattr(thread_local, "http_client", None)
        if cli is None:
            cli = httpx.Client(timeout=180.0)
            thread_local.http_client = cli
        return cli

    def _worker(task: tuple[str, int, tuple[float, ...]]) -> tuple[str, dict[str, Any] | None, Counter[str]]:
        env_name, seed, temps = task
        with write_lock:
            if accepted_by_env[env_name] >= target_by_env[env_name]:
                return env_name, None, Counter({"skipped_target_met": 1})
            if env_name in tripped_envs:
                return env_name, None, Counter({"skipped_circuit_breaker": 1})
        local_st: Counter[str] = Counter()
        best_row: dict[str, Any] | None = None
        best_key = (999, 999, 999999, 999)
        cli = _get_client()
        for t_idx, temp in enumerate(temps[: args.max_attempts_per_seed]):
            model = teachers[(seed + t_idx) % len(teachers)]
            local_st["attempts"] += 1
            try:
                ok, reason, row = _run_teacher_episode(
                    ae_mod=ae_mod,
                    http_client=cli,
                    base_url=args.base_url,
                    api_key=api_key,
                    teacher_model=model,
                    provider_name=provider_name,
                    env_name=env_name,
                    seed=seed,
                    temperature=temp,
                    max_turns=args.max_turns,
                    max_turn_tokens=args.max_turn_tokens,
                    max_inkling_tokens=args.max_inkling_tokens,
                    max_obs_chars=args.max_obs_chars,
                    matcher=matcher,
                    tok_counter=tok_counter,
                    budget=budget,
                )
            except Exception as exc:
                ok, reason, row = False, f"error:{type(exc).__name__}", None
            print(
                f"[{env_name} seed={seed} model={model}] ok={ok} reason={reason} "
                f"tok={row.get('inkling_tokens', 0) if row else 0}",
                flush=True,
            )
            local_st[f"reason:{reason}"] += 1
            if reason in ("budget_exhausted", "no_tool_call_abort"):
                break
            if ok and row is not None:
                k = _quality_key(row, tok_counter)
                if k < best_key:
                    best_row, best_key = row, k
                if t_idx == 0 and k[0] == 0 and k[1] == 0 and k[2] <= 18000:
                    break
        return env_name, best_row, local_st

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool, out_path.open("a", encoding="utf-8") as fh:
        futs = [pool.submit(_worker, t) for t in tasks]
        for fut in as_completed(futs):
            env_name, row, st = fut.result()
            with write_lock:
                stats.update(st)
                stats_by_env[env_name].update(st)
                if row is not None and accepted_by_env[env_name] < target_by_env[env_name]:
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    accepted_by_env[env_name] += 1
                elif row is None and not st.get("skipped_target_met") and not st.get("skipped_circuit_breaker"):
                    failed_seeds_by_env[env_name] += 1
                    if (
                        args.circuit_breaker_zero_seeds > 0
                        and accepted_by_env[env_name] == 0
                        and failed_seeds_by_env[env_name] >= args.circuit_breaker_zero_seeds
                    ):
                        tripped_envs.add(env_name)

    result = {
        "new_sft_jsonl": str(out_path),
        "accepted_by_env": dict(sorted(accepted_by_env.items())),
        "total_accepted": sum(accepted_by_env.values()),
        "target_by_env": target_by_env,
        "circuit_breaker_tripped_envs": sorted(tripped_envs),
        "token_usage": {
            "api_calls": budget.api_calls,
            "prompt_tokens": budget.prompt_tokens,
            "completion_tokens": budget.completion_tokens,
            "total_tokens": budget.total_tokens,
        },
        "stats": dict(stats),
    }
    print(json.dumps(result, indent=2))
    return result


def build_iter2_datasets(args: argparse.Namespace) -> dict[str, Any]:
    """Build strictly decontaminated Iter-2 SFT and rebalanced RL prompt datasets + report."""
    ae_mod = load_agent_envs(args.pipe_dir)

    matcher = DigestContaminationMatcher.from_paths(Path(args.digest_json), resolve_holdout_paths(args))
    tok_counter = InklingTokenCounter.from_local_cache(args.tokenizer_dir)
    if tok_counter is None:
        raise RuntimeError("Inkling-2 tokenizer snapshot not found locally; pass --tokenizer-dir.")

    holdout_pairs = load_existing_pairs(tuple(resolve_holdout_paths(args)))
    followup_sources = tuple(args.followup_user_turn_source)
    filtered_out: Counter[str] = Counter()
    sft_rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    seen_task_ids: set[str] = set()
    sft_env_counts: Counter[str] = Counter()
    sft_seeds_used: set[tuple[str, int]] = set()

    def _extract_seed(r: dict[str, Any]) -> int | None:
        if r.get("seed") is not None:
            try:
                return int(r["seed"])
            except (TypeError, ValueError):
                return None
        tid = str(r.get("task_id") or "")
        if ":" in tid:
            tail = tid.rsplit(":", 1)[-1]
            if tail.isdigit():
                return int(tail)
        return None

    def _admit_sft_row(raw: dict[str, Any], *, default_source: str, enforce_cap: bool) -> bool:
        env_name = str(raw.get("env_name") or "")
        if env_name in SEALED_MCC_HOLDOUT_ENVS:
            filtered_out["sealed_env"] += 1
            return False
        meta_blob = f"{env_name} {raw.get('family', '')} {raw.get('task_id', '')}"
        if _EXCLUDED_META_RE.search(meta_blob):
            filtered_out["excluded_meta"] += 1
            return False
        seed = _extract_seed(raw)
        if seed is not None and (exclusion := find_holdout_seed_exclusion(env_name, seed, holdout_pairs)):
            filtered_out[exclusion] += 1
            return False
        if enforce_cap and env_name in TRAIN_DOMAIN_BY_ENV and sft_env_counts[env_name] >= args.max_sft_per_env:
            filtered_out["sft_env_cap"] += 1
            return False

        cleaned = _sanitize_sft_row(
            raw,
            default_source=default_source,
            allow_followup_user_turns=_has_source_prefix(raw.get("source", default_source), followup_sources),
        )
        if cleaned is None:
            filtered_out["audit_failed"] += 1
            return False
        tid = str(cleaned.get("task_id") or "").strip()
        if tid and tid in seen_task_ids:
            filtered_out["duplicate_task_id"] += 1
            return False
        txt = _row_text(cleaned)
        if matcher.is_contaminated(txt):
            filtered_out["contamination_hit"] += 1
            return False
        h = _sha256_norm(txt)
        if h in seen_hashes:
            filtered_out["dedup_hash"] += 1
            return False
        ntok = tok_counter.count_tokens(cleaned)
        if ntok > args.max_seq_tokens:
            filtered_out["exceeds_max_seq_tokens"] += 1
            return False

        if tid:
            seen_task_ids.add(tid)
        seen_hashes.add(h)
        sft_rows.append(cleaned)
        if env_name:
            sft_env_counts[env_name] += 1
            if seed is not None:
                sft_seeds_used.add((env_name, seed))
        return True

    # 1. Keep all clean Iter-1 SFT rows first.
    iter1_sft_path = Path(args.iter1_sft_jsonl)
    iter1_kept = 0
    if iter1_sft_path.is_file():
        for line in iter1_sft_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            if _admit_sft_row(json.loads(line), default_source="iter1_sft", enforce_cap=False):
                iter1_kept += 1

    # 2. Merge verified new Iter-2 v41-v49 trajectories, ranked cleanest-first per env and capped <= max_sft_per_env.
    new_sft_path = Path(args.new_sft_jsonl)
    new_candidates_by_env: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if new_sft_path.is_file():
        for line in new_sft_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            new_candidates_by_env[str(r.get("env_name") or "unknown")].append(r)

    new_kept = 0
    for env_name in sorted(new_candidates_by_env):
        cands = new_candidates_by_env[env_name]
        cands.sort(key=lambda r: _quality_key(r, tok_counter))
        for r in cands:
            if _admit_sft_row(r, default_source="nebius_teacher_iter2", enforce_cap=True):
                new_kept += 1

    rng = random.Random(20261203)
    rng.shuffle(sft_rows)

    # 3. Build rebalanced Iter-2 Environmental RL prompts strictly disjoint from SFT & holdout seeds.
    rl_prompts: list[dict[str, Any]] = []
    rl_env_counts: Counter[str] = Counter()
    for env_name, target_cnt in ITER2_RL_PROMPT_COUNTS.items():
        if target_cnt <= 0 or env_name in SEALED_MCC_HOLDOUT_ENVS:
            continue
        lo, hi = ENV_SEED_RANGES[env_name]
        dom = TRAIN_DOMAIN_BY_ENV[env_name]
        built = 0
        seed = lo + 200
        attempts = 0
        max_attempts = target_cnt * 4
        while built < target_cnt and seed <= hi and (seed % 10000) < 9000 and attempts < max_attempts:
            attempts += 1
            cur_seed = seed
            seed += 1
            if (env_name, cur_seed) in sft_seeds_used or (env_name, cur_seed) in holdout_pairs:
                continue
            try:
                row, obs = build_lab_prompt_row(ae_mod, env_name, cur_seed, dom)
            except LabPromptError as exc:
                filtered_out[exc.reason] += 1
                continue
            if matcher.is_contaminated(obs):
                filtered_out["rl_prompt_contamination"] += 1
                continue
            rl_prompts.append(row)
            built += 1
            rl_env_counts[env_name] += 1
    rng.shuffle(rl_prompts)

    # 4. Write outputs and run strict post-write verification.
    sft_out = Path(args.sft_out)
    rl_out = Path(args.rl_out)
    report_out = Path(args.report_out)
    for p in (sft_out, rl_out, report_out):
        p.parent.mkdir(parents=True, exist_ok=True)
    sft_out.write_text("".join(json.dumps(r) + "\n" for r in sft_rows), encoding="utf-8")
    rl_out.write_text("".join(json.dumps(r) + "\n" for r in rl_prompts), encoding="utf-8")

    # Post-write assertions
    post_contam_hits = 0
    post_cjk_hits = 0
    post_host_path_hits = 0
    post_persona_hits = 0
    post_holdout_seed_hits = 0
    post_structural_issues = 0
    post_over_budget = 0
    max_tok_observed = 0
    tok_list: list[int] = []

    for row in sft_rows:
        txt = _row_text(row)
        if matcher.is_contaminated(txt) or row.get("env_name") in SEALED_MCC_HOLDOUT_ENVS:
            post_contam_hits += 1
        blob = json.dumps(row, ensure_ascii=False)
        if _CJK_RE.search(blob):
            post_cjk_hits += 1
        if _HOST_PATH_LEAK_RE.search(blob):
            post_host_path_hits += 1
        for m in row["messages"]:
            if m.get("role") == "assistant":
                c_txt = f"{m.get('content', '')}\n{m.get('reasoning_content', '')}"
                if _PERSONA_LEAK_RE.search(c_txt) or _ERGO_SELF_REF_RE.search(c_txt):
                    post_persona_hits += 1
                    break
        seed = _extract_seed(row)
        if row.get("env_name") in ENV_SEED_RANGES and seed is not None and (seed % 10000) >= 9000:
            post_holdout_seed_hits += 1
        raw_tools = row.get("tools", "[]")
        tlist = json.loads(raw_tools) if isinstance(raw_tools, str) else raw_tools
        if (
            finalize_and_audit_sft_messages(
                row["messages"],
                has_tools=(raw_tools != "[]"),
                tools_spec=tlist,
                allow_followup_user_turns=_has_source_prefix(row.get("source"), followup_sources),
            )
            is None
        ):
            post_structural_issues += 1
        nt = tok_counter.count_tokens(row)
        tok_list.append(nt)
        max_tok_observed = max(max_tok_observed, nt)
        if nt > args.max_seq_tokens:
            post_over_budget += 1

    rl_seed_set = {(r["env_name"], int(r["seed"])) for r in rl_prompts}
    for row in rl_prompts:
        body = str(row["prompt"]).split("\n\n--- LAB TOOL INTERFACE ---")[0]
        if matcher.is_contaminated(body) or row["env_name"] in SEALED_MCC_HOLDOUT_ENVS:
            post_contam_hits += 1
        blob = json.dumps(row, ensure_ascii=False)
        if _CJK_RE.search(blob):
            post_cjk_hits += 1
        if _HOST_PATH_LEAK_RE.search(blob):
            post_host_path_hits += 1
        if (int(row["seed"]) % 10000) >= 9000:
            post_holdout_seed_hits += 1

    sft_rl_seed_overlap = len(sft_seeds_used & rl_seed_set)
    assert post_contam_hits == 0, f"Post-write contamination hits={post_contam_hits}"
    assert post_cjk_hits == 0, f"Post-write CJK hits={post_cjk_hits}"
    assert post_host_path_hits == 0, f"Post-write host path hits={post_host_path_hits}"
    assert post_persona_hits == 0, f"Post-write persona hits={post_persona_hits}"
    assert post_holdout_seed_hits == 0, f"Post-write holdout seed hits={post_holdout_seed_hits}"
    assert post_structural_issues == 0, f"Post-write structural issues={post_structural_issues}"
    assert post_over_budget == 0, f"Post-write rows > {args.max_seq_tokens} tokens={post_over_budget}"
    assert sft_rl_seed_overlap == 0, f"SFT vs RL seed overlap={sft_rl_seed_overlap}"

    tok_sorted = sorted(tok_list)
    report = {
        "assert_zero_contamination": True,
        "sealed_13gram_index_size": matcher.total_indexed_13grams,
        "holdout_pairs_indexed": len(holdout_pairs),
        "post_write_checks": {
            "contamination_hits": post_contam_hits,
            "cjk_hits": post_cjk_hits,
            "host_path_hits": post_host_path_hits,
            "persona_hits": post_persona_hits,
            "holdout_seed_hits": post_holdout_seed_hits,
            "structural_issues": post_structural_issues,
            "over_max_seq_tokens": post_over_budget,
            "sft_rl_seed_overlap": sft_rl_seed_overlap,
        },
        "sft_rows": len(sft_rows),
        "sft_iter1_kept": iter1_kept,
        "sft_iter2_new_kept": new_kept,
        "sft_max_per_cobalt_env_cap": args.max_sft_per_env,
        "sft_by_source": dict(sorted(Counter(str(r.get("source", "")) for r in sft_rows).items())),
        "sft_by_domain": dict(sorted(Counter(str(r.get("domain", "")) for r in sft_rows).items())),
        "sft_by_env": dict(sorted((e, c) for e, c in sft_env_counts.items())),
        "sft_tokens": {
            "max_budget": args.max_seq_tokens,
            "min": tok_sorted[0] if tok_sorted else 0,
            "median": tok_sorted[len(tok_sorted) // 2] if tok_sorted else 0,
            "p90": tok_sorted[int(0.9 * len(tok_sorted))] if tok_sorted else 0,
            "max": max_tok_observed,
        },
        "rl_prompt_rows": len(rl_prompts),
        "rl_prompts_by_domain": dict(sorted(Counter(r["domain"] for r in rl_prompts).items())),
        "rl_prompts_by_env": dict(sorted(rl_env_counts.items())),
        "filtered_out_counts": dict(filtered_out),
    }
    report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    cobalt_dir = _brain_cobalt_data_dir()
    ap = argparse.ArgumentParser(description="Collect Iter-2 Cobalt SFT and build decontaminated Iter-2 datasets.")
    ap.add_argument("--collect-teachers", action="store_true", help="Collect verified v41-v49 teacher trajectories.")
    ap.add_argument("--build", action="store_true", help="Build Iter-2 SFT, RL prompt, and decontamination report.")
    ap.add_argument("--pipe-dir", default=str(DEFAULT_PIPE_ROOT))
    ap.add_argument("--digest-json", default=str(DEFAULT_DIGEST))
    ap.add_argument("--whole-holdout", default=str(DEFAULT_WHOLE_HOLDOUT))
    ap.add_argument("--factors-holdout", default=str(DEFAULT_FACTORS_HOLDOUT))
    ap.add_argument(
        "--extra-holdout-jsonl",
        action="append",
        default=None,
        help="Additional eval JSONL (repeatable): feeds the contamination matcher and the forbidden (env, seed) pairs.",
    )
    ap.add_argument("--tokenizer-dir", default=None)
    ap.add_argument("--base-url", default=DEFAULT_NEBIUS_BASE_URL)
    ap.add_argument("--api-key-env", default="NEBIUS_API_KEY")
    ap.add_argument("--teacher-models", default=",".join(DEFAULT_TEACHER_MODELS))
    ap.add_argument("--envs", default=None)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed-offset", type=int, default=600)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--max-turns", type=int, default=18)
    ap.add_argument("--max-turn-tokens", type=int, default=6144)
    ap.add_argument("--max-inkling-tokens", type=int, default=26000)
    ap.add_argument("--max-obs-chars", type=int, default=8192)
    ap.add_argument("--max-api-calls", type=int, default=1400)
    ap.add_argument("--max-total-tokens", type=int, default=8000000)
    ap.add_argument("--max-attempts-per-seed", type=int, default=1)
    ap.add_argument("--circuit-breaker-zero-seeds", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--iter1-sft-jsonl", default=str(cobalt_dir / "cobalt_mcc_sft_train.jsonl"))
    ap.add_argument("--iter1-rl-jsonl", default=str(cobalt_dir / "cobalt_mcc_env_prompts.jsonl"))
    ap.add_argument("--new-sft-jsonl", default=str(cobalt_dir / "nebius_iter2_v44_v49_sft.jsonl"))
    ap.add_argument("--sft-out", default=str(cobalt_dir / "cobalt_mcc_sft_iter2_train.jsonl"))
    ap.add_argument("--rl-out", default=str(cobalt_dir / "cobalt_mcc_env_prompts_iter2.jsonl"))
    ap.add_argument("--report-out", default=str(cobalt_dir / "iter2_decontamination_report.json"))
    ap.add_argument("--max-sft-per-env", type=int, default=14)
    ap.add_argument("--max-seq-tokens", type=int, default=28672)
    ap.add_argument(
        "--followup-user-turn-source",
        action="append",
        default=[],
        metavar="NAME",
        help="Rows whose source starts with NAME may hold user messages after the first assistant turn (repeatable).",
    )
    args = ap.parse_args()

    run_collect = args.collect_teachers
    run_build = args.build or not args.collect_teachers
    if run_collect:
        collect_iter2_teachers(args)
    if run_build and not args.dry_run:
        build_iter2_datasets(args)


if __name__ == "__main__":
    main()
