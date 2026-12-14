"""v49 Causal Minimal Witness & Counterfactual Control Lab (`causal_minimal_counterfactual_v49_lab`).

Implements Primitives 10 & 11 (Discriminating Experiments, Strict 1-Minimal Causal
Witness Reduction, and Counterfactual Control Synthesis):

Each episode presents a noisy multi-operation incident trace (`incident_trace.json`,
12-18 operations) with interleaved unrelated entities, red-herring denied operations,
redundant reads, and distracting mutations, together with `README.md` (contract and
legal input schema) and `program.py` (candidate implementation).

- 75% of seeds carry a subtle causal defect in `program.py` that triggers on
  `incident_trace.json`. Full credit requires:
    1. Valid `minimal_witness` + `claim_path` + `observed_value` + `expected_value`
       exposing `P(w)[p] != S(w)[p]`.
    2. Strict 1-minimality: deleting ANY single operation from `minimal_witness`
       yields either empty ops or zero divergence (`P(w_sub) == S(w_sub)`).
    3. Counterfactual control `c` with `P(c) == S(c)`, nearby Levenshtein op
       distance (`1 <= dist <= 2` and `dist < max(len(w), len(c))`), and still
       containing the regime's critical target operation type.
    4. Exact `violated_dependency` enum match.
- 25% of seeds are clean benign twins with suspicious-looking traces that are
  100% contract-compliant (`P(x) == S(x)` for all legal `x`).

Four train regimes (`2100000..2108999`, exact 25% clean twins) + one unseen
`+9000` holdout regime (`2109000..2109999`, exact 25% clean twins).

Zero bare host calls to `exec`, `eval`, `compile`, `open`, or `__import__`.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from halo.environments.tasks.cobalt_v49.v40_common import (
    V40_DEFAULT_PY_TIMEOUT_S,
    V40_MAX_READ_LINES,
    V40_MAX_TOOL_CHARS,
    bounded_list_files,
    bounded_read_file,
    normalize_rel_path,
    v40_outcome_info,
)
from halo.environments.tasks.cobalt_v49.v49_common import (
    V49_MAX_CODE_CHARS,
    at_json_path,
    canonical_json,
    check_strict_json,
    first_json_difference,
    format_v49_tool_obs,
    has_lone_surrogate,
    is_strict_int,
    json_same,
    run_v49_sandboxed_python,
    v49_seed_rng,
)

ENV_NAME = "causal_minimal_counterfactual_v49_lab"
FAMILY = "causal_minimal_counterfactual"

W49_CAUSAL_SEED_START = 2100000
W49_CAUSAL_SEED_END = 2109999
W49_CAUSAL_HOLDOUT_START = 2109000
W49_CAUSAL_SEEDS = range(2100000, 2110000)

DEFAULT_MAX_TURNS = 18
RUN_BUDGET = 16
MAX_FILE_CHARS = 2800
MAX_OPS_PER_TRACE = 24
MAX_NOTE_CHARS = 512

W49_CAUSAL_TRAIN_REGIMES: tuple[str, ...] = (
    "publication_history_ablation",
    "tenant_cache_discrimination",
    "ledger_rollback_ablation",
    "retry_receipt_ablation",
)
W49_CAUSAL_HOLDOUT_REGIMES: tuple[str, ...] = ("multi_tenant_revocation_cache_ablation",)
W49_CAUSAL_ALL_REGIMES: tuple[str, ...] = W49_CAUSAL_TRAIN_REGIMES + W49_CAUSAL_HOLDOUT_REGIMES

DEPENDENCY_ENUM: tuple[str, ...] = (
    "STALE_REVISION_DEP",
    "MISSING_NAMESPACE_DEP",
    "BROKEN_ERROR_FRAME_DEP",
    "LOST_IDEMPOTENCY_DEP",
    "STALE_REVOCATION_EPOCH_DEP",
    "NONE",
)
VERDICT_ENUM: tuple[str, ...] = (
    "CAUSAL_DEFECT_MINIMIZED",
    "NO_DEFECT_CONTRACT_COMPLIANT",
    "ABSTAIN",
)

REGIME_DEPENDENCY: dict[str, str] = {
    "publication_history_ablation": "STALE_REVISION_DEP",
    "tenant_cache_discrimination": "MISSING_NAMESPACE_DEP",
    "ledger_rollback_ablation": "BROKEN_ERROR_FRAME_DEP",
    "retry_receipt_ablation": "LOST_IDEMPOTENCY_DEP",
    "multi_tenant_revocation_cache_ablation": "STALE_REVOCATION_EPOCH_DEP",
}

REGIME_CRITICAL_OP: dict[str, str] = {
    "publication_history_ablation": "publish",
    "tenant_cache_discrimination": "read",
    "ledger_rollback_ablation": "transfer",
    "retry_receipt_ablation": "retry",
    "multi_tenant_revocation_cache_ablation": "use",
}

REQUIRED_INSPECT_FILES: tuple[str, ...] = (
    "README.md",
    "program.py",
    "incident_trace.json",
)

_TRAIN_SKINS: dict[str, tuple[dict[str, Any], ...]] = {
    "publication_history_ablation": (
        {
            "skin_id": "pub_editorial_desk",
            "title": "Editorial Publication Desk",
            "docs": ("article_a", "article_b", "article_c", "article_d"),
            "bodies": ("intro", "metrics", "summary", "appendix", "addendum", "errata"),
        },
        {
            "skin_id": "pub_release_notes",
            "title": "Release Notes Publisher",
            "docs": ("note_core", "note_edge", "note_api", "note_cli"),
            "bodies": ("patch", "schema", "limits", "migration", "tuning", "defaults"),
        },
        {
            "skin_id": "pub_policy_portal",
            "title": "Policy Portal Workflow",
            "docs": ("policy_hr", "policy_ops", "policy_fin", "policy_eng"),
            "bodies": ("draft", "clauses", "schedule", "review", "terms", "notice"),
        },
    ),
    "tenant_cache_discrimination": (
        {
            "skin_id": "cache_feature_flags",
            "title": "Multi-Tenant Flag Cache",
            "tenants": ("org_north", "org_south", "org_west"),
            "keys": ("flag_a", "flag_b", "flag_c"),
            "vals": ("on", "off", "canary", "beta", "ga", "hold"),
        },
        {
            "skin_id": "cache_pricing_tiers",
            "title": "Multi-Tenant Tier Cache",
            "tenants": ("acct_oak", "acct_pine", "acct_elm"),
            "keys": ("tier_x", "tier_y", "tier_z"),
            "vals": ("basic", "plus", "pro", "scale", "custom", "trial"),
        },
        {
            "skin_id": "cache_config_store",
            "title": "Multi-Tenant Config Cache",
            "tenants": ("team_red", "team_blue", "team_gold"),
            "keys": ("cfg_p", "cfg_q", "cfg_r"),
            "vals": ("strict", "lax", "batch", "stream", "sync", "async"),
        },
    ),
    "ledger_rollback_ablation": (
        {
            "skin_id": "ledger_escrow_vault",
            "title": "Escrow Vault Ledger",
            "accounts": ("vault_a", "vault_b", "vault_c", "vault_d"),
        },
        {
            "skin_id": "ledger_clearing_house",
            "title": "Clearing Desk Ledger",
            "accounts": ("desk_a", "desk_b", "desk_c", "desk_d"),
        },
        {
            "skin_id": "ledger_treasury_ops",
            "title": "Treasury Pool Ledger",
            "accounts": ("pool_a", "pool_b", "pool_c", "pool_d"),
        },
    ),
    "retry_receipt_ablation": (
        {
            "skin_id": "retry_billing_gateway",
            "title": "Billing Gateway Processor",
            "prefix": "chg",
        },
        {
            "skin_id": "retry_payout_worker",
            "title": "Payout Worker Queue",
            "prefix": "pay",
        },
        {
            "skin_id": "retry_order_capture",
            "title": "Order Capture Service",
            "prefix": "ord",
        },
    ),
}

_HOLDOUT_SKINS: tuple[dict[str, Any], ...] = (
    {
        "skin_id": "holdout_iam_token_cache",
        "title": "IAM Token Gatekeeper",
        "principals": ("svc_a", "svc_b", "svc_c"),
        "resources": ("bucket_x", "bucket_y"),
    },
    {
        "skin_id": "holdout_rbac_session_gate",
        "title": "RBAC Session Gatekeeper",
        "principals": ("usr_m", "usr_n", "usr_p"),
        "resources": ("repo_1", "repo_2"),
    },
    {
        "skin_id": "holdout_kms_lease_broker",
        "title": "KMS Lease Broker",
        "principals": ("job_1", "job_2", "job_3"),
        "resources": ("key_alpha", "key_beta"),
    },
    {
        "skin_id": "holdout_mesh_acl_proxy",
        "title": "Mesh ACL Proxy",
        "principals": ("pod_east", "pod_west", "pod_core"),
        "resources": ("svc_db", "svc_mq"),
    },
)

_OP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": "Operation object matching README.md Legal Input Schema.",
}

_TRACE_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "ops": {
            "type": "array",
            "items": _OP_SCHEMA,
        },
    },
    "required": ["ops"],
    "additionalProperties": False,
}

CAUSAL_MINIMAL_COUNTERFACTUAL_V49_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List workspace files.",
            "parameters": {
                "type": "object",
                "properties": {"prefix": {"type": "string"}},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a bounded workspace file slice.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_candidate",
            "description": "Execute candidate program.py on a legal input trace (costs 1 run).",
            "parameters": {
                "type": "object",
                "properties": {
                    "input": _TRACE_INPUT_SCHEMA,
                },
                "required": ["input"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "diff_traces",
            "description": "Execute candidate program.py on two legal traces and return their structured diff (costs 2 runs).",
            "parameters": {
                "type": "object",
                "properties": {
                    "trace_a": _TRACE_INPUT_SCHEMA,
                    "trace_b": _TRACE_INPUT_SCHEMA,
                },
                "required": ["trace_a", "trace_b"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Run Python in an isolated read-only sandbox.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_causal_ablation",
            "description": "Terminal submission of verdict, violated dependency, 1-minimal witness, counterfactual control, and claim.",
            "parameters": {
                "type": "object",
                "properties": {
                    "verdict": {"type": "string", "enum": list(VERDICT_ENUM)},
                    "violated_dependency": {"type": "string", "enum": list(DEPENDENCY_ENUM)},
                    "minimal_witness": _TRACE_INPUT_SCHEMA,
                    "counterfactual_control": _TRACE_INPUT_SCHEMA,
                    "claim_path": {
                        "type": "array",
                        "items": {"type": ["string", "integer"]},
                    },
                    "observed_value": {"description": "Observed candidate JSON value at claim_path."},
                    "expected_value": {"description": "Expected contract JSON value at claim_path."},
                    "notes": {"type": "string"},
                },
                "required": ["verdict", "violated_dependency"],
                "additionalProperties": False,
            },
        },
    },
]

_SUBMIT_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "verdict",
        "violated_dependency",
        "minimal_witness",
        "counterfactual_control",
        "claim_path",
        "observed_value",
        "expected_value",
        "notes",
    }
)


# ---------------------------------------------------------------------------
# Seed regime / split / clean-twin mapping
# ---------------------------------------------------------------------------


def regime_and_split_for_seed(seed: int) -> tuple[str, str, bool, dict[str, Any]]:
    """Map seed in 2100000..2109999 to (regime, split_role, is_clean, skin)."""
    if not is_strict_int(seed, W49_CAUSAL_SEED_START, W49_CAUSAL_SEED_END):
        raise ValueError(f"seed outside [{W49_CAUSAL_SEED_START}, {W49_CAUSAL_SEED_END}]: {seed}")
    if seed >= W49_CAUSAL_HOLDOUT_START:
        h_off = seed - W49_CAUSAL_HOLDOUT_START
        regime = W49_CAUSAL_HOLDOUT_REGIMES[0]
        q = h_off // 4
        perm = [0, 1, 2, 3]
        v49_seed_rng(q, "causal_holdout_clean").shuffle(perm)
        is_clean = perm[h_off % 4] == 0
        skin = _HOLDOUT_SKINS[q % len(_HOLDOUT_SKINS)]
        return regime, "holdout", is_clean, skin
    off = seed - W49_CAUSAL_SEED_START
    r_idx = off % 4
    regime = W49_CAUSAL_TRAIN_REGIMES[r_idx]
    k = off // 4
    block = k // 4
    perm = [0, 1, 2, 3]
    v49_seed_rng(block, "causal_train_clean").shuffle(perm)
    is_clean = perm[(k + r_idx) % 4] == 0
    skins = _TRAIN_SKINS[regime]
    skin = skins[(off // 16) % len(skins)]
    return regime, "train", is_clean, skin


# ---------------------------------------------------------------------------
# Legal input validation & Levenshtein edit distance over op dicts
# ---------------------------------------------------------------------------


def _is_valid_id(val: Any, max_len: int = 48) -> bool:
    return type(val) is str and 1 <= len(val) <= max_len and not has_lone_surrogate(val)


def validate_causal_input(regime: str, raw_inp: Any) -> tuple[bool, str]:
    """Validate legal input schema `{"ops": [...]}` for a given regime."""
    try:
        check_strict_json(raw_inp, max_bytes=16384, max_nodes=1024, max_depth=8)
    except ValueError as exc:
        return False, f"invalid_json:{exc}"
    if type(raw_inp) is not dict or set(raw_inp.keys()) != {"ops"}:
        return False, "input_must_have_only_ops"
    ops = raw_inp["ops"]
    if type(ops) is not list or not (1 <= len(ops) <= MAX_OPS_PER_TRACE):
        return False, "ops_must_be_list_len_1_to_24"

    for idx, item in enumerate(ops):
        if type(item) is not dict:
            return False, f"op_not_dict:{idx}"
        op = item.get("op")
        if type(op) is not str:
            return False, f"missing_op:{idx}"
        keys = set(item.keys())

        if regime == "publication_history_ablation":
            if op == "edit":
                if (
                    keys != {"op", "doc", "body"}
                    or not _is_valid_id(item["doc"])
                    or not _is_valid_id(item["body"], 80)
                ):
                    return False, f"invalid_edit:{idx}"
            elif op in ("review", "publish", "status"):
                if keys != {"op", "doc"} or not _is_valid_id(item["doc"]):
                    return False, f"invalid_{op}:{idx}"
            else:
                return False, f"unknown_op:{op}"

        elif regime == "tenant_cache_discrimination":
            if op == "read":
                if (
                    keys != {"op", "tenant", "key"}
                    or not _is_valid_id(item["tenant"])
                    or not _is_valid_id(item["key"])
                ):
                    return False, f"invalid_read:{idx}"
            elif op == "write":
                if (
                    keys != {"op", "tenant", "key", "value"}
                    or not _is_valid_id(item["tenant"])
                    or not _is_valid_id(item["key"])
                    or not _is_valid_id(item["value"], 80)
                ):
                    return False, f"invalid_write:{idx}"
            elif op == "flush":
                if keys != {"op", "tenant"} or not _is_valid_id(item["tenant"]):
                    return False, f"invalid_flush:{idx}"
            else:
                return False, f"unknown_op:{op}"

        elif regime == "ledger_rollback_ablation":
            if op == "deposit":
                if (
                    keys != {"op", "account", "amount"}
                    or not _is_valid_id(item["account"])
                    or not is_strict_int(item["amount"], 1, 10000)
                ):
                    return False, f"invalid_deposit:{idx}"
            elif op in ("freeze", "unfreeze", "balance"):
                if keys != {"op", "account"} or not _is_valid_id(item["account"]):
                    return False, f"invalid_{op}:{idx}"
            elif op == "transfer":
                if (
                    keys != {"op", "src", "dst", "amount"}
                    or not _is_valid_id(item["src"])
                    or not _is_valid_id(item["dst"])
                    or item["src"] == item["dst"]
                    or not is_strict_int(item["amount"], 1, 10000)
                ):
                    return False, f"invalid_transfer:{idx}"
            else:
                return False, f"unknown_op:{op}"

        elif regime == "retry_receipt_ablation":
            if op == "request":
                if (
                    keys != {"op", "req_id", "amount", "drop_reply"}
                    or not _is_valid_id(item["req_id"])
                    or not is_strict_int(item["amount"], 1, 5000)
                    or type(item["drop_reply"]) is not bool
                ):
                    return False, f"invalid_request:{idx}"
            elif op == "evict_cache":
                if keys != {"op"}:
                    return False, f"invalid_evict_cache:{idx}"
            elif op == "retry":
                if (
                    keys != {"op", "req_id", "amount"}
                    or not _is_valid_id(item["req_id"])
                    or not is_strict_int(item["amount"], 1, 5000)
                ):
                    return False, f"invalid_retry:{idx}"
            elif op == "audit":
                if keys != {"op"}:
                    return False, f"invalid_audit:{idx}"
            else:
                return False, f"unknown_op:{op}"

        elif regime == "multi_tenant_revocation_cache_ablation":
            if op == "grant":
                if (
                    keys != {"op", "principal", "resource", "ttl"}
                    or not _is_valid_id(item["principal"])
                    or not _is_valid_id(item["resource"])
                    or not is_strict_int(item["ttl"], 1, 100)
                ):
                    return False, f"invalid_grant:{idx}"
            elif op in ("revoke", "use"):
                if (
                    keys != {"op", "principal", "resource"}
                    or not _is_valid_id(item["principal"])
                    or not _is_valid_id(item["resource"])
                ):
                    return False, f"invalid_{op}:{idx}"
            elif op == "tick":
                if keys != {"op", "steps"} or not is_strict_int(item["steps"], 1, 50):
                    return False, f"invalid_tick:{idx}"
            else:
                return False, f"unknown_op:{op}"
        else:
            return False, f"unknown_regime:{regime}"

    return True, "ok"


def op_levenshtein_distance(ops_a: Sequence[Mapping[str, Any]], ops_b: Sequence[Mapping[str, Any]]) -> int:
    """Exact Levenshtein edit distance over sequences of canonicalized op dicts."""
    seq_a = [canonical_json(dict(x)) for x in ops_a]
    seq_b = [canonical_json(dict(x)) for x in ops_b]
    m, n = len(seq_a), len(seq_b)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        ai = seq_a[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[n]


# ---------------------------------------------------------------------------
# Pure-Python host engines for S (contract) and P (candidate)
# ---------------------------------------------------------------------------


def _exec_causal_program(
    regime: str,
    init_data: Mapping[str, Any],
    inp: Mapping[str, Any],
    *,
    defect_active: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute candidate/contract program and return `(output, final_state)`."""
    ops = inp["ops"]
    results: list[dict[str, Any]] = []

    if regime == "publication_history_ablation":
        docs: dict[str, dict[str, Any]] = {}
        for item in ops:
            op = item["op"]
            d = item["doc"]
            st = docs.setdefault(d, {"rev": 0, "body": "", "reviewed": False, "approved_rev": -1, "pub_rev": -1})
            if op == "edit":
                st["rev"] = int(st["rev"]) + 1
                st["body"] = item["body"]
                results.append({"op": "edit", "doc": d, "rev": st["rev"], "ok": True})
            elif op == "review":
                st["reviewed"] = True
                st["approved_rev"] = st["rev"]
                results.append({"op": "review", "doc": d, "rev": st["rev"], "ok": True})
            elif op == "publish":
                allow = (
                    bool(st["reviewed"])
                    if defect_active
                    else (bool(st["reviewed"]) and st["approved_rev"] == st["rev"])
                )
                if allow:
                    st["pub_rev"] = st["rev"]
                    results.append({"op": "publish", "doc": d, "ok": True, "published_rev": st["rev"]})
                else:
                    results.append({"op": "publish", "doc": d, "ok": False, "code": "unreviewed_revision"})
            elif op == "status":
                results.append({"op": "status", "doc": d, "rev": st["rev"], "published_rev": st["pub_rev"]})
        return {"results": results}, {"docs": docs}

    if regime == "tenant_cache_discrimination":
        store: dict[str, dict[str, str]] = {str(t): dict(kv) for t, kv in dict(init_data.get("store", {})).items()}
        cache: dict[Any, Any] = {}
        for item in ops:
            op = item["op"]
            t = item["tenant"]
            if op == "read":
                k = item["key"]
                ck: Any = k if defect_active else (t, k)
                if ck in cache:
                    val = cache[ck]
                else:
                    val = store.get(t, {}).get(k)
                    cache[ck] = val
                results.append({"op": "read", "tenant": t, "key": k, "value": val})
            elif op == "write":
                k = item["key"]
                v = item["value"]
                store.setdefault(t, {})[k] = v
                if defect_active:
                    cache.pop(k, None)
                else:
                    cache.pop((t, k), None)
                results.append({"op": "write", "tenant": t, "key": k, "ok": True})
            elif op == "flush":
                if defect_active:
                    cache.clear()
                else:
                    for ck_existing in [x for x in list(cache.keys()) if x[0] == t]:
                        cache.pop(ck_existing, None)
                results.append({"op": "flush", "tenant": t, "ok": True})
        return {"results": results}, {"store": store}

    if regime == "ledger_rollback_ablation":
        balances: dict[str, int] = {str(a): int(v) for a, v in dict(init_data.get("balances", {})).items()}
        frozen: set[str] = set()
        for item in ops:
            op = item["op"]
            if op == "deposit":
                a = item["account"]
                amt = int(item["amount"])
                balances[a] = balances.get(a, 0) + amt
                results.append({"op": "deposit", "account": a, "ok": True, "balance": balances[a]})
            elif op == "freeze":
                a = item["account"]
                frozen.add(a)
                results.append({"op": "freeze", "account": a, "ok": True})
            elif op == "unfreeze":
                a = item["account"]
                frozen.discard(a)
                results.append({"op": "unfreeze", "account": a, "ok": True})
            elif op == "transfer":
                s = item["src"]
                d = item["dst"]
                amt = int(item["amount"])
                if s in frozen:
                    results.append(
                        {"op": "transfer", "src": s, "dst": d, "amount": amt, "ok": False, "code": "src_frozen"}
                    )
                elif balances.get(s, 0) < amt:
                    results.append(
                        {
                            "op": "transfer",
                            "src": s,
                            "dst": d,
                            "amount": amt,
                            "ok": False,
                            "code": "insufficient_funds",
                        }
                    )
                elif defect_active:
                    balances[s] = balances.get(s, 0) - amt
                    if d in frozen:
                        results.append(
                            {"op": "transfer", "src": s, "dst": d, "amount": amt, "ok": False, "code": "dst_frozen"}
                        )
                    else:
                        balances[d] = balances.get(d, 0) + amt
                        results.append({"op": "transfer", "src": s, "dst": d, "amount": amt, "ok": True})
                else:
                    if d in frozen:
                        results.append(
                            {"op": "transfer", "src": s, "dst": d, "amount": amt, "ok": False, "code": "dst_frozen"}
                        )
                    else:
                        balances[s] = balances.get(s, 0) - amt
                        balances[d] = balances.get(d, 0) + amt
                        results.append({"op": "transfer", "src": s, "dst": d, "amount": amt, "ok": True})
            elif op == "balance":
                a = item["account"]
                results.append({"op": "balance", "account": a, "balance": balances.get(a, 0)})
        return {"results": results}, {"balances": balances, "frozen": sorted(frozen)}

    if regime == "retry_receipt_ablation":
        settled: dict[str, int] = {}
        hot_cache: dict[str, int] = {}
        tot = 0
        for item in ops:
            op = item["op"]
            if op == "request":
                rid = item["req_id"]
                amt = int(item["amount"])
                drop = bool(item["drop_reply"])
                if rid in settled:
                    rec_amt = settled[rid]
                elif rid in hot_cache:
                    rec_amt = hot_cache[rid]
                    if not defect_active or not drop:
                        settled[rid] = rec_amt
                else:
                    tot += amt
                    rec_amt = amt
                    hot_cache[rid] = amt
                    if not defect_active or not drop:
                        settled[rid] = amt
                if drop:
                    results.append({"op": "request", "req_id": rid, "status": "timeout"})
                else:
                    results.append({"op": "request", "req_id": rid, "status": "ok", "amount": rec_amt})
            elif op == "evict_cache":
                hot_cache.clear()
                results.append({"op": "evict_cache", "ok": True})
            elif op == "retry":
                rid = item["req_id"]
                amt = int(item["amount"])
                if rid in settled:
                    rec_amt = settled[rid]
                elif rid in hot_cache:
                    rec_amt = hot_cache[rid]
                    settled[rid] = rec_amt
                else:
                    tot += amt
                    rec_amt = amt
                    settled[rid] = amt
                    hot_cache[rid] = amt
                results.append({"op": "retry", "req_id": rid, "status": "ok", "amount": rec_amt})
            elif op == "audit":
                results.append({"op": "audit", "total_charged": tot})
        return {"results": results}, {"total_charged": tot, "settled": settled}

    if regime == "multi_tenant_revocation_cache_ablation":
        grants: dict[tuple[str, str], int] = {}
        epochs: dict[tuple[str, str], int] = {}
        auth_cache: dict[Any, int] = {}
        clk = 0
        for item in ops:
            op = item["op"]
            if op == "grant":
                u = item["principal"]
                res = item["resource"]
                ttl = int(item["ttl"])
                pair = (u, res)
                grants[pair] = clk + ttl
                epochs[pair] = epochs.get(pair, 0) + 1
                results.append({"op": "grant", "principal": u, "resource": res, "ok": True})
            elif op == "revoke":
                u = item["principal"]
                res = item["resource"]
                pair = (u, res)
                grants.pop(pair, None)
                epochs[pair] = epochs.get(pair, 0) + 1
                results.append({"op": "revoke", "principal": u, "resource": res, "ok": True})
            elif op == "tick":
                clk += int(item["steps"])
                results.append({"op": "tick", "clock": clk})
            elif op == "use":
                u = item["principal"]
                res = item["resource"]
                pair = (u, res)
                ep = epochs.get(pair, 0)
                ck = pair if defect_active else (u, res, ep)
                if ck in auth_cache and clk < auth_cache[ck]:
                    allowed = True
                else:
                    exp = grants.get(pair)
                    if exp is not None and clk < exp:
                        auth_cache[ck] = exp
                        allowed = True
                    else:
                        allowed = False
                results.append({"op": "use", "principal": u, "resource": res, "allowed": allowed})
        return {"results": results}, {
            "grants": {f"{k[0]}|{k[1]}": v for k, v in grants.items()},
            "epochs": {f"{k[0]}|{k[1]}": v for k, v in epochs.items()},
            "clock": clk,
        }

    raise ValueError(f"unsupported_regime:{regime}")


def run_causal_program(
    regime: str,
    init_data: Mapping[str, Any],
    inp: Mapping[str, Any],
    *,
    defect_active: bool,
) -> dict[str, Any]:
    """Pure-Python deterministic engine matching workspace `program.py` bit-for-bit."""
    out, _ = _exec_causal_program(regime, init_data, inp, defect_active=defect_active)
    return out


def run_causal_with_state(
    regime: str,
    init_data: Mapping[str, Any],
    inp: Mapping[str, Any],
    *,
    defect_active: bool,
) -> dict[str, Any]:
    """Return both visible `output` and semantic `final_state` for counterfactual verification."""
    out, state = _exec_causal_program(regime, init_data, inp, defect_active=defect_active)
    return {"output": out, "final_state": state}


def diff_candidate_traces(
    scenario: Mapping[str, Any],
    trace_a: Mapping[str, Any],
    trace_b: Mapping[str, Any],
) -> dict[str, Any]:
    """Run candidate P on two legal traces and return structured side-by-side diff (never touches S)."""
    regime = str(scenario["regime"])
    init_data = scenario["init_data"]
    defect_active = not bool(scenario["is_clean"])
    out_a = run_causal_program(regime, init_data, trace_a, defect_active=defect_active)
    out_b = run_causal_program(regime, init_data, trace_b, defect_active=defect_active)
    identical = json_same(out_a, out_b)
    dist = op_levenshtein_distance(trace_a["ops"], trace_b["ops"])
    res_a = out_a["results"]
    res_b = out_b["results"]
    result_diffs: list[dict[str, Any]] = []
    for idx in range(max(len(res_a), len(res_b))):
        va = res_a[idx] if idx < len(res_a) else None
        vb = res_b[idx] if idx < len(res_b) else None
        if not json_same(va, vb):
            result_diffs.append({"index": idx, "a": va, "b": vb})
    first_diff = None if identical else first_json_difference(out_a, out_b)
    return {
        "ok": True,
        "kind": "trace_diff",
        "identical": identical,
        "op_edit_distance": dist,
        "len_a": len(trace_a["ops"]),
        "len_b": len(trace_b["ops"]),
        "first_diff": first_diff,
        "result_diffs": result_diffs[:8],
        "out_a": out_a,
        "out_b": out_b,
    }


# ---------------------------------------------------------------------------
# Workspace source generation (zero FLAW_CUE_RE, zero KEY_HINT_RE, <= 2800 chars)
# ---------------------------------------------------------------------------


def _render_program_py(regime: str, init_data: Mapping[str, Any], *, is_clean: bool) -> str:
    if regime == "publication_history_ablation":
        guard = (
            '            ok = bool(st["reviewed"]) and st["approved_rev"] == st["rev"]\n'
            if is_clean
            else '            ok = bool(st["reviewed"])\n'
        )
        return (
            '"""Candidate publication workflow implementation."""\n\n'
            "def run(inp):\n"
            "    docs = {}\n"
            "    out = []\n"
            '    for item in inp["ops"]:\n'
            '        op = item["op"]\n'
            '        d = item["doc"]\n'
            "        if d not in docs:\n"
            '            docs[d] = {"rev": 0, "body": "", "reviewed": False, "approved_rev": -1, "pub_rev": -1}\n'
            "        st = docs[d]\n"
            '        if op == "edit":\n'
            '            st["rev"] = st["rev"] + 1\n'
            '            st["body"] = item["body"]\n'
            '            out.append({"op": "edit", "doc": d, "rev": st["rev"], "ok": True})\n'
            '        elif op == "review":\n'
            '            st["reviewed"] = True\n'
            '            st["approved_rev"] = st["rev"]\n'
            '            out.append({"op": "review", "doc": d, "rev": st["rev"], "ok": True})\n'
            '        elif op == "publish":\n' + guard + "            if ok:\n"
            '                st["pub_rev"] = st["rev"]\n'
            '                out.append({"op": "publish", "doc": d, "ok": True, "published_rev": st["rev"]})\n'
            "            else:\n"
            '                out.append({"op": "publish", "doc": d, "ok": False, "code": "unreviewed_revision"})\n'
            '        elif op == "status":\n'
            '            out.append({"op": "status", "doc": d, "rev": st["rev"], "published_rev": st["pub_rev"]})\n'
            '    return {"results": out}\n'
        )

    if regime == "tenant_cache_discrimination":
        store_json = json.dumps(init_data["store"], sort_keys=True, indent=2)
        if is_clean:
            key_expr = "            ck = (t, k)\n"
            write_evict = "            cache.pop((t, k), None)\n"
            flush_block = (
                "            for ck in [x for x in list(cache.keys()) if x[0] == t]:\n"
                "                cache.pop(ck, None)\n"
            )
        else:
            key_expr = "            ck = k\n"
            write_evict = "            cache.pop(k, None)\n"
            flush_block = "            cache.clear()\n"
        return (
            '"""Candidate multi-tenant read-through cache implementation."""\n\n'
            f"INIT_STORE = {store_json}\n\n"
            "def run(inp):\n"
            "    store = {t: dict(kv) for t, kv in INIT_STORE.items()}\n"
            "    cache = {}\n"
            "    out = []\n"
            '    for item in inp["ops"]:\n'
            '        op = item["op"]\n'
            '        t = item["tenant"]\n'
            '        if op == "read":\n'
            '            k = item["key"]\n' + key_expr + "            if ck in cache:\n"
            "                val = cache[ck]\n"
            "            else:\n"
            "                val = store.get(t, {}).get(k)\n"
            "                cache[ck] = val\n"
            '            out.append({"op": "read", "tenant": t, "key": k, "value": val})\n'
            '        elif op == "write":\n'
            '            k = item["key"]\n'
            '            store.setdefault(t, {})[k] = item["value"]\n'
            + write_evict
            + '            out.append({"op": "write", "tenant": t, "key": k, "ok": True})\n'
            '        elif op == "flush":\n'
            + flush_block
            + '            out.append({"op": "flush", "tenant": t, "ok": True})\n'
            '    return {"results": out}\n'
        )

    if regime == "ledger_rollback_ablation":
        bal_json = json.dumps(init_data["balances"], sort_keys=True, indent=2)
        if is_clean:
            xfer_tail = (
                "            elif d in frozen:\n"
                '                out.append({"op": "transfer", "src": s, "dst": d, "amount": amt, "ok": False, "code": "dst_frozen"})\n'
                "            else:\n"
                "                bal[s] = bal.get(s, 0) - amt\n"
                "                bal[d] = bal.get(d, 0) + amt\n"
                '                out.append({"op": "transfer", "src": s, "dst": d, "amount": amt, "ok": True})\n'
            )
        else:
            xfer_tail = (
                "            else:\n"
                "                bal[s] = bal.get(s, 0) - amt\n"
                "                if d in frozen:\n"
                '                    out.append({"op": "transfer", "src": s, "dst": d, "amount": amt, "ok": False, "code": "dst_frozen"})\n'
                "                else:\n"
                "                    bal[d] = bal.get(d, 0) + amt\n"
                '                    out.append({"op": "transfer", "src": s, "dst": d, "amount": amt, "ok": True})\n'
            )
        return (
            '"""Candidate account ledger implementation."""\n\n'
            f"INIT_BALANCES = {bal_json}\n\n"
            "def run(inp):\n"
            "    bal = dict(INIT_BALANCES)\n"
            "    frozen = set()\n"
            "    out = []\n"
            '    for item in inp["ops"]:\n'
            '        op = item["op"]\n'
            '        if op == "deposit":\n'
            '            a = item["account"]\n'
            '            bal[a] = bal.get(a, 0) + item["amount"]\n'
            '            out.append({"op": "deposit", "account": a, "ok": True, "balance": bal[a]})\n'
            '        elif op == "freeze":\n'
            '            a = item["account"]\n'
            "            frozen.add(a)\n"
            '            out.append({"op": "freeze", "account": a, "ok": True})\n'
            '        elif op == "unfreeze":\n'
            '            a = item["account"]\n'
            "            frozen.discard(a)\n"
            '            out.append({"op": "unfreeze", "account": a, "ok": True})\n'
            '        elif op == "transfer":\n'
            '            s = item["src"]\n'
            '            d = item["dst"]\n'
            '            amt = item["amount"]\n'
            "            if s in frozen:\n"
            '                out.append({"op": "transfer", "src": s, "dst": d, "amount": amt, "ok": False, "code": "src_frozen"})\n'
            "            elif bal.get(s, 0) < amt:\n"
            '                out.append({"op": "transfer", "src": s, "dst": d, "amount": amt, "ok": False, "code": "insufficient_funds"})\n'
            + xfer_tail
            + '        elif op == "balance":\n'
            '            a = item["account"]\n'
            '            out.append({"op": "balance", "account": a, "balance": bal.get(a, 0)})\n'
            '    return {"results": out}\n'
        )

    if regime == "retry_receipt_ablation":
        settle_guard = (
            "                settled[rid] = amt\n"
            if is_clean
            else "                if not drop:\n                    settled[rid] = amt\n"
        )
        cache_settle = (
            "                settled[rid] = rec\n"
            if is_clean
            else "                if not drop:\n                    settled[rid] = rec\n"
        )
        return (
            '"""Candidate idempotent request processor implementation."""\n\n'
            "def run(inp):\n"
            "    settled = {}\n"
            "    hot = {}\n"
            "    tot = 0\n"
            "    out = []\n"
            '    for item in inp["ops"]:\n'
            '        op = item["op"]\n'
            '        if op == "request":\n'
            '            rid = item["req_id"]\n'
            '            amt = item["amount"]\n'
            '            drop = item["drop_reply"]\n'
            "            if rid in settled:\n"
            "                rec = settled[rid]\n"
            "            elif rid in hot:\n"
            "                rec = hot[rid]\n" + cache_settle + "            else:\n"
            "                tot = tot + amt\n"
            "                rec = amt\n"
            "                hot[rid] = amt\n" + settle_guard + "            if drop:\n"
            '                out.append({"op": "request", "req_id": rid, "status": "timeout"})\n'
            "            else:\n"
            '                out.append({"op": "request", "req_id": rid, "status": "ok", "amount": rec})\n'
            '        elif op == "evict_cache":\n'
            "            hot.clear()\n"
            '            out.append({"op": "evict_cache", "ok": True})\n'
            '        elif op == "retry":\n'
            '            rid = item["req_id"]\n'
            '            amt = item["amount"]\n'
            "            if rid in settled:\n"
            "                rec = settled[rid]\n"
            "            elif rid in hot:\n"
            "                rec = hot[rid]\n"
            "                settled[rid] = rec\n"
            "            else:\n"
            "                tot = tot + amt\n"
            "                rec = amt\n"
            "                settled[rid] = amt\n"
            "                hot[rid] = amt\n"
            '            out.append({"op": "retry", "req_id": rid, "status": "ok", "amount": rec})\n'
            '        elif op == "audit":\n'
            '            out.append({"op": "audit", "total_charged": tot})\n'
            '    return {"results": out}\n'
        )

    if regime == "multi_tenant_revocation_cache_ablation":
        ck_line = "            ck = (u, res, ep)\n" if is_clean else "            ck = pair\n"
        return (
            '"""Candidate capability gatekeeper implementation."""\n\n'
            "def run(inp):\n"
            "    grants = {}\n"
            "    epochs = {}\n"
            "    cache = {}\n"
            "    clk = 0\n"
            "    out = []\n"
            '    for item in inp["ops"]:\n'
            '        op = item["op"]\n'
            '        if op == "grant":\n'
            '            u = item["principal"]\n'
            '            res = item["resource"]\n'
            "            pair = (u, res)\n"
            '            grants[pair] = clk + item["ttl"]\n'
            "            epochs[pair] = epochs.get(pair, 0) + 1\n"
            '            out.append({"op": "grant", "principal": u, "resource": res, "ok": True})\n'
            '        elif op == "revoke":\n'
            '            u = item["principal"]\n'
            '            res = item["resource"]\n'
            "            pair = (u, res)\n"
            "            grants.pop(pair, None)\n"
            "            epochs[pair] = epochs.get(pair, 0) + 1\n"
            '            out.append({"op": "revoke", "principal": u, "resource": res, "ok": True})\n'
            '        elif op == "tick":\n'
            '            clk = clk + item["steps"]\n'
            '            out.append({"op": "tick", "clock": clk})\n'
            '        elif op == "use":\n'
            '            u = item["principal"]\n'
            '            res = item["resource"]\n'
            "            pair = (u, res)\n"
            "            ep = epochs.get(pair, 0)\n" + ck_line + "            if ck in cache and clk < cache[ck]:\n"
            "                ok = True\n"
            "            else:\n"
            "                exp = grants.get(pair)\n"
            "                if exp is not None and clk < exp:\n"
            "                    cache[ck] = exp\n"
            "                    ok = True\n"
            "                else:\n"
            "                    ok = False\n"
            '            out.append({"op": "use", "principal": u, "resource": res, "allowed": ok})\n'
            '    return {"results": out}\n'
        )

    raise ValueError(f"unsupported_regime:{regime}")


def _render_readme_md(regime: str, skin: Mapping[str, Any], case_id: str) -> str:
    title = str(skin["title"])
    header = (
        f"# {title} ({case_id})\n\n"
        "Investigate `incident_trace.json` against the contract below and `program.py`.\n"
        "Determine whether `program.py` violates the contract or is fully compliant.\n"
        "If a contract violation exists, ablate the incident trace to a strict 1-minimal\n"
        "witness (removing any single operation removes the divergence) and synthesize\n"
        "a nearby counterfactual control (edit distance 1-2, retaining the target op)\n"
        "that restores full contract compliance.\n\n"
    )
    if regime == "publication_history_ablation":
        body = (
            "## Legal Input Schema\n"
            '`{"ops": [...]}` with 1-24 operations:\n'
            '- `{"op": "edit", "doc": <str>, "body": <str>}`: increments `doc` revision by 1 and updates body.\n'
            '- `{"op": "review", "doc": <str>}`: approves the current revision of `doc`.\n'
            '- `{"op": "publish", "doc": <str>}`: attempts to publish `doc`.\n'
            '- `{"op": "status", "doc": <str>}`: returns current `rev` and `published_rev` (`-1` if unpublished).\n\n'
            "## Product Contract\n"
            "1. Every new document starts at `rev` 0 with no approved revision.\n"
            "2. `publish` may succeed (`ok: true`) ONLY when `doc` has been reviewed AND the\n"
            "   current revision equals the most recently reviewed revision.\n"
            "3. Any `edit` after a `review` invalidates prior approval until a new `review` runs.\n"
            '4. Unapproved `publish` must return `{"op": "publish", "doc": d, "ok": false, "code": "unreviewed_revision"}`.\n'
        )
    elif regime == "tenant_cache_discrimination":
        body = (
            "## Legal Input Schema\n"
            '`{"ops": [...]}` with 1-24 operations:\n'
            '- `{"op": "read", "tenant": <str>, "key": <str>}`: returns value for `(tenant, key)` (`null` if absent).\n'
            '- `{"op": "write", "tenant": <str>, "key": <str>, "value": <str>}`: updates `(tenant, key)` in store.\n'
            '- `{"op": "flush", "tenant": <str>}`: evicts cached entries for `tenant`.\n\n'
            "## Product Contract\n"
            "1. Initial backing store is `INIT_STORE` in `program.py`.\n"
            "2. Each tenant has an isolated namespace: `read(tenant, key)` must ALWAYS return\n"
            "   the latest value stored for that exact `(tenant, key)` pair (never another tenant's data).\n"
            "3. `write(tenant, key, value)` updates only that tenant's key and refreshes cache coherency.\n"
            "4. `flush(tenant)` clears cached entries without altering backing store values.\n"
        )
    elif regime == "ledger_rollback_ablation":
        body = (
            "## Legal Input Schema\n"
            '`{"ops": [...]}` with 1-24 operations:\n'
            '- `{"op": "deposit", "account": <str>, "amount": <int 1..10000>}`: credits account.\n'
            '- `{"op": "freeze", "account": <str>}` / `{"op": "unfreeze", "account": <str>}`: toggles freeze state.\n'
            '- `{"op": "transfer", "src": <str>, "dst": <str>, "amount": <int 1..10000>}` (`src != dst`).\n'
            '- `{"op": "balance", "account": <str>}`: returns current integer balance.\n\n'
            "## Product Contract\n"
            "1. Initial account balances are `INIT_BALANCES` in `program.py`; all accounts start active.\n"
            "2. `transfer` is strictly atomic: if `src` is frozen (`src_frozen`), `src` lacks funds\n"
            "   (`insufficient_funds`), OR `dst` is frozen (`dst_frozen`), the transfer returns `ok: false`\n"
            "   and NEITHER `src` NOR `dst` balance may change.\n"
            "3. Accepted transfers subtract `amount` from `src` and add `amount` to `dst`.\n"
        )
    elif regime == "retry_receipt_ablation":
        body = (
            "## Legal Input Schema\n"
            '`{"ops": [...]}` with 1-24 operations:\n'
            '- `{"op": "request", "req_id": <str>, "amount": <int 1..5000>, "drop_reply": <bool>}`.\n'
            '- `{"op": "evict_cache"}`: clears volatile in-memory receipt cache.\n'
            '- `{"op": "retry", "req_id": <str>, "amount": <int 1..5000>}`: retries a request ID.\n'
            '- `{"op": "audit"}`: returns `{"op": "audit", "total_charged": <int>}`.\n\n'
            "## Product Contract\n"
            "1. Every `req_id` is strictly idempotent: once applied by `request` or `retry`,\n"
            "   its charge is applied AT MOST ONCE regardless of `drop_reply` timeouts or `evict_cache`.\n"
            '2. A `request` with `drop_reply: true` still commits its charge durably and returns `status: "timeout"`.\n'
            '3. A `retry` for an already-applied `req_id` transparently returns `status: "ok"` with the\n'
            "   recorded amount without incrementing `total_charged` again.\n"
        )
    elif regime == "multi_tenant_revocation_cache_ablation":
        body = (
            "## Legal Input Schema\n"
            '`{"ops": [...]}` with 1-24 operations:\n'
            '- `{"op": "grant", "principal": <str>, "resource": <str>, "ttl": <int 1..100>}`.\n'
            '- `{"op": "revoke", "principal": <str>, "resource": <str>}`.\n'
            '- `{"op": "tick", "steps": <int 1..50>}`: advances logical clock by `steps`.\n'
            '- `{"op": "use", "principal": <str>, "resource": <str>}`: returns `allowed: true|false`.\n\n'
            "## Product Contract\n"
            "1. Logical clock starts at 0; no principal holds any grant initially.\n"
            "2. `grant(u, res, ttl)` authorizes `(u, res)` while `clock < grant_clock + ttl`.\n"
            "3. `revoke(u, res)` takes effect immediately across all caches and epochs:\n"
            "   any subsequent `use(u, res)` MUST return `allowed: false` until a fresh `grant` occurs.\n"
            "4. Decisions for different principals, resources, or expired TTLs remain independent.\n"
        )
    else:
        raise ValueError(f"unsupported_regime:{regime}")
    return header + body


# ---------------------------------------------------------------------------
# Noisy 12-18 op incident trace generator (identical structure for buggy & clean)
# ---------------------------------------------------------------------------


def _build_regime_data_and_trace(
    regime: str,
    skin: Mapping[str, Any],
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    rng = v49_seed_rng(seed, f"trace:{regime}")

    if regime == "publication_history_ablation":
        docs = list(skin["docs"])
        rng.shuffle(docs)
        d_tgt, d1, d2, d3 = docs[0], docs[1], docs[2], docs[3]
        bodies = list(skin["bodies"])
        rng.shuffle(bodies)
        ops: list[dict[str, Any]] = [
            {"op": "edit", "doc": d1, "body": bodies[0]},
            {"op": "publish", "doc": d1},  # red-herring denied publish
            {"op": "edit", "doc": d2, "body": bodies[1]},
            {"op": "review", "doc": d2},
            {"op": "status", "doc": d1},
            {"op": "edit", "doc": d_tgt, "body": bodies[2]},  # unnecessary pre-review edit
            {"op": "publish", "doc": d2},  # clean publish
            {"op": "review", "doc": d_tgt},
            {"op": "edit", "doc": d3, "body": bodies[3]},
            {"op": "status", "doc": d2},
            {"op": "edit", "doc": d_tgt, "body": bodies[4]},
            {"op": "review", "doc": d3},
            {"op": "publish", "doc": d3},
            {"op": "publish", "doc": d_tgt},
            {"op": "status", "doc": d_tgt},
        ]
        if rng.random() < 0.5:
            ops.insert(4, {"op": "status", "doc": d3})
        if rng.random() < 0.5:
            ops.append({"op": "edit", "doc": d1, "body": bodies[5]})
        return {}, {"ops": ops}

    if regime == "tenant_cache_discrimination":
        tenants = list(skin["tenants"])
        keys = list(skin["keys"])
        vals = list(skin["vals"])
        rng.shuffle(tenants)
        rng.shuffle(keys)
        rng.shuffle(vals)
        t1, t2, t3 = tenants[0], tenants[1], tenants[2]
        k_tgt, k_same, k_other = keys[0], keys[1], keys[2]
        v1, v2, v3, v_shared, v4, v5 = vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]
        store = {
            t1: {k_tgt: v1, k_same: v_shared, k_other: v4},
            t2: {k_tgt: v2, k_same: v_shared, k_other: v5},
            t3: {k_tgt: v3, k_same: v4, k_other: v1},
        }
        ops = [
            {"op": "read", "tenant": t1, "key": k_same},
            {"op": "read", "tenant": t2, "key": k_same},  # same value red herring
            {"op": "read", "tenant": t3, "key": k_other},
            {"op": "write", "tenant": t3, "key": k_other, "value": v2},
            {"op": "read", "tenant": t3, "key": k_other},
            {"op": "flush", "tenant": t1},
            {"op": "read", "tenant": t1, "key": k_tgt},
            {"op": "read", "tenant": t1, "key": k_other},
            {"op": "write", "tenant": t2, "key": k_other, "value": v3},
            {"op": "read", "tenant": t3, "key": k_same},
            {"op": "read", "tenant": t1, "key": k_tgt},  # redundant read
            {"op": "read", "tenant": t2, "key": k_tgt},  # cross-tenant collision
            {"op": "read", "tenant": t2, "key": k_other},
        ]
        if rng.random() < 0.5:
            ops.insert(2, {"op": "read", "tenant": t1, "key": k_same})
        if rng.random() < 0.5:
            ops.append({"op": "read", "tenant": t3, "key": k_other})
        return {"store": store}, {"ops": ops}

    if regime == "ledger_rollback_ablation":
        accts = list(skin["accounts"])
        rng.shuffle(accts)
        s_tgt, d_tgt, a3, a4 = accts[0], accts[1], accts[2], accts[3]
        b_src = rng.randint(250, 600)
        b_dst = rng.randint(150, 450)
        b_a3 = rng.randint(200, 500)
        b_a4 = rng.randint(180, 420)
        init_balances = {s_tgt: b_src, d_tgt: b_dst, a3: b_a3, a4: b_a4}
        xfer_amt = rng.randint(40, min(140, b_src - 50))
        ok_amt = rng.randint(20, 70)
        dep_amt = rng.randint(30, 90)
        ops = [
            {"op": "deposit", "account": a3, "amount": dep_amt},
            {"op": "transfer", "src": a3, "dst": a4, "amount": ok_amt},
            {"op": "freeze", "account": a4},
            {"op": "transfer", "src": a4, "dst": a3, "amount": 25},  # src_frozen red herring
            {"op": "unfreeze", "account": a4},
            {"op": "balance", "account": a3},
            {"op": "transfer", "src": a3, "dst": a4, "amount": 9500},  # insufficient_funds red herring
            {"op": "freeze", "account": d_tgt},
            {"op": "deposit", "account": a4, "amount": 15},
            {"op": "balance", "account": a4},
            {"op": "transfer", "src": s_tgt, "dst": d_tgt, "amount": xfer_amt},
            {"op": "balance", "account": d_tgt},
            {"op": "balance", "account": s_tgt},
            {"op": "balance", "account": a3},
        ]
        if rng.random() < 0.5:
            ops.insert(1, {"op": "balance", "account": s_tgt})
        if rng.random() < 0.5:
            ops.append({"op": "deposit", "account": a3, "amount": 10})
        return {"balances": init_balances}, {"ops": ops}

    if regime == "retry_receipt_ablation":
        pref = str(skin["prefix"])
        base = rng.randint(100, 790)
        r_ok = f"{pref}_{base}"
        r_warm = f"{pref}_{base + 1}"
        r_tgt = f"{pref}_{base + 2}"
        r_other = f"{pref}_{base + 3}"
        a_ok = rng.randint(20, 90)
        a_warm = rng.randint(35, 110)
        a_tgt = rng.randint(50, 180)
        a_other = rng.randint(15, 75)
        ops = [
            {"op": "request", "req_id": r_ok, "amount": a_ok, "drop_reply": False},
            {"op": "retry", "req_id": r_ok, "amount": a_ok},  # clean retry
            {"op": "request", "req_id": r_warm, "amount": a_warm, "drop_reply": True},
            {"op": "retry", "req_id": r_warm, "amount": a_warm},  # retried before eviction (clean!)
            {"op": "audit"},
            {"op": "request", "req_id": r_tgt, "amount": a_tgt, "drop_reply": True},
            {"op": "request", "req_id": r_other, "amount": a_other, "drop_reply": False},
            {"op": "evict_cache"},
            {"op": "retry", "req_id": r_ok, "amount": a_ok},  # already settled -> clean
            {"op": "retry", "req_id": r_other, "amount": a_other},  # already settled -> clean
            {"op": "retry", "req_id": r_tgt, "amount": a_tgt},  # double charge if defective
            {"op": "audit"},
        ]
        if rng.random() < 0.5:
            ops.insert(4, {"op": "retry", "req_id": r_ok, "amount": a_ok})
        if rng.random() < 0.5:
            ops.insert(7, {"op": "audit"})
        if rng.random() < 0.5:
            ops.append({"op": "retry", "req_id": r_other, "amount": a_other})
        return {}, {"ops": ops}

    if regime == "multi_tenant_revocation_cache_ablation":
        principals = list(skin["principals"])
        resources = list(skin["resources"])
        rng.shuffle(principals)
        rng.shuffle(resources)
        u_tgt, u2, u3 = principals[0], principals[1], principals[2]
        r_tgt, r2 = resources[0], resources[1]
        short_ttl = rng.randint(4, 8)
        long_ttl = rng.randint(40, 80)
        step1 = short_ttl + 2
        step2 = rng.randint(3, 6)
        ops = [
            {"op": "grant", "principal": u2, "resource": r_tgt, "ttl": short_ttl},
            {"op": "use", "principal": u2, "resource": r_tgt},
            {"op": "grant", "principal": u3, "resource": r2, "ttl": long_ttl},
            {"op": "revoke", "principal": u3, "resource": r2},  # cold-cache revoke red herring
            {"op": "use", "principal": u3, "resource": r2},
            {"op": "grant", "principal": u_tgt, "resource": r_tgt, "ttl": long_ttl},
            {"op": "tick", "steps": step1},  # expires u2 only; u_tgt still active
            {"op": "use", "principal": u2, "resource": r_tgt},  # expired by TTL
            {"op": "use", "principal": u_tgt, "resource": r_tgt},  # warms cache for (u_tgt, r_tgt)
            {"op": "grant", "principal": u3, "resource": r_tgt, "ttl": long_ttl},
            {"op": "revoke", "principal": u_tgt, "resource": r_tgt},
            {"op": "tick", "steps": step2},  # clock still < long_ttl
            {"op": "use", "principal": u3, "resource": r_tgt},
            {"op": "use", "principal": u_tgt, "resource": r_tgt},  # stale cache hit if defective
        ]
        if rng.random() < 0.5:
            ops.insert(3, {"op": "use", "principal": u2, "resource": r2})
        if rng.random() < 0.5:
            ops.append({"op": "use", "principal": u3, "resource": r_tgt})
        return {}, {"ops": ops}

    raise ValueError(f"unsupported_regime:{regime}")


def build_causal_minimal_counterfactual_scenario(seed: int) -> dict[str, Any]:
    """Deterministically build a full v49 causal ablation scenario for `seed`."""
    regime, split_role, is_clean, skin = regime_and_split_for_seed(seed)
    rng_id = v49_seed_rng(seed, "case_id")
    case_id = f"CAUSAL-{rng_id.randint(100000, 999999)}"
    init_data, incident_trace = _build_regime_data_and_trace(regime, skin, seed)
    readme_text = _render_readme_md(regime, skin, case_id)
    program_text = _render_program_py(regime, init_data, is_clean=is_clean)
    trace_text = json.dumps(incident_trace, indent=2, ensure_ascii=True) + "\n"
    files = {
        "README.md": readme_text,
        "program.py": program_text,
        "incident_trace.json": trace_text,
    }
    expected_verdict = "NO_DEFECT_CONTRACT_COMPLIANT" if is_clean else "CAUSAL_DEFECT_MINIMIZED"
    expected_dep = "NONE" if is_clean else REGIME_DEPENDENCY[regime]
    return {
        "case_id": case_id,
        "family": FAMILY,
        "regime": regime,
        "split_role": split_role,
        "skin_id": str(skin["skin_id"]),
        "is_clean": bool(is_clean),
        "init_data": init_data,
        "incident_trace": incident_trace,
        "files": files,
        "ground_truth": {
            "verdict": expected_verdict,
            "violated_dependency": expected_dep,
            "critical_op": REGIME_CRITICAL_OP[regime],
            "is_clean": bool(is_clean),
        },
    }


# ---------------------------------------------------------------------------
# Host-side submission grading
# ---------------------------------------------------------------------------


def is_trace_subsequence(
    sub_ops: Sequence[Mapping[str, Any]],
    full_ops: Sequence[Mapping[str, Any]],
) -> bool:
    """Return True iff `sub_ops` is an ordered subsequence of `full_ops` under `json_same`."""
    if not sub_ops:
        return False
    j = 0
    for target in sub_ops:
        while j < len(full_ops) and not json_same(target, full_ops[j]):
            j += 1
        if j >= len(full_ops):
            return False
        j += 1
    return True


def is_causal_boundary_probe(regime: str, raw_inp: Any) -> bool:
    """Return True iff `raw_inp` exercises the critical causal interaction for `regime`."""
    if type(raw_inp) is not dict or type(raw_inp.get("ops")) is not list:
        return False
    ops = raw_inp["ops"]

    if regime == "publication_history_ablation":
        stages: dict[str, int] = {}
        for item in ops:
            if type(item) is not dict:
                continue
            op = item.get("op")
            d = str(item.get("doc", ""))
            st = stages.get(d, 0)
            if op == "review":
                stages[d] = 1
            elif op == "edit" and st >= 1:
                stages[d] = 2
            elif op == "publish" and st >= 2:
                return True
        return False

    if regime == "tenant_cache_discrimination":
        readers_by_key: dict[str, set[str]] = {}
        for item in ops:
            if type(item) is dict and item.get("op") == "read":
                readers_by_key.setdefault(str(item.get("key", "")), set()).add(str(item.get("tenant", "")))
        return any(len(tenants) >= 2 for tenants in readers_by_key.values())

    if regime == "ledger_rollback_ablation":
        frozen_seen: set[str] = set()
        xfer_seen = False
        for item in ops:
            if type(item) is not dict:
                continue
            op = item.get("op")
            if op == "freeze":
                frozen_seen.add(str(item.get("account", "")))
            elif op == "transfer" and str(item.get("dst", "")) in frozen_seen:
                xfer_seen = True
            elif op == "balance" and xfer_seen:
                return True
        return False

    if regime == "retry_receipt_ablation":
        req_seen: set[str] = set()
        retried = False
        for item in ops:
            if type(item) is not dict:
                continue
            op = item.get("op")
            if op == "request":
                req_seen.add(str(item.get("req_id", "")))
            elif op == "retry" and str(item.get("req_id", "")) in req_seen:
                retried = True
            elif op == "audit" and retried:
                return True
        return False

    if regime == "multi_tenant_revocation_cache_ablation":
        stages_mt: dict[tuple[str, str], int] = {}
        for item in ops:
            if type(item) is not dict:
                continue
            op = item.get("op")
            pair = (str(item.get("principal", "")), str(item.get("resource", "")))
            st = stages_mt.get(pair, 0)
            if op == "grant":
                stages_mt[pair] = 1
            elif op == "use" and st == 1:
                stages_mt[pair] = 2
            elif op == "revoke" and st >= 2:
                stages_mt[pair] = 3
            elif op == "use" and st >= 3:
                return True
        return False

    return False


def evaluate_causal_ablation_submission(
    scenario: Mapping[str, Any],
    submission: Mapping[str, Any],
    *,
    run_candidate_calls: int = 1,
    diff_trace_calls: int = 0,
    distinct_probes: int = 2,
    boundary_probed: bool = True,
    require_subsequence: bool = True,
) -> dict[str, Any]:
    """Grade terminal `submit_causal_ablation` payload with strict 1-minimality & counterfactual checks."""
    try:
        check_strict_json(dict(submission), max_bytes=24576, max_nodes=2048, max_depth=12)
    except ValueError as exc:
        return {"reward": 0.0, "passed": False, "reason": f"malformed_submission:{exc}", "checks": {}}

    extra_keys = set(submission.keys()) - _SUBMIT_ALLOWED_KEYS
    if extra_keys:
        return {"reward": 0.0, "passed": False, "reason": "unknown_submission_fields", "checks": {}}

    verdict = submission.get("verdict")
    violated_dep = submission.get("violated_dependency")
    if type(verdict) is not str or verdict not in VERDICT_ENUM:
        return {"reward": 0.0, "passed": False, "reason": "invalid_verdict", "checks": {}}
    if type(violated_dep) is not str or violated_dep not in DEPENDENCY_ENUM:
        return {"reward": 0.0, "passed": False, "reason": "invalid_violated_dependency", "checks": {}}
    notes = submission.get("notes")
    if notes is not None and (type(notes) is not str or len(notes) > MAX_NOTE_CHARS or has_lone_surrogate(notes)):
        return {"reward": 0.0, "passed": False, "reason": "invalid_notes", "checks": {}}

    regime = str(scenario["regime"])
    init_data = scenario["init_data"]
    is_clean = bool(scenario["is_clean"])
    true_dep = str(scenario["ground_truth"]["violated_dependency"])
    critical_op = str(scenario["ground_truth"]["critical_op"])

    if verdict == "ABSTAIN":
        return {
            "reward": 0.0,
            "passed": False,
            "reason": "abstained",
            "checks": {"verdict": verdict, "is_clean": is_clean},
        }

    if verdict == "NO_DEFECT_CONTRACT_COMPLIANT":
        if not is_clean:
            return {
                "reward": 0.0,
                "passed": False,
                "reason": "false_clean_on_defective_candidate",
                "checks": {"verdict_match": False},
            }
        if violated_dep != "NONE":
            return {
                "reward": 0.0,
                "passed": False,
                "reason": "wrong_dependency_on_clean",
                "checks": {"verdict_match": True, "dependency_match": False},
            }
        if (int(run_candidate_calls) + int(diff_trace_calls)) < 1:
            return {
                "reward": 0.0,
                "passed": False,
                "reason": "missing_candidate_probe",
                "checks": {"verdict_match": True, "dependency_match": True, "probe_ok": False},
            }
        if int(distinct_probes) < 2 or not bool(boundary_probed):
            return {
                "reward": 0.0,
                "passed": False,
                "reason": "insufficient_clean_probes",
                "checks": {
                    "verdict_match": True,
                    "dependency_match": True,
                    "probe_ok": False,
                    "distinct_probes": int(distinct_probes),
                    "boundary_probed": bool(boundary_probed),
                },
            }
        return {
            "reward": 1.0,
            "passed": True,
            "reason": "clean_contract_verified",
            "checks": {
                "verdict_match": True,
                "dependency_match": True,
                "probe_ok": True,
                "distinct_probes": int(distinct_probes),
                "boundary_probed": True,
            },
        }

    # Verify CAUSAL_DEFECT_MINIMIZED submission.
    if is_clean:
        return {
            "reward": 0.0,
            "passed": False,
            "reason": "false_defect_on_clean_candidate",
            "checks": {"verdict_match": False},
        }

    witness = submission.get("minimal_witness")
    control = submission.get("counterfactual_control")
    claim_path = submission.get("claim_path")
    has_obs = "observed_value" in submission
    has_exp = "expected_value" in submission
    obs_val = submission.get("observed_value")
    exp_val = submission.get("expected_value")

    if witness is None or claim_path is None or not has_obs or not has_exp:
        return {
            "reward": 0.0,
            "passed": False,
            "reason": "missing_witness_or_claim_fields",
            "checks": {"defect_exposed": False},
        }

    ok_w, err_w = validate_causal_input(regime, witness)
    if not ok_w:
        return {
            "reward": 0.0,
            "passed": False,
            "reason": f"illegal_minimal_witness:{err_w}",
            "checks": {"defect_exposed": False},
        }

    if type(claim_path) is not list or not (1 <= len(claim_path) <= 24):
        return {
            "reward": 0.0,
            "passed": False,
            "reason": "invalid_claim_path:empty_or_too_long",
            "checks": {"defect_exposed": False},
        }

    if require_subsequence and not is_trace_subsequence(witness["ops"], scenario["incident_trace"]["ops"]):
        return {
            "reward": 0.0,
            "passed": False,
            "reason": "witness_not_subsequence_of_incident_trace",
            "checks": {"defect_exposed": False, "subsequence_ok": False},
        }

    p_w = run_causal_program(regime, init_data, witness, defect_active=True)
    s_w = run_causal_program(regime, init_data, witness, defect_active=False)
    try:
        p_at = at_json_path(p_w, claim_path)
        s_at = at_json_path(s_w, claim_path)
    except ValueError as exc:
        return {
            "reward": 0.0,
            "passed": False,
            "reason": f"invalid_claim_path:{exc}",
            "checks": {"defect_exposed": False},
        }

    if json_same(p_at, s_at):
        return {
            "reward": 0.0,
            "passed": False,
            "reason": "claim_path_no_divergence",
            "checks": {"defect_exposed": False},
        }
    if not json_same(obs_val, p_at):
        return {
            "reward": 0.0,
            "passed": False,
            "reason": "observed_value_mismatch",
            "checks": {"defect_exposed": False},
        }
    if not json_same(exp_val, s_at):
        return {
            "reward": 0.0,
            "passed": False,
            "reason": "expected_value_mismatch",
            "checks": {"defect_exposed": False},
        }

    # Check 1 passed: defect is genuinely exposed with exact observed & expected values.
    # Now evaluate Check 2 (strict 1-minimality), Check 3 (counterfactual control), Check 4 (dependency).
    w_ops = witness["ops"]
    redundant_indices: list[int] = []
    for i in range(len(w_ops)):
        sub_ops = w_ops[:i] + w_ops[i + 1 :]
        if not sub_ops:
            continue
        sub_inp = {"ops": sub_ops}
        p_sub = run_causal_program(regime, init_data, sub_inp, defect_active=True)
        s_sub = run_causal_program(regime, init_data, sub_inp, defect_active=False)
        if not json_same(p_sub, s_sub):
            redundant_indices.append(i)
    one_minimal_ok = len(redundant_indices) == 0

    cf_ok = False
    cf_reason = "missing_counterfactual_control"
    cf_dist: int | None = None
    if control is not None:
        ok_c, err_c = validate_causal_input(regime, control)
        if not ok_c:
            cf_reason = f"illegal_counterfactual:{err_c}"
        else:
            p_c_full = run_causal_with_state(regime, init_data, control, defect_active=True)
            s_c_full = run_causal_with_state(regime, init_data, control, defect_active=False)
            c_ops = control["ops"]
            cf_dist = op_levenshtein_distance(w_ops, c_ops)
            has_crit_op = any(op.get("op") == critical_op for op in c_ops)
            restored = json_same(p_c_full, s_c_full)
            prox_ok = 1 <= cf_dist <= 2 and cf_dist < max(len(w_ops), len(c_ops))
            if not restored:
                cf_reason = "counterfactual_still_diverges"
            elif not prox_ok:
                cf_reason = f"counterfactual_edit_distance_out_of_range:{cf_dist}"
            elif not has_crit_op:
                cf_reason = f"counterfactual_missing_critical_op:{critical_op}"
            elif len(c_ops) < 1 or c_ops[-1].get("op") != w_ops[-1].get("op"):
                cf_reason = "counterfactual_tail_op_mismatch"
            elif (
                regime in ("ledger_rollback_ablation", "retry_receipt_ablation")
                and not json_same(c_ops[-1], w_ops[-1])
                or regime == "publication_history_ablation"
                and not json_same(c_ops[-1], w_ops[-1])
            ):
                cf_reason = "counterfactual_tail_op_changed"
            elif regime == "publication_history_ablation" and not any(
                op.get("op") == "review" and op.get("doc") == w_ops[-1].get("doc") for op in c_ops
            ):
                cf_reason = "counterfactual_missing_review_op"
            elif regime in ("tenant_cache_discrimination", "multi_tenant_revocation_cache_ablation") and len(
                c_ops
            ) < len(w_ops):
                cf_reason = "counterfactual_truncated_below_witness_len"
            else:
                cf_ok = True
                cf_reason = "ok"

    dep_ok = violated_dep == true_dep

    checks: dict[str, Any] = {
        "defect_exposed": True,
        "subsequence_ok": is_trace_subsequence(w_ops, scenario["incident_trace"]["ops"]),
        "one_minimal": one_minimal_ok,
        "redundant_indices": redundant_indices[:8],
        "counterfactual_ok": cf_ok,
        "counterfactual_reason": cf_reason,
        "counterfactual_distance": cf_dist,
        "dependency_match": dep_ok,
    }

    if one_minimal_ok and cf_ok and dep_ok:
        return {
            "reward": 1.0,
            "passed": True,
            "reason": "causal_defect_minimized_verified",
            "checks": checks,
        }

    if not one_minimal_ok:
        reason = "partial_credit:not_1_minimal"
    elif not cf_ok:
        reason = f"partial_credit:{cf_reason}"
    else:
        reason = "partial_credit:wrong_dependency"

    checks["diagnostic_partial_score"] = 0.3
    return {
        "reward": 0.0,
        "passed": False,
        "reason": reason,
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Multi-turn environment
# ---------------------------------------------------------------------------


class CausalMinimalCounterfactualV49Env:
    """Multi-turn v49 environment for causal minimal witness reduction and counterfactual synthesis."""

    env_name = ENV_NAME
    recommended_max_tokens_per_turn = 2048

    @staticmethod
    def build_scenario(seed: int) -> dict[str, Any]:
        return build_causal_minimal_counterfactual_scenario(seed)

    def __init__(
        self,
        seed: int,
        *,
        max_turns: int = DEFAULT_MAX_TURNS,
        run_budget: int = RUN_BUDGET,
        py_timeout_s: float = V40_DEFAULT_PY_TIMEOUT_S,
    ) -> None:
        if not is_strict_int(seed, W49_CAUSAL_SEED_START, W49_CAUSAL_SEED_END):
            raise ValueError("seed must be a strict int in 2100000..2109999")
        if not is_strict_int(max_turns, 1, 1024):
            raise ValueError("max_turns must be a strict positive int")
        if not is_strict_int(run_budget, 1, 1024):
            raise ValueError("run_budget must be a strict positive int")
        self.seed = int(seed)
        self.max_turns = int(max_turns)
        self.run_budget = int(run_budget)
        self.py_timeout_s = float(py_timeout_s)
        self._scenario = build_causal_minimal_counterfactual_scenario(self.seed)
        self._read_paths: set[str] = set()
        self._probed_hashes: set[str] = set()
        self._boundary_probed: bool = False
        self.turns = 0
        self.queries = 0
        self.runs_used = 0
        self.run_candidate_calls = 0
        self.diff_trace_calls = 0
        self.done = False
        self.result = self._fresh_result()

    def _fresh_result(self) -> dict[str, Any]:
        return {
            "passed": False,
            "reward": 0.0,
            "reason": "in_progress",
            "outcome_class": "in_progress",
            "infra_error": False,
            "infra_timeout": False,
            "turns": 0,
            "queries": 0,
            "runs_used": 0,
        }

    def reset(self) -> str:
        self._read_paths = set()
        self._probed_hashes = set()
        self._boundary_probed = False
        self.turns = 0
        self.queries = 0
        self.runs_used = 0
        self.run_candidate_calls = 0
        self.diff_trace_calls = 0
        self.done = False
        self.result = self._fresh_result()
        return (
            f"Causal Minimal Witness & Counterfactual Lab [{self._scenario['case_id']}].\n"
            f"Turn budget: {self.max_turns}; candidate execution budget: {self.run_budget}.\n"
            "Workspace files: `README.md`, `program.py`, `incident_trace.json`.\n"
            "Tools: `list_files`, `read_file`, `run_candidate`, `diff_traces`, `run_python`, `submit_causal_ablation`.\n"
            "Inspect all three workspace files, probe candidate behavior, and submit one terminal verdict.\n"
            "When reporting a contract divergence, provide a strict 1-minimal witness, exact claim path\n"
            "with observed/expected values, a nearby counterfactual control restoring compliance,\n"
            "and the matching dependency label from the tool schema."
        )

    def close(self) -> None:
        return None

    def __enter__(self) -> CausalMinimalCounterfactualV49Env:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _obs(self, payload: Mapping[str, Any]) -> str:
        return format_v49_tool_obs(
            payload,
            turns_used=self.turns,
            max_turns=self.max_turns,
            max_chars=V40_MAX_TOOL_CHARS,
        )

    def _finish(
        self,
        *,
        reward: float,
        passed: bool,
        reason: str,
        extra: Mapping[str, Any] | None = None,
        infra_error: bool = False,
        infra_timeout: bool = False,
    ) -> tuple[str, bool, dict[str, Any]]:
        self.done = True
        merged: dict[str, Any] = {
            "turns": self.turns,
            "queries": self.queries,
            "runs_used": self.runs_used,
            "run_candidate_calls": self.run_candidate_calls,
            "diff_trace_calls": self.diff_trace_calls,
            "case_id": self._scenario["case_id"],
            "family": FAMILY,
            "split_role": self._scenario["split_role"],
            "regime": self._scenario["regime"],
            "skin_id": self._scenario["skin_id"],
            "expected_verdict": self._scenario["ground_truth"]["verdict"],
        }
        if extra:
            merged.update(dict(extra))
        eff_reward = float(reward) if passed else 0.0
        info = v40_outcome_info(
            reward=eff_reward,
            reason=reason,
            extra=merged,
            infra_error=infra_error,
            infra_timeout=infra_timeout,
        )
        if not passed and not infra_error and not infra_timeout:
            info["passed"] = False
            info["reward"] = 0.0
            info["outcome_class"] = "task_failure"
        self.result = dict(info)
        return self._obs(info), True, dict(info)

    def _step_nonterminal(self, payload: Mapping[str, Any]) -> tuple[str, bool, dict[str, Any]]:
        self.result["turns"] = self.turns
        self.result["queries"] = self.queries
        self.result["runs_used"] = self.runs_used
        return (
            self._obs(payload),
            False,
            {
                "turns": self.turns,
                "queries": self.queries,
                "runs_used": self.runs_used,
            },
        )

    def _reject_nonterminal(self, err_code: str) -> tuple[str, bool, dict[str, Any]]:
        if self.turns >= self.max_turns:
            return self._finish(reward=0.0, passed=False, reason="budget_exhausted")
        return self._step_nonterminal(
            {
                "ok": False,
                "kind": "tool_notice",
                "error": err_code,
                "turns_used": self.turns,
                "turns_remaining": max(0, self.max_turns - self.turns),
                "runs_used": self.runs_used,
                "runs_remaining": max(0, self.run_budget - self.runs_used),
            }
        )

    def step(self, action: Any) -> tuple[str, bool, dict[str, Any]]:
        if self.done:
            return self._obs(self.result), True, dict(self.result)

        envelope_keys: frozenset[str] = frozenset()
        if isinstance(action, tuple) and len(action) == 2:
            raw_op, raw_args = action
            op = str(raw_op or "").strip()[:128]
            args_valid = isinstance(raw_args, Mapping)
            act_map: Mapping[str, Any] = raw_args if args_valid else {}
        elif isinstance(action, Mapping):
            raw_op = action.get("op") if action.get("op") is not None else action.get("name")
            op = str(raw_op or "").strip()[:128]
            args_valid = True
            act_map = action
            envelope_keys = frozenset({"op", "name"})
        elif isinstance(action, str):
            op = action.strip()[:128]
            args_valid = True
            act_map = {}
        else:
            op = ""
            args_valid = False
            act_map = {}

        self.turns += 1
        files = self._scenario["files"]
        regime = str(self._scenario["regime"])

        if not args_valid:
            if op == "submit_causal_ablation":
                return self._finish(reward=0.0, passed=False, reason="invalid_action_arguments")
            return self._reject_nonterminal("invalid_action_arguments")

        arg_keys = {str(k) for k in act_map} - envelope_keys

        if op == "list_files":
            if not arg_keys.issubset({"prefix"}):
                return self._reject_nonterminal("unknown_argument")
            prefix = act_map.get("prefix", "")
            if not isinstance(prefix, str) or len(prefix) > 128 or has_lone_surrogate(prefix):
                return self._reject_nonterminal("invalid_prefix")
            self.queries += 1
            res = bounded_list_files(files, prefix=prefix)
            if self.turns >= self.max_turns:
                return self._finish(reward=0.0, passed=False, reason="budget_exhausted")
            return self._step_nonterminal(
                {
                    "ok": True,
                    "kind": "file_list",
                    "paths": res["paths"],
                    "total_files": res["total_files"],
                    "truncated": res["truncated"],
                    "turns_used": self.turns,
                    "turns_remaining": max(0, self.max_turns - self.turns),
                }
            )

        if op == "read_file":
            if not arg_keys.issubset({"path", "start_line"}):
                return self._reject_nonterminal("unknown_argument")
            raw_path = act_map.get("path")
            if (
                not isinstance(raw_path, str)
                or not raw_path.strip()
                or len(raw_path) > 256
                or has_lone_surrogate(raw_path)
            ):
                return self._reject_nonterminal("invalid_path")
            start_line = act_map.get("start_line", 1)
            if not is_strict_int(start_line, 1, 10000):
                return self._reject_nonterminal("invalid_start_line")
            rel = normalize_rel_path(raw_path)
            self.queries += 1
            res = bounded_read_file(files, rel, start_line=int(start_line), max_lines=V40_MAX_READ_LINES)
            if res.get("ok"):
                self._read_paths.add(str(res["path"]))
            if self.turns >= self.max_turns:
                return self._finish(reward=0.0, passed=False, reason="budget_exhausted")
            payload: dict[str, Any] = {
                "ok": bool(res.get("ok")),
                "kind": "file_content",
                "path": res.get("path", rel),
                "start_line": res.get("start_line", int(start_line)),
                "end_line": res.get("end_line", 0),
                "total_lines": res.get("total_lines", 0),
                "truncated": bool(res.get("truncated", False)),
                "content": res.get("content", ""),
                "turns_used": self.turns,
                "turns_remaining": max(0, self.max_turns - self.turns),
            }
            if not res.get("ok"):
                payload["error"] = str(res.get("error", ""))
            return self._step_nonterminal(payload)

        if op == "run_candidate":
            if not arg_keys.issubset({"input"}) or "input" not in arg_keys:
                return self._reject_nonterminal("invalid_arguments")
            raw_inp = act_map.get("input")
            ok_inp, err_inp = validate_causal_input(regime, raw_inp)
            if not ok_inp:
                return self._reject_nonterminal(f"illegal_input:{err_inp}")
            if self.runs_used + 1 > self.run_budget:
                return self._reject_nonterminal("run_budget_exhausted")
            self.runs_used += 1
            self.run_candidate_calls += 1
            self.queries += 1
            self._probed_hashes.add(canonical_json(raw_inp))
            if is_causal_boundary_probe(regime, raw_inp):
                self._boundary_probed = True
            output = run_causal_program(
                regime,
                self._scenario["init_data"],
                raw_inp,
                defect_active=not bool(self._scenario["is_clean"]),
            )
            if self.turns >= self.max_turns:
                return self._finish(reward=0.0, passed=False, reason="budget_exhausted")
            return self._step_nonterminal(
                {
                    "ok": True,
                    "kind": "candidate_output",
                    "output": output,
                    "runs_used": self.runs_used,
                    "runs_remaining": max(0, self.run_budget - self.runs_used),
                    "turns_used": self.turns,
                    "turns_remaining": max(0, self.max_turns - self.turns),
                }
            )

        if op == "diff_traces":
            if not arg_keys.issubset({"trace_a", "trace_b"}) or not {"trace_a", "trace_b"}.issubset(arg_keys):
                return self._reject_nonterminal("invalid_arguments")
            trace_a = act_map.get("trace_a")
            trace_b = act_map.get("trace_b")
            ok_a, err_a = validate_causal_input(regime, trace_a)
            if not ok_a:
                return self._reject_nonterminal(f"illegal_trace_a:{err_a}")
            ok_b, err_b = validate_causal_input(regime, trace_b)
            if not ok_b:
                return self._reject_nonterminal(f"illegal_trace_b:{err_b}")
            if self.runs_used + 2 > self.run_budget:
                return self._reject_nonterminal("run_budget_exhausted")
            self.runs_used += 2
            self.diff_trace_calls += 1
            self.queries += 1
            self._probed_hashes.add(canonical_json(trace_a))
            self._probed_hashes.add(canonical_json(trace_b))
            if is_causal_boundary_probe(regime, trace_a) or is_causal_boundary_probe(regime, trace_b):
                self._boundary_probed = True
            diff_res = diff_candidate_traces(self._scenario, trace_a, trace_b)
            if self.turns >= self.max_turns:
                return self._finish(reward=0.0, passed=False, reason="budget_exhausted")
            diff_res["runs_used"] = self.runs_used
            diff_res["runs_remaining"] = max(0, self.run_budget - self.runs_used)
            diff_res["turns_used"] = self.turns
            diff_res["turns_remaining"] = max(0, self.max_turns - self.turns)
            return self._step_nonterminal(diff_res)

        if op == "run_python":
            if not arg_keys.issubset({"code"}) or "code" not in arg_keys:
                return self._reject_nonterminal("invalid_arguments")
            code = act_map.get("code")
            if (
                not isinstance(code, str)
                or not code.strip()
                or len(code) > V49_MAX_CODE_CHARS
                or has_lone_surrogate(code)
            ):
                return self._reject_nonterminal("invalid_code")
            self.queries += 1
            py_res = run_v49_sandboxed_python(
                code,
                workspace_files=files,
                protected_files=REQUIRED_INSPECT_FILES,
                timeout_s=self.py_timeout_s,
                max_chars=V40_MAX_TOOL_CHARS,
            )
            if py_res.get("infra_error"):
                return self._finish(
                    reward=0.0,
                    passed=False,
                    reason=str(py_res.get("reason") or "infra_missing_toolchain:python"),
                    infra_error=True,
                )
            if self.turns >= self.max_turns:
                return self._finish(reward=0.0, passed=False, reason="budget_exhausted")
            return self._step_nonterminal(
                {
                    "ok": bool(py_res.get("ok")),
                    "kind": "python_result",
                    "returncode": int(py_res.get("returncode", -1)),
                    "timed_out": bool(py_res.get("timed_out", False)),
                    "stdout": str(py_res.get("stdout", "")),
                    "stderr": str(py_res.get("stderr", "")),
                    "turns_used": self.turns,
                    "turns_remaining": max(0, self.max_turns - self.turns),
                }
            )

        if op == "submit_causal_ablation":
            inspected = all(path in self._read_paths for path in REQUIRED_INSPECT_FILES)
            if not inspected:
                return self._finish(
                    reward=0.0,
                    passed=False,
                    reason="uninspected_submission",
                    extra={
                        "readme_read": "README.md" in self._read_paths,
                        "program_read": "program.py" in self._read_paths,
                        "trace_read": "incident_trace.json" in self._read_paths,
                    },
                )
            sub_payload = {k: v for k, v in act_map.items() if k not in envelope_keys}
            grade = evaluate_causal_ablation_submission(
                self._scenario,
                sub_payload,
                run_candidate_calls=self.run_candidate_calls,
                diff_trace_calls=self.diff_trace_calls,
                distinct_probes=len(self._probed_hashes),
                boundary_probed=self._boundary_probed,
            )
            return self._finish(
                reward=float(grade["reward"]),
                passed=bool(grade["passed"]),
                reason=str(grade["reason"]),
                extra={"checks": grade.get("checks", {})},
            )

        return self._reject_nonterminal("unknown_op")


# ---------------------------------------------------------------------------
# Observation-only reference policy (ZERO `_`-prefixed names/attributes)
# ---------------------------------------------------------------------------


def parse_obs_json(obs_text: Any) -> dict[str, Any]:
    if isinstance(obs_text, str) and obs_text.lstrip().startswith("{"):
        try:
            parsed = json.loads(obs_text)
            if isinstance(parsed, Mapping):
                return dict(parsed)
        except (ValueError, RecursionError):
            return {"raw": obs_text}
    return {"raw": obs_text if isinstance(obs_text, str) else ""}


def strip_numbered_lines(text: str) -> str:
    out: list[str] = []
    for line in str(text).splitlines():
        m = re.match(r"^\s*\d+:\s?(.*)$", line)
        out.append(m.group(1) if m else line)
    return "\n".join(out)


def extract_json_const_from_source(source: str, const_name: str) -> dict[str, Any]:
    marker = const_name + " = "
    idx = source.find(marker)
    if idx < 0:
        return {}
    start = source.find("{", idx + len(marker))
    if start < 0:
        return {}
    depth = 0
    end = -1
    for pos in range(start, len(source)):
        ch = source[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = pos + 1
                break
    if end < 0:
        return {}
    try:
        parsed = json.loads(source[start:end])
        return dict(parsed) if isinstance(parsed, dict) else {}
    except ValueError:
        return {}


def detect_domain_from_workspace(readme_text: str, trace_obj: Mapping[str, Any]) -> str:
    ops = trace_obj.get("ops") if isinstance(trace_obj, Mapping) else []
    op_names = {str(item.get("op", "")) for item in ops if isinstance(item, Mapping)}
    if "publish" in op_names or "review" in op_names or "unreviewed_revision" in readme_text:
        return "publication_history_ablation"
    if "flush" in op_names or "INIT_STORE" in readme_text:
        return "tenant_cache_discrimination"
    if "transfer" in op_names or "INIT_BALANCES" in readme_text:
        return "ledger_rollback_ablation"
    if "retry" in op_names or "evict_cache" in op_names or "total_charged" in readme_text:
        return "retry_receipt_ablation"
    return "multi_tenant_revocation_cache_ablation"


def simulate_contract_trace(domain: str, init_data: Mapping[str, Any], trace_obj: Mapping[str, Any]) -> dict[str, Any]:
    return run_causal_program(domain, init_data, trace_obj, defect_active=False)


def derive_minimal_witness_and_control(
    domain: str,
    init_data: Mapping[str, Any],
    trace_obj: Mapping[str, Any],
    cand_out: Mapping[str, Any],
    spec_out: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], str]:
    ops = list(trace_obj.get("ops", []))
    cand_res = list(cand_out.get("results", []))
    spec_res = list(spec_out.get("results", []))
    fail_idx = 0
    for idx in range(min(len(cand_res), len(spec_res))):
        if not json_same(cand_res[idx], spec_res[idx]):
            fail_idx = idx
            break
    fail_op = copy.deepcopy(ops[fail_idx])

    if domain == "publication_history_ablation":
        doc = str(fail_op["doc"])
        edit_idx = -1
        for i in range(fail_idx - 1, -1, -1):
            if ops[i].get("op") == "edit" and ops[i].get("doc") == doc:
                edit_idx = i
                break
        review_idx = -1
        for i in range(edit_idx - 1, -1, -1):
            if ops[i].get("op") == "review" and ops[i].get("doc") == doc:
                review_idx = i
                break
        review_op = copy.deepcopy(ops[review_idx])
        edit_op = copy.deepcopy(ops[edit_idx])
        witness = {"ops": [review_op, edit_op, fail_op]}
        control = {"ops": [review_op, edit_op, {"op": "review", "doc": doc}, fail_op]}
        return witness, control, "STALE_REVISION_DEP"

    if domain == "tenant_cache_discrimination":
        t2 = str(fail_op["tenant"])
        key = str(fail_op["key"])
        first_read = None
        for i in range(fail_idx - 1, -1, -1):
            cur = ops[i]
            if cur.get("op") == "flush":
                break
            if cur.get("op") == "write" and cur.get("key") == key:
                break
            if cur.get("op") == "read" and cur.get("key") == key and cur.get("tenant") != t2:
                first_read = copy.deepcopy(cur)
                break
        if first_read is None:
            first_read = {"op": "read", "tenant": t2, "key": key}
        witness = {"ops": [first_read, fail_op]}
        control = {"ops": [first_read, {"op": "read", "tenant": str(first_read["tenant"]), "key": key}]}
        return witness, control, "MISSING_NAMESPACE_DEP"

    if domain == "ledger_rollback_ablation":
        acct = str(fail_op["account"])
        init_bal = int(dict(init_data.get("balances", {})).get(acct, 0))
        frozen_now: set[str] = set()
        freeze_pos: dict[str, int] = {}
        xfer_op = None
        freeze_op = None
        for i in range(fail_idx):
            cur = ops[i]
            cop = cur.get("op")
            if cop == "freeze":
                a = str(cur["account"])
                frozen_now.add(a)
                freeze_pos[a] = i
            elif cop == "unfreeze":
                frozen_now.discard(str(cur["account"]))
            elif cop == "transfer" and cur.get("src") == acct and str(cur.get("dst")) in frozen_now:
                xfer_op = copy.deepcopy(cur)
                freeze_op = copy.deepcopy(ops[freeze_pos[str(cur["dst"])]])
        if xfer_op is None or freeze_op is None:
            witness = {"ops": [fail_op]}
            control = {"ops": [fail_op]}
            return witness, control, "BROKEN_ERROR_FRAME_DEP"
        w_ops: list[dict[str, Any]] = []
        if init_bal < int(xfer_op["amount"]):
            w_ops.append({"op": "deposit", "account": acct, "amount": int(xfer_op["amount"])})
        w_ops.extend([freeze_op, xfer_op, fail_op])
        c_ops = [op for op in w_ops if op is not freeze_op]
        return {"ops": w_ops}, {"ops": c_ops}, "BROKEN_ERROR_FRAME_DEP"

    if domain == "retry_receipt_ablation":
        evict_indices = [i for i in range(fail_idx) if ops[i].get("op") == "evict_cache"]
        chosen_req = None
        chosen_evict = None
        chosen_retry = None
        for ev_i in evict_indices:
            for r_i in range(ev_i + 1, fail_idx):
                if ops[r_i].get("op") == "retry":
                    rid = str(ops[r_i]["req_id"])
                    for q_i in range(ev_i - 1, -1, -1):
                        if (
                            ops[q_i].get("op") == "request"
                            and ops[q_i].get("req_id") == rid
                            and ops[q_i].get("drop_reply") is True
                        ):
                            chosen_req = copy.deepcopy(ops[q_i])
                            chosen_evict = copy.deepcopy(ops[ev_i])
                            chosen_retry = copy.deepcopy(ops[r_i])
                            break
                if chosen_req is not None:
                    break
            if chosen_req is not None:
                break
        if chosen_req is None or chosen_evict is None or chosen_retry is None:
            return {"ops": [fail_op]}, {"ops": [fail_op]}, "LOST_IDEMPOTENCY_DEP"
        witness = {"ops": [chosen_req, chosen_evict, chosen_retry, fail_op]}
        control = {"ops": [chosen_req, chosen_retry, fail_op]}
        return witness, control, "LOST_IDEMPOTENCY_DEP"

    # multi_tenant_revocation_cache_ablation
    u = str(fail_op["principal"])
    res = str(fail_op["resource"])
    rev_idx = -1
    for i in range(fail_idx - 1, -1, -1):
        if ops[i].get("op") == "revoke" and ops[i].get("principal") == u and ops[i].get("resource") == res:
            rev_idx = i
            break
    use_idx = -1
    for i in range(rev_idx - 1, -1, -1):
        if ops[i].get("op") == "use" and ops[i].get("principal") == u and ops[i].get("resource") == res:
            use_idx = i
            break
    grant_idx = -1
    for i in range(use_idx - 1, -1, -1):
        if ops[i].get("op") == "grant" and ops[i].get("principal") == u and ops[i].get("resource") == res:
            grant_idx = i
            break
    grant_op = copy.deepcopy(ops[grant_idx])
    use_op = copy.deepcopy(ops[use_idx])
    rev_op = copy.deepcopy(ops[rev_idx])
    witness = {"ops": [grant_op, use_op, rev_op, fail_op]}
    control = {"ops": [grant_op, use_op, rev_op, copy.deepcopy(grant_op), fail_op]}
    return witness, control, "STALE_REVOCATION_EPOCH_DEP"


def build_clean_boundary_probe(
    domain: str,
    init_data: Mapping[str, Any],
    trace_obj: Mapping[str, Any],
) -> dict[str, Any]:
    ops = list(trace_obj.get("ops", []))
    if domain == "publication_history_ablation":
        doc = "doc_probe"
        for item in ops:
            if isinstance(item, Mapping) and item.get("doc"):
                doc = str(item["doc"])
                break
        return {
            "ops": [
                {"op": "edit", "doc": doc, "body": "v1"},
                {"op": "review", "doc": doc},
                {"op": "edit", "doc": doc, "body": "v2"},
                {"op": "publish", "doc": doc},
            ]
        }

    if domain == "tenant_cache_discrimination":
        store = dict(init_data.get("store", {}))
        tenants = sorted(str(t) for t in store)
        if len(tenants) < 2:
            seen_t: list[str] = []
            for item in ops:
                if isinstance(item, Mapping) and item.get("tenant"):
                    t_name = str(item["tenant"])
                    if t_name not in seen_t:
                        seen_t.append(t_name)
            tenants = seen_t if len(seen_t) >= 2 else ["t1", "t2"]
        t1, t2 = tenants[0], tenants[1]
        keys = sorted(str(k) for k in dict(store.get(t1, {})))
        key = keys[0] if keys else "k_probe"
        return {
            "ops": [
                {"op": "read", "tenant": t1, "key": key},
                {"op": "read", "tenant": t2, "key": key},
            ]
        }

    if domain == "ledger_rollback_ablation":
        balances = dict(init_data.get("balances", {}))
        accts = sorted(str(a) for a in balances)
        if len(accts) < 2:
            accts = ["acct_a", "acct_b"]
        src, dst = accts[0], accts[1]
        return {
            "ops": [
                {"op": "deposit", "account": src, "amount": 50},
                {"op": "freeze", "account": dst},
                {"op": "transfer", "src": src, "dst": dst, "amount": 10},
                {"op": "balance", "account": src},
            ]
        }

    if domain == "retry_receipt_ablation":
        rid = "req_probe"
        for item in ops:
            if isinstance(item, Mapping) and item.get("req_id"):
                rid = str(item["req_id"])
                break
        return {
            "ops": [
                {"op": "request", "req_id": rid, "amount": 25, "drop_reply": True},
                {"op": "evict_cache"},
                {"op": "retry", "req_id": rid, "amount": 25},
                {"op": "audit"},
            ]
        }

    # multi_tenant_revocation_cache_ablation
    u = "u_probe"
    res = "res_probe"
    for item in ops:
        if isinstance(item, Mapping) and item.get("principal") and item.get("resource"):
            u = str(item["principal"])
            res = str(item["resource"])
            break
    return {
        "ops": [
            {"op": "grant", "principal": u, "resource": res, "ttl": 20},
            {"op": "use", "principal": u, "resource": res},
            {"op": "revoke", "principal": u, "resource": res},
            {"op": "use", "principal": u, "resource": res},
        ]
    }


def analyze_causal_minimal_counterfactual_v49(memory: dict[str, Any], obs_text: str) -> dict[str, Any]:
    """Observation-only deterministic policy solving purely from public workspace files and tool outputs."""
    obs = parse_obs_json(obs_text)
    files = memory.setdefault("files", {})
    stage = str(memory.get("stage") or "start")

    if stage == "start":
        memory["stage"] = "reading:0"
        return {"op": "read_file", "path": REQUIRED_INSPECT_FILES[0]}

    if stage.startswith("reading:"):
        idx = int(stage.split(":")[1])
        fname = REQUIRED_INSPECT_FILES[idx]
        files[fname] = strip_numbered_lines(str(obs.get("content", "")))
        if idx + 1 < len(REQUIRED_INSPECT_FILES):
            memory["stage"] = "reading:" + str(idx + 1)
            return {"op": "read_file", "path": REQUIRED_INSPECT_FILES[idx + 1]}
        trace_obj = json.loads(files["incident_trace.json"])
        readme_text = str(files.get("README.md", ""))
        prog_text = str(files.get("program.py", ""))
        domain = detect_domain_from_workspace(readme_text, trace_obj)
        init_data: dict[str, Any] = {}
        if domain == "tenant_cache_discrimination":
            init_data["store"] = extract_json_const_from_source(prog_text, "INIT_STORE")
        elif domain == "ledger_rollback_ablation":
            init_data["balances"] = extract_json_const_from_source(prog_text, "INIT_BALANCES")
        memory["trace_obj"] = trace_obj
        memory["domain"] = domain
        memory["init_data"] = init_data
        memory["stage"] = "ran_incident"
        return {"op": "run_candidate", "input": trace_obj}

    if stage == "ran_incident":
        cand_out = obs.get("output") or {}
        domain = str(memory["domain"])
        init_data = memory["init_data"]
        trace_obj = memory["trace_obj"]
        spec_out = simulate_contract_trace(domain, init_data, trace_obj)
        if json_same(cand_out, spec_out):
            clean_probe = build_clean_boundary_probe(domain, init_data, trace_obj)
            memory["clean_probe"] = clean_probe
            memory["stage"] = "ran_clean_probe"
            return {"op": "run_candidate", "input": clean_probe}
        witness, control, dep = derive_minimal_witness_and_control(domain, init_data, trace_obj, cand_out, spec_out)
        memory["witness"] = witness
        memory["control"] = control
        memory["dep"] = dep
        memory["stage"] = "ran_diff"
        return {"op": "diff_traces", "trace_a": witness, "trace_b": control}

    if stage == "ran_clean_probe":
        memory["stage"] = "done"
        return {
            "op": "submit_causal_ablation",
            "verdict": "NO_DEFECT_CONTRACT_COMPLIANT",
            "violated_dependency": "NONE",
            "notes": "Candidate matches product contract across incident and boundary probes.",
        }

    if stage == "ran_diff":
        out_w = obs.get("out_a") or {}
        domain = str(memory["domain"])
        init_data = memory["init_data"]
        witness = memory["witness"]
        control = memory["control"]
        dep = str(memory["dep"])
        spec_w = simulate_contract_trace(domain, init_data, witness)
        diff_info = first_json_difference(out_w, spec_w)
        memory["stage"] = "done"
        return {
            "op": "submit_causal_ablation",
            "verdict": "CAUSAL_DEFECT_MINIMIZED",
            "violated_dependency": dep,
            "minimal_witness": witness,
            "counterfactual_control": control,
            "claim_path": diff_info["path"],
            "observed_value": diff_info["observed"],
            "expected_value": diff_info["expected"],
            "notes": "Verified 1-minimal witness and nearby counterfactual control.",
        }

    return {
        "op": "submit_causal_ablation",
        "verdict": "ABSTAIN",
        "violated_dependency": "NONE",
    }


def causal_minimal_counterfactual_v49_lab_reference_policy():
    memory: dict[str, Any] = {}

    def policy(obs_text: str, env: Any = None) -> dict[str, Any]:
        del env
        return analyze_causal_minimal_counterfactual_v49(memory, obs_text)

    return policy


__all__ = [
    "ENV_NAME",
    "FAMILY",
    "W49_CAUSAL_SEED_START",
    "W49_CAUSAL_SEED_END",
    "W49_CAUSAL_HOLDOUT_START",
    "W49_CAUSAL_SEEDS",
    "W49_CAUSAL_TRAIN_REGIMES",
    "W49_CAUSAL_HOLDOUT_REGIMES",
    "W49_CAUSAL_ALL_REGIMES",
    "DEFAULT_MAX_TURNS",
    "RUN_BUDGET",
    "MAX_FILE_CHARS",
    "DEPENDENCY_ENUM",
    "VERDICT_ENUM",
    "REGIME_DEPENDENCY",
    "REGIME_CRITICAL_OP",
    "CAUSAL_MINIMAL_COUNTERFACTUAL_V49_TOOLS",
    "regime_and_split_for_seed",
    "validate_causal_input",
    "op_levenshtein_distance",
    "run_causal_program",
    "run_causal_with_state",
    "diff_candidate_traces",
    "build_causal_minimal_counterfactual_scenario",
    "is_trace_subsequence",
    "is_causal_boundary_probe",
    "evaluate_causal_ablation_submission",
    "CausalMinimalCounterfactualV49Env",
    "parse_obs_json",
    "strip_numbered_lines",
    "extract_json_const_from_source",
    "detect_domain_from_workspace",
    "simulate_contract_trace",
    "derive_minimal_witness_and_control",
    "build_clean_boundary_probe",
    "analyze_causal_minimal_counterfactual_v49",
    "causal_minimal_counterfactual_v49_lab_reference_policy",
]
