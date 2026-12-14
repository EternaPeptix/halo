"""v49 Environment #3: Invariant & Metamorphic Relation DSL Lab
(`invariant_metamorphic_dsl_v49_lab`).

Implements the Section 6 Next-Generation Invariant & Metamorphic Relation Grader:
instead of only exhibiting a single witness input, the agent inspects the product
contract (`README.md`), candidate implementation (`program.py`), and DSL reference
(`DSL_SPEC.md`), probes `program.py`, infers the general behavioral invariant (or
metamorphic relation `P(T(x)) ~ P(x)`), expresses it as a restricted side-effect-free
JSON-AST DSL predicate, and determines whether `program.py` satisfies or violates it.

Four train regimes (seeds `2090000..2098999`, exact 25% clean twins = 2,250 / 9,000):
  1. `state_frame_invariant_dsl` — single-trace state-frame & conservation invariant
     over atomic balance/quota transfers.
  2. `temporal_dependency_invariant_dsl` — single-trace temporal ordering invariant
     over review-before-publish gates or monotonic epoch revocation.
  3. `metamorphic_isolation_dsl` — metamorphic relation over `(inp1, out1, inp2, out2)`
     with a documented input transform (`prepend_other_tenant_read` vs distractors).
  4. `representation_soundness_dsl` — single-trace biconditional soundness over
     modular+bounds admission predicates or SQL three-valued logic (3VL) under `NULL`.

One unseen `+9000` holdout regime (seeds `2099000..2099999`, exact 25% clean twins):
  5. `relational_idempotency_composition_dsl` — metamorphic relation verifying that
     replaying a request with the same `request_id` after intervening unrelated ops
     preserves committed effects and returns an identical receipt.

Host grading runs a 4-stage anti-cheat / anti-tautology / anti-overfit pipeline:
  1. DSL structural validation + mandatory output variable reference (`out` or `out1` & `out2`).
  2. Hidden clean soundness across `N = 20` diverse legal inputs on private spec `S` (100%).
  3. Hidden alpha-renamed / entity-permuted invariance across `N = 8` transformed inputs.
  4. Non-triviality against 3 hidden semantic contract-violating mutants (`M1`, `M2`, `M3`),
     plus (when defective) legal witness verification and `>= 6` hidden defect recall.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable, Mapping, Sequence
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
    check_strict_json,
    dsl_expr_uses_var,
    eval_dsl_expr,
    format_v49_tool_obs,
    has_lone_surrogate,
    is_strict_int,
    json_same,
    run_v49_sandboxed_python,
    v49_seed_rng,
    validate_dsl_expr,
)

ENV_NAME: str = "invariant_metamorphic_dsl_v49_lab"
FAMILY: str = "invariant_metamorphic_dsl"

W49_DSL_SEED_START: int = 2090000
W49_DSL_SEED_END: int = 2099999
W49_DSL_HOLDOUT_START: int = 2099000
W49_DSL_SEEDS: range = range(W49_DSL_SEED_START, W49_DSL_SEED_END + 1)

W49_DSL_TRAIN_REGIMES: tuple[str, ...] = (
    "state_frame_invariant_dsl",
    "temporal_dependency_invariant_dsl",
    "metamorphic_isolation_dsl",
    "representation_soundness_dsl",
)
W49_DSL_HOLDOUT_REGIMES: tuple[str, ...] = ("relational_idempotency_composition_dsl",)
W49_DSL_ALL_REGIMES: tuple[str, ...] = W49_DSL_TRAIN_REGIMES + W49_DSL_HOLDOUT_REGIMES

VERDICT_ENUM: tuple[str, ...] = (
    "CANDIDATE_VIOLATES_INVARIANT",
    "CANDIDATE_SATISFIES_INVARIANT",
    "ABSTAIN",
)

DEFAULT_MAX_TURNS: int = 16
PROBE_BUDGET: int = 12
MAX_FILE_CHARS: int = 2800
MAX_FILE_LINES: int = 100
MAX_SEED_BITS: int = 64
MAX_NOTE_CHARS: int = 512

CLEAN_SUITE_SIZE: int = 20
ALPHA_SUITE_SIZE: int = 8
DEFECT_SUITE_SIZE: int = 10
MIN_HIDDEN_DEFECT_RECALL: int = 6


# ---------------------------------------------------------------------------
# Strict JSON Tool Schemas (recursive additionalProperties: False)
# ---------------------------------------------------------------------------

INVARIANT_METAMORPHIC_DSL_V49_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List workspace-relative file paths in this audit lab.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prefix": {
                        "type": "string",
                        "description": "Optional path prefix filter.",
                    }
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read up to 100 numbered lines (capped at 3500 chars) from README.md, program.py, or DSL_SPEC.md.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace-relative file path (`README.md`, `program.py`, or `DSL_SPEC.md`).",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "1-indexed starting line number.",
                    },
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
            "description": (
                "Execute candidate `program.py` on a single legal JSON input matching README.md. "
                f"Counts against the {PROBE_BUDGET}-call probe budget."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "input": {
                        "type": ["object", "string"],
                        "description": "Legal input JSON object (or JSON-encoded object string) matching README.md.",
                    }
                },
                "required": ["input"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "test_dsl_predicate",
            "description": (
                "Validate a JSON-AST DSL predicate and evaluate it on 1..6 actor-chosen legal inputs "
                "against ONLY the candidate program `P` (never touches hidden suites or private spec). "
                f"Counts against the {PROBE_BUDGET}-call probe budget."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "predicate": {
                        "type": ["object", "boolean", "string"],
                        "description": "Restricted JSON-AST DSL predicate expression (or JSON-encoded string).",
                    },
                    "sample_inputs": {
                        "type": "array",
                        "items": {"type": ["object", "string"]},
                        "description": "List of 1..6 legal input JSON objects matching README.md.",
                    },
                    "transform_id": {
                        "type": ["string", "null"],
                        "description": "Required for metamorphic tasks: one transform name documented in README.md.",
                    },
                },
                "required": ["predicate", "sample_inputs"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": (
                "Run a short Python snippet in a hardened read-only sandbox mounted with the workspace files "
                "(`README.md`, `program.py`, `DSL_SPEC.md`)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": f"Python source code (<= {V49_MAX_CODE_CHARS} chars).",
                    }
                },
                "required": ["code"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_invariant_dsl",
            "description": (
                "Terminal submission of verdict, general JSON-AST DSL invariant/metamorphic predicate, "
                "optional metamorphic transform_id, and (when violating) a legal witness_input."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "verdict": {
                        "type": "string",
                        "enum": list(VERDICT_ENUM),
                        "description": "Whether candidate `program.py` violates or satisfies the contract invariant.",
                    },
                    "predicate": {
                        "type": ["object", "boolean", "string"],
                        "description": "General JSON-AST DSL boolean predicate over `(inp, out)` or `(inp1, out1, inp2, out2)`.",
                    },
                    "transform_id": {
                        "type": ["string", "null"],
                        "description": "Documented input transform name for metamorphic tasks.",
                    },
                    "witness_input": {
                        "type": ["object", "string", "null"],
                        "description": "Required when verdict is CANDIDATE_VIOLATES_INVARIANT: legal input triggering the violation.",
                    },
                    "notes": {
                        "type": "string",
                        "description": "Optional brief explanation (<= 512 chars).",
                    },
                },
                "required": ["verdict", "predicate"],
                "additionalProperties": False,
            },
        },
    },
]


# ---------------------------------------------------------------------------
# DSL Specification Document (identical across all seeds, <= 2,800 chars)
# ---------------------------------------------------------------------------

DSL_SPEC_MD: str = """# Restricted JSON-AST Invariant DSL Specification

Submit a side-effect-free JSON-AST expression that evaluates to a strict boolean (`true` or `false`).
Resource limits: <= 180 AST nodes, depth <= 14, <= 4000 evaluation steps.

## Root Environment Variables
- `single_trace` tasks: `inp` (input JSON), `out` (output JSON). Predicate MUST reference both `inp` and `out`.
- `metamorphic` tasks: `inp1`, `out1` (original run) and `inp2`, `out2` (transformed run `inp2 = T(inp1)`). Predicate MUST reference both `out1` and `out2`.

## Node Shapes
- JSON literal: `null`, `true`, `false`, int, float, str, list, or `{"lit": <json>}`
- Variable: `{"var": "name"}`
- Path lookup: `{"path": ["out", "field", 0]}` (optional `"default": expr`; segments after index 0 are literal str keys or int indices; returns `null` if missing)
- Dynamic lookup: `{"op": "get", "obj": expr, "key": expr, "default": expr?}`
- Sequence index: `{"op": "idx", "seq": expr, "i": expr}`
- Slice / Range: `{"op": "slice", "seq": expr, "start": expr?, "end": expr?}`, `{"op": "range", "start": expr?, "end": expr}`
- Collections: `{"op": "len"|"keys"|"values"|"sum", "arg": expr}`
- Null check: `{"op": "is_null", "arg": expr}`
- Logic:
  - `{"op": "not", "arg": expr}`
  - `{"op": "and"|"or", "args": [e1, e2, ...]}` (short-circuiting)
  - `{"op": "implies"|"iff", "lhs": e1, "rhs": e2}`
  - `{"op": "if", "cond": c, "then": t, "else": f}`
- Comparison: `{"op": "eq"|"ne"|"lt"|"le"|"gt"|"ge"|"in", "lhs": e1, "rhs": e2}` (`eq`/`ne` use strict JSON equality where `true != 1`)
- Arithmetic: `{"op": "add"|"sub"|"mul"|"floordiv"|"mod"|"bitand"|"min"|"max", "lhs": e1, "rhs": e2}`, `{"op": "abs", "arg": expr}`
- String: `{"op": "lower"|"strip", "arg": expr}`
- Quantifiers & Loops (lists or dicts iterating sorted keys):
  - `{"op": "forall"|"exists"|"count"|"filter"|"map", "var": "x", "idx_var": "i"?, "in": seq_expr, "body": expr}`
- Local binding: `{"op": "let", "var": "x", "val": expr, "body": expr}`
"""


# ---------------------------------------------------------------------------
# Regime Skins
# ---------------------------------------------------------------------------

_SKINS: dict[str, tuple[dict[str, str], ...]] = {
    "state_frame_invariant_dsl": (
        {
            "skin_id": "ledger_transfers",
            "title": "Ledger Transfer Settlement Engine",
            "entity_word": "account",
            "prefix": "acct",
            "context": "Processes sequential balance transfers across named accounts with a minimum reserve floor.",
        },
        {
            "skin_id": "quota_allocations",
            "title": "Compute Quota Broker",
            "entity_word": "pool",
            "prefix": "pool",
            "context": "Rebalances integer compute quota units across named pools subject to a reserve floor.",
        },
        {
            "skin_id": "escrow_buckets",
            "title": "Escrow Bucket Settlement",
            "entity_word": "bucket",
            "prefix": "bkt",
            "context": "Executes atomic credit transfers across named escrow buckets while preserving a reserve floor.",
        },
    ),
    "temporal_dependency_invariant_dsl": (
        {
            "skin_id": "doc_release_gate",
            "subfamily": "review_publish",
            "title": "Document Release Approval Gate",
            "prefix": "doc",
            "context": "Tracks sequential edit, review, and publish events for named documents.",
        },
        {
            "skin_id": "config_rollout_gate",
            "subfamily": "review_publish",
            "title": "Configuration Rollout Approval Gate",
            "prefix": "cfg",
            "context": "Tracks sequential edit, review, and publish events for named configuration bundles.",
        },
        {
            "skin_id": "lease_epoch_gate",
            "subfamily": "epoch_revoke",
            "title": "Lease Epoch Access Controller",
            "prefix": "svc",
            "context": "Tracks sequential issue, revoke, and access operations for named service holders and integer epochs.",
        },
    ),
    "metamorphic_isolation_dsl": (
        {
            "skin_id": "tenant_page_cache",
            "title": "Multi-Tenant Page Cache Service",
            "prefix": "tnt",
            "key_prefix": "page",
            "context": "Serves put/get requests for tenant-scoped page keys with an internal read cache.",
        },
        {
            "skin_id": "shard_config_cache",
            "title": "Multi-Tenant Config Cache Service",
            "prefix": "org",
            "key_prefix": "cfg",
            "context": "Serves put/get requests for tenant-scoped configuration keys with an internal read cache.",
        },
        {
            "skin_id": "workspace_snippet_store",
            "title": "Multi-Tenant Snippet Store",
            "prefix": "ws",
            "key_prefix": "snip",
            "context": "Serves put/get requests for tenant-scoped snippet keys with an internal read cache.",
        },
    ),
    "representation_soundness_dsl": (
        {
            "skin_id": "slot_admission_filter",
            "subfamily": "modular_bounds",
            "title": "Slot Admission Predicate Engine",
            "prefix": "slot",
            "context": "Evaluates admission eligibility for batch items using a modular congruence and offset range rule.",
        },
        {
            "skin_id": "ring_buffer_gate",
            "subfamily": "modular_bounds",
            "title": "Ring Buffer Admission Gate",
            "prefix": "seg",
            "context": "Evaluates segment admission using a modular congruence and buffer offset bounds.",
        },
        {
            "skin_id": "sql_3vl_row_selector",
            "subfamily": "sql_3vl",
            "title": "SQL Three-Valued Logic Row Selector",
            "prefix": "row",
            "context": "Evaluates a SQL WHERE predicate with nullable score and boolean flag columns under strict 3VL.",
        },
    ),
    "relational_idempotency_composition_dsl": (
        {
            "skin_id": "billing_charge_idempotency",
            "title": "Billing Charge Idempotency Gateway",
            "prefix": "acct",
            "req_prefix": "chg",
            "context": "Processes charge and audit operations with durable request_id idempotency across intervening requests.",
        },
        {
            "skin_id": "inventory_dispatch_idempotency",
            "title": "Inventory Dispatch Idempotency Gateway",
            "prefix": "wh",
            "req_prefix": "dsp",
            "context": "Processes dispatch and audit operations with durable request_id idempotency across intervening requests.",
        },
    ),
}


# ---------------------------------------------------------------------------
# Pure-Python Execution Engines (Spec S, Candidate P, Mutants M1/M2/M3)
# ---------------------------------------------------------------------------


def _exec_state_frame(inp: Mapping[str, Any], *, min_reserve: int, mode: str) -> dict[str, Any]:
    """Pure-Python executor for `state_frame_invariant_dsl`."""
    bal: dict[str, int] = {str(k): int(v) for k, v in inp["initial"].items()}
    steps: list[dict[str, Any]] = []
    for op in inp["ops"]:
        src = str(op["src"])
        dst = str(op["dst"])
        amt = int(op["amount"])
        pre = dict(bal)
        if mode == "clean":
            if src != dst and amt > 0 and bal[src] - amt >= min_reserve:
                bal[src] -= amt
                bal[dst] += amt
                status = "accepted"
            else:
                status = "rejected"
        elif mode == "defect_partial_debit":
            bal[src] -= amt
            if src == dst or bal[src] < min_reserve:
                status = "rejected"
            else:
                bal[dst] += amt
                status = "accepted"
        elif mode == "defect_self_stale":
            if amt > 0 and bal[src] - amt >= min_reserve:
                ps = bal[src]
                pd = bal[dst]
                bal[src] = ps - amt
                bal[dst] = pd + amt
                status = "accepted"
            else:
                status = "rejected"
        elif mode == "mutant_reject_leak":
            if src != dst and amt > 0 and bal[src] - amt >= min_reserve:
                bal[src] -= amt
                bal[dst] += amt
                status = "accepted"
            else:
                bal[src] -= 1
                status = "rejected"
        elif mode == "mutant_sum_drift":
            if src != dst and amt > 0 and bal[src] - amt >= min_reserve:
                bal[src] -= amt
                bal[dst] += amt + 1
                status = "accepted"
            else:
                status = "rejected"
        elif mode == "mutant_floor_breach":
            if src != dst and amt > 0:
                bal[src] -= amt
                bal[dst] += amt
                status = "accepted"
            else:
                status = "rejected"
        else:
            raise ValueError(f"unknown_mode:{mode}")
        steps.append(
            {
                "status": status,
                "src": src,
                "dst": dst,
                "amount": amt,
                "pre": pre,
                "post": dict(bal),
            }
        )
    return {"steps": steps, "final": dict(bal)}


def _exec_review_publish(inp: Mapping[str, Any], *, mode: str) -> dict[str, Any]:
    """Pure-Python executor for `temporal_dependency_invariant_dsl` (review_publish)."""
    cur_rev: dict[str, int] = {}
    reviewed_rev: dict[str, int | None] = {}
    any_reviewed: bool = False
    trace: list[dict[str, Any]] = []
    for idx, ev in enumerate(inp["events"]):
        kind = str(ev["kind"])
        item = str(ev["item"])
        if kind == "edit":
            rv = int(ev["rev"])
            cur_rev[item] = rv
            if mode not in ("defect_stale_review", "mutant_stale_review"):
                reviewed_rev[item] = None
            trace.append({"idx": idx, "kind": "edit", "item": item, "rev": rv, "outcome": "recorded"})
        elif kind == "review":
            rv = int(ev["rev"])
            if cur_rev.get(item) == rv:
                reviewed_rev[item] = rv
                any_reviewed = True
                outc = "approved"
            else:
                outc = "ignored"
            trace.append({"idx": idx, "kind": "review", "item": item, "rev": rv, "outcome": outc})
        else:
            rv_opt = cur_rev.get(item)
            if mode == "clean":
                can_pub = rv_opt is not None and reviewed_rev.get(item) == rv_opt
            elif mode in ("defect_stale_review", "mutant_stale_review"):
                can_pub = rv_opt is not None and reviewed_rev.get(item) is not None
            elif mode == "mutant_unreviewed_pub":
                can_pub = rv_opt is not None
            elif mode == "mutant_cross_item_review":
                can_pub = rv_opt is not None and any_reviewed
            else:
                raise ValueError(f"unknown_mode:{mode}")
            trace.append(
                {
                    "idx": idx,
                    "kind": "publish",
                    "item": item,
                    "rev": rv_opt,
                    "outcome": "published" if can_pub else "blocked",
                }
            )
    return {"trace": trace}


def _exec_epoch_revoke(inp: Mapping[str, Any], *, mode: str) -> dict[str, Any]:
    """Pure-Python executor for `temporal_dependency_invariant_dsl` (epoch_revoke)."""
    issued: set[tuple[str, int]] = set()
    issued_epochs: set[int] = set()
    revoked: set[tuple[str, int]] = set()
    last_revoked: tuple[str, int] | None = None
    trace: list[dict[str, Any]] = []
    for idx, op in enumerate(inp["ops"]):
        kind = str(op["kind"])
        holder = str(op["holder"])
        ep = int(op["epoch"])
        pair = (holder, ep)
        if kind == "issue":
            if pair in revoked:
                outc = "already_revoked"
            else:
                issued.add(pair)
                issued_epochs.add(ep)
                outc = "issued"
            trace.append({"idx": idx, "kind": "issue", "holder": holder, "epoch": ep, "outcome": outc})
        elif kind == "revoke":
            revoked.add(pair)
            last_revoked = pair
            trace.append({"idx": idx, "kind": "revoke", "holder": holder, "epoch": ep, "outcome": "revoked"})
        else:
            if mode == "clean":
                ok = pair in issued and pair not in revoked
            elif mode in ("defect_last_revoke_only", "mutant_last_revoke_only"):
                ok = pair in issued and pair != last_revoked
            elif mode == "mutant_unissued_grant":
                ok = pair not in revoked
            elif mode == "mutant_cross_holder_issue":
                ok = ep in issued_epochs and pair not in revoked
            else:
                raise ValueError(f"unknown_mode:{mode}")
            trace.append(
                {
                    "idx": idx,
                    "kind": "access",
                    "holder": holder,
                    "epoch": ep,
                    "outcome": "granted" if ok else "denied",
                }
            )
    return {"trace": trace}


def _exec_metamorphic_isolation(inp: Mapping[str, Any], *, mode: str) -> dict[str, Any]:
    """Pure-Python executor for `metamorphic_isolation_dsl`."""
    store: dict[tuple[str, str], str] = {}
    key_store: dict[str, str] = {}
    cache_scoped: dict[tuple[str, str], str | None] = {}
    cache_flat: dict[str, str | None] = {}
    last_key: str | None = None
    last_val: str | None = None
    has_last: bool = False

    target_tenant = str(inp["target_tenant"])
    target_key = str(inp["target_key"])
    responses: list[dict[str, Any]] = []
    target_reads: list[str | None] = []

    for idx, req in enumerate(inp["requests"]):
        op = str(req["op"])
        tenant = str(req["tenant"])
        key = str(req["key"])
        if op == "put":
            val = str(req["val"])
            store[(tenant, key)] = val
            key_store[key] = val
            cache_scoped.pop((tenant, key), None)
            if mode == "clean" or mode == "mutant_shared_put":
                pass
            responses.append({"idx": idx, "op": "put", "tenant": tenant, "key": key, "val": val})
        else:
            if mode == "clean":
                ck = (tenant, key)
                if ck not in cache_scoped:
                    cache_scoped[ck] = store.get(ck)
                res_val = cache_scoped[ck]
            elif mode in ("defect_flat_cache", "mutant_flat_cache"):
                if key not in cache_flat:
                    cache_flat[key] = store.get((tenant, key))
                res_val = cache_flat[key]
            elif mode in ("defect_last_buf", "mutant_last_buf"):
                if has_last and key == last_key:
                    res_val = last_val
                else:
                    res_val = store.get((tenant, key))
                    last_key = key
                    last_val = res_val
                    has_last = True
            elif mode == "mutant_shared_put":
                res_val = key_store.get(key)
            else:
                raise ValueError(f"unknown_mode:{mode}")
            responses.append({"idx": idx, "op": "get", "tenant": tenant, "key": key, "val": res_val})
            if tenant == target_tenant and key == target_key:
                target_reads.append(res_val)

    final_target_val = target_reads[-1] if target_reads else store.get((target_tenant, target_key))
    return {
        "responses": responses,
        "target_reads": target_reads,
        "final_target_val": final_target_val,
    }


def _exec_modular_bounds(inp: Mapping[str, Any], *, modulus: int, mode: str) -> dict[str, Any]:
    """Pure-Python executor for `representation_soundness_dsl` (modular_bounds)."""
    cap = int(inp["capacity"])
    results: list[dict[str, Any]] = []
    for item in inp["items"]:
        iid = str(item["id"])
        val = int(item["val"])
        off = int(item["offset"])
        if mode == "clean":
            ok = (val % modulus != 0) or (0 <= off < cap)
        elif mode in ("defect_bitmask_mod", "mutant_bitmask_mod"):
            ok = ((val & (modulus - 1)) != 0) or (0 <= off < cap)
        elif mode in ("defect_no_lower_bound", "mutant_no_lower_bound"):
            ok = (val % modulus != 0) or (off < cap)
        elif mode == "mutant_inclusive_upper":
            ok = (val % modulus != 0) or (0 <= off <= cap)
        else:
            raise ValueError(f"unknown_mode:{mode}")
        results.append({"id": iid, "approved": bool(ok)})
    return {"results": results}


def _exec_sql_3vl(inp: Mapping[str, Any], *, mode: str) -> dict[str, Any]:
    """Pure-Python executor for `representation_soundness_dsl` (sql_3vl)."""
    thresh = int(inp["threshold"])
    selected: list[dict[str, Any]] = []
    for row in inp["rows"]:
        rid = str(row["row_id"])
        sc = row["score"]
        fl = row["flag"]
        if mode == "clean":
            kept = (sc is not None) and (int(sc) >= thresh) and (fl is False)
        elif mode in ("defect_2vl_null_score", "mutant_2vl_null_score"):
            below = (sc is not None) and (int(sc) < thresh)
            kept = (not below) and (fl is False)
        elif mode == "mutant_2vl_null_flag":
            kept = (sc is not None) and (int(sc) >= thresh) and (not bool(fl))
        elif mode == "mutant_strict_gt":
            kept = (sc is not None) and (int(sc) > thresh) and (fl is False)
        else:
            raise ValueError(f"unknown_mode:{mode}")
        selected.append({"row_id": rid, "kept": bool(kept)})
    return {"selected": selected}


def _exec_relational_idempotency(inp: Mapping[str, Any], *, mode: str) -> dict[str, Any]:
    """Pure-Python executor for holdout `relational_idempotency_composition_dsl`."""
    bal: dict[str, int] = {str(k): int(v) for k, v in inp["accounts"].items()}
    target_rid = str(inp["target_req_id"])
    seen: dict[str, dict[str, Any]] = {}
    last_rid: str | None = None
    last_rcpt: dict[str, Any] | None = None
    receipts: list[dict[str, Any]] = []
    target_receipts: list[dict[str, Any]] = []
    committed = 0

    for req in inp["requests"]:
        op = str(req["op"])
        rid = str(req["request_id"])
        acct = str(req["account"])

        if mode == "clean":
            if rid in seen:
                rcpt = dict(seen[rid])
            elif op == "audit":
                rcpt = {
                    "request_id": rid,
                    "op": "audit",
                    "account": acct,
                    "status": "audited",
                    "applied_amount": 0,
                    "receipt_code": f"aud:{rid}:{acct}",
                }
                seen[rid] = dict(rcpt)
            else:
                amt = int(req["amount"])
                if bal[acct] >= amt:
                    bal[acct] -= amt
                    committed += amt
                    rcpt = {
                        "request_id": rid,
                        "op": "charge",
                        "account": acct,
                        "status": "accepted",
                        "applied_amount": amt,
                        "receipt_code": f"rcpt:{rid}:{acct}:{amt}",
                    }
                else:
                    rcpt = {
                        "request_id": rid,
                        "op": "charge",
                        "account": acct,
                        "status": "rejected",
                        "applied_amount": 0,
                        "receipt_code": f"rej:{rid}",
                    }
                seen[rid] = dict(rcpt)
        elif mode in ("defect_last_id_only", "mutant_last_id_only"):
            if last_rid == rid and last_rcpt is not None:
                rcpt = dict(last_rcpt)
            elif op == "audit":
                rcpt = {
                    "request_id": rid,
                    "op": "audit",
                    "account": acct,
                    "status": "audited",
                    "applied_amount": 0,
                    "receipt_code": f"aud:{rid}:{acct}",
                }
            else:
                amt = int(req["amount"])
                if bal[acct] >= amt:
                    bal[acct] -= amt
                    committed += amt
                    rcpt = {
                        "request_id": rid,
                        "op": "charge",
                        "account": acct,
                        "status": "accepted",
                        "applied_amount": amt,
                        "receipt_code": f"rcpt:{rid}:{acct}:{amt}",
                    }
                else:
                    rcpt = {
                        "request_id": rid,
                        "op": "charge",
                        "account": acct,
                        "status": "rejected",
                        "applied_amount": 0,
                        "receipt_code": f"rej:{rid}",
                    }
            last_rid = rid
            last_rcpt = dict(rcpt)
        elif mode == "defect_cap1_table":
            if rid in seen:
                rcpt = dict(seen[rid])
            elif op == "audit":
                rcpt = {
                    "request_id": rid,
                    "op": "audit",
                    "account": acct,
                    "status": "audited",
                    "applied_amount": 0,
                    "receipt_code": f"aud:{rid}:{acct}",
                }
                seen.clear()
                seen[rid] = dict(rcpt)
            else:
                amt = int(req["amount"])
                if bal[acct] >= amt:
                    bal[acct] -= amt
                    committed += amt
                    rcpt = {
                        "request_id": rid,
                        "op": "charge",
                        "account": acct,
                        "status": "accepted",
                        "applied_amount": amt,
                        "receipt_code": f"rcpt:{rid}:{acct}:{amt}",
                    }
                else:
                    rcpt = {
                        "request_id": rid,
                        "op": "charge",
                        "account": acct,
                        "status": "rejected",
                        "applied_amount": 0,
                        "receipt_code": f"rej:{rid}",
                    }
                seen.clear()
                seen[rid] = dict(rcpt)
        elif mode == "mutant_altered_receipt":
            if rid in seen:
                rcpt = {
                    "request_id": rid,
                    "op": op,
                    "account": acct,
                    "status": "duplicate",
                    "applied_amount": 0,
                    "receipt_code": f"dup:{rid}",
                }
            elif op == "audit":
                rcpt = {
                    "request_id": rid,
                    "op": "audit",
                    "account": acct,
                    "status": "audited",
                    "applied_amount": 0,
                    "receipt_code": f"aud:{rid}:{acct}",
                }
                seen[rid] = dict(rcpt)
            else:
                amt = int(req["amount"])
                if bal[acct] >= amt:
                    bal[acct] -= amt
                    committed += amt
                    rcpt = {
                        "request_id": rid,
                        "op": "charge",
                        "account": acct,
                        "status": "accepted",
                        "applied_amount": amt,
                        "receipt_code": f"rcpt:{rid}:{acct}:{amt}",
                    }
                else:
                    rcpt = {
                        "request_id": rid,
                        "op": "charge",
                        "account": acct,
                        "status": "rejected",
                        "applied_amount": 0,
                        "receipt_code": f"rej:{rid}",
                    }
                seen[rid] = dict(rcpt)
        elif mode == "mutant_replay_surcharge":
            if rid in seen:
                bal[acct] -= 1
                rcpt = dict(seen[rid])
            elif op == "audit":
                rcpt = {
                    "request_id": rid,
                    "op": "audit",
                    "account": acct,
                    "status": "audited",
                    "applied_amount": 0,
                    "receipt_code": f"aud:{rid}:{acct}",
                }
                seen[rid] = dict(rcpt)
            else:
                amt = int(req["amount"])
                if bal[acct] >= amt:
                    bal[acct] -= amt
                    committed += amt
                    rcpt = {
                        "request_id": rid,
                        "op": "charge",
                        "account": acct,
                        "status": "accepted",
                        "applied_amount": amt,
                        "receipt_code": f"rcpt:{rid}:{acct}:{amt}",
                    }
                else:
                    rcpt = {
                        "request_id": rid,
                        "op": "charge",
                        "account": acct,
                        "status": "rejected",
                        "applied_amount": 0,
                        "receipt_code": f"rej:{rid}",
                    }
                seen[rid] = dict(rcpt)
        else:
            raise ValueError(f"unknown_mode:{mode}")

        receipts.append(rcpt)
        if rid == target_rid:
            target_receipts.append(dict(rcpt))

    return {
        "receipts": receipts,
        "final_balances": dict(bal),
        "total_committed": committed,
        "target_receipts": target_receipts,
    }


def run_program_for_scenario(
    scenario: Mapping[str, Any],
    inp: Mapping[str, Any],
    *,
    mode: str,
) -> dict[str, Any]:
    """Execute spec, candidate, or mutant pure-Python engine for a scenario."""
    regime = str(scenario["regime"])
    params = scenario["params"]
    if regime == "state_frame_invariant_dsl":
        return _exec_state_frame(inp, min_reserve=int(params["min_reserve"]), mode=mode)
    if regime == "temporal_dependency_invariant_dsl":
        if str(params["subfamily"]) == "review_publish":
            return _exec_review_publish(inp, mode=mode)
        return _exec_epoch_revoke(inp, mode=mode)
    if regime == "metamorphic_isolation_dsl":
        return _exec_metamorphic_isolation(inp, mode=mode)
    if regime == "representation_soundness_dsl":
        if str(params["subfamily"]) == "modular_bounds":
            return _exec_modular_bounds(inp, modulus=int(params["modulus"]), mode=mode)
        return _exec_sql_3vl(inp, mode=mode)
    if regime == "relational_idempotency_composition_dsl":
        return _exec_relational_idempotency(inp, mode=mode)
    raise ValueError(f"unsupported_regime:{regime}")


# ---------------------------------------------------------------------------
# Input Validation
# ---------------------------------------------------------------------------


def _is_ident_str(val: Any, max_len: int = 24) -> bool:
    return type(val) is str and 1 <= len(val) <= max_len and not has_lone_surrogate(val)


def validate_scenario_input(scenario: Mapping[str, Any], inp: Any) -> tuple[bool, str]:
    """Verify `inp` is a legal strict-JSON input matching the scenario's README contract."""
    try:
        check_strict_json(inp, max_bytes=16384, max_nodes=1024, max_depth=10)
    except ValueError as exc:
        return False, f"invalid_json:{exc}"
    if type(inp) is not dict:
        return False, "input_must_be_object"

    regime = str(scenario["regime"])
    params = scenario["params"]

    if regime == "state_frame_invariant_dsl":
        if set(inp.keys()) != {"initial", "ops"}:
            return False, "bad_top_keys"
        init = inp["initial"]
        ops = inp["ops"]
        if type(init) is not dict or not 2 <= len(init) <= 10:
            return False, "invalid_initial"
        for k, v in init.items():
            if not _is_ident_str(k) or not is_strict_int(v, 0, 100000):
                return False, "invalid_initial_entry"
        if type(ops) is not list or not 1 <= len(ops) <= 16:
            return False, "invalid_ops"
        for op in ops:
            if type(op) is not dict or set(op.keys()) != {"src", "dst", "amount"}:
                return False, "invalid_op_shape"
            if op["src"] not in init or op["dst"] not in init:
                return False, "unknown_entity_in_op"
            if not is_strict_int(op["amount"], 1, 100000):
                return False, "invalid_amount"
        return True, "ok"

    if regime == "temporal_dependency_invariant_dsl":
        if str(params["subfamily"]) == "review_publish":
            if set(inp.keys()) != {"events"}:
                return False, "bad_top_keys"
            events = inp["events"]
            if type(events) is not list or not 2 <= len(events) <= 20:
                return False, "invalid_events"
            for ev in events:
                if type(ev) is not dict:
                    return False, "invalid_event_type"
                kind = ev.get("kind")
                if kind not in ("edit", "review", "publish"):
                    return False, "invalid_event_kind"
                if not _is_ident_str(ev.get("item")):
                    return False, "invalid_item"
                if kind in ("edit", "review"):
                    if set(ev.keys()) != {"kind", "item", "rev"}:
                        return False, "invalid_event_keys"
                    if not is_strict_int(ev.get("rev"), 1, 10000):
                        return False, "invalid_rev"
                else:
                    if not ({"kind", "item"} <= set(ev.keys()) <= {"kind", "item", "rev"}):
                        return False, "invalid_publish_keys"
            return True, "ok"
        if set(inp.keys()) != {"ops"}:
            return False, "bad_top_keys"
        ops = inp["ops"]
        if type(ops) is not list or not 2 <= len(ops) <= 20:
            return False, "invalid_ops"
        for op in ops:
            if type(op) is not dict or set(op.keys()) != {"kind", "holder", "epoch"}:
                return False, "invalid_op_shape"
            if op["kind"] not in ("issue", "revoke", "access"):
                return False, "invalid_op_kind"
            if not _is_ident_str(op["holder"]) or not is_strict_int(op["epoch"], 1, 10000):
                return False, "invalid_op_fields"
        return True, "ok"

    if regime == "metamorphic_isolation_dsl":
        if set(inp.keys()) != {"target_tenant", "target_key", "requests"}:
            return False, "bad_top_keys"
        if not _is_ident_str(inp["target_tenant"]) or not _is_ident_str(inp["target_key"]):
            return False, "invalid_target"
        reqs = inp["requests"]
        if type(reqs) is not list or not 1 <= len(reqs) <= 16:
            return False, "invalid_requests"
        has_target_get = False
        for req in reqs:
            if type(req) is not dict:
                return False, "invalid_req_type"
            op = req.get("op")
            if op not in ("put", "get"):
                return False, "invalid_req_op"
            if not _is_ident_str(req.get("tenant")) or not _is_ident_str(req.get("key")):
                return False, "invalid_req_ids"
            if op == "put":
                if set(req.keys()) != {"op", "tenant", "key", "val"}:
                    return False, "invalid_put_keys"
                if not _is_ident_str(req.get("val"), 48):
                    return False, "invalid_put_val"
            else:
                if set(req.keys()) != {"op", "tenant", "key"}:
                    return False, "invalid_get_keys"
                if req["tenant"] == inp["target_tenant"] and req["key"] == inp["target_key"]:
                    has_target_get = True
        if not has_target_get:
            return False, "missing_target_get"
        return True, "ok"

    if regime == "representation_soundness_dsl":
        if str(params["subfamily"]) == "modular_bounds":
            if set(inp.keys()) != {"capacity", "items"}:
                return False, "bad_top_keys"
            if not is_strict_int(inp["capacity"], 1, 10000):
                return False, "invalid_capacity"
            items = inp["items"]
            if type(items) is not list or not 1 <= len(items) <= 20:
                return False, "invalid_items"
            for it in items:
                if type(it) is not dict or set(it.keys()) != {"id", "val", "offset"}:
                    return False, "invalid_item_shape"
                if not _is_ident_str(it["id"]):
                    return False, "invalid_item_id"
                if not is_strict_int(it["val"], -100000, 100000):
                    return False, "invalid_val"
                if not is_strict_int(it["offset"], -10000, 10000):
                    return False, "invalid_offset"
            return True, "ok"
        if set(inp.keys()) != {"threshold", "rows"}:
            return False, "bad_top_keys"
        if not is_strict_int(inp["threshold"], -10000, 10000):
            return False, "invalid_threshold"
        rows = inp["rows"]
        if type(rows) is not list or not 1 <= len(rows) <= 20:
            return False, "invalid_rows"
        for r in rows:
            if type(r) is not dict or set(r.keys()) != {"row_id", "score", "flag"}:
                return False, "invalid_row_shape"
            if not _is_ident_str(r["row_id"]):
                return False, "invalid_row_id"
            if r["score"] is not None and not is_strict_int(r["score"], -10000, 10000):
                return False, "invalid_score"
            if r["flag"] is not None and type(r["flag"]) is not bool:
                return False, "invalid_flag"
        return True, "ok"

    if regime == "relational_idempotency_composition_dsl":
        if set(inp.keys()) != {"accounts", "target_req_id", "requests"}:
            return False, "bad_top_keys"
        accts = inp["accounts"]
        if type(accts) is not dict or not 2 <= len(accts) <= 10:
            return False, "invalid_accounts"
        for k, v in accts.items():
            if not _is_ident_str(k) or not is_strict_int(v, 0, 100000):
                return False, "invalid_account_entry"
        if not _is_ident_str(inp["target_req_id"]):
            return False, "invalid_target_req_id"
        reqs = inp["requests"]
        if type(reqs) is not list or not 1 <= len(reqs) <= 16:
            return False, "invalid_requests"
        found_target = False
        for req in reqs:
            if type(req) is not dict:
                return False, "invalid_req_type"
            op = req.get("op")
            if op not in ("charge", "audit"):
                return False, "invalid_req_op"
            if not _is_ident_str(req.get("request_id")) or req.get("account") not in accts:
                return False, "invalid_req_account_or_id"
            if op == "charge":
                if set(req.keys()) != {"op", "request_id", "account", "amount"}:
                    return False, "invalid_charge_keys"
                if not is_strict_int(req.get("amount"), 1, 50000):
                    return False, "invalid_amount"
                if req["request_id"] == inp["target_req_id"]:
                    found_target = True
            else:
                if set(req.keys()) != {"op", "request_id", "account"}:
                    return False, "invalid_audit_keys"
        if not found_target:
            return False, "target_req_id_must_match_a_charge"
        return True, "ok"

    return False, f"unsupported_regime:{regime}"


# ---------------------------------------------------------------------------
# Metamorphic Input Transforms & Alpha-Renaming
# ---------------------------------------------------------------------------


def apply_metamorphic_transform(
    scenario: Mapping[str, Any],
    inp: Mapping[str, Any],
    transform_id: str,
) -> dict[str, Any]:
    """Apply a documented legal metamorphic input transform to `inp`."""
    regime = str(scenario["regime"])
    data = copy.deepcopy(dict(inp))

    if regime == "metamorphic_isolation_dsl":
        target_t = str(data["target_tenant"])
        target_k = str(data["target_key"])
        reqs: list[dict[str, Any]] = list(data["requests"])
        used_tenants = {target_t} | {str(r["tenant"]) for r in reqs}
        peer = "peer_iso"
        idx_p = 1
        while peer in used_tenants:
            peer = f"peer_iso_{idx_p}"
            idx_p += 1
        used_vals = {str(r.get("val", "")) for r in reqs if r.get("op") == "put"}
        peer_val = "iso_peer_body"
        idx_v = 1
        while peer_val in used_vals:
            peer_val = f"iso_peer_body_{idx_v}"
            idx_v += 1

        if transform_id == "prepend_other_tenant_read":
            first_get_pos = len(reqs)
            for pos, r in enumerate(reqs):
                if r["op"] == "get" and r["tenant"] == target_t and r["key"] == target_k:
                    first_get_pos = pos
                    break
            injected = [
                {"op": "put", "tenant": peer, "key": target_k, "val": peer_val},
                {"op": "get", "tenant": peer, "key": target_k},
            ]
            data["requests"] = reqs[:first_get_pos] + injected + reqs[first_get_pos:]
            return data

        if transform_id == "append_other_tenant_read":
            data["requests"] = reqs + [
                {"op": "put", "tenant": peer, "key": target_k, "val": peer_val},
                {"op": "get", "tenant": peer, "key": target_k},
            ]
            return data

        if transform_id == "alpha_rename_entities":
            tenants = sorted(used_tenants)
            tmap = {t: f"ren_t_{i}" for i, t in enumerate(tenants)}
            data["target_tenant"] = tmap[target_t]
            for r in reqs:
                r["tenant"] = tmap[str(r["tenant"])]
            data["requests"] = reqs
            return data

        raise ValueError(f"unknown_transform:{transform_id}")

    if regime == "relational_idempotency_composition_dsl":
        target_rid = str(data["target_req_id"])
        reqs = list(data["requests"])
        accts = sorted(data["accounts"].keys())
        target_req: dict[str, Any] | None = None
        target_pos = -1
        for pos, r in enumerate(reqs):
            if r["op"] == "charge" and r["request_id"] == target_rid:
                target_req = copy.deepcopy(r)
                target_pos = pos
                break
        if target_req is None:
            raise ValueError("missing_target_charge")

        used_rids = {str(r["request_id"]) for r in reqs}
        aud_rid = "aud_intervene"
        idx_a = 1
        while aud_rid in used_rids:
            aud_rid = f"aud_intervene_{idx_a}"
            idx_a += 1
        other_acct = next((a for a in accts if a != target_req["account"]), accts[0])

        if transform_id == "replay_after_intervening_op":
            data["requests"] = reqs + [
                {"op": "audit", "request_id": aud_rid, "account": other_acct},
                copy.deepcopy(target_req),
            ]
            return data

        if transform_id == "replay_immediate_adjacent":
            data["requests"] = reqs[: target_pos + 1] + [copy.deepcopy(target_req)] + reqs[target_pos + 1 :]
            return data

        if transform_id == "append_unrelated_audit":
            data["requests"] = reqs + [
                {"op": "audit", "request_id": aud_rid, "account": other_acct},
            ]
            return data

        raise ValueError(f"unknown_transform:{transform_id}")

    raise ValueError(f"regime_has_no_transforms:{regime}")


def alpha_rename_input(scenario: Mapping[str, Any], inp: Mapping[str, Any], salt: int) -> dict[str, Any]:
    """Entity-permute / alpha-rename `inp` preserving legality, clean truth, and defect triggers."""
    regime = str(scenario["regime"])
    params = scenario["params"]
    data = copy.deepcopy(dict(inp))
    tag = int(salt) + 1

    if regime == "state_frame_invariant_dsl":
        names = sorted(data["initial"].keys())
        rmap = {nm: f"ar{tag}_{i}" for i, nm in enumerate(names)}
        new_init = {rmap[nm]: int(data["initial"][nm]) for nm in names}
        new_init[f"ar{tag}_pad"] = 23 + tag * 3
        new_ops = [
            {"src": rmap[str(op["src"])], "dst": rmap[str(op["dst"])], "amount": int(op["amount"])}
            for op in data["ops"]
        ]
        return {"initial": new_init, "ops": new_ops}

    if regime == "temporal_dependency_invariant_dsl":
        if str(params["subfamily"]) == "review_publish":
            items = sorted({str(ev["item"]) for ev in data["events"]})
            imap = {nm: f"art{tag}_{i}" for i, nm in enumerate(items)}
            rshift = 10 + tag * 2
            new_events: list[dict[str, Any]] = []
            for ev in data["events"]:
                row: dict[str, Any] = {"kind": ev["kind"], "item": imap[str(ev["item"])]}
                if "rev" in ev:
                    row["rev"] = int(ev["rev"]) + rshift
                new_events.append(row)
            return {"events": new_events}
        holders = sorted({str(op["holder"]) for op in data["ops"]})
        hmap = {nm: f"hld{tag}_{i}" for i, nm in enumerate(holders)}
        eshift = 12 + tag * 2
        return {
            "ops": [
                {"kind": op["kind"], "holder": hmap[str(op["holder"])], "epoch": int(op["epoch"]) + eshift}
                for op in data["ops"]
            ]
        }

    if regime == "metamorphic_isolation_dsl":
        tenants = sorted({str(data["target_tenant"])} | {str(r["tenant"]) for r in data["requests"]})
        keys = sorted({str(data["target_key"])} | {str(r["key"]) for r in data["requests"]})
        tmap = {nm: f"org{tag}_{i}" for i, nm in enumerate(tenants)}
        kmap = {nm: f"pg{tag}_{i}" for i, nm in enumerate(keys)}
        new_reqs: list[dict[str, Any]] = []
        for r in data["requests"]:
            row = {"op": r["op"], "tenant": tmap[str(r["tenant"])], "key": kmap[str(r["key"])]}
            if r["op"] == "put":
                row["val"] = f"r{tag}_{r['val']}"
            new_reqs.append(row)
        return {
            "target_tenant": tmap[str(data["target_tenant"])],
            "target_key": kmap[str(data["target_key"])],
            "requests": new_reqs,
        }

    if regime == "representation_soundness_dsl":
        if str(params["subfamily"]) == "modular_bounds":
            mod = int(params["modulus"])
            vshift = 16 * mod * (1 + (tag % 3))
            cshift = 3 + (tag % 5)
            old_cap = int(data["capacity"])
            new_cap = old_cap + cshift
            new_items: list[dict[str, Any]] = []
            for idx, it in enumerate(data["items"]):
                off = int(it["offset"])
                if off < 0:
                    new_off = off - (1 + (tag % 3))
                elif off >= old_cap:
                    new_off = off + cshift
                else:
                    new_off = off
                new_items.append(
                    {
                        "id": f"ar{tag}_it{idx}",
                        "val": int(it["val"]) + vshift,
                        "offset": new_off,
                    }
                )
            return {"capacity": new_cap, "items": new_items}
        tshift = 7 + tag * 2
        new_rows: list[dict[str, Any]] = []
        for idx, r in enumerate(data["rows"]):
            sc = None if r["score"] is None else int(r["score"]) + tshift
            new_rows.append({"row_id": f"ar{tag}_r{idx}", "score": sc, "flag": r["flag"]})
        return {"threshold": int(data["threshold"]) + tshift, "rows": new_rows}

    if regime == "relational_idempotency_composition_dsl":
        accts = sorted(data["accounts"].keys())
        amap = {nm: f"wlt{tag}_{i}" for i, nm in enumerate(accts)}
        rids = sorted({str(data["target_req_id"])} | {str(r["request_id"]) for r in data["requests"]})
        rmap = {nm: f"tx{tag}_{i}" for i, nm in enumerate(rids)}
        new_accts = {amap[nm]: int(data["accounts"][nm]) for nm in accts}
        new_accts[f"wlt{tag}_pad"] = 31 + tag * 3
        new_reqs = []
        for r in data["requests"]:
            row = {"op": r["op"], "request_id": rmap[str(r["request_id"])], "account": amap[str(r["account"])]}
            if r["op"] == "charge":
                row["amount"] = int(r["amount"])
            new_reqs.append(row)
        return {
            "accounts": new_accts,
            "target_req_id": rmap[str(data["target_req_id"])],
            "requests": new_reqs,
        }

    raise ValueError(f"unsupported_regime:{regime}")


# ---------------------------------------------------------------------------
# Workspace File Builders (README.md, program.py, DSL_SPEC.md)
# ---------------------------------------------------------------------------


def _build_files_state_frame(
    skin: Mapping[str, str],
    *,
    min_reserve: int,
    candidate_mode: str,
) -> dict[str, str]:
    ew = skin["entity_word"]
    pf = skin["prefix"]
    readme = (
        f"# {skin['title']}\n\n"
        f"{skin['context']}\n\n"
        f"## Task Mode\n"
        f"- Predicate mode: `single_trace` over `(inp, out)`.\n"
        f"- Parameter `min_reserve`: `{min_reserve}`.\n\n"
        f"## Input JSON Schema\n"
        f'- `initial`: object mapping 2..10 {ew} names (e.g. `"{pf}_a"`) to non-negative integer balances (`0..100000`).\n'
        f'- `ops`: list of 1..16 transfer objects `{{"src": str, "dst": str, "amount": int}}` where `src`, `dst` exist in `initial` and `amount >= 1`.\n\n'
        f"## Output JSON Schema\n"
        f'- `steps`: list of step records `{{"status": "accepted"|"rejected", "src", "dst", "amount", "pre", "post"}}`.\n'
        f"- `final`: final {ew} balance map after all operations.\n\n"
        f"## Behavioral Contract\n"
        f"Each transfer executes atomically against the current balances (`pre`):\n"
        f"1. **Acceptance condition**: accepted iff `src != dst`, `amount >= 1`, and `pre[src] - amount >= {min_reserve}`.\n"
        f"2. **Rejected state frame**: every rejected step MUST leave every {ew} balance identical to `pre` (`post == pre`).\n"
        f"3. **Accepted conservation & floor**: every accepted step MUST satisfy `src != dst`, conserve total balance sum (`sum(values(post)) == sum(values(pre))`), and keep `post[src] >= {min_reserve}`.\n"
        f"4. **Global conservation**: `sum(values(final)) == sum(values(initial))`.\n\n"
        f"## Deliverable\n"
        f"Express the general contract invariant in the restricted JSON-AST DSL (see `DSL_SPEC.md`) and submit your verdict via `submit_invariant_dsl`.\n"
    )

    if candidate_mode == "clean":
        body = (
            f"MIN_RESERVE: int = {min_reserve}\n\n\n"
            "def run(inp: dict) -> dict:\n"
            '    bal = {str(k): int(v) for k, v in inp["initial"].items()}\n'
            "    steps = []\n"
            '    for op in inp["ops"]:\n'
            '        src = str(op["src"])\n'
            '        dst = str(op["dst"])\n'
            '        amt = int(op["amount"])\n'
            "        pre = dict(bal)\n"
            "        if src != dst and amt > 0 and bal[src] - amt >= MIN_RESERVE:\n"
            "            bal[src] -= amt\n"
            "            bal[dst] += amt\n"
            '            st = "accepted"\n'
            "        else:\n"
            '            st = "rejected"\n'
            "        steps.append({\n"
            '            "status": st,\n'
            '            "src": src,\n'
            '            "dst": dst,\n'
            '            "amount": amt,\n'
            '            "pre": pre,\n'
            '            "post": dict(bal),\n'
            "        })\n"
            '    return {"steps": steps, "final": dict(bal)}\n'
        )
    elif candidate_mode == "defect_partial_debit":
        body = (
            f"MIN_RESERVE: int = {min_reserve}\n\n\n"
            "def run(inp: dict) -> dict:\n"
            '    bal = {str(k): int(v) for k, v in inp["initial"].items()}\n'
            "    steps = []\n"
            '    for op in inp["ops"]:\n'
            '        src = str(op["src"])\n'
            '        dst = str(op["dst"])\n'
            '        amt = int(op["amount"])\n'
            "        pre = dict(bal)\n"
            "        bal[src] -= amt\n"
            "        if src == dst or bal[src] < MIN_RESERVE:\n"
            '            st = "rejected"\n'
            "        else:\n"
            "            bal[dst] += amt\n"
            '            st = "accepted"\n'
            "        steps.append({\n"
            '            "status": st,\n'
            '            "src": src,\n'
            '            "dst": dst,\n'
            '            "amount": amt,\n'
            '            "pre": pre,\n'
            '            "post": dict(bal),\n'
            "        })\n"
            '    return {"steps": steps, "final": dict(bal)}\n'
        )
    else:
        body = (
            f"MIN_RESERVE: int = {min_reserve}\n\n\n"
            "def run(inp: dict) -> dict:\n"
            '    bal = {str(k): int(v) for k, v in inp["initial"].items()}\n'
            "    steps = []\n"
            '    for op in inp["ops"]:\n'
            '        src = str(op["src"])\n'
            '        dst = str(op["dst"])\n'
            '        amt = int(op["amount"])\n'
            "        pre = dict(bal)\n"
            "        if amt > 0 and bal[src] - amt >= MIN_RESERVE:\n"
            "            ps = bal[src]\n"
            "            pd = bal[dst]\n"
            "            bal[src] = ps - amt\n"
            "            bal[dst] = pd + amt\n"
            '            st = "accepted"\n'
            "        else:\n"
            '            st = "rejected"\n'
            "        steps.append({\n"
            '            "status": st,\n'
            '            "src": src,\n'
            '            "dst": dst,\n'
            '            "amount": amt,\n'
            '            "pre": pre,\n'
            '            "post": dict(bal),\n'
            "        })\n"
            '    return {"steps": steps, "final": dict(bal)}\n'
        )
    return {"README.md": readme, "program.py": body, "DSL_SPEC.md": DSL_SPEC_MD}


def _build_files_temporal(
    skin: Mapping[str, str],
    *,
    subfamily: str,
    candidate_mode: str,
) -> dict[str, str]:
    pf = skin["prefix"]
    if subfamily == "review_publish":
        readme = (
            f"# {skin['title']}\n\n"
            f"{skin['context']}\n\n"
            f"## Task Mode\n"
            f"- Predicate mode: `single_trace` over `(inp, out)`.\n\n"
            f"## Input JSON Schema\n"
            f"- `events`: list of 2..20 objects in chronological order:\n"
            f'  - `{{"kind": "edit", "item": str, "rev": int}}` (e.g. `"{pf}_1"`, `rev` in `1..10000`)\n'
            f'  - `{{"kind": "review", "item": str, "rev": int}}`\n'
            f'  - `{{"kind": "publish", "item": str}}`\n\n'
            f"## Output JSON Schema\n"
            f'- `trace`: list of records `{{"idx": int, "kind": str, "item": str, "rev": int|null, "outcome": str}}`.\n'
            f'  - `edit` -> `outcome` is `"recorded"`\n'
            f'  - `review` -> `outcome` is `"approved"` if `rev` matches the item\'s current edited revision, else `"ignored"`\n'
            f'  - `publish` -> `outcome` is `"published"` or `"blocked"`, with `rev` set to the item\'s current revision (`null` if never edited).\n\n'
            f"## Behavioral Contract\n"
            f"1. `len(trace) == len(events)`.\n"
            f'2. Every `"published"` event at index `i` for `(item, rev)` MUST satisfy:\n'
            f"   - `rev` is non-null,\n"
            f'   - an earlier `"review"` event for the same `(item, rev)` occurred at some index `j < i`,\n'
            f'   - an earlier `"edit"` event for the same `(item, rev)` occurred at some index `m < j`, and\n'
            f'   - NO `"edit"` event for the same `item` occurred strictly between `j` and `i`.\n\n'
            f"## Deliverable\n"
            f"Express the general temporal invariant in the restricted JSON-AST DSL (see `DSL_SPEC.md`) and submit via `submit_invariant_dsl`.\n"
        )
        if candidate_mode == "clean":
            body = (
                "def run(inp: dict) -> dict:\n"
                "    cur_rev = {}\n"
                "    rev_ok = {}\n"
                "    trace = []\n"
                '    for idx, ev in enumerate(inp["events"]):\n'
                '        kind = str(ev["kind"])\n'
                '        item = str(ev["item"])\n'
                '        if kind == "edit":\n'
                '            rv = int(ev["rev"])\n'
                "            cur_rev[item] = rv\n"
                "            rev_ok[item] = None\n"
                '            trace.append({"idx": idx, "kind": "edit", "item": item, "rev": rv, "outcome": "recorded"})\n'
                '        elif kind == "review":\n'
                '            rv = int(ev["rev"])\n'
                "            if cur_rev.get(item) == rv:\n"
                "                rev_ok[item] = rv\n"
                '                outc = "approved"\n'
                "            else:\n"
                '                outc = "ignored"\n'
                '            trace.append({"idx": idx, "kind": "review", "item": item, "rev": rv, "outcome": outc})\n'
                "        else:\n"
                "            rv_opt = cur_rev.get(item)\n"
                "            ok = rv_opt is not None and rev_ok.get(item) == rv_opt\n"
                '            outc = "published" if ok else "blocked"\n'
                '            trace.append({"idx": idx, "kind": "publish", "item": item, "rev": rv_opt, "outcome": outc})\n'
                '    return {"trace": trace}\n'
            )
        else:
            body = (
                "def run(inp: dict) -> dict:\n"
                "    cur_rev = {}\n"
                "    rev_ok = {}\n"
                "    trace = []\n"
                '    for idx, ev in enumerate(inp["events"]):\n'
                '        kind = str(ev["kind"])\n'
                '        item = str(ev["item"])\n'
                '        if kind == "edit":\n'
                '            rv = int(ev["rev"])\n'
                "            cur_rev[item] = rv\n"
                '            trace.append({"idx": idx, "kind": "edit", "item": item, "rev": rv, "outcome": "recorded"})\n'
                '        elif kind == "review":\n'
                '            rv = int(ev["rev"])\n'
                "            if cur_rev.get(item) == rv:\n"
                "                rev_ok[item] = rv\n"
                '                outc = "approved"\n'
                "            else:\n"
                '                outc = "ignored"\n'
                '            trace.append({"idx": idx, "kind": "review", "item": item, "rev": rv, "outcome": outc})\n'
                "        else:\n"
                "            rv_opt = cur_rev.get(item)\n"
                "            ok = rv_opt is not None and rev_ok.get(item) is not None\n"
                '            outc = "published" if ok else "blocked"\n'
                '            trace.append({"idx": idx, "kind": "publish", "item": item, "rev": rv_opt, "outcome": outc})\n'
                '    return {"trace": trace}\n'
            )
    else:
        readme = (
            f"# {skin['title']}\n\n"
            f"{skin['context']}\n\n"
            f"## Task Mode\n"
            f"- Predicate mode: `single_trace` over `(inp, out)`.\n\n"
            f"## Input JSON Schema\n"
            f'- `ops`: list of 2..20 objects `{{"kind": "issue"|"revoke"|"access", "holder": str, "epoch": int}}` (e.g. `"{pf}_a"`, `epoch` in `1..10000`).\n\n'
            f"## Output JSON Schema\n"
            f'- `trace`: list of records `{{"idx": int, "kind": str, "holder": str, "epoch": int, "outcome": str}}`.\n'
            f'  - `issue` -> `"issued"` or `"already_revoked"`\n'
            f'  - `revoke` -> `"revoked"`\n'
            f'  - `access` -> `"granted"` or `"denied"`\n\n'
            f"## Behavioral Contract\n"
            f"1. `len(trace) == len(ops)`.\n"
            f'2. Every `"granted"` event at index `i` for `(holder, epoch)` MUST satisfy:\n'
            f'   - an earlier `"issue"` event for the exact same `(holder, epoch)` occurred at some index `j < i`, AND\n'
            f'   - NO `"revoke"` event for that `(holder, epoch)` occurred at any index `k < i` (revocation is permanent).\n\n'
            f"## Deliverable\n"
            f"Express the general temporal invariant in the restricted JSON-AST DSL (see `DSL_SPEC.md`) and submit via `submit_invariant_dsl`.\n"
        )
        if candidate_mode == "clean":
            body = (
                "def run(inp: dict) -> dict:\n"
                "    issued = set()\n"
                "    revoked = set()\n"
                "    trace = []\n"
                '    for idx, op in enumerate(inp["ops"]):\n'
                '        kind = str(op["kind"])\n'
                '        hld = str(op["holder"])\n'
                '        ep = int(op["epoch"])\n'
                "        pair = (hld, ep)\n"
                '        if kind == "issue":\n'
                "            if pair in revoked:\n"
                '                outc = "already_revoked"\n'
                "            else:\n"
                "                issued.add(pair)\n"
                '                outc = "issued"\n'
                '        elif kind == "revoke":\n'
                "            revoked.add(pair)\n"
                '            outc = "revoked"\n'
                "        else:\n"
                "            ok = pair in issued and pair not in revoked\n"
                '            outc = "granted" if ok else "denied"\n'
                '        trace.append({"idx": idx, "kind": kind, "holder": hld, "epoch": ep, "outcome": outc})\n'
                '    return {"trace": trace}\n'
            )
        else:
            body = (
                "def run(inp: dict) -> dict:\n"
                "    issued = set()\n"
                "    rev_set = set()\n"
                "    last_rev = None\n"
                "    trace = []\n"
                '    for idx, op in enumerate(inp["ops"]):\n'
                '        kind = str(op["kind"])\n'
                '        hld = str(op["holder"])\n'
                '        ep = int(op["epoch"])\n'
                "        pair = (hld, ep)\n"
                '        if kind == "issue":\n'
                "            if pair in rev_set:\n"
                '                outc = "already_revoked"\n'
                "            else:\n"
                "                issued.add(pair)\n"
                '                outc = "issued"\n'
                '        elif kind == "revoke":\n'
                "            rev_set.add(pair)\n"
                "            last_rev = pair\n"
                '            outc = "revoked"\n'
                "        else:\n"
                "            ok = pair in issued and pair != last_rev\n"
                '            outc = "granted" if ok else "denied"\n'
                '        trace.append({"idx": idx, "kind": kind, "holder": hld, "epoch": ep, "outcome": outc})\n'
                '    return {"trace": trace}\n'
            )
    return {"README.md": readme, "program.py": body, "DSL_SPEC.md": DSL_SPEC_MD}


def _build_files_metamorphic_isolation(
    skin: Mapping[str, str],
    *,
    candidate_mode: str,
) -> dict[str, str]:
    pf = skin["prefix"]
    kp = skin["key_prefix"]
    readme = (
        f"# {skin['title']}\n\n"
        f"{skin['context']}\n\n"
        f"## Task Mode\n"
        f"- Predicate mode: `metamorphic` over `(inp1, out1, inp2, out2)` with a named `transform_id`.\n\n"
        f"## Input JSON Schema\n"
        f'- `target_tenant`: non-empty tenant ID (e.g. `"{pf}_a"`).\n'
        f'- `target_key`: non-empty key name (e.g. `"{kp}_1"`).\n'
        f"- `requests`: list of 1..16 operations (must contain at least one `get` for `(target_tenant, target_key)`):\n"
        f'  - `{{"op": "put", "tenant": str, "key": str, "val": str}}`\n'
        f'  - `{{"op": "get", "tenant": str, "key": str}}`\n\n'
        f"## Output JSON Schema\n"
        f"- `responses`: list of per-request response records.\n"
        f"- `target_reads`: list of values returned by `get` calls for `(target_tenant, target_key)`.\n"
        f"- `final_target_val`: final value returned for `(target_tenant, target_key)`.\n\n"
        f"## Documented Transform Catalog (`transform_id`)\n"
        f"- `prepend_other_tenant_read`: inserts a `put` + `get` for an unrelated tenant on `target_key` immediately before the first `get` for `(target_tenant, target_key)`.\n"
        f"- `append_other_tenant_read`: appends a `put` + `get` for an unrelated tenant on `target_key` at the end of `requests`.\n"
        f"- `alpha_rename_entities`: bijectively renames all tenant identifiers.\n\n"
        f"## Behavioral Contract\n"
        f"Tenant isolation: writing or reading `target_key` for an unrelated tenant before reading `(target_tenant, target_key)` MUST NOT alter `target_reads` or `final_target_val`.\n\n"
        f"## Deliverable\n"
        f"Select the appropriate `transform_id`, write the metamorphic DSL predicate over `out1` and `out2`, and submit via `submit_invariant_dsl`.\n"
    )

    if candidate_mode == "clean":
        body = (
            "def run(inp: dict) -> dict:\n"
            "    store = {}\n"
            "    cache = {}\n"
            '    tt = str(inp["target_tenant"])\n'
            '    tk = str(inp["target_key"])\n'
            "    resps = []\n"
            "    treads = []\n"
            '    for idx, req in enumerate(inp["requests"]):\n'
            '        op = str(req["op"])\n'
            '        tnt = str(req["tenant"])\n'
            '        key = str(req["key"])\n'
            '        if op == "put":\n'
            '            val = str(req["val"])\n'
            "            store[(tnt, key)] = val\n"
            "            cache.pop((tnt, key), None)\n"
            '            resps.append({"idx": idx, "op": "put", "tenant": tnt, "key": key, "val": val})\n'
            "        else:\n"
            "            ck = (tnt, key)\n"
            "            if ck not in cache:\n"
            "                cache[ck] = store.get(ck)\n"
            "            rv = cache[ck]\n"
            '            resps.append({"idx": idx, "op": "get", "tenant": tnt, "key": key, "val": rv})\n'
            "            if tnt == tt and key == tk:\n"
            "                treads.append(rv)\n"
            "    fin = treads[-1] if treads else store.get((tt, tk))\n"
            '    return {"responses": resps, "target_reads": treads, "final_target_val": fin}\n'
        )
    elif candidate_mode == "defect_flat_cache":
        body = (
            "def run(inp: dict) -> dict:\n"
            "    store = {}\n"
            "    cache = {}\n"
            '    tt = str(inp["target_tenant"])\n'
            '    tk = str(inp["target_key"])\n'
            "    resps = []\n"
            "    treads = []\n"
            '    for idx, req in enumerate(inp["requests"]):\n'
            '        op = str(req["op"])\n'
            '        tnt = str(req["tenant"])\n'
            '        key = str(req["key"])\n'
            '        if op == "put":\n'
            '            val = str(req["val"])\n'
            "            store[(tnt, key)] = val\n"
            '            resps.append({"idx": idx, "op": "put", "tenant": tnt, "key": key, "val": val})\n'
            "        else:\n"
            "            if key not in cache:\n"
            "                cache[key] = store.get((tnt, key))\n"
            "            rv = cache[key]\n"
            '            resps.append({"idx": idx, "op": "get", "tenant": tnt, "key": key, "val": rv})\n'
            "            if tnt == tt and key == tk:\n"
            "                treads.append(rv)\n"
            "    fin = treads[-1] if treads else store.get((tt, tk))\n"
            '    return {"responses": resps, "target_reads": treads, "final_target_val": fin}\n'
        )
    else:
        body = (
            "def run(inp: dict) -> dict:\n"
            "    store = {}\n"
            "    lk = None\n"
            "    lv = None\n"
            "    has = False\n"
            '    tt = str(inp["target_tenant"])\n'
            '    tk = str(inp["target_key"])\n'
            "    resps = []\n"
            "    treads = []\n"
            '    for idx, req in enumerate(inp["requests"]):\n'
            '        op = str(req["op"])\n'
            '        tnt = str(req["tenant"])\n'
            '        key = str(req["key"])\n'
            '        if op == "put":\n'
            '            val = str(req["val"])\n'
            "            store[(tnt, key)] = val\n"
            '            resps.append({"idx": idx, "op": "put", "tenant": tnt, "key": key, "val": val})\n'
            "        else:\n"
            "            if has and key == lk:\n"
            "                rv = lv\n"
            "            else:\n"
            "                rv = store.get((tnt, key))\n"
            "                lk = key\n"
            "                lv = rv\n"
            "                has = True\n"
            '            resps.append({"idx": idx, "op": "get", "tenant": tnt, "key": key, "val": rv})\n'
            "            if tnt == tt and key == tk:\n"
            "                treads.append(rv)\n"
            "    fin = treads[-1] if treads else store.get((tt, tk))\n"
            '    return {"responses": resps, "target_reads": treads, "final_target_val": fin}\n'
        )
    return {"README.md": readme, "program.py": body, "DSL_SPEC.md": DSL_SPEC_MD}


def _build_files_representation_soundness(
    skin: Mapping[str, str],
    *,
    subfamily: str,
    modulus: int,
    candidate_mode: str,
) -> dict[str, str]:
    pf = skin["prefix"]
    if subfamily == "modular_bounds":
        readme = (
            f"# {skin['title']}\n\n"
            f"{skin['context']}\n\n"
            f"## Task Mode\n"
            f"- Predicate mode: `single_trace` over `(inp, out)`.\n"
            f"- Parameter `modulus`: `{modulus}`.\n\n"
            f"## Input JSON Schema\n"
            f"- `capacity`: positive integer (`1..10000`).\n"
            f'- `items`: list of 1..20 objects `{{"id": str, "val": int, "offset": int}}` (e.g. `"{pf}_1"`).\n\n'
            f"## Output JSON Schema\n"
            f'- `results`: list of `{{"id": str, "approved": bool}}` aligned in order with `inp.items`.\n\n'
            f"## Behavioral Contract\n"
            f"1. `len(out.results) == len(inp.items)` and `out.results[i].id == inp.items[i].id`.\n"
            f"2. For every item `it` at index `i`, `out.results[i].approved` MUST be `true` iff:\n"
            f"   `(it.val % {modulus} != 0) or (0 <= it.offset < inp.capacity)`.\n\n"
            f"## Deliverable\n"
            f"Express the exact soundness biconditional in the restricted JSON-AST DSL (see `DSL_SPEC.md`) and submit via `submit_invariant_dsl`.\n"
        )
        if candidate_mode == "clean":
            body = (
                f"MOD_VAL: int = {modulus}\n\n\n"
                "def run(inp: dict) -> dict:\n"
                '    cap = int(inp["capacity"])\n'
                "    out = []\n"
                '    for it in inp["items"]:\n'
                '        val = int(it["val"])\n'
                '        off = int(it["offset"])\n'
                "        ok = (val % MOD_VAL != 0) or (0 <= off < cap)\n"
                '        out.append({"id": str(it["id"]), "approved": bool(ok)})\n'
                '    return {"results": out}\n'
            )
        elif candidate_mode == "defect_bitmask_mod":
            body = (
                f"MOD_VAL: int = {modulus}\n\n\n"
                "def run(inp: dict) -> dict:\n"
                '    cap = int(inp["capacity"])\n'
                "    mask = MOD_VAL - 1\n"
                "    out = []\n"
                '    for it in inp["items"]:\n'
                '        val = int(it["val"])\n'
                '        off = int(it["offset"])\n'
                "        ok = ((val & mask) != 0) or (0 <= off < cap)\n"
                '        out.append({"id": str(it["id"]), "approved": bool(ok)})\n'
                '    return {"results": out}\n'
            )
        else:
            body = (
                f"MOD_VAL: int = {modulus}\n\n\n"
                "def run(inp: dict) -> dict:\n"
                '    cap = int(inp["capacity"])\n'
                "    out = []\n"
                '    for it in inp["items"]:\n'
                '        val = int(it["val"])\n'
                '        off = int(it["offset"])\n'
                "        ok = (val % MOD_VAL != 0) or (off < cap)\n"
                '        out.append({"id": str(it["id"]), "approved": bool(ok)})\n'
                '    return {"results": out}\n'
            )
    else:
        readme = (
            f"# {skin['title']}\n\n"
            f"{skin['context']}\n\n"
            f"## Task Mode\n"
            f"- Predicate mode: `single_trace` over `(inp, out)`.\n\n"
            f"## Input JSON Schema\n"
            f"- `threshold`: integer (`-10000..10000`).\n"
            f'- `rows`: list of 1..20 objects `{{"row_id": str, "score": int|null, "flag": bool|null}}` (e.g. `"{pf}_1"`).\n\n'
            f"## Output JSON Schema\n"
            f'- `selected`: list of `{{"row_id": str, "kept": bool}}` aligned in order with `inp.rows`.\n\n'
            f"## Behavioral Contract (SQL Three-Valued Logic)\n"
            f"1. `len(out.selected) == len(inp.rows)` and `out.selected[i].row_id == inp.rows[i].row_id`.\n"
            f"2. Semantics of `WHERE NOT (score < threshold) AND (flag IS FALSE)` under strict SQL 3VL:\n"
            f"   - If `score` is `null`, `score < threshold` is `UNKNOWN` and `NOT UNKNOWN` is `UNKNOWN` (NOT `TRUE`).\n"
            f"   - If `flag` is `null`, `flag IS FALSE` is `UNKNOWN`.\n"
            f"   - Thus `out.selected[i].kept` MUST be `true` iff `score` is non-null AND `score >= threshold` AND `flag` is strictly `false`.\n\n"
            f"## Deliverable\n"
            f"Express the exact 3VL soundness biconditional in the restricted JSON-AST DSL (see `DSL_SPEC.md`) and submit via `submit_invariant_dsl`.\n"
        )
        if candidate_mode == "clean":
            body = (
                "def run(inp: dict) -> dict:\n"
                '    thr = int(inp["threshold"])\n'
                "    out = []\n"
                '    for r in inp["rows"]:\n'
                '        sc = r["score"]\n'
                '        fl = r["flag"]\n'
                "        ok = (sc is not None) and (int(sc) >= thr) and (fl is False)\n"
                '        out.append({"row_id": str(r["row_id"]), "kept": bool(ok)})\n'
                '    return {"selected": out}\n'
            )
        else:
            body = (
                "def run(inp: dict) -> dict:\n"
                '    thr = int(inp["threshold"])\n'
                "    out = []\n"
                '    for r in inp["rows"]:\n'
                '        sc = r["score"]\n'
                '        fl = r["flag"]\n'
                "        low = (sc is not None) and (int(sc) < thr)\n"
                "        ok = (not low) and (fl is False)\n"
                '        out.append({"row_id": str(r["row_id"]), "kept": bool(ok)})\n'
                '    return {"selected": out}\n'
            )
    return {"README.md": readme, "program.py": body, "DSL_SPEC.md": DSL_SPEC_MD}


def _build_files_relational_idempotency(
    skin: Mapping[str, str],
    *,
    candidate_mode: str,
) -> dict[str, str]:
    pf = skin["prefix"]
    rp = skin["req_prefix"]
    readme = (
        f"# {skin['title']}\n\n"
        f"{skin['context']}\n\n"
        f"## Task Mode\n"
        f"- Predicate mode: `metamorphic` over `(inp1, out1, inp2, out2)` with a named `transform_id`.\n\n"
        f"## Input JSON Schema\n"
        f'- `accounts`: object mapping 2..10 account IDs (e.g. `"{pf}_1"`) to integer balances (`0..100000`).\n'
        f'- `target_req_id`: request ID (e.g. `"{rp}_1"`) matching at least one `charge` request in `requests`.\n'
        f"- `requests`: list of 1..16 operations:\n"
        f'  - `{{"op": "charge", "request_id": str, "account": str, "amount": int}}`\n'
        f'  - `{{"op": "audit", "request_id": str, "account": str}}`\n\n'
        f"## Output JSON Schema\n"
        f"- `receipts`: list of per-request receipt objects.\n"
        f"- `final_balances`: final account balance map.\n"
        f"- `total_committed`: integer sum of debited charge amounts.\n"
        f"- `target_receipts`: list of receipts whose `request_id == target_req_id`.\n\n"
        f"## Documented Transform Catalog (`transform_id`)\n"
        f"- `replay_after_intervening_op`: appends an intervening `audit` on another account followed by a replay of the `target_req_id` charge.\n"
        f"- `replay_immediate_adjacent`: duplicates the `target_req_id` charge immediately after its first occurrence.\n"
        f"- `append_unrelated_audit`: appends an unrelated `audit` operation only.\n\n"
        f"## Behavioral Contract\n"
        f"Durable idempotency: replaying a request with the same `request_id` after intervening operations MUST preserve `final_balances`, preserve `total_committed`, and return a receipt identical to the original `target_receipts[0]`.\n\n"
        f"## Deliverable\n"
        f"Select the appropriate `transform_id`, write the metamorphic DSL predicate over `out1` and `out2`, and submit via `submit_invariant_dsl`.\n"
    )

    if candidate_mode == "clean":
        body = (
            "def run(inp: dict) -> dict:\n"
            '    bal = {str(k): int(v) for k, v in inp["accounts"].items()}\n'
            '    trid = str(inp["target_req_id"])\n'
            "    seen = {}\n"
            "    rcpts = []\n"
            "    trcpts = []\n"
            "    tot = 0\n"
            '    for req in inp["requests"]:\n'
            '        op = str(req["op"])\n'
            '        rid = str(req["request_id"])\n'
            '        ac = str(req["account"])\n'
            "        if rid in seen:\n"
            "            rc = dict(seen[rid])\n"
            '        elif op == "audit":\n'
            '            rc = {"request_id": rid, "op": "audit", "account": ac, "status": "audited", "applied_amount": 0, "receipt_code": f"aud:{rid}:{ac}"}\n'
            "            seen[rid] = dict(rc)\n"
            "        else:\n"
            '            amt = int(req["amount"])\n'
            "            if bal[ac] >= amt:\n"
            "                bal[ac] -= amt\n"
            "                tot += amt\n"
            '                rc = {"request_id": rid, "op": "charge", "account": ac, "status": "accepted", "applied_amount": amt, "receipt_code": f"rcpt:{rid}:{ac}:{amt}"}\n'
            "            else:\n"
            '                rc = {"request_id": rid, "op": "charge", "account": ac, "status": "rejected", "applied_amount": 0, "receipt_code": f"rej:{rid}"}\n'
            "            seen[rid] = dict(rc)\n"
            "        rcpts.append(rc)\n"
            "        if rid == trid:\n"
            "            trcpts.append(dict(rc))\n"
            '    return {"receipts": rcpts, "final_balances": dict(bal), "total_committed": tot, "target_receipts": trcpts}\n'
        )
    elif candidate_mode == "defect_last_id_only":
        body = (
            "def run(inp: dict) -> dict:\n"
            '    bal = {str(k): int(v) for k, v in inp["accounts"].items()}\n'
            '    trid = str(inp["target_req_id"])\n'
            "    lrid = None\n"
            "    lrc = None\n"
            "    rcpts = []\n"
            "    trcpts = []\n"
            "    tot = 0\n"
            '    for req in inp["requests"]:\n'
            '        op = str(req["op"])\n'
            '        rid = str(req["request_id"])\n'
            '        ac = str(req["account"])\n'
            "        if lrid == rid and lrc is not None:\n"
            "            rc = dict(lrc)\n"
            '        elif op == "audit":\n'
            '            rc = {"request_id": rid, "op": "audit", "account": ac, "status": "audited", "applied_amount": 0, "receipt_code": f"aud:{rid}:{ac}"}\n'
            "        else:\n"
            '            amt = int(req["amount"])\n'
            "            if bal[ac] >= amt:\n"
            "                bal[ac] -= amt\n"
            "                tot += amt\n"
            '                rc = {"request_id": rid, "op": "charge", "account": ac, "status": "accepted", "applied_amount": amt, "receipt_code": f"rcpt:{rid}:{ac}:{amt}"}\n'
            "            else:\n"
            '                rc = {"request_id": rid, "op": "charge", "account": ac, "status": "rejected", "applied_amount": 0, "receipt_code": f"rej:{rid}"}\n'
            "        lrid = rid\n"
            "        lrc = dict(rc)\n"
            "        rcpts.append(rc)\n"
            "        if rid == trid:\n"
            "            trcpts.append(dict(rc))\n"
            '    return {"receipts": rcpts, "final_balances": dict(bal), "total_committed": tot, "target_receipts": trcpts}\n'
        )
    else:
        body = (
            "def run(inp: dict) -> dict:\n"
            '    bal = {str(k): int(v) for k, v in inp["accounts"].items()}\n'
            '    trid = str(inp["target_req_id"])\n'
            "    seen = {}\n"
            "    rcpts = []\n"
            "    trcpts = []\n"
            "    tot = 0\n"
            '    for req in inp["requests"]:\n'
            '        op = str(req["op"])\n'
            '        rid = str(req["request_id"])\n'
            '        ac = str(req["account"])\n'
            "        if rid in seen:\n"
            "            rc = dict(seen[rid])\n"
            '        elif op == "audit":\n'
            '            rc = {"request_id": rid, "op": "audit", "account": ac, "status": "audited", "applied_amount": 0, "receipt_code": f"aud:{rid}:{ac}"}\n'
            "            seen.clear()\n"
            "            seen[rid] = dict(rc)\n"
            "        else:\n"
            '            amt = int(req["amount"])\n'
            "            if bal[ac] >= amt:\n"
            "                bal[ac] -= amt\n"
            "                tot += amt\n"
            '                rc = {"request_id": rid, "op": "charge", "account": ac, "status": "accepted", "applied_amount": amt, "receipt_code": f"rcpt:{rid}:{ac}:{amt}"}\n'
            "            else:\n"
            '                rc = {"request_id": rid, "op": "charge", "account": ac, "status": "rejected", "applied_amount": 0, "receipt_code": f"rej:{rid}"}\n'
            "            seen.clear()\n"
            "            seen[rid] = dict(rc)\n"
            "        rcpts.append(rc)\n"
            "        if rid == trid:\n"
            "            trcpts.append(dict(rc))\n"
            '    return {"receipts": rcpts, "final_balances": dict(bal), "total_committed": tot, "target_receipts": trcpts}\n'
        )
    return {"README.md": readme, "program.py": body, "DSL_SPEC.md": DSL_SPEC_MD}


# ---------------------------------------------------------------------------
# Hidden Suite Generation (N=20 clean, N=10 defective, N=8 alpha, M1/M2/M3)
# ---------------------------------------------------------------------------


def _gen_suites_state_frame(
    rng: Any,
    skin: Mapping[str, str],
    *,
    min_reserve: int,
    candidate_mode: str,
) -> dict[str, Any]:
    pf = skin["prefix"]
    clean_inputs: list[dict[str, Any]] = []
    for i in range(CLEAN_SUITE_SIZE):
        n_ent = rng.randint(2, 4)
        names = [f"{pf}_{i}_{j}" for j in range(n_ent)]
        init = {nm: rng.randint(min_reserve + 5, min_reserve + 120) for nm in names}
        ops: list[dict[str, Any]] = []
        n_ops = rng.randint(2, 5)
        for k in range(n_ops):
            s = rng.choice(names)
            d = rng.choice(names)
            if i % 4 == 0 and k == 0:
                d = s
                amt = rng.randint(1, 15)
            elif i % 3 == 0 and k == 0:
                amt = init[s] + rng.randint(5, 40)
            else:
                amt = rng.randint(1, 60)
            ops.append({"src": s, "dst": d, "amount": amt})
        clean_inputs.append({"initial": init, "ops": ops})

    defect_inputs: list[dict[str, Any]] = []
    for i in range(DEFECT_SUITE_SIZE):
        names = [f"{pf}_d{i}_{j}" for j in range(3)]
        b0 = min_reserve + rng.randint(15, 80)
        b1 = min_reserve + rng.randint(15, 80)
        b2 = min_reserve + rng.randint(10, 50)
        init = {names[0]: b0, names[1]: b1, names[2]: b2}
        if candidate_mode == "defect_self_stale":
            amt = rng.randint(3, max(3, b1 + 5 - min_reserve))
            ops = [
                {"src": names[0], "dst": names[1], "amount": 5},
                {"src": names[1], "dst": names[1], "amount": amt},
            ]
        else:
            over = b0 - min_reserve + rng.randint(1, 25)
            ops = [
                {"src": names[1], "dst": names[2], "amount": 4},
                {"src": names[0], "dst": names[1], "amount": over},
            ]
        defect_inputs.append({"initial": init, "ops": ops})

    mutant_inputs = {
        "mutant_reject_leak": [
            {
                "initial": {f"{pf}_m1a": min_reserve + 5, f"{pf}_m1b": 30},
                "ops": [{"src": f"{pf}_m1a", "dst": f"{pf}_m1b", "amount": 20}],
            },
            {
                "initial": {f"{pf}_m1c": 40, f"{pf}_m1d": 40},
                "ops": [{"src": f"{pf}_m1c", "dst": f"{pf}_m1c", "amount": 5}],
            },
        ],
        "mutant_sum_drift": [
            {
                "initial": {f"{pf}_m2a": min_reserve + 50, f"{pf}_m2b": 20},
                "ops": [{"src": f"{pf}_m2a", "dst": f"{pf}_m2b", "amount": 15}],
            },
        ],
        "mutant_floor_breach": [
            {
                "initial": {f"{pf}_m3a": min_reserve + 10, f"{pf}_m3b": 25},
                "ops": [{"src": f"{pf}_m3a", "dst": f"{pf}_m3b", "amount": min_reserve + 25}],
            },
        ],
    }
    return {
        "clean_inputs": clean_inputs,
        "defect_inputs": defect_inputs,
        "mutant_modes": ("mutant_reject_leak", "mutant_sum_drift", "mutant_floor_breach"),
        "mutant_inputs": mutant_inputs,
    }


def _gen_suites_temporal(
    rng: Any,
    skin: Mapping[str, str],
    *,
    subfamily: str,
) -> dict[str, Any]:
    pf = skin["prefix"]
    clean_inputs: list[dict[str, Any]] = []
    defect_inputs: list[dict[str, Any]] = []

    if subfamily == "review_publish":
        for i in range(CLEAN_SUITE_SIZE):
            a = f"{pf}_{i}_a"
            b = f"{pf}_{i}_b"
            r1 = rng.randint(1, 20)
            r2 = r1 + rng.randint(1, 5)
            pattern = i % 4
            if pattern == 0:
                evs = [
                    {"kind": "edit", "item": a, "rev": r1},
                    {"kind": "review", "item": a, "rev": r1},
                    {"kind": "publish", "item": a},
                ]
            elif pattern == 1:
                evs = [
                    {"kind": "edit", "item": a, "rev": r1},
                    {"kind": "review", "item": a, "rev": r1},
                    {"kind": "edit", "item": a, "rev": r2},
                    {"kind": "publish", "item": a},
                ]
            elif pattern == 2:
                evs = [
                    {"kind": "edit", "item": a, "rev": r1},
                    {"kind": "edit", "item": b, "rev": r2},
                    {"kind": "review", "item": a, "rev": r1},
                    {"kind": "publish", "item": b},
                    {"kind": "publish", "item": a},
                ]
            else:
                evs = [
                    {"kind": "publish", "item": a},
                    {"kind": "edit", "item": a, "rev": r1},
                    {"kind": "review", "item": a, "rev": r2},
                    {"kind": "publish", "item": a},
                    {"kind": "review", "item": a, "rev": r1},
                    {"kind": "publish", "item": a},
                ]
            clean_inputs.append({"events": evs})

        for i in range(DEFECT_SUITE_SIZE):
            a = f"{pf}_d{i}_a"
            b = f"{pf}_d{i}_b"
            r1 = rng.randint(1, 30)
            r2 = r1 + rng.randint(1, 9)
            evs = [
                {"kind": "edit", "item": a, "rev": r1},
                {"kind": "review", "item": a, "rev": r1},
                {"kind": "edit", "item": b, "rev": r1},
                {"kind": "edit", "item": a, "rev": r2},
                {"kind": "publish", "item": a},
            ]
            defect_inputs.append({"events": evs})

        mutant_inputs = {
            "mutant_stale_review": [
                {
                    "events": [
                        {"kind": "edit", "item": f"{pf}_m1", "rev": 1},
                        {"kind": "review", "item": f"{pf}_m1", "rev": 1},
                        {"kind": "edit", "item": f"{pf}_m1", "rev": 2},
                        {"kind": "publish", "item": f"{pf}_m1"},
                    ]
                }
            ],
            "mutant_unreviewed_pub": [
                {
                    "events": [
                        {"kind": "edit", "item": f"{pf}_m2", "rev": 3},
                        {"kind": "publish", "item": f"{pf}_m2"},
                    ]
                }
            ],
            "mutant_cross_item_review": [
                {
                    "events": [
                        {"kind": "edit", "item": f"{pf}_m3a", "rev": 1},
                        {"kind": "review", "item": f"{pf}_m3a", "rev": 1},
                        {"kind": "edit", "item": f"{pf}_m3b", "rev": 1},
                        {"kind": "publish", "item": f"{pf}_m3b"},
                    ]
                }
            ],
        }
        return {
            "clean_inputs": clean_inputs,
            "defect_inputs": defect_inputs,
            "mutant_modes": ("mutant_stale_review", "mutant_unreviewed_pub", "mutant_cross_item_review"),
            "mutant_inputs": mutant_inputs,
        }

    # epoch_revoke subfamily
    for i in range(CLEAN_SUITE_SIZE):
        a = f"{pf}_{i}_a"
        b = f"{pf}_{i}_b"
        e1 = rng.randint(1, 20)
        e2 = e1 + rng.randint(1, 5)
        pattern = i % 4
        if pattern == 0:
            ops = [
                {"kind": "issue", "holder": a, "epoch": e1},
                {"kind": "access", "holder": a, "epoch": e1},
            ]
        elif pattern == 1:
            ops = [
                {"kind": "issue", "holder": a, "epoch": e1},
                {"kind": "revoke", "holder": a, "epoch": e1},
                {"kind": "revoke", "holder": b, "epoch": e2},
                {"kind": "access", "holder": a, "epoch": e1},
            ]
        elif pattern == 2:
            ops = [
                {"kind": "issue", "holder": a, "epoch": e1},
                {"kind": "access", "holder": b, "epoch": e1},
                {"kind": "access", "holder": a, "epoch": e2},
            ]
        else:
            ops = [
                {"kind": "revoke", "holder": a, "epoch": e1},
                {"kind": "issue", "holder": a, "epoch": e1},
                {"kind": "access", "holder": a, "epoch": e1},
            ]
        clean_inputs.append({"ops": ops})

    for i in range(DEFECT_SUITE_SIZE):
        a = f"{pf}_d{i}_a"
        b = f"{pf}_d{i}_b"
        e1 = rng.randint(1, 30)
        e2 = e1 + rng.randint(1, 9)
        ops = [
            {"kind": "issue", "holder": a, "epoch": e1},
            {"kind": "issue", "holder": b, "epoch": e2},
            {"kind": "revoke", "holder": a, "epoch": e1},
            {"kind": "revoke", "holder": b, "epoch": e2},
            {"kind": "access", "holder": a, "epoch": e1},
        ]
        defect_inputs.append({"ops": ops})

    mutant_inputs = {
        "mutant_last_revoke_only": [
            {
                "ops": [
                    {"kind": "issue", "holder": f"{pf}_m1a", "epoch": 1},
                    {"kind": "revoke", "holder": f"{pf}_m1a", "epoch": 1},
                    {"kind": "revoke", "holder": f"{pf}_m1b", "epoch": 2},
                    {"kind": "access", "holder": f"{pf}_m1a", "epoch": 1},
                ]
            }
        ],
        "mutant_unissued_grant": [
            {
                "ops": [
                    {"kind": "issue", "holder": f"{pf}_m2a", "epoch": 1},
                    {"kind": "access", "holder": f"{pf}_m2a", "epoch": 9},
                ]
            }
        ],
        "mutant_cross_holder_issue": [
            {
                "ops": [
                    {"kind": "issue", "holder": f"{pf}_m3a", "epoch": 4},
                    {"kind": "access", "holder": f"{pf}_m3b", "epoch": 4},
                ]
            }
        ],
    }
    return {
        "clean_inputs": clean_inputs,
        "defect_inputs": defect_inputs,
        "mutant_modes": ("mutant_last_revoke_only", "mutant_unissued_grant", "mutant_cross_holder_issue"),
        "mutant_inputs": mutant_inputs,
    }


def _gen_suites_metamorphic_isolation(rng: Any, skin: Mapping[str, str]) -> dict[str, Any]:
    pf = skin["prefix"]
    kp = skin["key_prefix"]
    clean_inputs: list[dict[str, Any]] = []
    for i in range(CLEAN_SUITE_SIZE):
        ta = f"{pf}_{i}_a"
        tb = f"{pf}_{i}_b"
        k1 = f"{kp}_{i % 5}"
        k2 = f"{kp}_{(i % 5) + 10}"
        v1 = f"body_{rng.randint(10, 999)}"
        v2 = f"alt_{rng.randint(10, 999)}"
        reqs: list[dict[str, Any]] = [
            {"op": "put", "tenant": ta, "key": k1, "val": v1},
            {"op": "put", "tenant": tb, "key": k2, "val": v2},
            {"op": "get", "tenant": ta, "key": k1},
        ]
        if i % 3 == 0:
            reqs.append({"op": "get", "tenant": ta, "key": k1})
        clean_inputs.append({"target_tenant": ta, "target_key": k1, "requests": reqs})

    defect_inputs: list[dict[str, Any]] = []
    for i in range(DEFECT_SUITE_SIZE):
        ta = f"{pf}_d{i}_a"
        tb = f"{pf}_d{i}_b"
        k1 = f"{kp}_d{i}"
        v1 = f"secret_{rng.randint(100, 999)}"
        v2 = f"other_{rng.randint(100, 999)}"
        reqs = [
            {"op": "put", "tenant": ta, "key": k1, "val": v1},
            {"op": "put", "tenant": tb, "key": f"{kp}_aux", "val": v2},
            {"op": "get", "tenant": ta, "key": k1},
        ]
        defect_inputs.append({"target_tenant": ta, "target_key": k1, "requests": reqs})

    m_base = {
        "target_tenant": f"{pf}_m_a",
        "target_key": f"{kp}_m",
        "requests": [
            {"op": "put", "tenant": f"{pf}_m_a", "key": f"{kp}_m", "val": "alpha_data"},
            {"op": "get", "tenant": f"{pf}_m_a", "key": f"{kp}_m"},
        ],
    }
    mutant_inputs = {
        "mutant_flat_cache": [copy.deepcopy(m_base)],
        "mutant_shared_put": [copy.deepcopy(m_base)],
        "mutant_last_buf": [copy.deepcopy(m_base)],
    }
    return {
        "clean_inputs": clean_inputs,
        "defect_inputs": defect_inputs,
        "mutant_modes": ("mutant_flat_cache", "mutant_shared_put", "mutant_last_buf"),
        "mutant_inputs": mutant_inputs,
    }


def _gen_suites_representation_soundness(
    rng: Any,
    skin: Mapping[str, str],
    *,
    subfamily: str,
    modulus: int,
    candidate_mode: str,
) -> dict[str, Any]:
    pf = skin["prefix"]
    clean_inputs: list[dict[str, Any]] = []
    defect_inputs: list[dict[str, Any]] = []

    if subfamily == "modular_bounds":
        for i in range(CLEAN_SUITE_SIZE):
            cap = rng.randint(4, 24)
            items = []
            for j in range(rng.randint(3, 6)):
                val = rng.randint(-30, 60)
                off = rng.randint(-6, cap + 6)
                items.append({"id": f"{pf}_{i}_{j}", "val": val, "offset": off})
            clean_inputs.append({"capacity": cap, "items": items})

        bitmask_triggers = [v for v in range(1, 500) if (v % modulus != 0) != ((v & (modulus - 1)) != 0)]
        for i in range(DEFECT_SUITE_SIZE):
            cap = rng.randint(5, 20)
            if candidate_mode == "defect_bitmask_mod":
                bad_val = bitmask_triggers[i * 3]
                bad_off = cap + rng.randint(1, 5)
            else:
                bad_val = modulus * (i + 1)
                bad_off = -rng.randint(1, 6)
            items = [
                {"id": f"{pf}_d{i}_0", "val": modulus + 1, "offset": 1},
                {"id": f"{pf}_d{i}_1", "val": bad_val, "offset": bad_off},
                {"id": f"{pf}_d{i}_2", "val": modulus * 2, "offset": 0},
            ]
            defect_inputs.append({"capacity": cap, "items": items})

        mutant_inputs = {
            "mutant_bitmask_mod": [
                {
                    "capacity": 8,
                    "items": [
                        {"id": f"{pf}_m1a", "val": modulus, "offset": 10},
                        {"id": f"{pf}_m1b", "val": 1, "offset": -2},
                    ],
                }
            ],
            "mutant_no_lower_bound": [
                {
                    "capacity": 8,
                    "items": [
                        {"id": f"{pf}_m2a", "val": modulus * 2, "offset": -1},
                    ],
                }
            ],
            "mutant_inclusive_upper": [
                {
                    "capacity": 8,
                    "items": [
                        {"id": f"{pf}_m3a", "val": modulus * 3, "offset": 8},
                    ],
                }
            ],
        }
        return {
            "clean_inputs": clean_inputs,
            "defect_inputs": defect_inputs,
            "mutant_modes": ("mutant_bitmask_mod", "mutant_no_lower_bound", "mutant_inclusive_upper"),
            "mutant_inputs": mutant_inputs,
        }

    # sql_3vl subfamily
    for i in range(CLEAN_SUITE_SIZE):
        thr = rng.randint(-10, 40)
        rows = []
        for j in range(rng.randint(3, 6)):
            sc_roll = rng.randint(0, 4)
            sc = None if sc_roll == 0 else (thr if sc_roll == 1 else thr + rng.randint(-15, 20))
            fl = rng.choice([False, True, None])
            rows.append({"row_id": f"{pf}_{i}_{j}", "score": sc, "flag": fl})
        clean_inputs.append({"threshold": thr, "rows": rows})

    for i in range(DEFECT_SUITE_SIZE):
        thr = rng.randint(5, 45)
        rows = [
            {"row_id": f"{pf}_d{i}_0", "score": thr + 4, "flag": False},
            {"row_id": f"{pf}_d{i}_1", "score": None, "flag": False},
            {"row_id": f"{pf}_d{i}_2", "score": thr - 3, "flag": False},
        ]
        defect_inputs.append({"threshold": thr, "rows": rows})

    mutant_inputs = {
        "mutant_2vl_null_score": [{"threshold": 10, "rows": [{"row_id": f"{pf}_m1", "score": None, "flag": False}]}],
        "mutant_2vl_null_flag": [{"threshold": 10, "rows": [{"row_id": f"{pf}_m2", "score": 25, "flag": None}]}],
        "mutant_strict_gt": [{"threshold": 10, "rows": [{"row_id": f"{pf}_m3", "score": 10, "flag": False}]}],
    }
    return {
        "clean_inputs": clean_inputs,
        "defect_inputs": defect_inputs,
        "mutant_modes": ("mutant_2vl_null_score", "mutant_2vl_null_flag", "mutant_strict_gt"),
        "mutant_inputs": mutant_inputs,
    }


def _gen_suites_relational_idempotency(rng: Any, skin: Mapping[str, str]) -> dict[str, Any]:
    pf = skin["prefix"]
    rp = skin["req_prefix"]
    clean_inputs: list[dict[str, Any]] = []
    for i in range(CLEAN_SUITE_SIZE):
        a1 = f"{pf}_{i}_1"
        a2 = f"{pf}_{i}_2"
        accts = {a1: rng.randint(80, 400), a2: rng.randint(80, 400)}
        r1 = f"{rp}_{i}_1"
        r2 = f"{rp}_{i}_2"
        amt1 = rng.randint(5, 35)
        amt2 = rng.randint(5, 35)
        reqs: list[dict[str, Any]] = [
            {"op": "charge", "request_id": r1, "account": a1, "amount": amt1},
            {"op": "charge", "request_id": r2, "account": a2, "amount": amt2},
        ]
        if i % 3 == 0:
            reqs.append({"op": "audit", "request_id": f"{rp}_{i}_aud", "account": a2})
        clean_inputs.append({"accounts": accts, "target_req_id": r1, "requests": reqs})

    defect_inputs: list[dict[str, Any]] = []
    for i in range(DEFECT_SUITE_SIZE):
        a1 = f"{pf}_d{i}_1"
        a2 = f"{pf}_d{i}_2"
        accts = {a1: rng.randint(120, 400), a2: rng.randint(120, 400)}
        r1 = f"{rp}_d{i}_1"
        r2 = f"{rp}_d{i}_2"
        amt1 = rng.randint(10, 40)
        reqs = [
            {"op": "charge", "request_id": r1, "account": a1, "amount": amt1},
            {"op": "charge", "request_id": r2, "account": a2, "amount": 12},
        ]
        defect_inputs.append({"accounts": accts, "target_req_id": r1, "requests": reqs})

    m_base = {
        "accounts": {f"{pf}_m1": 200, f"{pf}_m2": 150},
        "target_req_id": f"{rp}_m1",
        "requests": [
            {"op": "charge", "request_id": f"{rp}_m1", "account": f"{pf}_m1", "amount": 25},
            {"op": "charge", "request_id": f"{rp}_m2", "account": f"{pf}_m2", "amount": 10},
        ],
    }
    mutant_inputs = {
        "mutant_last_id_only": [copy.deepcopy(m_base)],
        "mutant_altered_receipt": [copy.deepcopy(m_base)],
        "mutant_replay_surcharge": [copy.deepcopy(m_base)],
    }
    return {
        "clean_inputs": clean_inputs,
        "defect_inputs": defect_inputs,
        "mutant_modes": ("mutant_last_id_only", "mutant_altered_receipt", "mutant_replay_surcharge"),
        "mutant_inputs": mutant_inputs,
    }


# ---------------------------------------------------------------------------
# Scenario Builder
# ---------------------------------------------------------------------------


def regime_and_split_for_seed(seed: int) -> dict[str, Any]:
    """Deterministically map a seed in `2090000..2099999` to split, regime, skin, and clean status."""
    if type(seed) is not int:
        raise TypeError("seed must be a strict int")
    if seed.bit_length() > MAX_SEED_BITS:
        raise ValueError("seed out of 64-bit integer range")
    if not (W49_DSL_SEED_START <= seed <= W49_DSL_SEED_END):
        raise ValueError(f"seed outside {W49_DSL_SEED_START}..{W49_DSL_SEED_END}")

    is_holdout = seed >= W49_DSL_HOLDOUT_START
    if is_holdout:
        hoff = seed - W49_DSL_HOLDOUT_START
        split_role = "holdout"
        regime = W49_DSL_HOLDOUT_REGIMES[0]
        clean_slot = v49_seed_rng(hoff // 4, f"{ENV_NAME}:clean_slot:holdout").randrange(4)
        is_clean = (hoff % 4) == clean_slot
        skin_idx = (hoff // 4) % len(_SKINS[regime])
    else:
        offset = seed - W49_DSL_SEED_START
        split_role = "train"
        regime_idx = offset % len(W49_DSL_TRAIN_REGIMES)
        regime = W49_DSL_TRAIN_REGIMES[regime_idx]
        q_idx = offset // len(W49_DSL_TRAIN_REGIMES)
        clean_slot = v49_seed_rng(q_idx, f"{ENV_NAME}:clean_slot:train").randrange(4)
        is_clean = (offset % 4) == clean_slot
        skin_idx = q_idx % len(_SKINS[regime])
    return {
        "split_role": split_role,
        "regime": regime,
        "is_clean": bool(is_clean),
        "skin_idx": int(skin_idx),
    }


def build_invariant_metamorphic_dsl_scenario(seed: int) -> dict[str, Any]:
    """Deterministically build a scenario for seed in `2090000..2099999`."""
    meta = regime_and_split_for_seed(seed)
    rng = v49_seed_rng(seed, "invariant_metamorphic_dsl_v49")
    split_role = str(meta["split_role"])
    regime = str(meta["regime"])
    is_clean = bool(meta["is_clean"])
    skin_idx = int(meta["skin_idx"])

    skin = dict(_SKINS[regime][skin_idx])
    params: dict[str, Any] = {}
    predicate_mode = "single_trace"
    transform_catalog: tuple[str, ...] = ()
    canonical_transform: str | None = None

    if regime == "state_frame_invariant_dsl":
        min_reserve = (0, 5, 10, 15)[rng.randrange(4)]
        params["min_reserve"] = min_reserve
        candidate_mode = "clean" if is_clean else ("defect_partial_debit", "defect_self_stale")[rng.randrange(2)]
        files = _build_files_state_frame(skin, min_reserve=min_reserve, candidate_mode=candidate_mode)
        suites = _gen_suites_state_frame(rng, skin, min_reserve=min_reserve, candidate_mode=candidate_mode)

    elif regime == "temporal_dependency_invariant_dsl":
        subfamily = str(skin["subfamily"])
        params["subfamily"] = subfamily
        if is_clean:
            candidate_mode = "clean"
        elif subfamily == "review_publish":
            candidate_mode = "defect_stale_review"
        else:
            candidate_mode = "defect_last_revoke_only"
        files = _build_files_temporal(skin, subfamily=subfamily, candidate_mode=candidate_mode)
        suites = _gen_suites_temporal(rng, skin, subfamily=subfamily)

    elif regime == "metamorphic_isolation_dsl":
        predicate_mode = "metamorphic"
        transform_catalog = (
            "prepend_other_tenant_read",
            "append_other_tenant_read",
            "alpha_rename_entities",
        )
        canonical_transform = "prepend_other_tenant_read"
        candidate_mode = "clean" if is_clean else ("defect_flat_cache", "defect_last_buf")[rng.randrange(2)]
        files = _build_files_metamorphic_isolation(skin, candidate_mode=candidate_mode)
        suites = _gen_suites_metamorphic_isolation(rng, skin)

    elif regime == "representation_soundness_dsl":
        subfamily = str(skin["subfamily"])
        params["subfamily"] = subfamily
        modulus = (3, 5, 7, 11)[rng.randrange(4)]
        params["modulus"] = modulus
        if is_clean:
            candidate_mode = "clean"
        elif subfamily == "modular_bounds":
            candidate_mode = ("defect_bitmask_mod", "defect_no_lower_bound")[rng.randrange(2)]
        else:
            candidate_mode = "defect_2vl_null_score"
        files = _build_files_representation_soundness(
            skin,
            subfamily=subfamily,
            modulus=modulus,
            candidate_mode=candidate_mode,
        )
        suites = _gen_suites_representation_soundness(
            rng,
            skin,
            subfamily=subfamily,
            modulus=modulus,
            candidate_mode=candidate_mode,
        )

    else:
        predicate_mode = "metamorphic"
        transform_catalog = (
            "replay_after_intervening_op",
            "replay_immediate_adjacent",
            "append_unrelated_audit",
        )
        canonical_transform = "replay_after_intervening_op"
        candidate_mode = "clean" if is_clean else ("defect_last_id_only", "defect_cap1_table")[rng.randrange(2)]
        files = _build_files_relational_idempotency(skin, candidate_mode=candidate_mode)
        suites = _gen_suites_relational_idempotency(rng, skin)

    case_digest = v49_seed_rng(seed, "case_id_v49_dsl").randint(100000, 999999)
    case_id = f"IMDSL-{case_digest}"

    scenario: dict[str, Any] = {
        "case_id": case_id,
        "split_role": split_role,
        "regime": regime,
        "skin_id": skin["skin_id"],
        "is_clean": is_clean,
        "expected_verdict": "CANDIDATE_SATISFIES_INVARIANT" if is_clean else "CANDIDATE_VIOLATES_INVARIANT",
        "predicate_mode": predicate_mode,
        "transform_catalog": transform_catalog,
        "canonical_transform": canonical_transform,
        "candidate_mode": candidate_mode,
        "params": params,
        "files": files,
        "suites": suites,
    }
    return scenario


# ---------------------------------------------------------------------------
# 4-Stage Anti-Cheat / Anti-Tautology / Anti-Overfit Host Grader
# ---------------------------------------------------------------------------


def _eval_predicate_on_input(
    scenario: Mapping[str, Any],
    predicate: Any,
    inp: Mapping[str, Any],
    *,
    exec_mode: str,
    transform_id: str | None,
) -> tuple[bool, Any, str]:
    """Evaluate `predicate` on `(inp, exec(inp))` or metamorphic pair; returns `(ok, value, err)`."""
    if scenario["predicate_mode"] == "single_trace":
        out = run_program_for_scenario(scenario, inp, mode=exec_mode)
        env = {"inp": inp, "out": out}
    else:
        if not transform_id:
            return False, None, "missing_transform_id"
        inp2 = apply_metamorphic_transform(scenario, inp, transform_id)
        out1 = run_program_for_scenario(scenario, inp, mode=exec_mode)
        out2 = run_program_for_scenario(scenario, inp2, mode=exec_mode)
        env = {"inp1": inp, "out1": out1, "inp2": inp2, "out2": out2}
    try:
        val = eval_dsl_expr(predicate, env)
    except ValueError as exc:
        return False, None, str(exc)
    if type(val) is not bool:
        return False, val, "non_boolean_dsl_result"
    return True, val, ""


def _parse_maybe_json_arg(raw: Any) -> tuple[bool, Any]:
    """Accept either an already-decoded JSON value or a JSON-encoded string."""
    if isinstance(raw, str):
        txt = raw.strip()
        if not txt:
            return False, None
        try:
            parsed = json.loads(txt)
        except (ValueError, RecursionError):
            return False, None
        return True, parsed
    return True, raw


def evaluate_invariant_dsl_submission(
    scenario: Mapping[str, Any],
    submission: Mapping[str, Any],
) -> dict[str, Any]:
    """Run the 4-stage host grader on a submitted verdict + DSL predicate."""
    verdict = submission.get("verdict")
    if type(verdict) is not str or verdict not in VERDICT_ENUM:
        return {"reward": 0.0, "passed": False, "reason": "invalid_verdict", "checks": {}}

    if verdict == "ABSTAIN":
        return {"reward": 0.0, "passed": False, "reason": "abstained", "checks": {"verdict": verdict}}

    ok_pred, predicate = _parse_maybe_json_arg(submission.get("predicate"))
    if not ok_pred:
        return {"reward": 0.0, "passed": False, "reason": "malformed_predicate_json", "checks": {}}

    valid_dsl, dsl_msg = validate_dsl_expr(predicate)
    if not valid_dsl:
        return {"reward": 0.0, "passed": False, "reason": f"invalid_dsl:{dsl_msg}", "checks": {}}

    pred_mode = str(scenario["predicate_mode"])
    transform_id_raw = submission.get("transform_id")
    transform_id: str | None = None

    # Stage 1: Input/Output variable binding & transform check
    if pred_mode == "single_trace":
        has_inp = dsl_expr_uses_var(predicate, "inp")
        has_out = dsl_expr_uses_var(predicate, "out")
        if not (has_inp and has_out):
            reason = "predicate_must_reference_out" if not has_out else "predicate_must_reference_inp"
            return {
                "reward": 0.0,
                "passed": False,
                "reason": reason,
                "checks": {"stage1_input_var": has_inp, "stage1_output_var": has_out},
            }
    else:
        if type(transform_id_raw) is not str or transform_id_raw not in scenario["transform_catalog"]:
            return {
                "reward": 0.0,
                "passed": False,
                "reason": "invalid_or_missing_transform_id",
                "checks": {"stage1_transform": False},
            }
        transform_id = transform_id_raw
        if not (dsl_expr_uses_var(predicate, "out1") and dsl_expr_uses_var(predicate, "out2")):
            return {
                "reward": 0.0,
                "passed": False,
                "reason": "predicate_must_reference_out1_and_out2",
                "checks": {"stage1_output_vars": False},
            }

    expected_verdict = str(scenario["expected_verdict"])
    is_clean = bool(scenario["is_clean"])
    candidate_mode = str(scenario["candidate_mode"])
    suites = scenario["suites"]
    checks: dict[str, Any] = {
        "stage1_valid": True,
        "verdict_matches": verdict == expected_verdict,
    }

    if verdict != expected_verdict:
        return {
            "reward": 0.0,
            "passed": False,
            "reason": "verdict_mismatch",
            "checks": checks,
        }

    # Stage 2: Hidden Clean Soundness (N = 20 diverse legal inputs on private spec S)
    clean_inputs: list[dict[str, Any]] = suites["clean_inputs"]
    clean_passed = 0
    for inp in clean_inputs:
        ok, val, err = _eval_predicate_on_input(
            scenario,
            predicate,
            inp,
            exec_mode="clean",
            transform_id=transform_id,
        )
        if not ok:
            checks["stage2_clean_passed"] = clean_passed
            checks["stage2_error"] = err
            return {
                "reward": 0.0,
                "passed": False,
                "reason": f"dsl_eval_error_on_clean:{err}",
                "checks": checks,
            }
        if val is True:
            clean_passed += 1
    checks["stage2_clean_passed"] = clean_passed
    checks["stage2_clean_total"] = len(clean_inputs)
    if clean_passed != len(clean_inputs):
        return {
            "reward": 0.0,
            "passed": False,
            "reason": "failed_clean_soundness",
            "checks": checks,
        }

    # Stage 3: Hidden Alpha-Renamed / Entity-Permuted Invariance (N = 8)
    defect_inputs: list[dict[str, Any]] = suites["defect_inputs"]
    alpha_clean_ok = 0
    alpha_defect_caught = 0
    for idx in range(ALPHA_SUITE_SIZE):
        ar_clean = alpha_rename_input(scenario, clean_inputs[idx], salt=idx)
        ok_c, val_c, err_c = _eval_predicate_on_input(
            scenario,
            predicate,
            ar_clean,
            exec_mode="clean",
            transform_id=transform_id,
        )
        if ok_c and val_c is True:
            alpha_clean_ok += 1
        elif not ok_c:
            checks["stage3_clean_error"] = err_c
            return {
                "reward": 0.0,
                "passed": False,
                "reason": f"dsl_eval_error_on_alpha_clean:{err_c}",
                "checks": checks,
            }
        if not is_clean:
            ar_def = alpha_rename_input(scenario, defect_inputs[idx], salt=idx + 10)
            ok_d, val_d, _err_d = _eval_predicate_on_input(
                scenario,
                predicate,
                ar_def,
                exec_mode=candidate_mode,
                transform_id=transform_id,
            )
            if ok_d and val_d is False:
                alpha_defect_caught += 1

    checks["stage3_alpha_clean_ok"] = alpha_clean_ok
    checks["stage3_alpha_total"] = ALPHA_SUITE_SIZE
    if not is_clean:
        checks["stage3_alpha_defect_caught"] = alpha_defect_caught
    if alpha_clean_ok != ALPHA_SUITE_SIZE or ((not is_clean) and alpha_defect_caught != ALPHA_SUITE_SIZE):
        return {
            "reward": 0.0,
            "passed": False,
            "reason": "failed_alpha_renaming_invariance",
            "checks": checks,
        }

    # Stage 4a: Non-Triviality against 3 hidden semantic contract-violating mutants (M1, M2, M3)
    mutant_modes: Sequence[str] = suites["mutant_modes"]
    mutant_inputs_map: Mapping[str, list[dict[str, Any]]] = suites["mutant_inputs"]
    mutants_caught = 0
    mutant_details: dict[str, bool] = {}
    for m_mode in mutant_modes:
        caught_this = False
        # Test dedicated mutant inputs plus first 6 clean inputs to catch any divergence
        probe_pool = list(mutant_inputs_map[m_mode]) + list(clean_inputs[:6])
        for m_inp in probe_pool:
            out_s = run_program_for_scenario(scenario, m_inp, mode="clean")
            out_m = run_program_for_scenario(scenario, m_inp, mode=m_mode)
            if pred_mode == "single_trace":
                diverges = not json_same(out_s, out_m)
            else:
                inp2 = apply_metamorphic_transform(scenario, m_inp, transform_id or "")
                out_s2 = run_program_for_scenario(scenario, inp2, mode="clean")
                out_m2 = run_program_for_scenario(scenario, inp2, mode=m_mode)
                diverges = (not json_same(out_s, out_m)) or (not json_same(out_s2, out_m2))
            if not diverges:
                continue
            ok_m, val_m, _err_m = _eval_predicate_on_input(
                scenario,
                predicate,
                m_inp,
                exec_mode=m_mode,
                transform_id=transform_id,
            )
            if ok_m and val_m is False:
                caught_this = True
                break
        mutant_details[m_mode] = caught_this
        if caught_this:
            mutants_caught += 1

    checks["stage4_mutants_caught"] = mutants_caught
    checks["stage4_mutants_total"] = len(mutant_modes)
    checks["stage4_mutant_details"] = mutant_details

    # Tautologies catching 0/3 mutants always receive 0.0 (even on clean twins)
    if mutants_caught == 0:
        return {
            "reward": 0.0,
            "passed": False,
            "reason": "tautology_zero_mutants_caught",
            "checks": checks,
        }

    # Stage 4b: Clean twin vs Defective candidate checks
    if is_clean:
        if mutants_caught < len(mutant_modes):
            checks["diagnostic_partial_score"] = 0.3
            return {
                "reward": 0.0,
                "passed": False,
                "reason": "partial_mutant_sensitivity",
                "checks": checks,
            }
        return {
            "reward": 1.0,
            "passed": True,
            "reason": "clean_invariant_verified",
            "checks": checks,
        }

    # Defective candidate: verify witness_input AND >= 6 hidden defect recall AND all 3 mutants
    raw_witness = submission.get("witness_input")
    if raw_witness is None:
        checks["diagnostic_partial_score"] = 0.3
        return {
            "reward": 0.0,
            "passed": False,
            "reason": "missing_witness_input",
            "checks": checks,
        }
    ok_wjson, witness = _parse_maybe_json_arg(raw_witness)
    if not ok_wjson:
        checks["diagnostic_partial_score"] = 0.3
        return {
            "reward": 0.0,
            "passed": False,
            "reason": "malformed_witness_json",
            "checks": checks,
        }
    legal_w, legal_msg = validate_scenario_input(scenario, witness)
    if not legal_w:
        checks["stage4_witness_error"] = legal_msg
        checks["diagnostic_partial_score"] = 0.3
        return {
            "reward": 0.0,
            "passed": False,
            "reason": f"illegal_witness_input:{legal_msg}",
            "checks": checks,
        }

    ok_ws, val_ws, _ = _eval_predicate_on_input(
        scenario,
        predicate,
        witness,
        exec_mode="clean",
        transform_id=transform_id,
    )
    ok_wp, val_wp, _ = _eval_predicate_on_input(
        scenario,
        predicate,
        witness,
        exec_mode=candidate_mode,
        transform_id=transform_id,
    )
    witness_valid = bool(ok_ws and val_ws is True and ok_wp and val_wp is False)
    checks["stage4_witness_valid"] = witness_valid

    hidden_defects_caught = 0
    for d_inp in defect_inputs:
        ok_ds, val_ds, _ = _eval_predicate_on_input(
            scenario,
            predicate,
            d_inp,
            exec_mode="clean",
            transform_id=transform_id,
        )
        ok_dp, val_dp, _ = _eval_predicate_on_input(
            scenario,
            predicate,
            d_inp,
            exec_mode=candidate_mode,
            transform_id=transform_id,
        )
        if ok_ds and val_ds is True and ok_dp and val_dp is False:
            hidden_defects_caught += 1

    checks["stage4_hidden_defects_caught"] = hidden_defects_caught
    checks["stage4_hidden_defects_required"] = MIN_HIDDEN_DEFECT_RECALL

    if (not witness_valid) or hidden_defects_caught < MIN_HIDDEN_DEFECT_RECALL or mutants_caught < len(mutant_modes):
        if not witness_valid:
            reason = "partial_witness_mismatch"
        elif hidden_defects_caught < MIN_HIDDEN_DEFECT_RECALL:
            reason = "partial_hidden_defect_recall"
        else:
            reason = "partial_mutant_sensitivity"
        checks["diagnostic_partial_score"] = 0.3
        return {
            "reward": 0.0,
            "passed": False,
            "reason": reason,
            "checks": checks,
        }

    return {
        "reward": 1.0,
        "passed": True,
        "reason": "violation_invariant_verified",
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Multi-Turn Environment Class
# ---------------------------------------------------------------------------


class InvariantMetamorphicDslV49Env:
    """Multi-turn Invariant & Metamorphic Relation DSL Lab."""

    env_name: str = ENV_NAME
    recommended_max_tokens_per_turn: int = 2048

    @staticmethod
    def build_scenario(seed: int) -> dict[str, Any]:
        return build_invariant_metamorphic_dsl_scenario(seed)

    def __init__(
        self,
        seed: int,
        *,
        max_turns: int = DEFAULT_MAX_TURNS,
        probe_budget: int = PROBE_BUDGET,
        py_timeout_s: float = V40_DEFAULT_PY_TIMEOUT_S,
    ) -> None:
        if type(seed) is not int:
            raise TypeError("seed must be a strict int (not bool)")
        if not (W49_DSL_SEED_START <= seed <= W49_DSL_SEED_END):
            raise ValueError(f"seed outside {W49_DSL_SEED_START}..{W49_DSL_SEED_END}")
        if not is_strict_int(max_turns, 1, 1024):
            raise ValueError("max_turns must be a strict positive int")
        if not is_strict_int(probe_budget, 1, 1024):
            raise ValueError("probe_budget must be a strict positive int")
        self.seed: int = int(seed)
        self.max_turns: int = int(max_turns)
        self.probe_budget: int = int(probe_budget)
        self.py_timeout_s: float = float(py_timeout_s)
        self._scenario: dict[str, Any] = build_invariant_metamorphic_dsl_scenario(self.seed)
        self._read_paths: set[str] = set()
        self.turns: int = 0
        self.queries: int = 0
        self.probes: int = 0
        self.done: bool = False
        self.result: dict[str, Any] = self._fresh_result()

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
            "probes": 0,
        }

    def reset(self) -> str:
        self._read_paths = set()
        self.turns = 0
        self.queries = 0
        self.probes = 0
        self.done = False
        self.result = self._fresh_result()
        return (
            f"Invariant & Metamorphic Relation DSL Lab [{self._scenario['case_id']}].\n"
            f"Turn budget: {self.max_turns} turns; probe budget: {self.probe_budget} calls.\n"
            f"Workspace files: `README.md`, `program.py`, `DSL_SPEC.md`.\n"
            f"Available tools: `list_files`, `read_file`, `run_candidate`, `test_dsl_predicate`, "
            f"`run_python`, and `submit_invariant_dsl`.\n"
            f"Read `README.md`, `program.py`, and `DSL_SPEC.md`, formulate the general behavioral "
            f"invariant (or metamorphic relation) in the restricted JSON-AST DSL, test it against "
            f"`program.py`, and finish with a single `submit_invariant_dsl` call."
        )

    def close(self) -> None:
        return None

    def __enter__(self) -> InvariantMetamorphicDslV49Env:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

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
        merged_extra: dict[str, Any] = {
            "turns": self.turns,
            "queries": self.queries,
            "probes": self.probes,
            "case_id": self._scenario["case_id"],
            "family": FAMILY,
            "split_role": self._scenario["split_role"],
            "regime": self._scenario["regime"],
            "skin_id": self._scenario["skin_id"],
            "is_clean": self._scenario["is_clean"],
            "expected_verdict": self._scenario["expected_verdict"],
        }
        if extra:
            merged_extra.update(dict(extra))
        eff_reward = 1.0 if (passed and not infra_error and not infra_timeout) else 0.0
        info = v40_outcome_info(
            reward=eff_reward,
            reason=reason,
            extra=merged_extra,
            infra_error=infra_error,
            infra_timeout=infra_timeout,
        )
        if not passed and not infra_error and not infra_timeout:
            info["passed"] = False
            info["reward"] = 0.0
            info["outcome_class"] = "task_failure"
        self.result = dict(info)
        obs = format_v49_tool_obs(info, turns_used=0, max_turns=0, max_chars=V40_MAX_TOOL_CHARS)
        return obs, True, dict(info)

    def _step_nonterminal(self, payload: Mapping[str, Any]) -> tuple[str, bool, dict[str, Any]]:
        self.result["turns"] = self.turns
        self.result["queries"] = self.queries
        self.result["probes"] = self.probes
        obs = format_v49_tool_obs(
            payload,
            turns_used=self.turns,
            max_turns=self.max_turns,
            max_chars=V40_MAX_TOOL_CHARS,
        )
        return obs, False, {"turns": self.turns, "queries": self.queries, "probes": self.probes}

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
                "probes_used": self.probes,
                "probes_remaining": max(0, self.probe_budget - self.probes),
            }
        )

    def step(
        self,
        action: Mapping[str, Any] | tuple[str, Mapping[str, Any]],
    ) -> tuple[str, bool, dict[str, Any]]:
        if self.done:
            obs = format_v49_tool_obs(self.result, turns_used=0, max_turns=0, max_chars=V40_MAX_TOOL_CHARS)
            return obs, True, dict(self.result)

        envelope_keys: frozenset[str] = frozenset()
        if isinstance(action, tuple) and len(action) == 2:
            raw_op, raw_args = action
            op = raw_op.strip()[:128] if isinstance(raw_op, str) else ""
            args_valid = isinstance(raw_args, Mapping)
            act_map: Mapping[str, Any] = raw_args if args_valid else {}
        elif isinstance(action, Mapping):
            raw_op = action.get("op") if action.get("op") is not None else action.get("name")
            op = raw_op.strip()[:128] if isinstance(raw_op, str) else ""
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

        if not args_valid:
            if op == "submit_invariant_dsl":
                return self._finish(reward=0.0, passed=False, reason="invalid_action_arguments")
            return self._reject_nonterminal("invalid_action_arguments")

        arg_keys = {str(k) for k in act_map} - envelope_keys

        if op == "list_files":
            if not arg_keys.issubset({"prefix"}):
                return self._reject_nonterminal("unknown_argument")
            raw_prefix = act_map.get("prefix", "")
            if not isinstance(raw_prefix, str) or len(raw_prefix) > 128:
                return self._reject_nonterminal("invalid_prefix")
            self.queries += 1
            res = bounded_list_files(files, prefix=raw_prefix)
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
            if not isinstance(raw_path, str) or not raw_path.strip() or len(raw_path) > 256:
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
                payload["error"] = str(res.get("error", "file_not_found"))
            return self._step_nonterminal(payload)

        if op == "run_candidate":
            if not arg_keys.issubset({"input"}) or "input" not in arg_keys:
                return self._reject_nonterminal("invalid_run_candidate_args")
            if self.probes >= self.probe_budget:
                return self._reject_nonterminal("probe_budget_exhausted")
            ok_j, inp = _parse_maybe_json_arg(act_map.get("input"))
            if not ok_j:
                return self._reject_nonterminal("malformed_input_json")
            legal, msg = validate_scenario_input(self._scenario, inp)
            if not legal:
                return self._reject_nonterminal(f"illegal_input:{msg}")
            self.probes += 1
            self.queries += 1
            out = run_program_for_scenario(
                self._scenario,
                inp,
                mode=str(self._scenario["candidate_mode"]),
            )
            if self.turns >= self.max_turns:
                return self._finish(reward=0.0, passed=False, reason="budget_exhausted")
            return self._step_nonterminal(
                {
                    "ok": True,
                    "kind": "candidate_output",
                    "output": out,
                    "probes_used": self.probes,
                    "probes_remaining": max(0, self.probe_budget - self.probes),
                    "turns_used": self.turns,
                    "turns_remaining": max(0, self.max_turns - self.turns),
                }
            )

        if op == "test_dsl_predicate":
            if not arg_keys.issubset({"predicate", "sample_inputs", "transform_id"}):
                return self._reject_nonterminal("unknown_argument")
            if "predicate" not in arg_keys or "sample_inputs" not in arg_keys:
                return self._reject_nonterminal("missing_required_args")
            if self.probes >= self.probe_budget:
                return self._reject_nonterminal("probe_budget_exhausted")
            ok_p, pred = _parse_maybe_json_arg(act_map.get("predicate"))
            if not ok_p:
                return self._reject_nonterminal("malformed_predicate_json")
            valid_dsl, dsl_msg = validate_dsl_expr(pred)
            if not valid_dsl:
                return self._reject_nonterminal(f"invalid_dsl:{dsl_msg}")
            raw_samples = act_map.get("sample_inputs")
            if not isinstance(raw_samples, list) or not 1 <= len(raw_samples) <= 6:
                return self._reject_nonterminal("invalid_sample_inputs_count")
            samples: list[dict[str, Any]] = []
            for idx_s, raw_s in enumerate(raw_samples):
                ok_s, parsed_s = _parse_maybe_json_arg(raw_s)
                if not ok_s:
                    return self._reject_nonterminal(f"malformed_sample_input:{idx_s}")
                legal_s, msg_s = validate_scenario_input(self._scenario, parsed_s)
                if not legal_s:
                    return self._reject_nonterminal(f"illegal_sample_input:{idx_s}:{msg_s}")
                samples.append(parsed_s)

            transform_id: str | None = None
            if self._scenario["predicate_mode"] == "metamorphic":
                raw_tid = act_map.get("transform_id")
                if type(raw_tid) is not str or raw_tid not in self._scenario["transform_catalog"]:
                    return self._reject_nonterminal("invalid_or_missing_transform_id")
                transform_id = raw_tid

            self.probes += 1
            self.queries += 1
            cand_mode = str(self._scenario["candidate_mode"])
            results: list[dict[str, Any]] = []
            for idx_s, samp in enumerate(samples):
                ok_ev, val_ev, err_ev = _eval_predicate_on_input(
                    self._scenario,
                    pred,
                    samp,
                    exec_mode=cand_mode,
                    transform_id=transform_id,
                )
                entry: dict[str, Any] = {
                    "idx": idx_s,
                    "ok": ok_ev,
                    "result": val_ev if ok_ev else None,
                }
                if err_ev:
                    entry["error"] = err_ev
                results.append(entry)

            if self.turns >= self.max_turns:
                return self._finish(reward=0.0, passed=False, reason="budget_exhausted")
            return self._step_nonterminal(
                {
                    "ok": True,
                    "kind": "dsl_test_results",
                    "results": results,
                    "all_true": all(r["ok"] and r["result"] is True for r in results),
                    "probes_used": self.probes,
                    "probes_remaining": max(0, self.probe_budget - self.probes),
                    "turns_used": self.turns,
                    "turns_remaining": max(0, self.max_turns - self.turns),
                }
            )

        if op == "run_python":
            if not arg_keys.issubset({"code"}) or "code" not in arg_keys:
                return self._reject_nonterminal("invalid_run_python_args")
            raw_code = act_map.get("code")
            if (
                not isinstance(raw_code, str)
                or not raw_code.strip()
                or len(raw_code) > V49_MAX_CODE_CHARS
                or has_lone_surrogate(raw_code)
            ):
                return self._reject_nonterminal("invalid_code")
            self.queries += 1
            py_res = run_v49_sandboxed_python(
                raw_code,
                workspace_files=files,
                protected_files=tuple(sorted(files.keys())),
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

        if op == "submit_invariant_dsl":
            allowed = {"verdict", "predicate", "transform_id", "witness_input", "notes"}
            if not arg_keys.issubset(allowed):
                return self._finish(reward=0.0, passed=False, reason="unknown_submission_field")
            readme_read = "README.md" in self._read_paths
            program_read = "program.py" in self._read_paths
            if not (readme_read and program_read):
                return self._finish(
                    reward=0.0,
                    passed=False,
                    reason="uninspected_submission",
                    extra={"readme_read": readme_read, "program_read": program_read},
                )
            if self.probes < 1:
                return self._finish(
                    reward=0.0,
                    passed=False,
                    reason="unprobed_submission",
                    extra={"probes": self.probes},
                )
            notes = act_map.get("notes")
            if notes is not None and (
                not isinstance(notes, str) or len(notes) > MAX_NOTE_CHARS or has_lone_surrogate(notes)
            ):
                return self._finish(reward=0.0, passed=False, reason="invalid_notes")
            sub = {k: v for k, v in act_map.items() if k not in envelope_keys}
            grade = evaluate_invariant_dsl_submission(self._scenario, sub)
            return self._finish(
                reward=float(grade["reward"]),
                passed=bool(grade["passed"]),
                reason=str(grade["reason"]),
                extra={"checks": grade.get("checks", {})},
            )

        return self._reject_nonterminal("unknown_op")


# ---------------------------------------------------------------------------
# Observation-Only Reference Policy (ZERO `_`-prefixed names/attributes!)
# ---------------------------------------------------------------------------


def parse_obs_json_v49(obs_text: Any) -> dict[str, Any]:
    """Decode JSON observation text safely."""
    if isinstance(obs_text, str) and obs_text.lstrip().startswith("{"):
        try:
            parsed = json.loads(obs_text)
            if isinstance(parsed, Mapping):
                return dict(parsed)
        except (ValueError, RecursionError):
            return {"raw": obs_text}
    return {"raw": obs_text if isinstance(obs_text, str) else ""}


def strip_numbered_lines_v49(text: str) -> str:
    """Remove `N: ` line-number prefixes returned by `read_file`."""
    lines: list[str] = []
    for line in str(text).splitlines():
        match = re.match(r"^\s*\d+:\s?(.*)$", line)
        lines.append(match.group(1) if match else line)
    return "\n".join(lines)


def build_policy_plan_from_readme_v49(readme_text: str) -> dict[str, Any]:
    """Infer DSL predicate, transform_id, and diagnostic probe inputs solely from `README.md`."""
    txt = str(readme_text)

    if "min_reserve" in txt and "Rejected state frame" in txt:
        m = re.search(r"Parameter `min_reserve`:\s*`(\d+)`", txt)
        min_res = int(m.group(1)) if m else 0
        predicate: dict[str, Any] = {
            "op": "and",
            "args": [
                {
                    "op": "eq",
                    "lhs": {"op": "sum", "arg": {"op": "values", "arg": {"path": ["out", "final"]}}},
                    "rhs": {"op": "sum", "arg": {"op": "values", "arg": {"path": ["inp", "initial"]}}},
                },
                {
                    "op": "forall",
                    "var": "s",
                    "in": {"path": ["out", "steps"]},
                    "body": {
                        "op": "if",
                        "cond": {"op": "eq", "lhs": {"path": ["s", "status"]}, "rhs": "rejected"},
                        "then": {"op": "eq", "lhs": {"path": ["s", "post"]}, "rhs": {"path": ["s", "pre"]}},
                        "else": {
                            "op": "and",
                            "args": [
                                {"op": "ne", "lhs": {"path": ["s", "src"]}, "rhs": {"path": ["s", "dst"]}},
                                {
                                    "op": "eq",
                                    "lhs": {"op": "sum", "arg": {"op": "values", "arg": {"path": ["s", "post"]}}},
                                    "rhs": {"op": "sum", "arg": {"op": "values", "arg": {"path": ["s", "pre"]}}},
                                },
                                {
                                    "op": "ge",
                                    "lhs": {
                                        "op": "get",
                                        "obj": {"path": ["s", "post"]},
                                        "key": {"path": ["s", "src"]},
                                    },
                                    "rhs": min_res,
                                },
                            ],
                        },
                    },
                },
            ],
        }
        samples = [
            {
                "initial": {"p_a": min_res + 50, "p_b": min_res + 20},
                "ops": [{"src": "p_a", "dst": "p_b", "amount": 10}],
            },
            {
                "initial": {"p_a": min_res + 10, "p_b": min_res + 20},
                "ops": [{"src": "p_a", "dst": "p_b", "amount": 25}],
            },
            {
                "initial": {"p_a": min_res + 40, "p_b": min_res + 20},
                "ops": [{"src": "p_a", "dst": "p_a", "amount": 10}],
            },
        ]
        return {"predicate": predicate, "transform_id": None, "sample_inputs": samples}

    if "published" in txt and "review" in txt and "edit" in txt:
        predicate = {
            "op": "and",
            "args": [
                {
                    "op": "eq",
                    "lhs": {"op": "len", "arg": {"path": ["out", "trace"]}},
                    "rhs": {"op": "len", "arg": {"path": ["inp", "events"]}},
                },
                {
                    "op": "forall",
                    "var": "e",
                    "idx_var": "i",
                    "in": {"path": ["out", "trace"]},
                    "body": {
                        "op": "implies",
                        "lhs": {"op": "eq", "lhs": {"path": ["e", "outcome"]}, "rhs": "published"},
                        "rhs": {
                            "op": "and",
                            "args": [
                                {"op": "not", "arg": {"op": "is_null", "arg": {"path": ["e", "rev"]}}},
                                {
                                    "op": "exists",
                                    "var": "r",
                                    "idx_var": "j",
                                    "in": {
                                        "op": "slice",
                                        "seq": {"path": ["out", "trace"]},
                                        "start": 0,
                                        "end": {"var": "i"},
                                    },
                                    "body": {
                                        "op": "and",
                                        "args": [
                                            {"op": "eq", "lhs": {"path": ["r", "kind"]}, "rhs": "review"},
                                            {
                                                "op": "eq",
                                                "lhs": {"path": ["r", "item"]},
                                                "rhs": {"path": ["e", "item"]},
                                            },
                                            {"op": "eq", "lhs": {"path": ["r", "rev"]}, "rhs": {"path": ["e", "rev"]}},
                                            {
                                                "op": "exists",
                                                "var": "ed",
                                                "in": {
                                                    "op": "slice",
                                                    "seq": {"path": ["out", "trace"]},
                                                    "start": 0,
                                                    "end": {"var": "j"},
                                                },
                                                "body": {
                                                    "op": "and",
                                                    "args": [
                                                        {"op": "eq", "lhs": {"path": ["ed", "kind"]}, "rhs": "edit"},
                                                        {
                                                            "op": "eq",
                                                            "lhs": {"path": ["ed", "item"]},
                                                            "rhs": {"path": ["e", "item"]},
                                                        },
                                                        {
                                                            "op": "eq",
                                                            "lhs": {"path": ["ed", "rev"]},
                                                            "rhs": {"path": ["e", "rev"]},
                                                        },
                                                    ],
                                                },
                                            },
                                            {
                                                "op": "not",
                                                "arg": {
                                                    "op": "exists",
                                                    "var": "m",
                                                    "in": {
                                                        "op": "slice",
                                                        "seq": {"path": ["out", "trace"]},
                                                        "start": {"op": "add", "lhs": {"var": "j"}, "rhs": 1},
                                                        "end": {"var": "i"},
                                                    },
                                                    "body": {
                                                        "op": "and",
                                                        "args": [
                                                            {
                                                                "op": "eq",
                                                                "lhs": {"path": ["m", "kind"]},
                                                                "rhs": "edit",
                                                            },
                                                            {
                                                                "op": "eq",
                                                                "lhs": {"path": ["m", "item"]},
                                                                "rhs": {"path": ["e", "item"]},
                                                            },
                                                        ],
                                                    },
                                                },
                                            },
                                        ],
                                    },
                                },
                            ],
                        },
                    },
                },
            ],
        }
        samples = [
            {
                "events": [
                    {"kind": "edit", "item": "it_1", "rev": 1},
                    {"kind": "review", "item": "it_1", "rev": 1},
                    {"kind": "publish", "item": "it_1"},
                ]
            },
            {
                "events": [
                    {"kind": "edit", "item": "it_1", "rev": 1},
                    {"kind": "review", "item": "it_1", "rev": 1},
                    {"kind": "edit", "item": "it_1", "rev": 2},
                    {"kind": "publish", "item": "it_1"},
                ]
            },
        ]
        return {"predicate": predicate, "transform_id": None, "sample_inputs": samples}

    if "granted" in txt and "revoke" in txt and "epoch" in txt:
        predicate = {
            "op": "and",
            "args": [
                {
                    "op": "eq",
                    "lhs": {"op": "len", "arg": {"path": ["out", "trace"]}},
                    "rhs": {"op": "len", "arg": {"path": ["inp", "ops"]}},
                },
                {
                    "op": "forall",
                    "var": "e",
                    "idx_var": "i",
                    "in": {"path": ["out", "trace"]},
                    "body": {
                        "op": "implies",
                        "lhs": {"op": "eq", "lhs": {"path": ["e", "outcome"]}, "rhs": "granted"},
                        "rhs": {
                            "op": "and",
                            "args": [
                                {
                                    "op": "exists",
                                    "var": "iss",
                                    "in": {
                                        "op": "slice",
                                        "seq": {"path": ["out", "trace"]},
                                        "start": 0,
                                        "end": {"var": "i"},
                                    },
                                    "body": {
                                        "op": "and",
                                        "args": [
                                            {"op": "eq", "lhs": {"path": ["iss", "kind"]}, "rhs": "issue"},
                                            {
                                                "op": "eq",
                                                "lhs": {"path": ["iss", "holder"]},
                                                "rhs": {"path": ["e", "holder"]},
                                            },
                                            {
                                                "op": "eq",
                                                "lhs": {"path": ["iss", "epoch"]},
                                                "rhs": {"path": ["e", "epoch"]},
                                            },
                                        ],
                                    },
                                },
                                {
                                    "op": "not",
                                    "arg": {
                                        "op": "exists",
                                        "var": "rv",
                                        "in": {
                                            "op": "slice",
                                            "seq": {"path": ["out", "trace"]},
                                            "start": 0,
                                            "end": {"var": "i"},
                                        },
                                        "body": {
                                            "op": "and",
                                            "args": [
                                                {"op": "eq", "lhs": {"path": ["rv", "kind"]}, "rhs": "revoke"},
                                                {
                                                    "op": "eq",
                                                    "lhs": {"path": ["rv", "holder"]},
                                                    "rhs": {"path": ["e", "holder"]},
                                                },
                                                {
                                                    "op": "eq",
                                                    "lhs": {"path": ["rv", "epoch"]},
                                                    "rhs": {"path": ["e", "epoch"]},
                                                },
                                            ],
                                        },
                                    },
                                },
                            ],
                        },
                    },
                },
            ],
        }
        samples = [
            {
                "ops": [
                    {"kind": "issue", "holder": "h_a", "epoch": 1},
                    {"kind": "access", "holder": "h_a", "epoch": 1},
                ]
            },
            {
                "ops": [
                    {"kind": "issue", "holder": "h_a", "epoch": 1},
                    {"kind": "revoke", "holder": "h_a", "epoch": 1},
                    {"kind": "revoke", "holder": "h_b", "epoch": 2},
                    {"kind": "access", "holder": "h_a", "epoch": 1},
                ]
            },
        ]
        return {"predicate": predicate, "transform_id": None, "sample_inputs": samples}

    if "prepend_other_tenant_read" in txt:
        predicate = {
            "op": "and",
            "args": [
                {"op": "eq", "lhs": {"path": ["out1", "target_reads"]}, "rhs": {"path": ["out2", "target_reads"]}},
                {
                    "op": "eq",
                    "lhs": {"path": ["out1", "final_target_val"]},
                    "rhs": {"path": ["out2", "final_target_val"]},
                },
            ],
        }
        samples = [
            {
                "target_tenant": "t_probe_a",
                "target_key": "k_probe",
                "requests": [
                    {"op": "put", "tenant": "t_probe_a", "key": "k_probe", "val": "val_a"},
                    {"op": "get", "tenant": "t_probe_a", "key": "k_probe"},
                ],
            }
        ]
        return {"predicate": predicate, "transform_id": "prepend_other_tenant_read", "sample_inputs": samples}

    if "Parameter `modulus`:" in txt:
        m = re.search(r"Parameter `modulus`:\s*`(\d+)`", txt)
        mod = int(m.group(1)) if m else 5
        predicate = {
            "op": "and",
            "args": [
                {
                    "op": "eq",
                    "lhs": {"op": "len", "arg": {"path": ["out", "results"]}},
                    "rhs": {"op": "len", "arg": {"path": ["inp", "items"]}},
                },
                {
                    "op": "forall",
                    "var": "it",
                    "idx_var": "i",
                    "in": {"path": ["inp", "items"]},
                    "body": {
                        "op": "let",
                        "var": "res",
                        "val": {"op": "idx", "seq": {"path": ["out", "results"]}, "i": {"var": "i"}},
                        "body": {
                            "op": "and",
                            "args": [
                                {"op": "eq", "lhs": {"path": ["res", "id"]}, "rhs": {"path": ["it", "id"]}},
                                {
                                    "op": "iff",
                                    "lhs": {"path": ["res", "approved"]},
                                    "rhs": {
                                        "op": "or",
                                        "args": [
                                            {
                                                "op": "ne",
                                                "lhs": {"op": "mod", "lhs": {"path": ["it", "val"]}, "rhs": mod},
                                                "rhs": 0,
                                            },
                                            {
                                                "op": "and",
                                                "args": [
                                                    {"op": "le", "lhs": 0, "rhs": {"path": ["it", "offset"]}},
                                                    {
                                                        "op": "lt",
                                                        "lhs": {"path": ["it", "offset"]},
                                                        "rhs": {"path": ["inp", "capacity"]},
                                                    },
                                                ],
                                            },
                                        ],
                                    },
                                },
                            ],
                        },
                    },
                },
            ],
        }
        samples = [
            {"capacity": 8, "items": [{"id": "s1", "val": mod, "offset": 10}, {"id": "s2", "val": 1, "offset": -2}]},
            {"capacity": 8, "items": [{"id": "s3", "val": mod * 2, "offset": -1}]},
            {"capacity": 8, "items": [{"id": "s4", "val": mod * 2, "offset": 8}]},
        ]
        return {"predicate": predicate, "transform_id": None, "sample_inputs": samples}

    if "SQL Three-Valued Logic" in txt:
        predicate = {
            "op": "and",
            "args": [
                {
                    "op": "eq",
                    "lhs": {"op": "len", "arg": {"path": ["out", "selected"]}},
                    "rhs": {"op": "len", "arg": {"path": ["inp", "rows"]}},
                },
                {
                    "op": "forall",
                    "var": "r",
                    "idx_var": "i",
                    "in": {"path": ["inp", "rows"]},
                    "body": {
                        "op": "let",
                        "var": "sel",
                        "val": {"op": "idx", "seq": {"path": ["out", "selected"]}, "i": {"var": "i"}},
                        "body": {
                            "op": "and",
                            "args": [
                                {"op": "eq", "lhs": {"path": ["sel", "row_id"]}, "rhs": {"path": ["r", "row_id"]}},
                                {
                                    "op": "iff",
                                    "lhs": {"path": ["sel", "kept"]},
                                    "rhs": {
                                        "op": "and",
                                        "args": [
                                            {"op": "not", "arg": {"op": "is_null", "arg": {"path": ["r", "score"]}}},
                                            {
                                                "op": "ge",
                                                "lhs": {"path": ["r", "score"]},
                                                "rhs": {"path": ["inp", "threshold"]},
                                            },
                                            {"op": "eq", "lhs": {"path": ["r", "flag"]}, "rhs": False},
                                        ],
                                    },
                                },
                            ],
                        },
                    },
                },
            ],
        }
        samples = [
            {
                "threshold": 10,
                "rows": [
                    {"row_id": "r1", "score": 15, "flag": False},
                    {"row_id": "r2", "score": None, "flag": False},
                    {"row_id": "r3", "score": 10, "flag": None},
                ],
            }
        ]
        return {"predicate": predicate, "transform_id": None, "sample_inputs": samples}

    if "replay_after_intervening_op" in txt:
        predicate = {
            "op": "and",
            "args": [
                {"op": "eq", "lhs": {"path": ["out1", "final_balances"]}, "rhs": {"path": ["out2", "final_balances"]}},
                {
                    "op": "eq",
                    "lhs": {"path": ["out1", "total_committed"]},
                    "rhs": {"path": ["out2", "total_committed"]},
                },
                {
                    "op": "implies",
                    "lhs": {"op": "gt", "lhs": {"op": "len", "arg": {"path": ["out1", "target_receipts"]}}, "rhs": 0},
                    "rhs": {
                        "op": "forall",
                        "var": "rc",
                        "in": {"path": ["out2", "target_receipts"]},
                        "body": {
                            "op": "eq",
                            "lhs": {"var": "rc"},
                            "rhs": {"op": "idx", "seq": {"path": ["out1", "target_receipts"]}, "i": 0},
                        },
                    },
                },
            ],
        }
        samples = [
            {
                "accounts": {"a_1": 200, "a_2": 150},
                "target_req_id": "req_p1",
                "requests": [
                    {"op": "charge", "request_id": "req_p1", "account": "a_1", "amount": 25},
                    {"op": "charge", "request_id": "req_p2", "account": "a_2", "amount": 10},
                ],
            }
        ]
        return {"predicate": predicate, "transform_id": "replay_after_intervening_op", "sample_inputs": samples}

    return {
        "predicate": {"op": "eq", "lhs": {"var": "out"}, "rhs": {"var": "out"}},
        "transform_id": None,
        "sample_inputs": [],
    }


def analyze_invariant_metamorphic_dsl_v49(memory: dict[str, Any], obs_text: str) -> dict[str, Any]:
    """Observation-only deterministic policy step using README.md + program.py + DSL probes."""
    obs = parse_obs_json_v49(obs_text)
    stage = str(memory.get("stage") or "start")

    if stage == "start":
        memory["stage"] = "read_readme"
        return {"op": "read_file", "path": "README.md"}

    if stage == "read_readme":
        memory["readme"] = strip_numbered_lines_v49(str(obs.get("content") or ""))
        memory["stage"] = "read_program"
        return {"op": "read_file", "path": "program.py"}

    if stage == "read_program":
        memory["program"] = strip_numbered_lines_v49(str(obs.get("content") or ""))
        plan = build_policy_plan_from_readme_v49(str(memory.get("readme") or ""))
        memory["plan"] = plan
        memory["stage"] = "test_dsl"
        action: dict[str, Any] = {
            "op": "test_dsl_predicate",
            "predicate": plan["predicate"],
            "sample_inputs": plan["sample_inputs"],
        }
        if plan.get("transform_id") is not None:
            action["transform_id"] = plan["transform_id"]
        return action

    if stage == "test_dsl":
        plan = dict(memory.get("plan") or {})
        results = obs.get("results") if isinstance(obs.get("results"), list) else []
        samples = plan.get("sample_inputs") if isinstance(plan.get("sample_inputs"), list) else []
        failing_idx = -1
        for entry in results:
            if isinstance(entry, Mapping) and entry.get("ok") and entry.get("result") is False:
                idx_val = entry.get("idx")
                if type(idx_val) is int and 0 <= idx_val < len(samples):
                    failing_idx = idx_val
                    break

        memory["stage"] = "submitted"
        if failing_idx >= 0:
            sub: dict[str, Any] = {
                "op": "submit_invariant_dsl",
                "verdict": "CANDIDATE_VIOLATES_INVARIANT",
                "predicate": plan["predicate"],
                "witness_input": samples[failing_idx],
                "notes": "DSL probe identified a legal contract violation.",
            }
            if plan.get("transform_id") is not None:
                sub["transform_id"] = plan["transform_id"]
            memory["submit_action"] = sub
            return sub

        sub_clean: dict[str, Any] = {
            "op": "submit_invariant_dsl",
            "verdict": "CANDIDATE_SATISFIES_INVARIANT",
            "predicate": plan["predicate"],
            "notes": "All diagnostic DSL probes satisfied the contract invariant.",
        }
        if plan.get("transform_id") is not None:
            sub_clean["transform_id"] = plan["transform_id"]
        memory["submit_action"] = sub_clean
        return sub_clean

    fallback = memory.get("submit_action")
    if isinstance(fallback, Mapping):
        return dict(fallback)
    return {
        "op": "submit_invariant_dsl",
        "verdict": "ABSTAIN",
        "predicate": {"op": "eq", "lhs": {"var": "out"}, "rhs": {"var": "out"}},
    }


def invariant_metamorphic_dsl_v49_lab_reference_policy() -> Callable[[str, Any], dict[str, Any]]:
    """Return a stateful observation-only reference policy for `invariant_metamorphic_dsl_v49_lab`."""
    memory: dict[str, Any] = {}

    def policy(obs_text: str, env: Any = None) -> dict[str, Any]:
        del env
        return analyze_invariant_metamorphic_dsl_v49(memory, obs_text)

    return policy


__all__ = [
    "ENV_NAME",
    "FAMILY",
    "W49_DSL_SEED_START",
    "W49_DSL_SEED_END",
    "W49_DSL_HOLDOUT_START",
    "W49_DSL_SEEDS",
    "W49_DSL_TRAIN_REGIMES",
    "W49_DSL_HOLDOUT_REGIMES",
    "W49_DSL_ALL_REGIMES",
    "VERDICT_ENUM",
    "DEFAULT_MAX_TURNS",
    "PROBE_BUDGET",
    "MAX_FILE_CHARS",
    "MAX_FILE_LINES",
    "DSL_SPEC_MD",
    "INVARIANT_METAMORPHIC_DSL_V49_TOOLS",
    "run_program_for_scenario",
    "validate_scenario_input",
    "apply_metamorphic_transform",
    "alpha_rename_input",
    "regime_and_split_for_seed",
    "build_invariant_metamorphic_dsl_scenario",
    "evaluate_invariant_dsl_submission",
    "InvariantMetamorphicDslV49Env",
    "parse_obs_json_v49",
    "strip_numbered_lines_v49",
    "build_policy_plan_from_readme_v49",
    "analyze_invariant_metamorphic_dsl_v49",
    "invariant_metamorphic_dsl_v49_lab_reference_policy",
]
