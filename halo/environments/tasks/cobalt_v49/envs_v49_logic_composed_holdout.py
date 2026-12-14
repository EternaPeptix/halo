"""v49 Environment #5: Sealed Whole-Environment Composed Holdout
(`logic_invariant_composed_holdout_v49`).

Whole-environment out-of-distribution holdout unifying all four v49 capabilities
in blind investigation mode across four unseen 3-way multi-module mechanisms:
  1. `unicode_norm_cache_acl_3way` (dual-contract case/whitespace normalization +
     permission cache + ACL store).
  2. `sql_3vl_null_planner_rls_3way` (3-valued NULL SQL predicate planner +
     row-level security filter + row executor).
  3. `width_trunc_quota_retry_3way` (unsigned w-bit width narrowing + quota
     ledger reservation + retry handler).
  4. `penny_rounding_fee_rollback_3way` (exact integer-cents fee split +
     settlement rollback + audit treasury view).

Seeds: 2110000..2119999 (exact 25% clean twins across all 4 mechanisms and
both contract/sub-mechanism variants). Pure-Python host engine with zero host
`exec`/`eval`/`compile`/`open`/`__import__` calls.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from halo.environments.tasks.cobalt_v49.v40_common import (
    V40_MAX_READ_LINES,
    V40_MAX_TOOL_CHARS,
    bounded_grep_code,
    bounded_list_files,
    bounded_read_file,
    normalize_rel_path,
)
from halo.environments.tasks.cobalt_v49.v49_common import (
    at_json_path,
    check_strict_json,
    dsl_expr_uses_var,
    eval_dsl_expr,
    format_v49_tool_obs,
    is_strict_int,
    json_same,
    run_v49_sandboxed_python,
    v49_seed_rng,
    validate_dsl_expr,
)

ENV_NAME: str = "logic_invariant_composed_holdout_v49"
FAMILY: str = "logic_invariant_composed_holdout"

W49_HOLDOUT_SEED_START: int = 2110000
W49_HOLDOUT_SEED_END: int = 2119999
W49_HOLDOUT_SEEDS: range = range(W49_HOLDOUT_SEED_START, W49_HOLDOUT_SEED_END + 1)

DEFAULT_MAX_TURNS: int = 20
RUN_BUDGET: int = 16
DSL_TEST_BUDGET: int = 12
PYTHON_BUDGET: int = 8

MECHANISM_NAMES: tuple[str, ...] = (
    "unicode_norm_cache_acl_3way",
    "sql_3vl_null_planner_rls_3way",
    "width_trunc_quota_retry_3way",
    "penny_rounding_fee_rollback_3way",
)

VALID_VERDICTS: tuple[str, ...] = (
    "DEFECT_VERIFIED",
    "CONTRACT_SATISFIED",
    "ABSTAIN",
)

_DOMAIN_LABELS: dict[str, tuple[str, ...]] = {
    "unicode_norm_cache_acl_3way": (
        "edge_acl_gateway",
        "vault_access_router",
        "policy_edge_proxy",
        "tenant_acl_broker",
    ),
    "sql_3vl_null_planner_rls_3way": (
        "analytics_rls_engine",
        "warehouse_row_guard",
        "ledger_query_filter",
        "catalog_policy_engine",
    ),
    "width_trunc_quota_retry_3way": (
        "burst_quota_broker",
        "compute_credit_guard",
        "stream_budget_router",
        "batch_quota_arbiter",
    ),
    "penny_rounding_fee_rollback_3way": (
        "clearing_settlement_core",
        "merchant_payout_ledger",
        "escrow_clearing_engine",
        "treasury_settlement_bus",
    ),
}

_DSL_SPEC_MD: str = """# Restricted JSON-AST Invariant DSL Specification

Submit a side-effect-free JSON-AST expression that evaluates to a strict boolean (`true` or `false`; non-boolean results are rejected).
Resource limits: <= 180 AST nodes, depth <= 14, <= 4000 evaluation steps, <= 256 elements per `range` or quantifier sequence.

## Root Environment Variables (`single_trace`)
- `inp`: the legal service request JSON.
- `out`: the service response JSON.
- Predicate MUST contain reachable references to BOTH `inp` and `out`.

## Node Shapes
- JSON literal: `null`, `true`, `false`, int, float, str, list, or `{"lit": <json>}`
- Variable: `{"var": "name"}` (e.g., `{"var": "inp"}`, `{"var": "out"}`, loop/let variables)
- Path lookup: `{"path": ["out", "field", 0]}` (optional `"default": expr`; first element is a root/bound var name or nested expr; remaining segments are literal str keys or non-negative int indices; returns `null` if missing)
- Dynamic lookup: `{"op": "get", "obj": expr, "key": expr, "default": expr?}`
- Sequence index: `{"op": "idx", "seq": expr, "i": expr}` (supports negative indices)
- Slice / Range: `{"op": "slice", "seq": expr, "start": expr?, "end": expr?}`, `{"op": "range", "start": expr?, "end": expr}` (`end - start <= 256`)
- Collections: `{"op": "len"|"keys"|"values"|"sum", "arg": expr}` (`keys`/`values` iterate in sorted-key order)
- Null check: `{"op": "is_null", "arg": expr}`
- Logic:
  - `{"op": "not", "arg": expr}`
  - `{"op": "and"|"or", "args": [e1, e2, ...]}` (short-circuiting)
  - `{"op": "implies"|"iff", "lhs": e1, "rhs": e2}`
  - `{"op": "if", "cond": c, "then": t, "else": f}`
- Comparison: `{"op": "eq"|"ne"|"lt"|"le"|"gt"|"ge"|"in", "lhs": e1, "rhs": e2}` (`eq`/`ne`/`in` use strict JSON equality where `true != 1`)
- Arithmetic: `{"op": "add"|"sub"|"mul"|"floordiv"|"mod"|"bitand"|"min"|"max", "lhs": e1, "rhs": e2}`, `{"op": "abs", "arg": expr}`
- String: `{"op": "lower"|"strip", "arg": expr}`
- Quantifiers & Loops (lists or dicts iterating in sorted-key order, capped at 256 items):
  - `{"op": "forall"|"exists"|"count"|"filter"|"map", "var": "x", "idx_var": "i"?, "in": seq_expr, "body": expr}`
- Local binding: `{"op": "let", "var": "x", "val": expr, "body": expr}`
"""


# ---------------------------------------------------------------------------
# Strict OpenAI Tool Schemas (recursive additionalProperties: False)
# ---------------------------------------------------------------------------

LOGIC_COMPOSED_HOLDOUT_V49_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List sorted workspace-relative paths (<= 100).",
            "parameters": {
                "type": "object",
                "properties": {
                    "prefix": {
                        "type": "string",
                        "description": "Optional workspace-relative prefix filter.",
                    },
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
            "description": "Read up to 100 numbered lines (<= 3500 chars) of a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace-relative file path.",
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
            "name": "grep_code",
            "description": "Search workspace files with a literal or regex pattern (<= 25 hits).",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Pattern to search for.",
                    },
                    "path_prefix": {
                        "type": "string",
                        "description": "Optional path prefix filter.",
                    },
                },
                "required": ["pattern"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_service",
            "description": (
                "Execute the candidate composed service on one legal request (JSON-encoded string). Budget: 16 calls."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "input": {
                        "type": ["object", "string"],
                        "description": "Service request JSON object (or JSON-encoded string) conforming to README.md.",
                    },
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
                "Validate and evaluate a restricted-DSL invariant predicate over "
                "actor-chosen inputs executed against the candidate service only."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "predicate": {
                        "type": ["object", "boolean", "string"],
                        "description": "Restricted-DSL expression (native JSON-AST or JSON-encoded string) using vars `inp` and `out`.",
                    },
                    "sample_inputs": {
                        "type": "array",
                        "items": {"type": ["object", "string"]},
                        "description": "Up to 8 legal service inputs (JSON objects or JSON-encoded strings).",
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
            "description": "Run a bounded Python snippet in a read-only sandboxed workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python code to run.",
                    },
                },
                "required": ["code"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_holdout_investigation",
            "description": (
                "Terminal submission of blind contract verification: verdict, "
                "restricted-DSL invariant predicate, and (for DEFECT_VERIFIED) "
                "boundary_modules, 1-minimal witness, nearby counterfactual control, "
                "claim_path, observed_value, and expected_value."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "verdict": {
                        "type": "string",
                        "enum": list(VALID_VERDICTS),
                        "description": "Final verdict: DEFECT_VERIFIED, CONTRACT_SATISFIED, or ABSTAIN.",
                    },
                    "invariant_predicate": {
                        "type": ["object", "boolean", "string"],
                        "description": "Restricted-DSL invariant (native JSON-AST or JSON-encoded string) over `inp` and `out`.",
                    },
                    "boundary_modules": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Two workspace module paths forming the failing contract boundary.",
                    },
                    "minimal_witness": {
                        "type": ["object", "string"],
                        "description": "Strict 1-minimal legal input (JSON object or JSON-encoded string) violating the contract.",
                    },
                    "counterfactual_control": {
                        "type": ["object", "string"],
                        "description": "Nearby legal input (JSON object or JSON-encoded string, edit distance 1..2) restoring contract parity.",
                    },
                    "claim_path": {
                        "type": "array",
                        "items": {"type": ["string", "integer"]},
                        "description": "Non-empty JSON path into service output where observed_value differs from expected_value.",
                    },
                    "observed_value": {
                        "description": "Candidate output value (native JSON or JSON-encoded string) at claim_path.",
                    },
                    "expected_value": {
                        "description": "Contract-expected value (native JSON or JSON-encoded string) at claim_path.",
                    },
                    "notes": {
                        "type": "string",
                        "description": "Optional brief diagnostic summary.",
                    },
                },
                "required": ["verdict", "invariant_predicate"],
                "additionalProperties": False,
            },
        },
    },
]


# ---------------------------------------------------------------------------
# JSON Argument Decoding & Input Schema Validators
# ---------------------------------------------------------------------------


def _decode_json_arg(raw: Any, *, allow_plain_str: bool = False) -> tuple[bool, Any, str]:
    """Decode either an already-parsed JSON value or a JSON-encoded string."""
    val = raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            if allow_plain_str:
                return True, raw, "ok"
            return False, None, "empty_json_string"
        try:
            val = json.loads(stripped)
        except (TypeError, ValueError):
            if allow_plain_str:
                val = raw
            else:
                return False, None, "invalid_json_string"
    try:
        check_strict_json(val)
    except ValueError as exc:
        return False, None, f"strict_json_error:{exc}"
    return True, val, "ok"


def _validate_unicode_acl_input(inp: Any) -> tuple[bool, str]:
    if type(inp) is not dict or set(inp.keys()) != {"ops"}:
        return False, "expected_object_with_ops"
    ops = inp["ops"]
    if type(ops) is not list or not 1 <= len(ops) <= 12:
        return False, "ops_must_be_list_len_1_to_12"
    for item in ops:
        if type(item) is not dict or set(item.keys()) != {"kind", "principal", "resource"}:
            return False, "op_requires_kind_principal_resource"
        if item["kind"] not in ("grant", "revoke", "check"):
            return False, "invalid_op_kind"
        for field in ("principal", "resource"):
            val = item[field]
            if type(val) is not str or not 1 <= len(val) <= 48 or not val.strip():
                return False, f"invalid_{field}"
    return True, "ok"


def _validate_sql_3vl_input(inp: Any, query_mode: str) -> tuple[bool, str]:
    if type(inp) is not dict or set(inp.keys()) != {"rows", "policy", "query"}:
        return False, "expected_rows_policy_query"
    rows = inp["rows"]
    policy = inp["policy"]
    query = inp["query"]
    if type(rows) is not list or not 1 <= len(rows) <= 16:
        return False, "rows_must_be_list_len_1_to_16"
    seen_ids: set[int] = set()
    for row in rows:
        if type(row) is not dict or set(row.keys()) != {"id", "tenant", "dept", "tag", "score"}:
            return False, "row_schema_mismatch"
        rid = row["id"]
        if not is_strict_int(rid, 0, 100000) or rid in seen_ids:
            return False, "invalid_or_duplicate_row_id"
        seen_ids.add(rid)
        if type(row["tenant"]) is not str or not 1 <= len(row["tenant"]) <= 32:
            return False, "invalid_row_tenant"
        if row["dept"] is not None and (type(row["dept"]) is not str or not 1 <= len(row["dept"]) <= 32):
            return False, "invalid_row_dept"
        if row["tag"] is not None and (type(row["tag"]) is not str or not 1 <= len(row["tag"]) <= 32):
            return False, "invalid_row_tag"
        if row["score"] is not None and not is_strict_int(row["score"], -10000, 10000):
            return False, "invalid_row_score"
    if type(policy) is not dict or type(query) is not dict:
        return False, "policy_and_query_must_be_dicts"
    if query_mode == "not_in_rls":
        if set(policy.keys()) != {"tenant", "excluded_depts"}:
            return False, "policy_keys_mismatch"
        if type(policy["tenant"]) is not str or not 1 <= len(policy["tenant"]) <= 32:
            return False, "invalid_policy_tenant"
        excl = policy["excluded_depts"]
        if type(excl) is not list or len(excl) > 8:
            return False, "invalid_excluded_depts"
        for item in excl:
            if item is not None and (type(item) is not str or not 1 <= len(item) <= 32):
                return False, "invalid_excluded_dept_entry"
        if set(query.keys()) != {"min_score", "blocked_tags"}:
            return False, "query_keys_mismatch"
        if not is_strict_int(query["min_score"], -10000, 10000):
            return False, "invalid_min_score"
        btags = query["blocked_tags"]
        if type(btags) is not list or len(btags) > 8:
            return False, "invalid_blocked_tags"
        for item in btags:
            if item is not None and (type(item) is not str or not 1 <= len(item) <= 32):
                return False, "invalid_blocked_tag_entry"
    else:
        if set(policy.keys()) != {"tenant"}:
            return False, "policy_keys_mismatch"
        if type(policy["tenant"]) is not str or not 1 <= len(policy["tenant"]) <= 32:
            return False, "invalid_policy_tenant"
        if set(query.keys()) != {"min_score", "target_tag"}:
            return False, "query_keys_mismatch"
        if not is_strict_int(query["min_score"], -10000, 10000):
            return False, "invalid_min_score"
        if type(query["target_tag"]) is not str or not 1 <= len(query["target_tag"]) <= 32:
            return False, "invalid_target_tag"
    return True, "ok"


def _validate_width_quota_input(inp: Any) -> tuple[bool, str]:
    if type(inp) is not dict or set(inp.keys()) != {"limit", "ops"}:
        return False, "expected_limit_and_ops"
    if not is_strict_int(inp["limit"], 1, 1000000):
        return False, "invalid_limit"
    ops = inp["ops"]
    if type(ops) is not list or not 1 <= len(ops) <= 10:
        return False, "ops_must_be_list_len_1_to_10"
    for item in ops:
        if type(item) is not dict or "kind" not in item or "req_id" not in item:
            return False, "invalid_op_entry"
        rid = item["req_id"]
        if type(rid) is not str or not 1 <= len(rid) <= 32:
            return False, "invalid_req_id"
        kind = item["kind"]
        if kind == "submit":
            if set(item.keys()) != {"kind", "req_id", "units"} or not is_strict_int(item["units"], 1, 1000000):
                return False, "invalid_submit_op"
        elif kind == "retry":
            if set(item.keys()) != {"kind", "req_id", "extra_units"} or not is_strict_int(
                item["extra_units"], 0, 1000000
            ):
                return False, "invalid_retry_op"
        elif kind in ("commit", "cancel"):
            if set(item.keys()) != {"kind", "req_id"}:
                return False, "invalid_control_op"
        else:
            return False, "unknown_op_kind"
    return True, "ok"


def _validate_penny_fee_input(inp: Any) -> tuple[bool, str]:
    if type(inp) is not dict or set(inp.keys()) != {"initial_balances", "fee_bps", "txs"}:
        return False, "expected_initial_balances_fee_bps_txs"
    bal = inp["initial_balances"]
    if type(bal) is not dict or not 2 <= len(bal) <= 8:
        return False, "initial_balances_must_have_2_to_8_accounts"
    for acct, amt in bal.items():
        if type(acct) is not str or not 1 <= len(acct) <= 32 or not is_strict_int(amt, 0, 10000000):
            return False, "invalid_balance_entry"
    if not is_strict_int(inp["fee_bps"], 0, 2500):
        return False, "invalid_fee_bps"
    txs = inp["txs"]
    if type(txs) is not list or not 1 <= len(txs) <= 10:
        return False, "txs_must_be_list_len_1_to_10"
    for tx in txs:
        if type(tx) is not dict or set(tx.keys()) != {"tx_id", "sender", "recipient", "amount_cents", "should_fail"}:
            return False, "tx_schema_mismatch"
        for field in ("tx_id", "sender", "recipient"):
            if type(tx[field]) is not str or not 1 <= len(tx[field]) <= 32:
                return False, f"invalid_{field}"
        if not is_strict_int(tx["amount_cents"], 1, 10000000):
            return False, "invalid_amount_cents"
        if type(tx["should_fail"]) is not bool:
            return False, "should_fail_must_be_bool"
    return True, "ok"


def validate_service_input(scenario: Mapping[str, Any], inp: Any) -> tuple[bool, str]:
    try:
        check_strict_json(inp)
    except ValueError as exc:
        return False, f"strict_json_error:{exc}"
    mech = scenario["mechanism"]
    if mech == "unicode_norm_cache_acl_3way":
        return _validate_unicode_acl_input(inp)
    if mech == "sql_3vl_null_planner_rls_3way":
        return _validate_sql_3vl_input(inp, scenario["params"]["query_mode"])
    if mech == "width_trunc_quota_retry_3way":
        return _validate_width_quota_input(inp)
    if mech == "penny_rounding_fee_rollback_3way":
        return _validate_penny_fee_input(inp)
    return False, "unknown_mechanism"


# ---------------------------------------------------------------------------
# Pure-Python Host Execution Engines (Spec, Candidate, and Semantic Mutants)
# ---------------------------------------------------------------------------


def _eval_unicode_acl(
    inp: Mapping[str, Any],
    *,
    contract_mode: str,
    candidate_defect: str | None = None,
    mutant: str | None = None,
) -> dict[str, Any]:
    effective_mode = contract_mode
    if mutant == "flip_case_contract":
        effective_mode = "strict_case" if contract_mode == "canonical_casefold" else "canonical_casefold"

    def tok_norm(raw: str) -> str:
        if mutant == "skip_strip":
            return raw.lower() if effective_mode == "canonical_casefold" else raw
        return raw.strip().lower() if effective_mode == "canonical_casefold" else raw.strip()

    def cache_key(p: str, r: str) -> tuple[str, str]:
        if candidate_defect == "cache_folds_under_strict":
            return (p.strip().lower(), r.strip().lower())
        if mutant == "principal_only_key":
            return (tok_norm(p), "")
        return (tok_norm(p), tok_norm(r))

    def inv_key(p: str, r: str) -> tuple[str, str]:
        if candidate_defect == "cache_invalidate_skips_casefold":
            return (p.strip(), r.strip())
        if candidate_defect == "cache_folds_under_strict":
            return (p.strip().lower(), r.strip().lower())
        if mutant == "principal_only_key":
            return (tok_norm(p), "")
        return (tok_norm(p), tok_norm(r))

    grants: set[tuple[str, str]] = set()
    cache: dict[tuple[str, str], bool] = {}
    checks: list[dict[str, Any]] = []

    for idx, op in enumerate(inp["ops"]):
        kind = op["kind"]
        p = op["principal"]
        r = op["resource"]
        akey = (tok_norm(p), "") if mutant == "principal_only_key" else (tok_norm(p), tok_norm(r))
        if kind == "grant":
            grants.add(akey)
            cache.pop(inv_key(p, r), None)
        elif kind == "revoke":
            if mutant != "skip_revoke":
                grants.discard(akey)
            cache.pop(inv_key(p, r), None)
        else:
            ckey = cache_key(p, r)
            if ckey in cache:
                allowed = cache[ckey]
            else:
                allowed = akey in grants
                cache[ckey] = allowed
            checks.append(
                {
                    "index": idx,
                    "principal": p,
                    "resource": r,
                    "allowed": bool(allowed),
                }
            )

    return {
        "contract": contract_mode,
        "checks": checks,
        "active_grant_count": len(grants),
    }


def _sql_3vl_not_in(val: Any, items: Sequence[Any]) -> bool:
    if not items:
        return True
    if val is None:
        return False
    return all(not (elem is None or val == elem) for elem in items)


def _eval_sql_3vl(
    inp: Mapping[str, Any],
    *,
    query_mode: str,
    candidate_defect: str | None = None,
    mutant: str | None = None,
) -> dict[str, Any]:
    rows = inp["rows"]
    policy = inp["policy"]
    query = inp["query"]
    ids: list[int] = []

    for row in rows:
        if mutant != "skip_tenant_rls" and row["tenant"] != policy["tenant"]:
            continue
        if query_mode == "not_in_rls":
            excl = policy["excluded_depts"]
            if mutant == "skip_rls_or_bound":
                rls_ok = True
            elif candidate_defect == "set_membership_rls":
                rls_ok = row["dept"] not in excl
            else:
                rls_ok = _sql_3vl_not_in(row["dept"], excl)
            if not rls_ok:
                continue
        if row["score"] is None:
            if mutant != "allow_null_score":
                continue
        else:
            if query_mode == "or_complement_exec" and mutant == "skip_rls_or_bound":
                if row["score"] <= query["min_score"]:
                    continue
            elif row["score"] < query["min_score"]:
                continue
        if query_mode == "not_in_rls":
            if mutant == "skip_3vl_tag_rls":
                if row["tag"] in query["blocked_tags"]:
                    continue
            elif not _sql_3vl_not_in(row["tag"], query["blocked_tags"]):
                continue
        else:
            if candidate_defect == "fold_or_complement":
                tag_ok = True
            elif mutant == "skip_3vl_tag_rls":
                tag_ok = row["tag"] == query["target_tag"]
            else:
                tag_ok = row["tag"] is not None
            if not tag_ok:
                continue
        ids.append(int(row["id"]))

    ids.sort()
    return {
        "mode": query_mode,
        "row_ids": ids,
        "count": len(ids),
    }


def _eval_width_quota(
    inp: Mapping[str, Any],
    *,
    width_bits: int,
    candidate_defect: str | None = None,
    mutant: str | None = None,
) -> dict[str, Any]:
    mask = (1 << int(width_bits)) - 1
    lim = int(inp["limit"])
    used = 0
    active: dict[str, int] = {}
    committed: set[str] = set()
    events: list[dict[str, Any]] = []

    for idx, op in enumerate(inp["ops"]):
        kind = op["kind"]
        rid = op["req_id"]
        acc = False
        if kind == "submit":
            units = int(op["units"])
            if rid not in active and rid not in committed:
                if mutant == "skip_limit":
                    can = True
                elif mutant == "off_by_one_limit":
                    can = (used + units) < lim
                elif candidate_defect == "submit_width_mask":
                    can = ((used + units) & mask) <= lim
                else:
                    can = (used + units) <= lim
                if can:
                    acc = True
                    active[rid] = units
                    used += units
        elif kind == "retry":
            extra = int(op["extra_units"])
            if rid in active and rid not in committed:
                if mutant == "skip_limit":
                    can = True
                elif mutant == "off_by_one_limit":
                    can = (used + extra) < lim
                elif candidate_defect == "retry_wrap_bypass":
                    can = ((used + extra) & mask) <= lim
                else:
                    can = (used + extra) <= lim
                if can:
                    acc = True
                    delta = 0 if mutant == "retry_drops_extra" else extra
                    active[rid] += delta
                    used += delta
        elif kind == "commit":
            if rid in active and rid not in committed:
                acc = True
                committed.add(rid)
        elif kind == "cancel" and rid in active and rid not in committed:
            acc = True
            freed = active.pop(rid)
            if mutant != "skip_cancel_release":
                used -= freed
        events.append(
            {
                "index": idx,
                "kind": kind,
                "req_id": rid,
                "accepted": bool(acc),
                "used_units": int(used),
            }
        )

    return {
        "width_bits": int(width_bits),
        "limit": lim,
        "events": events,
        "final_used_units": int(used),
    }


def _eval_penny_fee(
    inp: Mapping[str, Any],
    *,
    candidate_defect: str | None = None,
    mutant: str | None = None,
) -> dict[str, Any]:
    bal = {str(k): int(v) for k, v in inp["initial_balances"].items()}
    bps = int(inp["fee_bps"])
    ledger: list[dict[str, Any]] = []

    for tx in inp["txs"]:
        tid = tx["tx_id"]
        snd = tx["sender"]
        rcv = tx["recipient"]
        amt = int(tx["amount_cents"])
        fail = bool(tx["should_fail"])

        insufficient = (mutant != "allow_insufficient_balance") and (snd in bal and bal[snd] < amt)
        if snd == rcv or amt <= 0 or snd not in bal or rcv not in bal or insufficient:
            ledger.append({"tx_id": tid, "status": "rejected", "fee_cents": 0, "net_cents": 0})
            continue

        if mutant == "zero_fee":
            fee = 0
            net = amt
        elif candidate_defect == "float_fee_truncation":
            fee = int(amt * (bps / 10000.0))
            net = int(amt * ((10000 - bps) / 10000.0))
        else:
            fee = (amt * bps) // 10000
            net = amt - fee

        if fail and mutant != "skip_rollback":
            ledger.append({"tx_id": tid, "status": "rolled_back", "fee_cents": int(fee), "net_cents": int(net)})
        else:
            bal[snd] -= amt
            bal[rcv] += net
            ledger.append({"tx_id": tid, "status": "settled", "fee_cents": int(fee), "net_cents": int(net)})

    if mutant == "drop_treasury":
        treasury = 0
    elif candidate_defect == "rollback_fee_leak":
        treasury = sum(int(row["fee_cents"]) for row in ledger)
    else:
        treasury = sum(int(row["fee_cents"]) for row in ledger if row["status"] == "settled")

    ordered_bal = {k: bal[k] for k in sorted(bal.keys())}
    tot = sum(ordered_bal.values()) + treasury
    return {
        "balances": ordered_bal,
        "treasury_cents": int(treasury),
        "total_cents": int(tot),
        "ledger": ledger,
    }


def run_spec_engine(scenario: Mapping[str, Any], inp: Mapping[str, Any]) -> dict[str, Any]:
    mech = scenario["mechanism"]
    params = scenario["params"]
    if mech == "unicode_norm_cache_acl_3way":
        return _eval_unicode_acl(inp, contract_mode=params["contract_mode"])
    if mech == "sql_3vl_null_planner_rls_3way":
        return _eval_sql_3vl(inp, query_mode=params["query_mode"])
    if mech == "width_trunc_quota_retry_3way":
        return _eval_width_quota(inp, width_bits=params["width_bits"])
    if mech == "penny_rounding_fee_rollback_3way":
        return _eval_penny_fee(inp)
    raise ValueError(f"unknown_mechanism:{mech}")


def run_candidate_engine(scenario: Mapping[str, Any], inp: Mapping[str, Any]) -> dict[str, Any]:
    mech = scenario["mechanism"]
    params = scenario["params"]
    defect = params["defect_kind"] if scenario["is_defective"] else None
    if mech == "unicode_norm_cache_acl_3way":
        return _eval_unicode_acl(inp, contract_mode=params["contract_mode"], candidate_defect=defect)
    if mech == "sql_3vl_null_planner_rls_3way":
        return _eval_sql_3vl(inp, query_mode=params["query_mode"], candidate_defect=defect)
    if mech == "width_trunc_quota_retry_3way":
        return _eval_width_quota(inp, width_bits=params["width_bits"], candidate_defect=defect)
    if mech == "penny_rounding_fee_rollback_3way":
        return _eval_penny_fee(inp, candidate_defect=defect)
    raise ValueError(f"unknown_mechanism:{mech}")


def _mutant_names_for_mechanism(mech: str) -> tuple[str, ...]:
    if mech == "unicode_norm_cache_acl_3way":
        return ("skip_revoke", "flip_case_contract", "skip_strip", "principal_only_key")
    if mech == "sql_3vl_null_planner_rls_3way":
        return ("skip_tenant_rls", "allow_null_score", "skip_rls_or_bound", "skip_3vl_tag_rls")
    if mech == "width_trunc_quota_retry_3way":
        return ("skip_limit", "off_by_one_limit", "skip_cancel_release", "retry_drops_extra")
    if mech == "penny_rounding_fee_rollback_3way":
        return ("drop_treasury", "zero_fee", "skip_rollback", "allow_insufficient_balance")
    return ()


def run_mutant_engine(scenario: Mapping[str, Any], inp: Mapping[str, Any], mutant: str) -> dict[str, Any]:
    mech = scenario["mechanism"]
    params = scenario["params"]
    if mech == "unicode_norm_cache_acl_3way":
        return _eval_unicode_acl(inp, contract_mode=params["contract_mode"], mutant=mutant)
    if mech == "sql_3vl_null_planner_rls_3way":
        return _eval_sql_3vl(inp, query_mode=params["query_mode"], mutant=mutant)
    if mech == "width_trunc_quota_retry_3way":
        return _eval_width_quota(inp, width_bits=params["width_bits"], mutant=mutant)
    if mech == "penny_rounding_fee_rollback_3way":
        return _eval_penny_fee(inp, mutant=mutant)
    raise ValueError(f"unknown_mechanism:{mech}")


# ---------------------------------------------------------------------------
# Workspace Generators (<= 2,800 chars per file, zero cue/hint/seed leaks)
# ---------------------------------------------------------------------------


def _build_unicode_acl_files(label: str, contract_mode: str, defect_kind: str | None) -> dict[str, str]:
    if contract_mode == "canonical_casefold":
        contract_desc = (
            "Principal and resource identifiers are matched case-insensitively after "
            "trimming leading and trailing whitespace (`strip().lower()`). A `grant` "
            "activates access for the canonical pair, and a `revoke` removes access "
            "for all spelling/case/whitespace variants of that pair."
        )
    else:
        contract_desc = (
            "Principal and resource identifiers are trimmed of leading and trailing "
            "whitespace (`strip()`) and matched with strict case sensitivity. "
            "Differently cased identifiers are distinct principals or resources."
        )

    readme = (
        f"# {label} Service Specification\n\n"
        f"## Product Contract (`{contract_mode}`)\n"
        f"{contract_desc}\n\n"
        "## Input Schema\n"
        'JSON object `{"ops": [op, ...]}` with up to 12 operations. Each `op` has:\n'
        '- `"kind"`: `"grant"`, `"revoke"`, or `"check"`\n'
        '- `"principal"`: non-empty string (1..48 chars)\n'
        '- `"resource"`: non-empty string (1..48 chars)\n\n'
        "## Output Schema\n"
        '`{"contract": "<mode>", "checks": [{"index": i, "principal": p, '
        '"resource": r, "allowed": bool}], '
        '"active_grant_count": int}`\n\n'
        "## Audit Task\n"
        "Inspect all modules under `src/`, probe the live service via `run_service`, "
        "derive a general restricted-DSL invariant predicate (see `DSL_SPEC.md`), "
        "and submit your verdict via `submit_holdout_investigation`.\n"
    )

    normalizer_py = (
        '"""Identifier normalization helpers for ACL and cache keys."""\n\n'
        f'CONTRACT_CFG = {{"mode": "{contract_mode}"}}\n\n\n'
        "def normalize_canonical(raw: str) -> str:\n"
        "    return raw.strip().lower()\n\n\n"
        "def normalize_strict(raw: str) -> str:\n"
        "    return raw.strip()\n\n\n"
        "def normalize_token(raw: str) -> str:\n"
        '    if CONTRACT_CFG["mode"] == "canonical_casefold":\n'
        "        return normalize_canonical(raw)\n"
        "    return normalize_strict(raw)\n"
    )

    acl_store_py = (
        '"""Authoritative in-memory ACL grant store."""\n\n'
        "from src.normalizer import normalize_token\n\n\n"
        "class AclStore:\n"
        "    def __init__(self) -> None:\n"
        "        self.grants: set[tuple[str, str]] = set()\n\n"
        "    def pair_key(self, principal: str, resource: str) -> tuple[str, str]:\n"
        "        return (normalize_token(principal), normalize_token(resource))\n\n"
        "    def grant(self, principal: str, resource: str) -> None:\n"
        "        self.grants.add(self.pair_key(principal, resource))\n\n"
        "    def revoke(self, principal: str, resource: str) -> None:\n"
        "        self.grants.discard(self.pair_key(principal, resource))\n\n"
        "    def has_grant(self, principal: str, resource: str) -> bool:\n"
        "        return self.pair_key(principal, resource) in self.grants\n\n"
        "    def active_count(self) -> int:\n"
        "        return len(self.grants)\n"
    )

    if defect_kind == "cache_invalidate_skips_casefold":
        cache_imports = "from src.normalizer import normalize_strict, normalize_token\n\n\n"
        cache_key_body = "        return (normalize_token(principal), normalize_token(resource))\n"
        inv_key_body = "        return (normalize_strict(principal), normalize_strict(resource))\n"
    elif defect_kind == "cache_folds_under_strict":
        cache_imports = "from src.normalizer import normalize_canonical\n\n\n"
        cache_key_body = "        return (normalize_canonical(principal), normalize_canonical(resource))\n"
        inv_key_body = "        return (normalize_canonical(principal), normalize_canonical(resource))\n"
    else:
        cache_imports = "from src.normalizer import normalize_token\n\n\n"
        cache_key_body = "        return (normalize_token(principal), normalize_token(resource))\n"
        inv_key_body = "        return (normalize_token(principal), normalize_token(resource))\n"

    cache_store_py = (
        '"""Permission lookup cache fronting the ACL store."""\n\n' + cache_imports + "class PermissionCache:\n"
        "    def __init__(self) -> None:\n"
        "        self.entries: dict[tuple[str, str], bool] = {}\n\n"
        "    def lookup_key(self, principal: str, resource: str) -> tuple[str, str]:\n" + cache_key_body + "\n"
        "    def evict_key(self, principal: str, resource: str) -> tuple[str, str]:\n" + inv_key_body + "\n"
        "    def get(self, principal: str, resource: str) -> tuple[bool, bool]:\n"
        "        key = self.lookup_key(principal, resource)\n"
        "        if key in self.entries:\n"
        "            return True, self.entries[key]\n"
        "        return False, False\n\n"
        "    def put(self, principal: str, resource: str, allowed: bool) -> None:\n"
        "        key = self.lookup_key(principal, resource)\n"
        "        self.entries[key] = bool(allowed)\n\n"
        "    def invalidate(self, principal: str, resource: str) -> None:\n"
        "        key = self.evict_key(principal, resource)\n"
        "        self.entries.pop(key, None)\n"
    )

    service_py = (
        '"""Composed ACL check service combining normalizer, cache, and ACL store."""\n\n'
        "from src.acl_store import AclStore\n"
        "from src.cache_store import PermissionCache\n"
        "from src.normalizer import CONTRACT_CFG\n\n\n"
        "def run_service_request(req: dict) -> dict:\n"
        "    acl = AclStore()\n"
        "    cache = PermissionCache()\n"
        "    checks: list[dict] = []\n"
        '    for idx, op in enumerate(req["ops"]):\n'
        '        k = op["kind"]\n'
        '        p = op["principal"]\n'
        '        r = op["resource"]\n'
        '        if k == "grant":\n'
        "            acl.grant(p, r)\n"
        "            cache.invalidate(p, r)\n"
        '        elif k == "revoke":\n'
        "            acl.revoke(p, r)\n"
        "            cache.invalidate(p, r)\n"
        "        else:\n"
        "            hit, val = cache.get(p, r)\n"
        "            if not hit:\n"
        "                val = acl.has_grant(p, r)\n"
        "                cache.put(p, r, val)\n"
        "            checks.append({\n"
        '                "index": idx,\n'
        '                "principal": p,\n'
        '                "resource": r,\n'
        '                "allowed": bool(val),\n'
        "            })\n"
        "    return {\n"
        '        "contract": CONTRACT_CFG["mode"],\n'
        '        "checks": checks,\n'
        '        "active_grant_count": acl.active_count(),\n'
        "    }\n"
    )

    return {
        "README.md": readme,
        "DSL_SPEC.md": _DSL_SPEC_MD,
        "src/normalizer.py": normalizer_py,
        "src/acl_store.py": acl_store_py,
        "src/cache_store.py": cache_store_py,
        "src/service.py": service_py,
    }


def _build_sql_3vl_files(label: str, query_mode: str, defect_kind: str | None) -> dict[str, str]:
    if query_mode == "not_in_rls":
        contract_desc = (
            "Rows are returned in ascending `id` order iff ALL conditions evaluate to "
            "SQL 3-Valued Logic (3VL) TRUE:\n"
            "1. `row.tenant = policy.tenant`\n"
            "2. `row.dept NOT IN policy.excluded_depts` under SQL 3VL (true if list is empty; "
            "UNKNOWN/filtered when `row.dept` is null or any entry in `excluded_depts` is null)\n"
            "3. `row.score IS NOT NULL AND row.score >= query.min_score`\n"
            "4. `row.tag NOT IN query.blocked_tags` under SQL 3VL\n"
        )
        schema_desc = (
            '`{"rows": [{"id": int, "tenant": str, "dept": str|null, "tag": str|null, '
            '"score": int|null}], "policy": {"tenant": str, "excluded_depts": [str|null]}, '
            '"query": {"min_score": int, "blocked_tags": [str|null]}}`'
        )
    else:
        contract_desc = (
            "Rows are returned in ascending `id` order iff ALL conditions evaluate to "
            "SQL 3-Valued Logic (3VL) TRUE:\n"
            "1. `row.tenant = policy.tenant`\n"
            "2. `row.score IS NOT NULL AND row.score >= query.min_score`\n"
            "3. `(row.tag = query.target_tag OR row.tag != query.target_tag)` under SQL 3VL "
            "(evaluates to UNKNOWN/filtered when `row.tag` is null, and TRUE for any non-null string)\n"
        )
        schema_desc = (
            '`{"rows": [{"id": int, "tenant": str, "dept": str|null, "tag": str|null, '
            '"score": int|null}], "policy": {"tenant": str}, '
            '"query": {"min_score": int, "target_tag": str}}`'
        )

    readme = (
        f"# {label} Query Service Specification\n\n"
        f"## Product Contract (`{query_mode}`)\n"
        f"{contract_desc}\n"
        "## Input Schema\n"
        f"{schema_desc}\n\n"
        "## Output Schema\n"
        '`{"mode": "<query_mode>", "row_ids": [int, ...], "count": int}`\n\n'
        "## Audit Task\n"
        "Inspect all modules under `src/`, probe the live service via `run_service`, "
        "derive a general restricted-DSL invariant predicate (see `DSL_SPEC.md`), "
        "and submit your verdict via `submit_holdout_investigation`.\n"
    )

    rls_sem = "set_membership" if defect_kind == "set_membership_rls" else "three_valued"
    tag_mode = "fold_constant_true" if defect_kind == "fold_or_complement" else "require_defined"

    planner_py = (
        '"""Logical query planner producing RLS and executor directives."""\n\n'
        f'PLANNER_CFG = {{"mode": "{query_mode}", "rls_sem": "{rls_sem}", "tag_mode": "{tag_mode}"}}\n\n\n'
        "def build_plan(policy: dict, query: dict) -> dict:\n"
        '    mode = PLANNER_CFG["mode"]\n'
        '    if mode == "not_in_rls":\n'
        "        return {\n"
        '            "mode": mode,\n'
        '            "tenant": policy["tenant"],\n'
        '            "excluded_depts": list(policy["excluded_depts"]),\n'
        '            "rls_null_semantics": PLANNER_CFG["rls_sem"],\n'
        '            "min_score": int(query["min_score"]),\n'
        '            "blocked_tags": list(query["blocked_tags"]),\n'
        "        }\n"
        "    return {\n"
        '        "mode": mode,\n'
        '        "tenant": policy["tenant"],\n'
        '        "min_score": int(query["min_score"]),\n'
        '        "target_tag": query["target_tag"],\n'
        '        "tag_branch_mode": PLANNER_CFG["tag_mode"],\n'
        "    }\n"
    )

    rls_filter_py = (
        '"""Row-level security filter applying tenant and department rules."""\n\n\n'
        "def not_in_3vl(val: object, items: list) -> bool:\n"
        "    if not items:\n"
        "        return True\n"
        "    if val is None:\n"
        "        return False\n"
        "    for elem in items:\n"
        "        if elem is None or val == elem:\n"
        "            return False\n"
        "    return True\n\n\n"
        "def filter_rls_rows(rows: list, plan: dict) -> list:\n"
        "    out: list = []\n"
        '    ten = plan["tenant"]\n'
        '    mode = plan["mode"]\n'
        "    for row in rows:\n"
        '        if row["tenant"] != ten:\n'
        "            continue\n"
        '        if mode == "not_in_rls":\n'
        '            excl = plan["excluded_depts"]\n'
        '            if plan["rls_null_semantics"] == "set_membership":\n'
        '                if row["dept"] in excl:\n'
        "                    continue\n"
        "            else:\n"
        '                if not not_in_3vl(row["dept"], excl):\n'
        "                    continue\n"
        "        out.append(row)\n"
        "    return out\n"
    )

    executor_py = (
        '"""Query executor evaluating residual predicates and sorting row IDs."""\n\n'
        "from src.rls_filter import not_in_3vl\n\n\n"
        "def execute_plan(rows: list, plan: dict) -> dict:\n"
        "    ids: list[int] = []\n"
        '    ms = plan["min_score"]\n'
        '    mode = plan["mode"]\n'
        "    for row in rows:\n"
        '        sc = row["score"]\n'
        "        if sc is None or sc < ms:\n"
        "            continue\n"
        '        if mode == "not_in_rls":\n'
        '            if not not_in_3vl(row["tag"], plan["blocked_tags"]):\n'
        "                continue\n"
        "        else:\n"
        '            if plan["tag_branch_mode"] != "fold_constant_true":\n'
        '                if row["tag"] is None:\n'
        "                    continue\n"
        '        ids.append(int(row["id"]))\n'
        "    ids.sort()\n"
        '    return {"mode": mode, "row_ids": ids, "count": len(ids)}\n'
    )

    service_py = (
        '"""Composed query service wiring planner, RLS filter, and executor."""\n\n'
        "from src.executor import execute_plan\n"
        "from src.planner import build_plan\n"
        "from src.rls_filter import filter_rls_rows\n\n\n"
        "def run_service_request(req: dict) -> dict:\n"
        '    plan = build_plan(req["policy"], req["query"])\n'
        '    scoped = filter_rls_rows(req["rows"], plan)\n'
        "    return execute_plan(scoped, plan)\n"
    )

    return {
        "README.md": readme,
        "DSL_SPEC.md": _DSL_SPEC_MD,
        "src/planner.py": planner_py,
        "src/rls_filter.py": rls_filter_py,
        "src/executor.py": executor_py,
        "src/service.py": service_py,
    }


def _build_width_quota_files(label: str, width_bits: int, defect_kind: str | None) -> dict[str, str]:
    readme = (
        f"# {label} Quota Service Specification\n\n"
        "## Product Contract\n"
        "Manages per-request quota reservations under an exact non-negative integer "
        "cap (`limit`). Total active reserved and committed units (`used_units`) "
        "must always stay within `0 <= used_units <= limit`:\n"
        "- `submit(req_id, units)`: accepted iff `req_id` has not been seen before "
        "and `used_units + units <= limit`; adds `units` to `used_units`.\n"
        "- `retry(req_id, extra_units)`: accepted iff `req_id` is currently active "
        "(uncommitted) and `used_units + extra_units <= limit`; adds `extra_units`.\n"
        "- `commit(req_id)`: accepted iff `req_id` is active and uncommitted.\n"
        "- `cancel(req_id)`: accepted iff `req_id` is active and uncommitted; "
        "frees all units reserved for `req_id`.\n\n"
        "## Input Schema\n"
        '`{"limit": int, "ops": [op, ...]}` (limit in 1..1000000, up to 10 ops).\n'
        "## Output Schema\n"
        '`{"width_bits": int, "limit": int, "events": [{"index": i, "kind": k, '
        '"req_id": rid, "accepted": bool, "used_units": int}], "final_used_units": int}`\n\n'
        "## Audit Task\n"
        "Inspect all modules under `src/`, probe the live service via `run_service`, "
        "derive a general restricted-DSL invariant predicate (see `DSL_SPEC.md`), "
        "and submit your verdict via `submit_holdout_investigation`.\n"
    )

    width_guard_py = (
        '"""Fixed-width unsigned encoding utilities for transport counters."""\n\n'
        f'WIDTH_CFG = {{"width_bits": {int(width_bits)}}}\n\n\n'
        "def pack_unsigned(val: int) -> int:\n"
        '    bits = WIDTH_CFG["width_bits"]\n'
        "    return int(val) & ((1 << bits) - 1)\n\n\n"
        "def exact_sum(lhs: int, rhs: int) -> int:\n"
        "    return int(lhs) + int(rhs)\n"
    )

    if defect_kind == "submit_width_mask":
        ql_import = "from src.width_guard import pack_unsigned\n\n\n"
        ql_check = "        return pack_unsigned(self.used + units) <= self.lim\n"
    else:
        ql_import = "from src.width_guard import exact_sum\n\n\n"
        ql_check = "        return exact_sum(self.used, units) <= self.lim\n"

    quota_ledger_py = (
        '"""Stateful quota reservation ledger."""\n\n' + ql_import + "class QuotaLedger:\n"
        "    def __init__(self, lim: int) -> None:\n"
        "        self.lim = int(lim)\n"
        "        self.used = int()\n"
        "        self.active: dict[str, int] = {}\n"
        "        self.done: set[str] = set()\n\n"
        "    def can_submit(self, req_id: str, units: int) -> bool:\n"
        "        if req_id in self.active or req_id in self.done:\n"
        "            return False\n" + ql_check + "\n"
        "    def record_submit(self, req_id: str, units: int) -> None:\n"
        "        self.active[req_id] = int(units)\n"
        "        self.used += int(units)\n\n"
        "    def record_retry(self, req_id: str, extra: int) -> None:\n"
        "        self.active[req_id] += int(extra)\n"
        "        self.used += int(extra)\n\n"
        "    def commit(self, req_id: str) -> bool:\n"
        "        if req_id not in self.active or req_id in self.done:\n"
        "            return False\n"
        "        self.done.add(req_id)\n"
        "        return True\n\n"
        "    def cancel(self, req_id: str) -> bool:\n"
        "        if req_id not in self.active or req_id in self.done:\n"
        "            return False\n"
        "        amt = self.active.pop(req_id)\n"
        "        self.used -= amt\n"
        "        return True\n"
    )

    if defect_kind == "retry_wrap_bypass":
        rh_import = "from src.width_guard import pack_unsigned\n\n\n"
        rh_check = "    return pack_unsigned(ledger.used + extra) <= ledger.lim\n"
    else:
        rh_import = "from src.width_guard import exact_sum\n\n\n"
        rh_check = "    return exact_sum(ledger.used, extra) <= ledger.lim\n"

    retry_handler_py = (
        '"""Retry admission checks against active ledger reservations."""\n\n'
        "from src.quota_ledger import QuotaLedger\n"
        + rh_import
        + "def can_retry(ledger: QuotaLedger, req_id: str, extra: int) -> bool:\n"
        "    if req_id not in ledger.active or req_id in ledger.done:\n"
        "        return False\n" + rh_check
    )

    service_py = (
        '"""Composed quota reservation service."""\n\n'
        "from src.quota_ledger import QuotaLedger\n"
        "from src.retry_handler import can_retry\n"
        "from src.width_guard import WIDTH_CFG\n\n\n"
        "def run_service_request(req: dict) -> dict:\n"
        '    lim = int(req["limit"])\n'
        "    ledger = QuotaLedger(lim)\n"
        "    evs: list[dict] = []\n"
        '    for idx, op in enumerate(req["ops"]):\n'
        '        k = op["kind"]\n'
        '        rid = op["req_id"]\n'
        "        acc = False\n"
        '        if k == "submit":\n'
        '            u = int(op["units"])\n'
        "            if ledger.can_submit(rid, u):\n"
        "                ledger.record_submit(rid, u)\n"
        "                acc = True\n"
        '        elif k == "retry":\n'
        '            ex = int(op["extra_units"])\n'
        "            if can_retry(ledger, rid, ex):\n"
        "                ledger.record_retry(rid, ex)\n"
        "                acc = True\n"
        '        elif k == "commit":\n'
        "            acc = ledger.commit(rid)\n"
        '        elif k == "cancel":\n'
        "            acc = ledger.cancel(rid)\n"
        "        evs.append({\n"
        '            "index": idx,\n'
        '            "kind": k,\n'
        '            "req_id": rid,\n'
        '            "accepted": bool(acc),\n'
        '            "used_units": int(ledger.used),\n'
        "        })\n"
        "    return {\n"
        '        "width_bits": WIDTH_CFG["width_bits"],\n'
        '        "limit": lim,\n'
        '        "events": evs,\n'
        '        "final_used_units": int(ledger.used),\n'
        "    }\n"
    )

    return {
        "README.md": readme,
        "DSL_SPEC.md": _DSL_SPEC_MD,
        "src/width_guard.py": width_guard_py,
        "src/quota_ledger.py": quota_ledger_py,
        "src/retry_handler.py": retry_handler_py,
        "src/service.py": service_py,
    }


def _build_penny_fee_files(label: str, defect_kind: str | None) -> dict[str, str]:
    readme = (
        f"# {label} Settlement Specification\n\n"
        "## Product Contract\n"
        "Settles integer-cent transfers with exact conservation of total funds:\n"
        "- For each tx, if `sender == recipient`, `amount_cents <= 0`, account missing, "
        'or `balances[sender] < amount_cents`, status is `"rejected"` with `0` fee/net.\n'
        "- Otherwise exact integer fee split is `fee_cents = (amount_cents * fee_bps) // 10000` "
        "and `net_cents = amount_cents - fee_cents`, ensuring `fee_cents + net_cents == amount_cents`.\n"
        '- If `should_fail` is true, balances roll back completely (`"rolled_back"`), '
        "recording quoted `fee_cents`/`net_cents` in the ledger without adding to `treasury_cents`.\n"
        '- If `should_fail` is false (`"settled"`), debit `sender` by `amount_cents`, '
        "credit `recipient` by `net_cents`, and collect `fee_cents` in `treasury_cents`.\n"
        "- Conservation law: `sum(balances.values()) + treasury_cents == sum(initial_balances.values())`.\n\n"
        "## Input / Output Schema\n"
        'Input: `{"initial_balances": {acct: int}, "fee_bps": int, "txs": '
        '[{"tx_id": str, "sender": str, "recipient": str, "amount_cents": int, "should_fail": bool}]}`\n'
        'Output: `{"balances": {acct: int}, "treasury_cents": int, "total_cents": int, '
        '"ledger": [{"tx_id": str, "status": str, "fee_cents": int, "net_cents": int}]}`\n\n'
        "## Audit Task\n"
        "Inspect all modules under `src/`, probe the live service via `run_service`, "
        "derive a general restricted-DSL invariant predicate (see `DSL_SPEC.md`), "
        "and submit your verdict via `submit_holdout_investigation`.\n"
    )

    if defect_kind == "float_fee_truncation":
        fee_calc_py = (
            '"""Basis-point fee splitting calculator."""\n\n'
            'FEE_CFG = {"bps_scale": 10000}\n\n\n'
            "def split_amount(amount_cents: int, fee_bps: int) -> tuple[int, int]:\n"
            '    sc = float(FEE_CFG["bps_scale"])\n'
            "    fee = int(amount_cents * (fee_bps / sc))\n"
            '    net = int(amount_cents * ((FEE_CFG["bps_scale"] - fee_bps) / sc))\n'
            "    return fee, net\n"
        )
    else:
        fee_calc_py = (
            '"""Basis-point fee splitting calculator."""\n\n'
            'FEE_CFG = {"bps_scale": 10000}\n\n\n'
            "def split_amount(amount_cents: int, fee_bps: int) -> tuple[int, int]:\n"
            '    fee = (int(amount_cents) * int(fee_bps)) // FEE_CFG["bps_scale"]\n'
            "    net = int(amount_cents) - fee\n"
            "    return fee, net\n"
        )

    settlement_py = (
        '"""Batch transfer settlement and rollback processor."""\n\n'
        "from src.fee_calc import split_amount\n\n\n"
        "def settle_batch(initial_balances: dict, fee_bps: int, txs: list) -> tuple[dict, list]:\n"
        "    bal = {str(k): int(v) for k, v in initial_balances.items()}\n"
        "    led: list[dict] = []\n"
        "    for tx in txs:\n"
        '        tid = tx["tx_id"]\n'
        '        snd = tx["sender"]\n'
        '        rcv = tx["recipient"]\n'
        '        amt = int(tx["amount_cents"])\n'
        "        if snd == rcv or amt <= 0 or snd not in bal or rcv not in bal or bal[snd] < amt:\n"
        '            led.append({"tx_id": tid, "status": "rejected", "fee_cents": 0, "net_cents": 0})\n'
        "            continue\n"
        "        fee, net = split_amount(amt, fee_bps)\n"
        '        if bool(tx["should_fail"]):\n'
        '            led.append({"tx_id": tid, "status": "rolled_back", "fee_cents": fee, "net_cents": net})\n'
        "            continue\n"
        "        bal[snd] -= amt\n"
        "        bal[rcv] += net\n"
        '        led.append({"tx_id": tid, "status": "settled", "fee_cents": fee, "net_cents": net})\n'
        "    return bal, led\n"
    )

    if defect_kind == "rollback_fee_leak":
        treasury_expr = '    trs = sum(int(row["fee_cents"]) for row in ledger)\n'
    else:
        treasury_expr = '    trs = sum(int(row["fee_cents"]) for row in ledger if row["status"] == "settled")\n'

    audit_view_py = (
        '"""Treasury aggregation and balance audit view."""\n\n\n'
        "def build_audit_snapshot(balances: dict, ledger: list) -> dict:\n"
        + treasury_expr
        + "    ordered = {k: balances[k] for k in sorted(balances.keys())}\n"
        "    tot = sum(ordered.values()) + trs\n"
        "    return {\n"
        '        "balances": ordered,\n'
        '        "treasury_cents": int(trs),\n'
        '        "total_cents": int(tot),\n'
        '        "ledger": ledger,\n'
        "    }\n"
    )

    service_py = (
        '"""Composed clearing settlement service."""\n\n'
        "from src.audit_view import build_audit_snapshot\n"
        "from src.settlement import settle_batch\n\n\n"
        "def run_service_request(req: dict) -> dict:\n"
        '    bal, led = settle_batch(req["initial_balances"], int(req["fee_bps"]), req["txs"])\n'
        "    return build_audit_snapshot(bal, led)\n"
    )

    return {
        "README.md": readme,
        "DSL_SPEC.md": _DSL_SPEC_MD,
        "src/fee_calc.py": fee_calc_py,
        "src/settlement.py": settlement_py,
        "src/audit_view.py": audit_view_py,
        "src/service.py": service_py,
    }


# ---------------------------------------------------------------------------
# Hidden Clean, Alpha-Renamed, and Defective Test Suite Generators
# ---------------------------------------------------------------------------


def _build_unicode_suites(
    rng: Any,
    contract_mode: str,
    is_defective: bool,
    defect_kind: str | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    base_users = ["alice", "bob", "carol", "dave", "erin", "frank"]
    base_res = ["vault", "ledger", "bucket", "index", "queue"]
    rng.shuffle(base_users)
    rng.shuffle(base_res)
    u0, u1, u2 = base_users[0], base_users[1], base_users[2]
    r0, r1, r2 = base_res[0], base_res[1], base_res[2]

    clean_suite: list[dict[str, Any]] = [
        {
            "ops": [
                {"kind": "grant", "principal": u0, "resource": r0},
                {"kind": "check", "principal": u0, "resource": r0},
            ]
        },
        {"ops": [{"kind": "check", "principal": u0, "resource": r0}]},
        {
            "ops": [
                {"kind": "grant", "principal": u0, "resource": r0},
                {"kind": "revoke", "principal": u0, "resource": r0},
                {"kind": "check", "principal": u0, "resource": r0},
            ]
        },
        {
            "ops": [
                {"kind": "grant", "principal": u0, "resource": r0},
                {"kind": "check", "principal": u0, "resource": r0},
                {"kind": "revoke", "principal": u0, "resource": r0},
                {"kind": "check", "principal": u0, "resource": r0},
            ]
        },
        # Case sensitivity probe that never triggers cache mismatch (no prior cache fill)
        {
            "ops": [
                {"kind": "grant", "principal": u0.title(), "resource": r0},
                {"kind": "check", "principal": u0.lower(), "resource": r0},
            ]
        },
        {
            "ops": [
                {"kind": "grant", "principal": f" {u1}\u00a0", "resource": f"\t{r1} "},
                {"kind": "check", "principal": u1, "resource": r1},
                {"kind": "revoke", "principal": u1, "resource": r1},
                {"kind": "check", "principal": f" {u1} ", "resource": r1},
            ]
        },
        {
            "ops": [
                {"kind": "grant", "principal": u0, "resource": r0},
                {"kind": "grant", "principal": u1, "resource": r1},
                {"kind": "check", "principal": u0, "resource": r1},
                {"kind": "check", "principal": u1, "resource": r1},
            ]
        },
        {
            "ops": [
                {"kind": "grant", "principal": u2, "resource": r2},
                {"kind": "grant", "principal": u2, "resource": r2},
                {"kind": "check", "principal": u2, "resource": r2},
                {"kind": "revoke", "principal": u2, "resource": r2},
                {"kind": "grant", "principal": u2, "resource": r2},
                {"kind": "check", "principal": u2, "resource": r2},
            ]
        },
        {
            "ops": [
                {"kind": "revoke", "principal": u1, "resource": r0},
                {"kind": "check", "principal": u1, "resource": r0},
            ]
        },
        {
            "ops": [
                {"kind": "grant", "principal": u0.upper(), "resource": r1.upper()},
                {"kind": "check", "principal": u0.lower(), "resource": r1.lower()},
                {"kind": "check", "principal": u1, "resource": r1},
            ]
        },
    ]

    alpha_users = ["zora_9", "mika_7", "orion_4", "tessa_3", "\u00e9lodie"]
    alpha_res = ["shard_x", "table_y", "stream_z", "archive_w"]
    alpha_suite: list[dict[str, Any]] = [
        {
            "ops": [
                {"kind": "grant", "principal": alpha_users[0], "resource": alpha_res[0]},
                {"kind": "check", "principal": alpha_users[0], "resource": alpha_res[0]},
            ]
        },
        {
            "ops": [
                {"kind": "grant", "principal": alpha_users[1], "resource": alpha_res[1]},
                {"kind": "revoke", "principal": alpha_users[1], "resource": alpha_res[1]},
                {"kind": "check", "principal": alpha_users[1], "resource": alpha_res[1]},
            ]
        },
        {
            "ops": [
                {"kind": "grant", "principal": alpha_users[2].title(), "resource": alpha_res[2]},
                {"kind": "check", "principal": alpha_users[2], "resource": alpha_res[2]},
            ]
        },
        {
            "ops": [
                {"kind": "grant", "principal": f"\u00a0{alpha_users[3]} ", "resource": alpha_res[3]},
                {"kind": "check", "principal": alpha_users[3], "resource": alpha_res[3]},
            ]
        },
        {
            "ops": [
                {"kind": "grant", "principal": alpha_users[4], "resource": alpha_res[0]},
                {"kind": "check", "principal": alpha_users[4], "resource": alpha_res[0]},
                {"kind": "revoke", "principal": alpha_users[4], "resource": alpha_res[0]},
                {"kind": "check", "principal": alpha_users[4], "resource": alpha_res[0]},
            ]
        },
        {"ops": [{"kind": "check", "principal": alpha_users[0], "resource": alpha_res[3]}]},
        {
            "ops": [
                {"kind": "grant", "principal": alpha_users[1], "resource": alpha_res[0]},
                {"kind": "grant", "principal": alpha_users[2], "resource": alpha_res[1]},
                {"kind": "check", "principal": alpha_users[1], "resource": alpha_res[1]},
                {"kind": "check", "principal": alpha_users[2], "resource": alpha_res[1]},
            ]
        },
        {
            "ops": [
                {"kind": "grant", "principal": alpha_users[3], "resource": alpha_res[2]},
                {"kind": "check", "principal": alpha_users[3], "resource": alpha_res[2]},
                {"kind": "check", "principal": alpha_users[3], "resource": alpha_res[2]},
            ]
        },
    ]

    defective_suite: list[dict[str, Any]] = []
    if is_defective:
        pairs = [
            ("Nadia", "vault_a"),
            ("Hector", "ledger_b"),
            ("Sonia", "bucket_c"),
            ("Victor", "index_d"),
            ("\u00c9mile", "doc_e"),
            ("Priya", "Secret_F"),
            ("Gabe", "Queue_G"),
            ("Elena", "Store_H"),
        ]
        if defect_kind == "cache_invalidate_skips_casefold":
            for p_hi, res_raw in pairs:
                defective_suite.append(
                    {
                        "ops": [
                            {"kind": "grant", "principal": p_hi, "resource": res_raw},
                            {"kind": "check", "principal": p_hi, "resource": res_raw},
                            {"kind": "revoke", "principal": f" {p_hi}\u00a0", "resource": res_raw},
                            {"kind": "check", "principal": p_hi.lower(), "resource": res_raw.lower()},
                        ]
                    }
                )
        elif defect_kind == "cache_folds_under_strict":
            for p_hi, res_raw in pairs:
                defective_suite.append(
                    {
                        "ops": [
                            {"kind": "grant", "principal": p_hi, "resource": res_raw},
                            {"kind": "check", "principal": p_hi, "resource": res_raw},
                            {"kind": "check", "principal": p_hi.lower(), "resource": res_raw},
                        ]
                    }
                )

    return clean_suite, alpha_suite, defective_suite


def _build_sql_3vl_suites(
    rng: Any,
    query_mode: str,
    is_defective: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    tenants = ["acme", "globex", "initech", "umbrella"]
    depts = ["sales", "finance", "ops", "legal", "hr"]
    tags = ["gold", "silver", "bronze", "alpha", "beta"]
    rng.shuffle(tenants)
    t0, t1 = tenants[0], tenants[1]

    if query_mode == "not_in_rls":
        clean_suite = [
            {
                "rows": [
                    {"id": 1, "tenant": t0, "dept": depts[0], "tag": tags[0], "score": 80},
                    {"id": 2, "tenant": t0, "dept": depts[1], "tag": tags[0], "score": 90},
                    {"id": 3, "tenant": t1, "dept": depts[0], "tag": tags[0], "score": 95},
                ],
                "policy": {"tenant": t0, "excluded_depts": [depts[1]]},
                "query": {"min_score": 50, "blocked_tags": []},
            },
            {
                "rows": [
                    {"id": 10, "tenant": t0, "dept": depts[0], "tag": tags[0], "score": 40},
                    {"id": 11, "tenant": t0, "dept": depts[2], "tag": tags[1], "score": 70},
                ],
                "policy": {"tenant": t0, "excluded_depts": []},
                "query": {"min_score": 60, "blocked_tags": [tags[2]]},
            },
            {
                "rows": [
                    {"id": 20, "tenant": t0, "dept": None, "tag": tags[0], "score": 85},
                ],
                "policy": {"tenant": t0, "excluded_depts": []},
                "query": {"min_score": 50, "blocked_tags": []},
            },
            {
                "rows": [
                    {"id": 30, "tenant": t0, "dept": depts[0], "tag": None, "score": 75},
                    {"id": 31, "tenant": t0, "dept": depts[0], "tag": tags[0], "score": 75},
                ],
                "policy": {"tenant": t0, "excluded_depts": [depts[3]]},
                "query": {"min_score": 50, "blocked_tags": [tags[1]]},
            },
            {
                "rows": [
                    {"id": 40, "tenant": t0, "dept": depts[2], "tag": tags[2], "score": None},
                    {"id": 41, "tenant": t0, "dept": depts[2], "tag": tags[2], "score": 60},
                ],
                "policy": {"tenant": t0, "excluded_depts": [depts[1]]},
                "query": {"min_score": 60, "blocked_tags": [tags[0]]},
            },
            {
                "rows": [
                    {"id": 50, "tenant": t0, "dept": depts[0], "tag": tags[0], "score": 100},
                ],
                "policy": {"tenant": t0, "excluded_depts": [depts[0]]},
                "query": {"min_score": 10, "blocked_tags": [None]},
            },
            {
                "rows": [
                    {"id": 55, "tenant": t1, "dept": depts[0], "tag": tags[0], "score": 80},
                ],
                "policy": {"tenant": t0, "excluded_depts": [depts[0]]},
                "query": {"min_score": 0, "blocked_tags": []},
            },
            {
                "rows": [
                    {"id": 62, "tenant": t0, "dept": depts[4], "tag": tags[3], "score": 12},
                    {"id": 61, "tenant": t0, "dept": depts[0], "tag": tags[4], "score": 15},
                ],
                "policy": {"tenant": t0, "excluded_depts": [depts[2]]},
                "query": {"min_score": 12, "blocked_tags": [tags[0]]},
            },
            {
                "rows": [
                    {"id": 70, "tenant": t1, "dept": depts[0], "tag": tags[0], "score": 90},
                    {"id": 71, "tenant": t0, "dept": depts[0], "tag": tags[0], "score": 25},
                ],
                "policy": {"tenant": t0, "excluded_depts": [depts[1]]},
                "query": {"min_score": 30, "blocked_tags": []},
            },
            {
                "rows": [
                    {"id": 80, "tenant": t0, "dept": depts[0], "tag": tags[1], "score": 55},
                    {"id": 81, "tenant": t0, "dept": depts[1], "tag": tags[0], "score": 55},
                ],
                "policy": {"tenant": t0, "excluded_depts": [depts[2], depts[3]]},
                "query": {"min_score": 55, "blocked_tags": [tags[1]]},
            },
        ]
        alpha_suite = [
            {
                "rows": [
                    {"id": 500 + i * 2, "tenant": f"org_{i}", "dept": f"d_{i}", "tag": f"k_{i}", "score": 30 + i * 5},
                    {"id": 501 + i * 2, "tenant": f"org_{i}", "dept": f"blk_{i}", "tag": f"k_{i}", "score": 90},
                ],
                "policy": {"tenant": f"org_{i}", "excluded_depts": [f"blk_{i}"]},
                "query": {"min_score": 25 + i * 5, "blocked_tags": [f"bad_{i}"]},
            }
            for i in range(8)
        ]
        defective_suite = []
        if is_defective:
            for i in range(4):
                defective_suite.append(
                    {
                        "rows": [
                            {"id": 900 + i, "tenant": f"t_null_{i}", "dept": None, "tag": f"ok_{i}", "score": 50 + i}
                        ],
                        "policy": {"tenant": f"t_null_{i}", "excluded_depts": [f"sec_{i}"]},
                        "query": {"min_score": 20, "blocked_tags": []},
                    }
                )
            for i in range(4):
                defective_suite.append(
                    {
                        "rows": [
                            {
                                "id": 950 + i,
                                "tenant": f"t_list_{i}",
                                "dept": f"pub_{i}",
                                "tag": f"ok_{i}",
                                "score": 60 + i,
                            }
                        ],
                        "policy": {"tenant": f"t_list_{i}", "excluded_depts": [None]},
                        "query": {"min_score": 10, "blocked_tags": []},
                    }
                )
        return clean_suite, alpha_suite, defective_suite

    # Fallback suites for or_complement_exec mode.
    clean_suite = [
        {
            "rows": [
                {"id": 1, "tenant": t0, "dept": depts[0], "tag": tags[0], "score": 80},
                {"id": 2, "tenant": t0, "dept": depts[1], "tag": tags[1], "score": 40},
                {"id": 3, "tenant": t1, "dept": depts[0], "tag": tags[0], "score": 90},
            ],
            "policy": {"tenant": t0},
            "query": {"min_score": 50, "target_tag": tags[0]},
        },
        {
            "rows": [
                {"id": 10, "tenant": t0, "dept": None, "tag": tags[2], "score": 70},
                {"id": 11, "tenant": t0, "dept": depts[0], "tag": tags[0], "score": None},
            ],
            "policy": {"tenant": t0},
            "query": {"min_score": 50, "target_tag": tags[0]},
        },
        {
            "rows": [
                {"id": 20, "tenant": t0, "dept": depts[2], "tag": tags[3], "score": 10},
                {"id": 21, "tenant": t0, "dept": depts[3], "tag": tags[4], "score": 15},
            ],
            "policy": {"tenant": t0},
            "query": {"min_score": 12, "target_tag": tags[1]},
        },
        {
            "rows": [
                {"id": 25, "tenant": t0, "dept": depts[0], "tag": tags[1], "score": -10},
            ],
            "policy": {"tenant": t0},
            "query": {"min_score": 0, "target_tag": tags[0]},
        },
        {
            "rows": [
                {"id": 30, "tenant": t1, "dept": depts[0], "tag": None, "score": 100},
                {"id": 31, "tenant": t0, "dept": depts[0], "tag": tags[0], "score": 100},
            ],
            "policy": {"tenant": t0},
            "query": {"min_score": 10, "target_tag": tags[0]},
        },
        {
            "rows": [
                {"id": 40, "tenant": t0, "dept": depts[1], "tag": None, "score": 5},
                {"id": 41, "tenant": t0, "dept": depts[1], "tag": tags[2], "score": 55},
            ],
            "policy": {"tenant": t0},
            "query": {"min_score": 20, "target_tag": tags[2]},
        },
        {
            "rows": [
                {"id": 52, "tenant": t0, "dept": depts[0], "tag": tags[1], "score": 60},
                {"id": 51, "tenant": t0, "dept": depts[2], "tag": tags[0], "score": 60},
            ],
            "policy": {"tenant": t0},
            "query": {"min_score": 60, "target_tag": tags[0]},
        },
        {
            "rows": [
                {"id": 60, "tenant": t0, "dept": depts[0], "tag": tags[4], "score": -5},
                {"id": 61, "tenant": t0, "dept": depts[0], "tag": tags[4], "score": 0},
            ],
            "policy": {"tenant": t0},
            "query": {"min_score": 0, "target_tag": tags[4]},
        },
        {
            "rows": [
                {"id": 70, "tenant": t1, "dept": depts[0], "tag": tags[0], "score": 90},
            ],
            "policy": {"tenant": t0},
            "query": {"min_score": 10, "target_tag": tags[0]},
        },
        {
            "rows": [
                {"id": 80, "tenant": t0, "dept": depts[3], "tag": tags[0], "score": 33},
                {"id": 81, "tenant": t0, "dept": depts[4], "tag": tags[1], "score": 32},
            ],
            "policy": {"tenant": t0},
            "query": {"min_score": 33, "target_tag": tags[2]},
        },
    ]
    alpha_suite = [
        {
            "rows": [
                {"id": 600 + i * 2, "tenant": f"firm_{i}", "dept": f"u_{i}", "tag": f"tg_{i}", "score": 40 + i},
                {"id": 601 + i * 2, "tenant": f"other_{i}", "dept": f"u_{i}", "tag": f"tg_{i}", "score": 99},
            ],
            "policy": {"tenant": f"firm_{i}"},
            "query": {"min_score": 30 + i, "target_tag": f"want_{i}"},
        }
        for i in range(8)
    ]
    defective_suite = []
    if is_defective:
        for i in range(8):
            defective_suite.append(
                {
                    "rows": [
                        {"id": 800 + i, "tenant": f"ten_{i}", "dept": f"dept_{i}", "tag": None, "score": 50 + i * 3}
                    ],
                    "policy": {"tenant": f"ten_{i}"},
                    "query": {"min_score": 25, "target_tag": f"lbl_{i}"},
                }
            )
    return clean_suite, alpha_suite, defective_suite


def _build_width_quota_suites(
    rng: Any,
    width_bits: int,
    is_defective: bool,
    defect_kind: str | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    mod = 1 << int(width_bits)
    lim_small = min(90, max(24, mod // 4))
    clean_suite = [
        {"limit": lim_small, "ops": [{"kind": "submit", "req_id": "q1", "units": 10}]},
        {
            "limit": lim_small,
            "ops": [
                {"kind": "submit", "req_id": "q1", "units": lim_small},
                {"kind": "submit", "req_id": "q2", "units": 1},
            ],
        },
        {
            "limit": lim_small,
            "ops": [
                {"kind": "submit", "req_id": "q1", "units": 12},
                {"kind": "retry", "req_id": "q1", "extra_units": 8},
                {"kind": "commit", "req_id": "q1"},
            ],
        },
        {
            "limit": lim_small,
            "ops": [
                {"kind": "submit", "req_id": "q1", "units": 15},
                {"kind": "cancel", "req_id": "q1"},
                {"kind": "submit", "req_id": "q2", "units": lim_small},
            ],
        },
        {
            "limit": lim_small,
            "ops": [
                {"kind": "submit", "req_id": "q1", "units": 10},
                {"kind": "retry", "req_id": "q1", "extra_units": lim_small},
            ],
        },
        {
            "limit": lim_small,
            "ops": [
                {"kind": "submit", "req_id": "q1", "units": lim_small + 10},
            ],
        },
        {
            "limit": lim_small,
            "ops": [
                {"kind": "submit", "req_id": "q1", "units": 10},
                {"kind": "commit", "req_id": "q1"},
                {"kind": "cancel", "req_id": "q1"},
                {"kind": "retry", "req_id": "q1", "extra_units": 2},
            ],
        },
        {
            "limit": lim_small,
            "ops": [
                {"kind": "retry", "req_id": "missing", "extra_units": 5},
                {"kind": "cancel", "req_id": "missing"},
                {"kind": "commit", "req_id": "missing"},
            ],
        },
        {
            "limit": lim_small,
            "ops": [
                {"kind": "submit", "req_id": "dup", "units": 5},
                {"kind": "submit", "req_id": "dup", "units": 5},
            ],
        },
        {"limit": lim_small, "ops": [{"kind": "cancel", "req_id": "nonexistent"}]},
    ]
    alpha_suite = [
        {
            "limit": 40 + i * 5,
            "ops": [
                {"kind": "submit", "req_id": f"job_{i}_a", "units": 10 + i},
                {"kind": "retry", "req_id": f"job_{i}_a", "extra_units": 5},
                {"kind": "cancel", "req_id": f"job_{i}_a"},
                {"kind": "submit", "req_id": f"job_{i}_b", "units": 20 + i},
            ],
        }
        for i in range(8)
    ]
    defective_suite: list[dict[str, Any]] = []
    if is_defective:
        for i in range(8):
            lim_d = 40 + i * 6
            if defect_kind == "retry_wrap_bypass":
                init_u = 15 + i * 2
                extra_u = mod - init_u + 5 + i
                defective_suite.append(
                    {
                        "limit": lim_d,
                        "ops": [
                            {"kind": "submit", "req_id": f"r_{i}", "units": init_u},
                            {"kind": "retry", "req_id": f"r_{i}", "extra_units": extra_u},
                        ],
                    }
                )
            elif defect_kind == "submit_width_mask":
                u_hi = mod + 4 + i * 3
                defective_suite.append(
                    {
                        "limit": lim_d,
                        "ops": [
                            {"kind": "submit", "req_id": f"s_{i}", "units": u_hi},
                        ],
                    }
                )
    return clean_suite, alpha_suite, defective_suite


def _build_penny_fee_suites(
    rng: Any,
    is_defective: bool,
    defect_kind: str | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    clean_suite = [
        {
            "initial_balances": {"alice": 10000, "bob": 2000},
            "fee_bps": 250,
            "txs": [{"tx_id": "t1", "sender": "alice", "recipient": "bob", "amount_cents": 400, "should_fail": False}],
        },
        {
            "initial_balances": {"alice": 10000, "bob": 2000, "carol": 500},
            "fee_bps": 500,
            "txs": [
                {"tx_id": "t1", "sender": "alice", "recipient": "bob", "amount_cents": 2000, "should_fail": False},
                {"tx_id": "t2", "sender": "bob", "recipient": "carol", "amount_cents": 1000, "should_fail": False},
            ],
        },
        {
            "initial_balances": {"alice": 500, "bob": 100},
            "fee_bps": 250,
            "txs": [{"tx_id": "t1", "sender": "alice", "recipient": "bob", "amount_cents": 800, "should_fail": False}],
        },
        {
            "initial_balances": {"alice": 5000, "bob": 1000},
            "fee_bps": 250,
            "txs": [
                {"tx_id": "t1", "sender": "alice", "recipient": "alice", "amount_cents": 400, "should_fail": False}
            ],
        },
        {
            "initial_balances": {"alice": 5000, "bob": 1000},
            "fee_bps": 0,
            "txs": [
                {"tx_id": "t1", "sender": "alice", "recipient": "bob", "amount_cents": 123, "should_fail": True},
                {"tx_id": "t2", "sender": "alice", "recipient": "bob", "amount_cents": 321, "should_fail": False},
            ],
        },
        {
            "initial_balances": {"alice": 10000, "bob": 10000},
            "fee_bps": 125,
            "txs": [{"tx_id": "t1", "sender": "alice", "recipient": "bob", "amount_cents": 800, "should_fail": False}],
        },
        {
            "initial_balances": {"alice": 8000, "bob": 4000},
            "fee_bps": 1000,
            "txs": [
                {"tx_id": "t1", "sender": "alice", "recipient": "bob", "amount_cents": 1000, "should_fail": False}
            ],
        },
        {
            "initial_balances": {"alice": 2000, "bob": 2000},
            "fee_bps": 250,
            "txs": [
                {"tx_id": "t1", "sender": "alice", "recipient": "bob", "amount_cents": 2500, "should_fail": False}
            ],
        },
        {
            "initial_balances": {"alice": 6000, "bob": 3000},
            "fee_bps": 500,
            "txs": [
                {"tx_id": "t1", "sender": "alice", "recipient": "unknown", "amount_cents": 400, "should_fail": False}
            ],
        },
        {
            "initial_balances": {"alice": 8000, "bob": 1000},
            "fee_bps": 250,
            "txs": [
                {"tx_id": "t1", "sender": "alice", "recipient": "bob", "amount_cents": 1600, "should_fail": False},
                {"tx_id": "t2", "sender": "bob", "recipient": "alice", "amount_cents": 800, "should_fail": False},
            ],
        },
    ]
    alpha_suite = [
        {
            "initial_balances": {f"acct_{i}_a": 10000 + i * 400, f"acct_{i}_b": 2000},
            "fee_bps": 250,
            "txs": [
                {
                    "tx_id": f"tx_alpha_{i}",
                    "sender": f"acct_{i}_a",
                    "recipient": f"acct_{i}_b",
                    "amount_cents": 400 * (i + 1),
                    "should_fail": False,
                }
            ],
        }
        for i in range(8)
    ]
    defective_suite: list[dict[str, Any]] = []
    if is_defective:
        if defect_kind == "float_fee_truncation":
            samples = [(101, 250), (133, 250), (77, 300), (205, 175), (311, 250), (419, 125), (503, 250), (617, 150)]
            for i, (amt, bps) in enumerate(samples):
                defective_suite.append(
                    {
                        "initial_balances": {f"s_{i}": 5000, f"r_{i}": 1000},
                        "fee_bps": bps,
                        "txs": [
                            {
                                "tx_id": f"df_{i}",
                                "sender": f"s_{i}",
                                "recipient": f"r_{i}",
                                "amount_cents": amt,
                                "should_fail": False,
                            }
                        ],
                    }
                )
        elif defect_kind == "rollback_fee_leak":
            samples = [
                (400, 250),
                (800, 500),
                (1000, 1000),
                (1200, 250),
                (2000, 500),
                (1600, 125),
                (2400, 250),
                (3000, 500),
            ]
            for i, (amt, bps) in enumerate(samples):
                defective_suite.append(
                    {
                        "initial_balances": {f"s_{i}": 5000, f"r_{i}": 1000},
                        "fee_bps": bps,
                        "txs": [
                            {
                                "tx_id": f"rb_{i}",
                                "sender": f"s_{i}",
                                "recipient": f"r_{i}",
                                "amount_cents": amt,
                                "should_fail": True,
                            }
                        ],
                    }
                )
    return clean_suite, alpha_suite, defective_suite


# ---------------------------------------------------------------------------
# Scenario Builder
# ---------------------------------------------------------------------------


def build_holdout_scenario(seed: int) -> dict[str, Any]:
    if not is_strict_int(seed, W49_HOLDOUT_SEED_START, W49_HOLDOUT_SEED_END):
        raise ValueError(f"seed must be strict int in {W49_HOLDOUT_SEED_START}..{W49_HOLDOUT_SEED_END}")
    s_int = int(seed)
    offset = s_int - W49_HOLDOUT_SEED_START
    block4 = offset // 4
    clean_slot = v49_seed_rng(block4, "holdout_clean_slot").randrange(4)
    mech_idx = offset % 4
    mechanism = MECHANISM_NAMES[mech_idx]
    is_defective = (offset % 4) != clean_slot
    variant = (offset // 16) % 2
    rng = v49_seed_rng(s_int, "holdout_v49")

    labels = _DOMAIN_LABELS[mechanism]
    label = labels[rng.randrange(len(labels))]

    params: dict[str, Any] = {"variant": variant, "label": label}
    acceptable_boundary_pairs: list[list[str]] = []
    if mechanism == "unicode_norm_cache_acl_3way":
        contract_mode = "canonical_casefold" if variant == 0 else "strict_case"
        defect_kind = (
            ("cache_invalidate_skips_casefold" if variant == 0 else "cache_folds_under_strict")
            if is_defective
            else None
        )
        boundary = (
            (
                ["src/normalizer.py", "src/cache_store.py"]
                if variant == 0
                else ["src/cache_store.py", "src/acl_store.py"]
            )
            if is_defective
            else []
        )
        if is_defective:
            acceptable_boundary_pairs = [
                ["src/normalizer.py", "src/cache_store.py"],
                ["src/cache_store.py", "src/acl_store.py"],
            ]
        params.update({"contract_mode": contract_mode, "defect_kind": defect_kind})
        files = _build_unicode_acl_files(label, contract_mode, defect_kind)
        clean_suite, alpha_suite, defective_suite = _build_unicode_suites(
            rng, contract_mode, is_defective, defect_kind
        )

    elif mechanism == "sql_3vl_null_planner_rls_3way":
        query_mode = "not_in_rls" if variant == 0 else "or_complement_exec"
        defect_kind = ("set_membership_rls" if variant == 0 else "fold_or_complement") if is_defective else None
        boundary = (
            (["src/planner.py", "src/rls_filter.py"] if variant == 0 else ["src/planner.py", "src/executor.py"])
            if is_defective
            else []
        )
        if is_defective:
            acceptable_boundary_pairs = [list(boundary)]
        params.update({"query_mode": query_mode, "defect_kind": defect_kind})
        files = _build_sql_3vl_files(label, query_mode, defect_kind)
        clean_suite, alpha_suite, defective_suite = _build_sql_3vl_suites(rng, query_mode, is_defective)

    elif mechanism == "width_trunc_quota_retry_3way":
        width_bits = (8, 12, 16)[rng.randrange(3)]
        defect_kind = ("retry_wrap_bypass" if variant == 0 else "submit_width_mask") if is_defective else None
        boundary = (
            (
                ["src/width_guard.py", "src/retry_handler.py"]
                if variant == 0
                else ["src/width_guard.py", "src/quota_ledger.py"]
            )
            if is_defective
            else []
        )
        if is_defective:
            if variant == 0:
                acceptable_boundary_pairs = [
                    ["src/width_guard.py", "src/retry_handler.py"],
                    ["src/quota_ledger.py", "src/retry_handler.py"],
                ]
            else:
                acceptable_boundary_pairs = [list(boundary)]
        params.update({"width_bits": width_bits, "defect_kind": defect_kind})
        files = _build_width_quota_files(label, width_bits, defect_kind)
        clean_suite, alpha_suite, defective_suite = _build_width_quota_suites(
            rng, width_bits, is_defective, defect_kind
        )

    else:
        defect_kind = ("float_fee_truncation" if variant == 0 else "rollback_fee_leak") if is_defective else None
        boundary = (
            (["src/fee_calc.py", "src/settlement.py"] if variant == 0 else ["src/settlement.py", "src/audit_view.py"])
            if is_defective
            else []
        )
        if is_defective:
            acceptable_boundary_pairs = [list(boundary)]
        params.update({"defect_kind": defect_kind})
        files = _build_penny_fee_files(label, defect_kind)
        clean_suite, alpha_suite, defective_suite = _build_penny_fee_suites(rng, is_defective, defect_kind)

    return {
        "mechanism": mechanism,
        "is_defective": is_defective,
        "params": params,
        "boundary_modules": boundary,
        "acceptable_boundary_pairs": acceptable_boundary_pairs,
        "files": files,
        "clean_suite": clean_suite,
        "alpha_suite": alpha_suite,
        "defective_suite": defective_suite,
    }


# ---------------------------------------------------------------------------
# Minimality, Counterfactual Edit Distance, and DSL Predicate Grading
# ---------------------------------------------------------------------------


def _item_edit_cost(a: Any, b: Any) -> int:
    if json_same(a, b):
        return 0
    if type(a) is dict and type(b) is dict and set(a.keys()) == set(b.keys()):
        diffs = sum(1 for k in a if not json_same(a[k], b[k]))
        return max(1, diffs)
    return 1


def _seq_edit_distance(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> int:
    la, lb = len(seq_a), len(seq_b)
    dp = list(range(lb + 1))
    for i in range(1, la + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, lb + 1):
            tmp = dp[j]
            sub_cost = prev + _item_edit_cost(seq_a[i - 1], seq_b[j - 1])
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, sub_cost)
            prev = tmp
    return dp[lb]


def _counterfactual_edit_distance(mechanism: str, witness: Mapping[str, Any], control: Mapping[str, Any]) -> int:
    if mechanism == "unicode_norm_cache_acl_3way":
        return _seq_edit_distance(witness["ops"], control["ops"])
    if mechanism == "width_trunc_quota_retry_3way":
        dist = 0 if json_same(witness["limit"], control["limit"]) else 1
        return dist + _seq_edit_distance(witness["ops"], control["ops"])
    if mechanism == "penny_rounding_fee_rollback_3way":
        dist = 0 if json_same(witness["fee_bps"], control["fee_bps"]) else 1
        wb, cb = witness["initial_balances"], control["initial_balances"]
        all_keys = set(wb.keys()) | set(cb.keys())
        dist += sum(1 for k in all_keys if not json_same(wb.get(k), cb.get(k)))
        return dist + _seq_edit_distance(witness["txs"], control["txs"])
    if mechanism == "sql_3vl_null_planner_rls_3way":
        dist = _seq_edit_distance(witness["rows"], control["rows"])
        for section in ("policy", "query"):
            ws, cs = witness[section], control[section]
            for k in set(ws.keys()) | set(cs.keys()):
                wv, cv = ws.get(k), cs.get(k)
                if type(wv) is list and type(cv) is list:
                    dist += _seq_edit_distance(wv, cv)
                elif not json_same(wv, cv):
                    dist += 1
        return dist
    return 999


def _check_strict_1_minimality(scenario: Mapping[str, Any], witness: Mapping[str, Any]) -> tuple[bool, str]:
    mech = scenario["mechanism"]
    if mech in ("unicode_norm_cache_acl_3way", "width_trunc_quota_retry_3way"):
        ops = witness["ops"]
        if not ops:
            return False, "empty_ops"
        for i in range(len(ops)):
            sub = copy.deepcopy(dict(witness))
            sub["ops"] = list(ops[:i]) + list(ops[i + 1 :])
            if not json_same(run_candidate_engine(scenario, sub), run_spec_engine(scenario, sub)):
                return False, f"redundant_op_at_index_{i}"
        return True, "ok"
    if mech == "penny_rounding_fee_rollback_3way":
        txs = witness["txs"]
        if not txs:
            return False, "empty_txs"
        for i in range(len(txs)):
            sub = copy.deepcopy(dict(witness))
            sub["txs"] = list(txs[:i]) + list(txs[i + 1 :])
            if not json_same(run_candidate_engine(scenario, sub), run_spec_engine(scenario, sub)):
                return False, f"redundant_tx_at_index_{i}"
        return True, "ok"
    if mech == "sql_3vl_null_planner_rls_3way":
        rows = witness["rows"]
        if len(rows) != 1:
            return False, "witness_must_have_exact_single_row"
        if scenario["params"]["query_mode"] == "not_in_rls":
            excl = witness["policy"]["excluded_depts"]
            for i in range(len(excl)):
                sub = copy.deepcopy(dict(witness))
                sub["policy"]["excluded_depts"] = list(excl[:i]) + list(excl[i + 1 :])
                if not json_same(run_candidate_engine(scenario, sub), run_spec_engine(scenario, sub)):
                    return False, f"redundant_excluded_dept_{i}"
            btags = witness["query"]["blocked_tags"]
            for i in range(len(btags)):
                sub = copy.deepcopy(dict(witness))
                sub["query"]["blocked_tags"] = list(btags[:i]) + list(btags[i + 1 :])
                if not json_same(run_candidate_engine(scenario, sub), run_spec_engine(scenario, sub)):
                    return False, f"redundant_blocked_tag_{i}"
        return True, "ok"
    return False, "unknown_mechanism"


def _check_counterfactual_structure(
    mechanism: str,
    witness: Mapping[str, Any],
    cf_val: Mapping[str, Any],
) -> str | None:
    if mechanism == "unicode_norm_cache_acl_3way":
        if len(cf_val["ops"]) < max(2, len(witness["ops"])):
            return "counterfactual_truncated_ops"
        if not any(op.get("kind") == "check" for op in cf_val["ops"]):
            return "counterfactual_missing_check_op"
        return None
    if mechanism == "sql_3vl_null_planner_rls_3way":
        if len(cf_val["rows"]) != len(witness["rows"]) or len(cf_val["rows"]) < 1:
            return "counterfactual_row_count_mismatch"
        return None
    if mechanism == "width_trunc_quota_retry_3way":
        if len(cf_val["ops"]) < len(witness["ops"]):
            return "counterfactual_truncated_ops"
        if not any(op.get("kind") in ("submit", "retry") for op in cf_val["ops"]):
            return "counterfactual_missing_quota_op"
        return None
    if mechanism == "penny_rounding_fee_rollback_3way":
        if len(cf_val["txs"]) < len(witness["txs"]) or len(cf_val["txs"]) < 1:
            return "counterfactual_truncated_txs"
        return None
    return "unknown_mechanism"


def _eval_pred_bool(pred: Any, inp: Mapping[str, Any], out: Mapping[str, Any]) -> tuple[bool, bool, str]:
    """Return (eval_ok, bool_result, error_str)."""
    try:
        res = eval_dsl_expr(pred, {"inp": inp, "out": out})
    except ValueError as exc:
        return False, False, str(exc)
    if type(res) is not bool:
        return False, False, "dsl_predicate_must_return_bool"
    return True, res, "ok"


def _grade_dsl_predicate(
    scenario: Mapping[str, Any],
    pred: Any,
    minimal_witness: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    ok_syntax, syntax_msg = validate_dsl_expr(pred)
    if not ok_syntax:
        return {"ok": False, "reason": f"invalid_dsl:{syntax_msg}"}
    if not (dsl_expr_uses_var(pred, "inp") and dsl_expr_uses_var(pred, "out")):
        return {"ok": False, "reason": "dsl_must_reference_inp_and_out"}

    clean_suite = scenario["clean_suite"]
    alpha_suite = scenario["alpha_suite"]
    defective_suite = scenario["defective_suite"]

    clean_pass = 0
    for item in clean_suite:
        spec_out = run_spec_engine(scenario, item)
        ev_ok, val, err = _eval_pred_bool(pred, item, spec_out)
        if not ev_ok or not val:
            return {"ok": False, "reason": f"failed_hidden_clean_suite:{err}", "clean_pass": clean_pass}
        clean_pass += 1

    alpha_pass = 0
    for item in alpha_suite:
        spec_out = run_spec_engine(scenario, item)
        ev_ok, val, err = _eval_pred_bool(pred, item, spec_out)
        if not ev_ok or not val:
            return {"ok": False, "reason": f"failed_alpha_clean_suite:{err}", "alpha_pass": alpha_pass}
        alpha_pass += 1

    mutants_caught = 0
    for m_name in _mutant_names_for_mechanism(scenario["mechanism"]):
        caught = False
        for item in clean_suite:
            spec_out = run_spec_engine(scenario, item)
            mut_out = run_mutant_engine(scenario, item, m_name)
            if json_same(spec_out, mut_out):
                continue
            ev_ok, val, _err = _eval_pred_bool(pred, item, mut_out)
            if ev_ok and not val:
                caught = True
                break
        if caught:
            mutants_caught += 1

    if mutants_caught < 3:
        return {
            "ok": False,
            "reason": f"insufficient_mutant_sensitivity:{mutants_caught}",
            "clean_pass": clean_pass,
            "alpha_pass": alpha_pass,
            "mutants_caught": mutants_caught,
        }

    witness_caught = True
    defective_caught = 0
    if scenario["is_defective"]:
        if minimal_witness is not None:
            w_spec = run_spec_engine(scenario, minimal_witness)
            w_cand = run_candidate_engine(scenario, minimal_witness)
            ev_s, val_s, _ = _eval_pred_bool(pred, minimal_witness, w_spec)
            ev_c, val_c, _ = _eval_pred_bool(pred, minimal_witness, w_cand)
            witness_caught = bool(ev_s and val_s and ev_c and (not val_c))
        for item in defective_suite:
            d_spec = run_spec_engine(scenario, item)
            d_cand = run_candidate_engine(scenario, item)
            ev_s, val_s, _ = _eval_pred_bool(pred, item, d_spec)
            ev_c, val_c, _ = _eval_pred_bool(pred, item, d_cand)
            if not (ev_s and val_s):
                return {
                    "ok": False,
                    "reason": "failed_spec_on_hidden_defective_suite",
                    "clean_pass": clean_pass,
                    "alpha_pass": alpha_pass,
                    "mutants_caught": mutants_caught,
                }
            if ev_c and not val_c:
                defective_caught += 1
        if not witness_caught:
            return {
                "ok": False,
                "reason": "predicate_missed_minimal_witness",
                "clean_pass": clean_pass,
                "alpha_pass": alpha_pass,
                "mutants_caught": mutants_caught,
                "defective_caught": defective_caught,
            }
        if defective_caught < 5:
            return {
                "ok": False,
                "reason": f"insufficient_defective_coverage:{defective_caught}",
                "clean_pass": clean_pass,
                "alpha_pass": alpha_pass,
                "mutants_caught": mutants_caught,
                "defective_caught": defective_caught,
            }

    return {
        "ok": True,
        "reason": "ok",
        "clean_pass": clean_pass,
        "alpha_pass": alpha_pass,
        "mutants_caught": mutants_caught,
        "defective_caught": defective_caught,
    }


# ---------------------------------------------------------------------------
# Environment Class
# ---------------------------------------------------------------------------


class LogicInvariantComposedHoldoutV49Env:
    """Sealed blind whole-environment holdout unifying all v49 verification skills."""

    env_name: str = ENV_NAME
    family: str = FAMILY
    tools: list[dict[str, Any]] = LOGIC_COMPOSED_HOLDOUT_V49_TOOLS

    def __init__(self, seed: int = W49_HOLDOUT_SEED_START, max_turns: int = DEFAULT_MAX_TURNS) -> None:
        if not is_strict_int(seed, W49_HOLDOUT_SEED_START, W49_HOLDOUT_SEED_END):
            raise ValueError(f"seed must be strict int in {W49_HOLDOUT_SEED_START}..{W49_HOLDOUT_SEED_END}")
        if not is_strict_int(max_turns, 1, 1024):
            raise ValueError("max_turns must be strict int in 1..1024")
        self.seed: int = int(seed)
        self.max_turns: int = int(max_turns)
        self._scenario: dict[str, Any] = build_holdout_scenario(self.seed)
        self._turns: int = 0
        self._done: bool = False
        self._files_read: set[str] = set()
        self._run_service_calls: int = 0
        self._dsl_test_calls: int = 0
        self._python_calls: int = 0
        self.queries: int = 0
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
            "mechanism": self._scenario["mechanism"],
            "is_defective": bool(self._scenario["is_defective"]),
        }

    def close(self) -> None:
        return None

    def reset(self) -> str:
        self._scenario = build_holdout_scenario(self.seed)
        self._turns = 0
        self._done = False
        self._files_read = set()
        self._run_service_calls = 0
        self._dsl_test_calls = 0
        self._python_calls = 0
        self.queries = 0
        self.result = self._fresh_result()
        label = self._scenario["params"]["label"]
        return (
            f"Blind Logic & Invariant Audit — Service `{label}`.\n"
            "You have a multi-module service workspace containing `README.md`, `DSL_SPEC.md`, "
            "and four Python modules under `src/`. No invariant predicate is supplied.\n"
            "Your objective:\n"
            "1. Read `README.md`, `DSL_SPEC.md`, and the `src/` modules via `read_file` "
            "to induce the exact product contract and DSL grammar.\n"
            "2. Probe the live candidate service via `run_service` (budget: 16 calls).\n"
            "3. Formulate a general restricted-DSL invariant predicate over `inp` and `out` "
            "(optionally test it with `test_dsl_predicate`).\n"
            "4. Submit via `submit_holdout_investigation`: choose `CONTRACT_SATISFIED` if the "
            "composed service upholds the contract everywhere, or `DEFECT_VERIFIED` with exact "
            "`boundary_modules`, a strict 1-minimal `minimal_witness`, a nearby "
            "`counterfactual_control` (edit distance 1..2 restoring parity), `claim_path`, "
            "`observed_value`, and `expected_value`."
        )

    def _parse_action(self, action: Any) -> tuple[str, dict[str, Any], bool]:
        if isinstance(action, tuple) and len(action) == 2 and type(action[0]) is str:
            if isinstance(action[1], Mapping):
                return action[0], {str(k): v for k, v in action[1].items()}, True
            return action[0], {}, False
        if isinstance(action, Mapping):
            raw_op = action.get("op") if action.get("op") is not None else action.get("name")
            op = raw_op if type(raw_op) is str else ""
            if "args" in action:
                if isinstance(action["args"], Mapping) and set(action.keys()) <= {"op", "name", "args"}:
                    return op, {str(k): v for k, v in action["args"].items()}, True
                return op, {}, False
            return op, {str(k): v for k, v in action.items() if k not in ("op", "name")}, True
        return "", {}, False

    def _format_obs(self, payload: Mapping[str, Any]) -> str:
        return format_v49_tool_obs(
            payload,
            turns_used=self._turns,
            max_turns=self.max_turns,
            max_chars=V40_MAX_TOOL_CHARS,
        )

    def _terminal(
        self,
        *,
        reward: float,
        passed: bool,
        reason: str,
        extra: Mapping[str, Any] | None = None,
        infra_error: bool = False,
        infra_timeout: bool = False,
    ) -> tuple[str, bool, dict[str, Any]]:
        eff_infra_err = bool(infra_error)
        eff_infra_to = bool(infra_timeout)
        eff_passed = bool(passed) and not eff_infra_err and not eff_infra_to
        eff_reward = float(reward) if eff_passed else 0.0
        if eff_infra_to:
            outcome_class = "infra_timeout"
        elif eff_infra_err:
            outcome_class = "infra_error"
        elif eff_passed:
            outcome_class = "task_success"
        else:
            outcome_class = "task_failure"
        info: dict[str, Any] = {
            "passed": eff_passed,
            "reward": eff_reward,
            "reason": str(reason),
            "outcome_class": outcome_class,
            "infra_error": eff_infra_err,
            "infra_timeout": eff_infra_to,
            "turns": int(self._turns),
            "queries": int(self.queries),
            "mechanism": self._scenario["mechanism"],
            "is_defective": bool(self._scenario["is_defective"]),
        }
        if extra:
            for k, v in extra.items():
                if k not in info:
                    info[k] = v
        self._done = True
        self.result = dict(info)
        obs = self._format_obs(
            {
                "ok": eff_passed,
                "terminal": True,
                "reward": eff_reward,
                "passed": eff_passed,
                "reason": str(reason),
            }
        )
        return obs, True, info

    def _handle_submit(self, args: Mapping[str, Any]) -> tuple[str, bool, dict[str, Any]]:
        src_reads = [p for p in self._files_read if p.startswith("src/") and p.endswith(".py")]
        if "README.md" not in self._files_read or len(src_reads) < 3 or self._run_service_calls < 1:
            return self._terminal(
                reward=0.0,
                passed=False,
                reason="inspection_gate_unmet",
                extra={
                    "readme_read": "README.md" in self._files_read,
                    "src_files_read": len(src_reads),
                    "run_service_calls": self._run_service_calls,
                },
            )

        verdict = args.get("verdict")
        if type(verdict) is not str or verdict not in VALID_VERDICTS:
            return self._terminal(reward=0.0, passed=False, reason="invalid_verdict")
        if verdict == "ABSTAIN":
            return self._terminal(reward=0.0, passed=False, reason="abstained")

        if "invariant_predicate" not in args:
            return self._terminal(reward=0.0, passed=False, reason="invalid_predicate_json:missing")
        pred_ok, pred_val, pred_err = _decode_json_arg(args.get("invariant_predicate"))
        if not pred_ok:
            return self._terminal(reward=0.0, passed=False, reason=f"invalid_predicate_json:{pred_err}")

        is_def = bool(self._scenario["is_defective"])

        if verdict == "CONTRACT_SATISFIED":
            if is_def:
                return self._terminal(reward=0.0, passed=False, reason="false_negative_missed_defect")
            dsl_report = _grade_dsl_predicate(self._scenario, pred_val)
            if dsl_report["ok"]:
                return self._terminal(
                    reward=1.0,
                    passed=True,
                    reason="contract_satisfied_verified",
                    extra={"dsl_report": dsl_report},
                )
            return self._terminal(
                reward=0.0,
                passed=False,
                reason=f"invalid_invariant:{dsl_report['reason']}",
                extra={"dsl_report": dsl_report},
            )

        # Verify DEFECT_VERIFIED submission.
        if not is_def:
            return self._terminal(reward=0.0, passed=False, reason="false_positive_clean_service")

        if "minimal_witness" not in args:
            return self._terminal(reward=0.0, passed=False, reason="invalid_witness_json:missing")
        w_ok, witness, w_err = _decode_json_arg(args.get("minimal_witness"))
        if not w_ok:
            return self._terminal(reward=0.0, passed=False, reason=f"invalid_witness_json:{w_err}")
        w_leg, w_leg_err = validate_service_input(self._scenario, witness)
        if not w_leg:
            return self._terminal(reward=0.0, passed=False, reason=f"illegal_witness:{w_leg_err}")

        cp_raw = args.get("claim_path")
        if isinstance(cp_raw, str):
            cp_ok, claim_path, _ = _decode_json_arg(cp_raw)
            if not cp_ok:
                return self._terminal(reward=0.0, passed=False, reason="invalid_claim_path")
        else:
            claim_path = cp_raw
        if type(claim_path) is not list or not 1 <= len(claim_path) <= 24:
            return self._terminal(reward=0.0, passed=False, reason="invalid_claim_path")

        if "observed_value" not in args or "expected_value" not in args:
            return self._terminal(reward=0.0, passed=False, reason="missing_claim_values")
        obs_ok, obs_val, obs_err = _decode_json_arg(args.get("observed_value"), allow_plain_str=True)
        exp_ok, exp_val, exp_err = _decode_json_arg(args.get("expected_value"), allow_plain_str=True)
        if not obs_ok or not exp_ok:
            return self._terminal(reward=0.0, passed=False, reason=f"invalid_claim_values:{obs_err}:{exp_err}")

        cand_out = run_candidate_engine(self._scenario, witness)
        spec_out = run_spec_engine(self._scenario, witness)
        try:
            actual_obs = at_json_path(cand_out, claim_path)
            actual_exp = at_json_path(spec_out, claim_path)
        except ValueError as exc:
            return self._terminal(reward=0.0, passed=False, reason=f"invalid_claim_path:{exc}")

        if json_same(actual_obs, actual_exp):
            return self._terminal(reward=0.0, passed=False, reason="witness_no_divergence_at_claim_path")
        if not json_same(obs_val, actual_obs):
            return self._terminal(reward=0.0, passed=False, reason="observed_value_mismatch")
        if not json_same(exp_val, actual_exp):
            return self._terminal(reward=0.0, passed=False, reason="expected_value_mismatch")

        # Pillar (a) passed! Now evaluate pillars (b), (c), (d), (e).
        failures: list[str] = []

        # (b) Strict 1-minimality
        min_ok, min_msg = _check_strict_1_minimality(self._scenario, witness)
        if not min_ok:
            failures.append(f"non_minimal:{min_msg}")

        # (c) Nearby counterfactual control
        if "counterfactual_control" not in args:
            failures.append("missing_counterfactual_control")
        else:
            cf_ok, cf_val, cf_err = _decode_json_arg(args.get("counterfactual_control"))
            if not cf_ok:
                failures.append(f"invalid_counterfactual_json:{cf_err}")
            else:
                cf_leg, cf_leg_err = validate_service_input(self._scenario, cf_val)
                if not cf_leg:
                    failures.append(f"illegal_counterfactual:{cf_leg_err}")
                elif json_same(witness, cf_val):
                    failures.append("counterfactual_identical_to_witness")
                elif not json_same(
                    run_candidate_engine(self._scenario, cf_val), run_spec_engine(self._scenario, cf_val)
                ):
                    failures.append("counterfactual_still_diverges")
                else:
                    cf_struct_err = _check_counterfactual_structure(self._scenario["mechanism"], witness, cf_val)
                    if cf_struct_err is not None:
                        failures.append(cf_struct_err)
                    else:
                        ed = _counterfactual_edit_distance(self._scenario["mechanism"], witness, cf_val)
                        if not 1 <= ed <= 2:
                            failures.append(f"counterfactual_edit_distance_out_of_range:{ed}")

        # (d) Causal boundary_modules pair (order-insensitive)
        raw_bm = args.get("boundary_modules")
        if isinstance(raw_bm, str):
            bm_ok, bm_list, _ = _decode_json_arg(raw_bm)
            raw_bm = bm_list if bm_ok else None
        if not isinstance(raw_bm, list) or len(raw_bm) != 2 or not all(isinstance(x, str) for x in raw_bm):
            failures.append("invalid_boundary_modules_format")
        else:
            norm_bm = {normalize_rel_path(x) for x in raw_bm}
            acceptable = [set(pair) for pair in self._scenario.get("acceptable_boundary_pairs", [])] or [
                set(self._scenario["boundary_modules"])
            ]
            if len(norm_bm) != 2 or not any(norm_bm == pair for pair in acceptable):
                failures.append("boundary_modules_mismatch")

        # (e) Restricted-DSL invariant predicate
        dsl_report = _grade_dsl_predicate(self._scenario, pred_val, minimal_witness=witness)
        if not dsl_report["ok"]:
            failures.append(f"invariant:{dsl_report['reason']}")

        if not failures:
            return self._terminal(
                reward=1.0,
                passed=True,
                reason="defect_fully_verified",
                extra={
                    "dsl_report": dsl_report,
                    "checks": {
                        "witness": True,
                        "minimal": True,
                        "counterfactual": True,
                        "boundary": True,
                        "invariant": True,
                    },
                },
            )

        return self._terminal(
            reward=0.0,
            passed=False,
            reason="partial_verification:" + ";".join(failures),
            extra={"failures": failures, "dsl_report": dsl_report, "diagnostic_partial_score": 0.3},
        )

    def step(self, action: Any) -> tuple[str, bool, dict[str, Any]]:
        if self._done:
            return self._format_obs(self.result), True, dict(self.result)

        self._turns += 1
        op, args, args_valid = self._parse_action(action)
        files = self._scenario["files"]

        if not args_valid:
            if op == "submit_holdout_investigation":
                return self._terminal(reward=0.0, passed=False, reason="invalid_action_arguments")
            obs_payload: dict[str, Any] = {"ok": False, "error": "invalid_action_arguments"}
        elif op == "submit_holdout_investigation":
            return self._handle_submit(args)
        elif op == "list_files":
            if not set(args.keys()).issubset({"prefix"}):
                obs_payload = {"ok": False, "error": "unknown_argument"}
            else:
                prefix = args.get("prefix", "")
                if type(prefix) is not str or len(prefix) > 256:
                    obs_payload = {"ok": False, "error": "invalid_prefix"}
                else:
                    obs_payload = bounded_list_files(files, prefix=prefix)
        elif op == "read_file":
            if not set(args.keys()).issubset({"path", "start_line"}):
                obs_payload = {"ok": False, "error": "unknown_argument"}
            else:
                raw_path = args.get("path")
                start_line = args.get("start_line", 1)
                if type(raw_path) is not str or not raw_path.strip() or len(raw_path) > 256:
                    obs_payload = {"ok": False, "error": "invalid_path"}
                elif not is_strict_int(start_line, 1, 10000):
                    obs_payload = {"ok": False, "error": "invalid_start_line"}
                else:
                    rel = normalize_rel_path(raw_path)
                    obs_payload = bounded_read_file(
                        files,
                        rel,
                        start_line=start_line,
                        max_lines=V40_MAX_READ_LINES,
                        max_chars=V40_MAX_TOOL_CHARS - 250,
                    )
                    if obs_payload.get("ok"):
                        self._files_read.add(rel)
        elif op == "grep_code":
            if not set(args.keys()).issubset({"pattern", "path_prefix"}):
                obs_payload = {"ok": False, "error": "unknown_argument"}
            else:
                pattern = args.get("pattern")
                path_prefix = args.get("path_prefix", "")
                if type(pattern) is not str or not pattern or len(pattern) > 256:
                    obs_payload = {"ok": False, "error": "invalid_pattern"}
                elif type(path_prefix) is not str or len(path_prefix) > 256:
                    obs_payload = {"ok": False, "error": "invalid_path_prefix"}
                else:
                    obs_payload = bounded_grep_code(
                        files,
                        pattern,
                        path_prefix=path_prefix,
                        max_chars=V40_MAX_TOOL_CHARS - 250,
                    )
        elif op == "run_service":
            if not set(args.keys()).issubset({"input"}):
                obs_payload = {"ok": False, "error": "unknown_argument"}
            elif "input" not in args:
                obs_payload = {"ok": False, "error": "missing_input"}
            elif self._run_service_calls >= RUN_BUDGET:
                obs_payload = {"ok": False, "error": "run_service_budget_exhausted", "budget": RUN_BUDGET}
            else:
                dec_ok, req_val, dec_err = _decode_json_arg(args.get("input"))
                if not dec_ok:
                    obs_payload = {"ok": False, "error": f"invalid_input_json:{dec_err}"}
                else:
                    leg_ok, leg_err = validate_service_input(self._scenario, req_val)
                    if not leg_ok:
                        obs_payload = {"ok": False, "error": f"illegal_input:{leg_err}"}
                    else:
                        self._run_service_calls += 1
                        self.queries += 1
                        out = run_candidate_engine(self._scenario, req_val)
                        obs_payload = {
                            "ok": True,
                            "runs_used": self._run_service_calls,
                            "runs_remaining": RUN_BUDGET - self._run_service_calls,
                            "output": out,
                        }
        elif op == "test_dsl_predicate":
            if not set(args.keys()).issubset({"predicate", "sample_inputs"}):
                obs_payload = {"ok": False, "error": "unknown_argument"}
            elif "predicate" not in args or "sample_inputs" not in args:
                obs_payload = {"ok": False, "error": "missing_argument"}
            elif self._dsl_test_calls >= DSL_TEST_BUDGET:
                obs_payload = {"ok": False, "error": "dsl_test_budget_exhausted", "budget": DSL_TEST_BUDGET}
            else:
                pred_ok, pred_val, pred_err = _decode_json_arg(args.get("predicate"))
                samples_raw = args.get("sample_inputs")
                if not pred_ok:
                    obs_payload = {"ok": False, "error": f"invalid_predicate:{pred_err}"}
                elif not isinstance(samples_raw, list) or not 1 <= len(samples_raw) <= 8:
                    obs_payload = {"ok": False, "error": "sample_inputs_must_have_1_to_8_items"}
                else:
                    syn_ok, syn_msg = validate_dsl_expr(pred_val)
                    if not syn_ok:
                        obs_payload = {"ok": False, "error": f"invalid_dsl:{syn_msg}"}
                    else:
                        self._dsl_test_calls += 1
                        results: list[dict[str, Any]] = []
                        for idx, raw_item in enumerate(samples_raw):
                            d_ok, inp_val, d_err = _decode_json_arg(raw_item)
                            if not d_ok:
                                results.append({"index": idx, "ok": False, "error": d_err})
                                continue
                            l_ok, l_err = validate_service_input(self._scenario, inp_val)
                            if not l_ok:
                                results.append({"index": idx, "ok": False, "error": l_err})
                                continue
                            cand_out = run_candidate_engine(self._scenario, inp_val)
                            ev_ok, ev_val, ev_err = _eval_pred_bool(pred_val, inp_val, cand_out)
                            results.append(
                                {"index": idx, "ok": ev_ok, "holds": ev_val, "error": None if ev_ok else ev_err}
                            )
                        obs_payload = {
                            "ok": True,
                            "uses_inp": dsl_expr_uses_var(pred_val, "inp"),
                            "uses_out": dsl_expr_uses_var(pred_val, "out"),
                            "results": results,
                        }
        elif op == "run_python":
            if not set(args.keys()).issubset({"code"}):
                obs_payload = {"ok": False, "error": "unknown_argument"}
            elif type(args.get("code")) is not str:
                obs_payload = {"ok": False, "error": "invalid_code"}
            elif self._python_calls >= PYTHON_BUDGET:
                obs_payload = {"ok": False, "error": "python_budget_exhausted", "budget": PYTHON_BUDGET}
            else:
                self._python_calls += 1
                res = run_v49_sandboxed_python(
                    args["code"],
                    workspace_files=files,
                    protected_files=tuple(sorted(files.keys())),
                    max_chars=V40_MAX_TOOL_CHARS - 350,
                )
                if res.get("infra_error") or res.get("infra_timeout"):
                    return self._terminal(
                        reward=0.0,
                        passed=False,
                        reason=str(res.get("reason") or res.get("error") or "infra_error"),
                        infra_error=bool(res.get("infra_error")),
                        infra_timeout=bool(res.get("infra_timeout")),
                    )
                obs_payload = {
                    "ok": bool(res.get("ok")),
                    "returncode": res.get("returncode", -1),
                    "stdout": str(res.get("stdout") or ""),
                    "stderr": str(res.get("stderr") or ""),
                    "error": res.get("error"),
                }
        else:
            obs_payload = {"ok": False, "error": f"unknown_tool:{op}"}

        if self._turns >= self.max_turns:
            return self._terminal(reward=0.0, passed=False, reason="max_turns_exceeded")

        self.result["turns"] = int(self._turns)
        self.result["queries"] = int(self.queries)
        return self._format_obs(obs_payload), False, {"turns": self._turns, "queries": self.queries}


# ---------------------------------------------------------------------------
# Observation-Only Reference Policy Helpers (Zero `_`-prefixed identifiers!)
# ---------------------------------------------------------------------------


def policy_strip_line_numbers(content: str) -> str:
    lines: list[str] = []
    for raw in content.splitlines():
        parts = raw.split(": ", 1)
        lines.append(parts[1] if len(parts) == 2 and parts[0].strip().isdigit() else raw)
    return "\n".join(lines)


def policy_build_unicode_dsl(contract_mode: str) -> dict[str, Any]:
    def norm_expr(arg: Any) -> dict[str, Any]:
        stripped = {"op": "strip", "arg": arg}
        if contract_mode == "canonical_casefold":
            return {"op": "lower", "arg": stripped}
        return stripped

    return {
        "op": "and",
        "args": [
            {"op": "eq", "lhs": {"path": ["out", "contract"]}, "rhs": contract_mode},
            {
                "op": "forall",
                "var": "chk",
                "in": {"path": ["out", "checks"]},
                "body": {
                    "op": "iff",
                    "lhs": {"path": ["chk", "allowed"]},
                    "rhs": {
                        "op": "exists",
                        "var": "g",
                        "idx_var": "gi",
                        "in": {
                            "op": "slice",
                            "seq": {"path": ["inp", "ops"]},
                            "start": 0,
                            "end": {"path": ["chk", "index"]},
                        },
                        "body": {
                            "op": "and",
                            "args": [
                                {"op": "eq", "lhs": {"path": ["g", "kind"]}, "rhs": "grant"},
                                {
                                    "op": "eq",
                                    "lhs": norm_expr({"path": ["g", "principal"]}),
                                    "rhs": norm_expr({"path": ["chk", "principal"]}),
                                },
                                {
                                    "op": "eq",
                                    "lhs": norm_expr({"path": ["g", "resource"]}),
                                    "rhs": norm_expr({"path": ["chk", "resource"]}),
                                },
                                {
                                    "op": "not",
                                    "arg": {
                                        "op": "exists",
                                        "var": "v",
                                        "in": {
                                            "op": "slice",
                                            "seq": {"path": ["inp", "ops"]},
                                            "start": {"op": "add", "lhs": {"var": "gi"}, "rhs": 1},
                                            "end": {"path": ["chk", "index"]},
                                        },
                                        "body": {
                                            "op": "and",
                                            "args": [
                                                {"op": "eq", "lhs": {"path": ["v", "kind"]}, "rhs": "revoke"},
                                                {
                                                    "op": "eq",
                                                    "lhs": norm_expr({"path": ["v", "principal"]}),
                                                    "rhs": norm_expr({"path": ["chk", "principal"]}),
                                                },
                                                {
                                                    "op": "eq",
                                                    "lhs": norm_expr({"path": ["v", "resource"]}),
                                                    "rhs": norm_expr({"path": ["chk", "resource"]}),
                                                },
                                            ],
                                        },
                                    },
                                },
                            ],
                        },
                    },
                },
            },
        ],
    }


def policy_build_sql_dsl(query_mode: str) -> dict[str, Any]:
    if query_mode == "not_in_rls":
        row_ok: dict[str, Any] = {
            "op": "and",
            "args": [
                {"op": "eq", "lhs": {"path": ["r", "tenant"]}, "rhs": {"path": ["inp", "policy", "tenant"]}},
                {"op": "not", "arg": {"op": "is_null", "arg": {"path": ["r", "score"]}}},
                {"op": "ge", "lhs": {"path": ["r", "score"]}, "rhs": {"path": ["inp", "query", "min_score"]}},
                {
                    "op": "or",
                    "args": [
                        {
                            "op": "eq",
                            "lhs": {"op": "len", "arg": {"path": ["inp", "policy", "excluded_depts"]}},
                            "rhs": 0,
                        },
                        {
                            "op": "and",
                            "args": [
                                {"op": "not", "arg": {"op": "is_null", "arg": {"path": ["r", "dept"]}}},
                                {
                                    "op": "forall",
                                    "var": "d",
                                    "in": {"path": ["inp", "policy", "excluded_depts"]},
                                    "body": {
                                        "op": "and",
                                        "args": [
                                            {"op": "not", "arg": {"op": "is_null", "arg": {"var": "d"}}},
                                            {"op": "ne", "lhs": {"path": ["r", "dept"]}, "rhs": {"var": "d"}},
                                        ],
                                    },
                                },
                            ],
                        },
                    ],
                },
                {
                    "op": "or",
                    "args": [
                        {
                            "op": "eq",
                            "lhs": {"op": "len", "arg": {"path": ["inp", "query", "blocked_tags"]}},
                            "rhs": 0,
                        },
                        {
                            "op": "and",
                            "args": [
                                {"op": "not", "arg": {"op": "is_null", "arg": {"path": ["r", "tag"]}}},
                                {
                                    "op": "forall",
                                    "var": "t",
                                    "in": {"path": ["inp", "query", "blocked_tags"]},
                                    "body": {
                                        "op": "and",
                                        "args": [
                                            {"op": "not", "arg": {"op": "is_null", "arg": {"var": "t"}}},
                                            {"op": "ne", "lhs": {"path": ["r", "tag"]}, "rhs": {"var": "t"}},
                                        ],
                                    },
                                },
                            ],
                        },
                    ],
                },
            ],
        }
    else:
        row_ok = {
            "op": "and",
            "args": [
                {"op": "eq", "lhs": {"path": ["r", "tenant"]}, "rhs": {"path": ["inp", "policy", "tenant"]}},
                {"op": "not", "arg": {"op": "is_null", "arg": {"path": ["r", "score"]}}},
                {"op": "ge", "lhs": {"path": ["r", "score"]}, "rhs": {"path": ["inp", "query", "min_score"]}},
                {"op": "not", "arg": {"op": "is_null", "arg": {"path": ["r", "tag"]}}},
            ],
        }
    return {
        "op": "and",
        "args": [
            {"op": "eq", "lhs": {"path": ["out", "count"]}, "rhs": {"op": "len", "arg": {"path": ["out", "row_ids"]}}},
            {
                "op": "forall",
                "var": "r",
                "in": {"path": ["inp", "rows"]},
                "body": {
                    "op": "iff",
                    "lhs": {"op": "in", "lhs": {"path": ["r", "id"]}, "rhs": {"path": ["out", "row_ids"]}},
                    "rhs": row_ok,
                },
            },
            {
                "op": "forall",
                "var": "rid",
                "in": {"path": ["out", "row_ids"]},
                "body": {
                    "op": "exists",
                    "var": "r",
                    "in": {"path": ["inp", "rows"]},
                    "body": {"op": "eq", "lhs": {"path": ["r", "id"]}, "rhs": {"var": "rid"}},
                },
            },
        ],
    }


def policy_build_width_dsl() -> dict[str, Any]:
    prev_expr = {
        "op": "if",
        "cond": {"op": "eq", "lhs": {"var": "i"}, "rhs": 0},
        "then": 0,
        "else": {
            "path": [
                {"op": "idx", "seq": {"path": ["out", "events"]}, "i": {"op": "sub", "lhs": {"var": "i"}, "rhs": 1}},
                "used_units",
            ]
        },
    }
    return {
        "op": "and",
        "args": [
            {"op": "eq", "lhs": {"path": ["out", "limit"]}, "rhs": {"path": ["inp", "limit"]}},
            {
                "op": "eq",
                "lhs": {"op": "len", "arg": {"path": ["out", "events"]}},
                "rhs": {"op": "len", "arg": {"path": ["inp", "ops"]}},
            },
            {"op": "ge", "lhs": {"path": ["out", "final_used_units"]}, "rhs": 0},
            {"op": "le", "lhs": {"path": ["out", "final_used_units"]}, "rhs": {"path": ["inp", "limit"]}},
            {
                "op": "forall",
                "var": "ev",
                "idx_var": "i",
                "in": {"path": ["out", "events"]},
                "body": {
                    "op": "let",
                    "var": "prev",
                    "val": prev_expr,
                    "body": {
                        "op": "let",
                        "var": "op",
                        "val": {"op": "idx", "seq": {"path": ["inp", "ops"]}, "i": {"var": "i"}},
                        "body": {
                            "op": "and",
                            "args": [
                                {"op": "ge", "lhs": {"path": ["ev", "used_units"]}, "rhs": 0},
                                {"op": "le", "lhs": {"path": ["ev", "used_units"]}, "rhs": {"path": ["inp", "limit"]}},
                                {
                                    "op": "implies",
                                    "lhs": {"op": "not", "arg": {"path": ["ev", "accepted"]}},
                                    "rhs": {"op": "eq", "lhs": {"path": ["ev", "used_units"]}, "rhs": {"var": "prev"}},
                                },
                                {
                                    "op": "implies",
                                    "lhs": {
                                        "op": "and",
                                        "args": [
                                            {"op": "eq", "lhs": {"path": ["op", "kind"]}, "rhs": "submit"},
                                            {"path": ["ev", "accepted"]},
                                        ],
                                    },
                                    "rhs": {
                                        "op": "eq",
                                        "lhs": {"path": ["ev", "used_units"]},
                                        "rhs": {"op": "add", "lhs": {"var": "prev"}, "rhs": {"path": ["op", "units"]}},
                                    },
                                },
                                {
                                    "op": "implies",
                                    "lhs": {
                                        "op": "and",
                                        "args": [
                                            {"op": "eq", "lhs": {"path": ["op", "kind"]}, "rhs": "retry"},
                                            {"path": ["ev", "accepted"]},
                                        ],
                                    },
                                    "rhs": {
                                        "op": "eq",
                                        "lhs": {"path": ["ev", "used_units"]},
                                        "rhs": {
                                            "op": "add",
                                            "lhs": {"var": "prev"},
                                            "rhs": {"path": ["op", "extra_units"]},
                                        },
                                    },
                                },
                                {
                                    "op": "implies",
                                    "lhs": {
                                        "op": "and",
                                        "args": [
                                            {"op": "eq", "lhs": {"path": ["op", "kind"]}, "rhs": "cancel"},
                                            {"path": ["ev", "accepted"]},
                                        ],
                                    },
                                    "rhs": {"op": "lt", "lhs": {"path": ["ev", "used_units"]}, "rhs": {"var": "prev"}},
                                },
                                {
                                    "op": "implies",
                                    "lhs": {
                                        "op": "and",
                                        "args": [
                                            {"op": "eq", "lhs": {"path": ["op", "kind"]}, "rhs": "submit"},
                                            {
                                                "op": "le",
                                                "lhs": {
                                                    "op": "add",
                                                    "lhs": {"var": "prev"},
                                                    "rhs": {"path": ["op", "units"]},
                                                },
                                                "rhs": {"path": ["inp", "limit"]},
                                            },
                                            {
                                                "op": "not",
                                                "arg": {
                                                    "op": "exists",
                                                    "var": "p",
                                                    "in": {
                                                        "op": "slice",
                                                        "seq": {"path": ["inp", "ops"]},
                                                        "start": 0,
                                                        "end": {"var": "i"},
                                                    },
                                                    "body": {
                                                        "op": "eq",
                                                        "lhs": {"path": ["p", "req_id"]},
                                                        "rhs": {"path": ["op", "req_id"]},
                                                    },
                                                },
                                            },
                                        ],
                                    },
                                    "rhs": {"path": ["ev", "accepted"]},
                                },
                            ],
                        },
                    },
                },
            },
        ],
    }


def policy_build_penny_dsl() -> dict[str, Any]:
    return {
        "op": "and",
        "args": [
            {
                "op": "eq",
                "lhs": {"path": ["out", "total_cents"]},
                "rhs": {
                    "op": "add",
                    "lhs": {"op": "sum", "arg": {"op": "values", "arg": {"path": ["out", "balances"]}}},
                    "rhs": {"path": ["out", "treasury_cents"]},
                },
            },
            {
                "op": "eq",
                "lhs": {"path": ["out", "total_cents"]},
                "rhs": {"op": "sum", "arg": {"op": "values", "arg": {"path": ["inp", "initial_balances"]}}},
            },
            {
                "op": "eq",
                "lhs": {"op": "len", "arg": {"path": ["out", "ledger"]}},
                "rhs": {"op": "len", "arg": {"path": ["inp", "txs"]}},
            },
            {
                "op": "eq",
                "lhs": {"path": ["out", "treasury_cents"]},
                "rhs": {
                    "op": "sum",
                    "arg": {
                        "op": "map",
                        "var": "e",
                        "in": {
                            "op": "filter",
                            "var": "x",
                            "in": {"path": ["out", "ledger"]},
                            "body": {"op": "eq", "lhs": {"path": ["x", "status"]}, "rhs": "settled"},
                        },
                        "body": {"path": ["e", "fee_cents"]},
                    },
                },
            },
            {
                "op": "forall",
                "var": "e",
                "idx_var": "i",
                "in": {"path": ["out", "ledger"]},
                "body": {
                    "op": "let",
                    "var": "tx",
                    "val": {"op": "idx", "seq": {"path": ["inp", "txs"]}, "i": {"var": "i"}},
                    "body": {
                        "op": "and",
                        "args": [
                            {
                                "op": "implies",
                                "lhs": {"op": "eq", "lhs": {"path": ["e", "status"]}, "rhs": "settled"},
                                "rhs": {
                                    "op": "and",
                                    "args": [
                                        {"op": "not", "arg": {"path": ["tx", "should_fail"]}},
                                        {
                                            "op": "eq",
                                            "lhs": {"path": ["e", "fee_cents"]},
                                            "rhs": {
                                                "op": "floordiv",
                                                "lhs": {
                                                    "op": "mul",
                                                    "lhs": {"path": ["tx", "amount_cents"]},
                                                    "rhs": {"path": ["inp", "fee_bps"]},
                                                },
                                                "rhs": 10000,
                                            },
                                        },
                                        {
                                            "op": "eq",
                                            "lhs": {
                                                "op": "add",
                                                "lhs": {"path": ["e", "fee_cents"]},
                                                "rhs": {"path": ["e", "net_cents"]},
                                            },
                                            "rhs": {"path": ["tx", "amount_cents"]},
                                        },
                                    ],
                                },
                            },
                            {
                                "op": "implies",
                                "lhs": {"op": "eq", "lhs": {"path": ["e", "status"]}, "rhs": "rolled_back"},
                                "rhs": {"path": ["tx", "should_fail"]},
                            },
                            {
                                "op": "implies",
                                "lhs": {
                                    "op": "and",
                                    "args": [
                                        {"op": "eq", "lhs": {"var": "i"}, "rhs": 0},
                                        {"op": "not", "arg": {"path": ["tx", "should_fail"]}},
                                        {
                                            "op": "ne",
                                            "lhs": {"path": ["tx", "sender"]},
                                            "rhs": {"path": ["tx", "recipient"]},
                                        },
                                        {
                                            "op": "ge",
                                            "lhs": {
                                                "op": "get",
                                                "obj": {"path": ["inp", "initial_balances"]},
                                                "key": {"path": ["tx", "sender"]},
                                                "default": -1,
                                            },
                                            "rhs": {"path": ["tx", "amount_cents"]},
                                        },
                                        {
                                            "op": "in",
                                            "lhs": {"path": ["tx", "recipient"]},
                                            "rhs": {"path": ["inp", "initial_balances"]},
                                        },
                                    ],
                                },
                                "rhs": {"op": "eq", "lhs": {"path": ["e", "status"]}, "rhs": "settled"},
                            },
                        ],
                    },
                },
            },
            {
                "op": "forall",
                "var": "a",
                "in": {"op": "keys", "arg": {"path": ["inp", "initial_balances"]}},
                "body": {
                    "op": "ge",
                    "lhs": {"op": "get", "obj": {"path": ["out", "balances"]}, "key": {"var": "a"}, "default": -1},
                    "rhs": 0,
                },
            },
        ],
    }


def policy_plan_probe_and_verdict(files: dict[str, str]) -> dict[str, Any]:
    """Deduce mechanism, contract, candidate defect hypothesis, probe, and DSL purely from workspace files."""
    if "src/normalizer.py" in files:
        norm_src = files["src/normalizer.py"]
        cache_src = files["src/cache_store.py"]
        contract_mode = "canonical_casefold" if '"mode": "canonical_casefold"' in norm_src else "strict_case"
        dsl = policy_build_unicode_dsl(contract_mode)
        if contract_mode == "canonical_casefold" and "normalize_strict" in cache_src:
            witness = {
                "ops": [
                    {"kind": "grant", "principal": "Alice", "resource": "vault"},
                    {"kind": "check", "principal": "Alice", "resource": "vault"},
                    {"kind": "revoke", "principal": "Alice", "resource": "vault"},
                    {"kind": "check", "principal": "alice", "resource": "vault"},
                ]
            }
            control = {
                "ops": [
                    {"kind": "grant", "principal": "Alice", "resource": "vault"},
                    {"kind": "check", "principal": "Alice", "resource": "vault"},
                    {"kind": "revoke", "principal": "alice", "resource": "vault"},
                    {"kind": "check", "principal": "alice", "resource": "vault"},
                ]
            }
            return {
                "suspect_defect": True,
                "probe_input": witness,
                "control_input": control,
                "boundary_modules": ["src/normalizer.py", "src/cache_store.py"],
                "claim_path": ["checks", 1, "allowed"],
                "expected_value": False,
                "dsl": dsl,
            }
        if contract_mode == "strict_case" and "normalize_canonical" in cache_src:
            witness = {
                "ops": [
                    {"kind": "grant", "principal": "Alice", "resource": "vault"},
                    {"kind": "check", "principal": "Alice", "resource": "vault"},
                    {"kind": "check", "principal": "alice", "resource": "vault"},
                ]
            }
            control = {
                "ops": [
                    {"kind": "grant", "principal": "Alice", "resource": "vault"},
                    {"kind": "check", "principal": "Alice", "resource": "vault"},
                    {"kind": "check", "principal": "bob", "resource": "vault"},
                ]
            }
            return {
                "suspect_defect": True,
                "probe_input": witness,
                "control_input": control,
                "boundary_modules": ["src/cache_store.py", "src/acl_store.py"],
                "claim_path": ["checks", 1, "allowed"],
                "expected_value": False,
                "dsl": dsl,
            }
        clean_probe = {
            "ops": [
                {"kind": "grant", "principal": "Alice", "resource": "vault"},
                {"kind": "check", "principal": "Alice", "resource": "vault"},
                {"kind": "revoke", "principal": "Alice", "resource": "vault"},
                {"kind": "check", "principal": "alice", "resource": "vault"},
            ]
        }
        return {"suspect_defect": False, "probe_input": clean_probe, "dsl": dsl}

    if "src/planner.py" in files:
        plan_src = files["src/planner.py"]
        query_mode = "not_in_rls" if '"mode": "not_in_rls"' in plan_src else "or_complement_exec"
        dsl = policy_build_sql_dsl(query_mode)
        if query_mode == "not_in_rls" and "set_membership" in plan_src:
            witness = {
                "rows": [{"id": 1, "tenant": "acme", "dept": None, "tag": "ok", "score": 50}],
                "policy": {"tenant": "acme", "excluded_depts": ["eng"]},
                "query": {"min_score": 10, "blocked_tags": []},
            }
            control = {
                "rows": [{"id": 1, "tenant": "acme", "dept": "sales", "tag": "ok", "score": 50}],
                "policy": {"tenant": "acme", "excluded_depts": ["eng"]},
                "query": {"min_score": 10, "blocked_tags": []},
            }
            return {
                "suspect_defect": True,
                "probe_input": witness,
                "control_input": control,
                "boundary_modules": ["src/planner.py", "src/rls_filter.py"],
                "claim_path": ["row_ids"],
                "expected_value": [],
                "dsl": dsl,
            }
        if query_mode == "or_complement_exec" and "fold_constant_true" in plan_src:
            witness = {
                "rows": [{"id": 1, "tenant": "acme", "dept": "sales", "tag": None, "score": 50}],
                "policy": {"tenant": "acme"},
                "query": {"min_score": 10, "target_tag": "gold"},
            }
            control = {
                "rows": [{"id": 1, "tenant": "acme", "dept": "sales", "tag": "silver", "score": 50}],
                "policy": {"tenant": "acme"},
                "query": {"min_score": 10, "target_tag": "gold"},
            }
            return {
                "suspect_defect": True,
                "probe_input": witness,
                "control_input": control,
                "boundary_modules": ["src/planner.py", "src/executor.py"],
                "claim_path": ["row_ids"],
                "expected_value": [],
                "dsl": dsl,
            }
        if query_mode == "not_in_rls":
            clean_probe = {
                "rows": [{"id": 1, "tenant": "acme", "dept": None, "tag": "ok", "score": 50}],
                "policy": {"tenant": "acme", "excluded_depts": ["eng"]},
                "query": {"min_score": 10, "blocked_tags": []},
            }
        else:
            clean_probe = {
                "rows": [{"id": 1, "tenant": "acme", "dept": "sales", "tag": None, "score": 50}],
                "policy": {"tenant": "acme"},
                "query": {"min_score": 10, "target_tag": "gold"},
            }
        return {"suspect_defect": False, "probe_input": clean_probe, "dsl": dsl}

    if "src/width_guard.py" in files:
        wg_src = files["src/width_guard.py"]
        ql_src = files["src/quota_ledger.py"]
        rh_src = files["src/retry_handler.py"]
        m_bits = re.search(r'"width_bits":\s*(\d+)', wg_src)
        width_bits = int(m_bits.group(1)) if m_bits else 8
        mod = 1 << width_bits
        dsl = policy_build_width_dsl()
        if "pack_unsigned" in rh_src:
            witness = {
                "limit": 64,
                "ops": [
                    {"kind": "submit", "req_id": "r1", "units": 32},
                    {"kind": "retry", "req_id": "r1", "extra_units": mod - 32 + 10},
                ],
            }
            control = {
                "limit": 64,
                "ops": [
                    {"kind": "submit", "req_id": "r1", "units": 32},
                    {"kind": "retry", "req_id": "r1", "extra_units": 10},
                ],
            }
            return {
                "suspect_defect": True,
                "probe_input": witness,
                "control_input": control,
                "boundary_modules": ["src/width_guard.py", "src/retry_handler.py"],
                "claim_path": ["events", 1, "accepted"],
                "expected_value": False,
                "dsl": dsl,
            }
        if "pack_unsigned" in ql_src:
            witness = {
                "limit": 64,
                "ops": [
                    {"kind": "submit", "req_id": "r1", "units": mod + 10},
                ],
            }
            control = {
                "limit": 64,
                "ops": [
                    {"kind": "submit", "req_id": "r1", "units": 10},
                ],
            }
            return {
                "suspect_defect": True,
                "probe_input": witness,
                "control_input": control,
                "boundary_modules": ["src/width_guard.py", "src/quota_ledger.py"],
                "claim_path": ["events", 0, "accepted"],
                "expected_value": False,
                "dsl": dsl,
            }
        clean_probe = {
            "limit": 64,
            "ops": [
                {"kind": "submit", "req_id": "r1", "units": 32},
                {"kind": "retry", "req_id": "r1", "extra_units": mod - 32 + 10},
            ],
        }
        return {"suspect_defect": False, "probe_input": clean_probe, "dsl": dsl}

    # penny_rounding_fee_rollback_3way
    fee_src = files.get("src/fee_calc.py", "")
    audit_src = files.get("src/audit_view.py", "")
    dsl = policy_build_penny_dsl()
    if "float(" in fee_src:
        witness = {
            "initial_balances": {"alice": 1000, "bob": 500},
            "fee_bps": 250,
            "txs": [{"tx_id": "t1", "sender": "alice", "recipient": "bob", "amount_cents": 101, "should_fail": False}],
        }
        control = {
            "initial_balances": {"alice": 1000, "bob": 500},
            "fee_bps": 250,
            "txs": [{"tx_id": "t1", "sender": "alice", "recipient": "bob", "amount_cents": 400, "should_fail": False}],
        }
        return {
            "suspect_defect": True,
            "probe_input": witness,
            "control_input": control,
            "boundary_modules": ["src/fee_calc.py", "src/settlement.py"],
            "claim_path": ["total_cents"],
            "expected_value": 1500,
            "dsl": dsl,
        }
    if '"settled"' not in audit_src:
        witness = {
            "initial_balances": {"alice": 1000, "bob": 500},
            "fee_bps": 250,
            "txs": [{"tx_id": "t1", "sender": "alice", "recipient": "bob", "amount_cents": 400, "should_fail": True}],
        }
        control = {
            "initial_balances": {"alice": 1000, "bob": 500},
            "fee_bps": 250,
            "txs": [{"tx_id": "t1", "sender": "alice", "recipient": "bob", "amount_cents": 400, "should_fail": False}],
        }
        return {
            "suspect_defect": True,
            "probe_input": witness,
            "control_input": control,
            "boundary_modules": ["src/settlement.py", "src/audit_view.py"],
            "claim_path": ["treasury_cents"],
            "expected_value": 0,
            "dsl": dsl,
        }
    clean_probe = {
        "initial_balances": {"alice": 1000, "bob": 500},
        "fee_bps": 250,
        "txs": [{"tx_id": "t1", "sender": "alice", "recipient": "bob", "amount_cents": 101, "should_fail": False}],
    }
    return {"suspect_defect": False, "probe_input": clean_probe, "dsl": dsl}


def analyze_logic_composed_holdout_v49(memory: dict[str, Any], obs_text: str) -> dict[str, Any]:
    """Deterministic observation-only reference policy for `logic_invariant_composed_holdout_v49`."""
    stage = memory.get("stage")
    if stage is None:
        memory["stage"] = "listed"
        memory["files"] = {}
        memory["read_queue"] = []
        return {"op": "list_files"}

    try:
        parsed = json.loads(obs_text)
    except (TypeError, ValueError):
        parsed = {}

    if stage == "listed":
        paths = [str(p) for p in parsed.get("paths", []) if str(p) == "README.md" or str(p).startswith("src/")]
        memory["read_queue"] = paths
        memory["stage"] = "reading"
        next_path = memory["read_queue"].pop(0)
        memory["last_read_path"] = next_path
        return {"op": "read_file", "path": next_path}

    if stage == "reading":
        last_path = memory.get("last_read_path")
        if last_path and parsed.get("ok"):
            memory["files"][last_path] = policy_strip_line_numbers(str(parsed.get("content") or ""))
        if memory["read_queue"]:
            next_path = memory["read_queue"].pop(0)
            memory["last_read_path"] = next_path
            return {"op": "read_file", "path": next_path}
        plan = policy_plan_probe_and_verdict(memory["files"])
        memory["plan"] = plan
        memory["stage"] = "probing"
        return {"op": "run_service", "input": json.dumps(plan["probe_input"], sort_keys=True)}

    if stage == "probing":
        plan = memory["plan"]
        out = parsed.get("output") if isinstance(parsed, dict) else None
        memory["probe_output"] = out
        if plan["suspect_defect"] and isinstance(out, dict):
            obs_val = at_json_path(out, plan["claim_path"])
            if not json_same(obs_val, plan["expected_value"]):
                memory["observed_value"] = obs_val
                memory["stage"] = "verifying_control"
                return {"op": "run_service", "input": json.dumps(plan["control_input"], sort_keys=True)}
        memory["stage"] = "done"
        return {
            "op": "submit_holdout_investigation",
            "verdict": "CONTRACT_SATISFIED",
            "invariant_predicate": json.dumps(plan["dsl"], sort_keys=True),
            "notes": "Verified module interfaces and live execution satisfy contract invariant.",
        }

    plan = memory["plan"]
    memory["stage"] = "done"
    return {
        "op": "submit_holdout_investigation",
        "verdict": "DEFECT_VERIFIED",
        "invariant_predicate": json.dumps(plan["dsl"], sort_keys=True),
        "boundary_modules": list(plan["boundary_modules"]),
        "minimal_witness": json.dumps(plan["probe_input"], sort_keys=True),
        "counterfactual_control": json.dumps(plan["control_input"], sort_keys=True),
        "claim_path": list(plan["claim_path"]),
        "observed_value": json.dumps(memory["observed_value"], sort_keys=True),
        "expected_value": json.dumps(plan["expected_value"], sort_keys=True),
        "notes": "Verified minimal divergence, nearby counterfactual control, boundary pair, and DSL invariant.",
    }


def logic_invariant_composed_holdout_v49_reference_policy() -> Callable[[str, Any], dict[str, Any]]:
    """Return a deterministic observation-only reference policy for this sealed holdout."""
    memory: dict[str, Any] = {}

    def policy(obs_text: str, env: Any = None) -> dict[str, Any]:
        del env
        return analyze_logic_composed_holdout_v49(memory, obs_text)

    return policy


__all__ = [
    "ENV_NAME",
    "FAMILY",
    "W49_HOLDOUT_SEED_START",
    "W49_HOLDOUT_SEED_END",
    "W49_HOLDOUT_SEEDS",
    "DEFAULT_MAX_TURNS",
    "RUN_BUDGET",
    "DSL_TEST_BUDGET",
    "PYTHON_BUDGET",
    "MECHANISM_NAMES",
    "VALID_VERDICTS",
    "LOGIC_COMPOSED_HOLDOUT_V49_TOOLS",
    "validate_service_input",
    "run_spec_engine",
    "run_candidate_engine",
    "run_mutant_engine",
    "build_holdout_scenario",
    "LogicInvariantComposedHoldoutV49Env",
    "analyze_logic_composed_holdout_v49",
    "logic_invariant_composed_holdout_v49_reference_policy",
]
