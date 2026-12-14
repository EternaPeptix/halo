"""v49 Environment #2: Composed Multi-Module Contract Variation Lab (`composed_contract_variation_v49_lab`).

Tier 3 Composed Multi-Module Assumption Mismatch + Contract Variation environment.
Every workspace is a realistic multi-file Python service (`README.md` + 4 `src/*.py`
modules) where every individual module is locally reasonable and defects exist ONLY in
the assumption mismatch between two interacting modules under the active product
contract declared in `README.md`.

Anti-pattern-matching Contract Variation:
  Each composition regime supports two legitimate product contracts (`contract_mode`
  `"A"` vs `"B"`). Identical or near-identical module implementations are CLEAN under
  one contract and DEFECTIVE under the other, requiring true reading of `README.md`
  and cross-module assumption tracing rather than memorizing static code shapes.

Regimes:
  Train (`2080000..2088999`, exact 25% per regime, exact 25% clean twins):
    1. `approval_cache_composition` (`live_revision_gating` vs `pinned_snapshot_publish`)
    2. `normalizer_authz_composition` (`canonical_casefold_acl` vs `exact_case_isolation`)
    3. `retry_tx_partial_commit_composition` (`at_most_once_side_effect` vs `idempotent_receipt_dedup`)
    4. `revocation_token_cache_composition` (`immediate_revocation` vs `epoch_pinned_grace_ticks`)
  Holdout (`2089000..2089999`, unseen +9000 3-way composition, exact 25% clean twins):
    5. `width_cache_executor_3way` (`strict_bounds` vs `wrap_safe_ring`)

Tools:
  - `list_files(prefix?)`
  - `read_file(path, start_line?)`
  - `grep_code(pattern, path_prefix?)`
  - `run_service(input)` (pure-Python candidate execution only; never returns spec oracle)
  - `run_python(code)` (hardened audit-hook sandbox via `run_v49_sandboxed_python`)
  - `submit_composition_audit(...)` (terminal)
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from halo.environments.tasks.cobalt_v49.v40_common import (
    V40_DEFAULT_PY_TIMEOUT_S,
    V40_MAX_GREP_HITS,
    V40_MAX_READ_LINES,
    V40_MAX_TOOL_CHARS,
    bounded_grep_code,
    bounded_list_files,
    bounded_read_file,
    normalize_rel_path,
    v40_outcome_info,
)
from halo.environments.tasks.cobalt_v49.v49_common import (
    V49_MAX_CODE_CHARS,
    at_json_path,
    check_strict_json,
    first_json_difference,
    format_v49_tool_obs,
    has_lone_surrogate,
    is_strict_int,
    json_same,
    run_v49_sandboxed_python,
    v49_seed_rng,
)

ENV_NAME: str = "composed_contract_variation_v49_lab"
FAMILY: str = "composed_contract_variation"

W49_COMPOSED_SEED_START: int = 2080000
W49_COMPOSED_SEED_END: int = 2089999
W49_COMPOSED_HOLDOUT_START: int = 2089000
W49_COMPOSED_SEEDS: range = range(W49_COMPOSED_SEED_START, W49_COMPOSED_SEED_END + 1)

W49_COMPOSED_TRAIN_REGIMES: tuple[str, ...] = (
    "approval_cache_composition",
    "normalizer_authz_composition",
    "retry_tx_partial_commit_composition",
    "revocation_token_cache_composition",
)
W49_COMPOSED_HOLDOUT_REGIMES: tuple[str, ...] = ("width_cache_executor_3way",)
W49_COMPOSED_ALL_REGIMES: tuple[str, ...] = W49_COMPOSED_TRAIN_REGIMES + W49_COMPOSED_HOLDOUT_REGIMES

VERDICT_ENUM: tuple[str, ...] = (
    "DEFECT_VERIFIED",
    "CONTRACT_SATISFIED",
    "ABSTAIN",
)

DEFAULT_MAX_TURNS: int = 18
RUN_BUDGET: int = 14
MAX_NOTE_CHARS: int = 1024

COMPOSED_CONTRACT_VARIATION_V49_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files in the service workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prefix": {"type": "string"},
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
            "description": "Read a bounded slice of a workspace file (<= 100 lines).",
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
            "name": "grep_code",
            "description": "Search workspace files with a regex or literal pattern (<= 25 hits).",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path_prefix": {"type": "string"},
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
                "Execute the candidate composed service on a strict JSON input payload "
                "matching README.md. Budget: 14 calls."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "input": {"description": "Strict JSON input object matching the service schema in README.md."},
                },
                "required": ["input"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Run a short Python snippet in an isolated read-only workspace sandbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                },
                "required": ["code"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_composition_audit",
            "description": (
                "Terminal audit submission. Must first read README.md and at least 2 src/*.py files. "
                "For DEFECT_VERIFIED, supply boundary_modules (2 module paths), witness_input, "
                "claim_path, observed_value, and expected_value."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "verdict": {
                        "type": "string",
                        "enum": list(VERDICT_ENUM),
                    },
                    "boundary_modules": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "witness_input": {
                        "description": "Strict JSON witness input triggering the cross-module mismatch."
                    },
                    "claim_path": {
                        "type": "array",
                        "items": {"description": "String object key or non-negative integer list index."},
                    },
                    "observed_value": {
                        "description": "Exact JSON value produced by the candidate service at claim_path."
                    },
                    "expected_value": {
                        "description": "Exact JSON value required by the README.md contract at claim_path."
                    },
                    "notes": {"type": "string"},
                },
                "required": ["verdict"],
                "additionalProperties": False,
            },
        },
    },
]

_SUBMIT_KEYS: frozenset[str] = frozenset(
    {
        "verdict",
        "boundary_modules",
        "witness_input",
        "claim_path",
        "observed_value",
        "expected_value",
        "notes",
    }
)

_TRAIN_SKINS: dict[str, tuple[dict[str, str], ...]] = {
    "approval_cache_composition": (
        {"skin_id": "editorial_publish_gate", "title": "Editorial Publish Gate Service"},
        {"skin_id": "release_manifest_desk", "title": "Release Manifest Approval Service"},
        {"skin_id": "policy_rollout_service", "title": "Policy Rollout Desk Service"},
    ),
    "normalizer_authz_composition": (
        {"skin_id": "config_vault_gateway", "title": "Configuration Vault Access Gateway"},
        {"skin_id": "artifact_acl_router", "title": "Artifact ACL Routing Service"},
        {"skin_id": "secret_namespace_proxy", "title": "Namespace Storage Proxy Service"},
    ),
    "retry_tx_partial_commit_composition": (
        {"skin_id": "ledger_payout_worker", "title": "Ledger Payout Dispatch Service"},
        {"skin_id": "settlement_debit_bridge", "title": "Settlement Debit Bridge Service"},
        {"skin_id": "webhook_escrow_dispatcher", "title": "Escrow Transfer Webhook Service"},
    ),
    "revocation_token_cache_composition": (
        {"skin_id": "session_edge_authorizer", "title": "Session Edge Authorizer Service"},
        {"skin_id": "api_key_gatekeeper", "title": "API Token Gatekeeper Service"},
        {"skin_id": "tenant_token_verifier", "title": "Tenant Credential Verifier Service"},
    ),
}

_HOLDOUT_SKINS: tuple[dict[str, str], ...] = (
    {"skin_id": "ring_slot_sequencer", "title": "Ring Slot Sequencer Service"},
    {"skin_id": "packet_window_allocator", "title": "Packet Window Allocator Service"},
    {"skin_id": "dma_descriptor_ring", "title": "Descriptor Ring Planner Service"},
    {"skin_id": "telemetry_frame_router", "title": "Telemetry Frame Ring Service"},
)

_REGIME_CONTRACT_NAMES: dict[str, dict[str, str]] = {
    "approval_cache_composition": {
        "A": "live_revision_gating",
        "B": "pinned_snapshot_publish",
    },
    "normalizer_authz_composition": {
        "A": "canonical_casefold_acl",
        "B": "exact_case_isolation",
    },
    "retry_tx_partial_commit_composition": {
        "A": "at_most_once_side_effect",
        "B": "idempotent_receipt_dedup",
    },
    "revocation_token_cache_composition": {
        "A": "immediate_revocation",
        "B": "epoch_pinned_grace_ticks",
    },
    "width_cache_executor_3way": {
        "A": "strict_bounds",
        "B": "wrap_safe_ring",
    },
}


# ---------------------------------------------------------------------------
# Regime & split assignment
# ---------------------------------------------------------------------------


def regime_and_split_for_seed(seed: int) -> dict[str, Any]:
    """Deterministic Latin-square regime, contract mode, and clean/buggy assignment."""
    if not is_strict_int(seed, W49_COMPOSED_SEED_START, W49_COMPOSED_SEED_END):
        raise ValueError("seed outside valid v49 composed range")
    if seed < W49_COMPOSED_HOLDOUT_START:
        offset = seed - W49_COMPOSED_SEED_START
        regime_idx = offset % len(W49_COMPOSED_TRAIN_REGIMES)
        k = offset // len(W49_COMPOSED_TRAIN_REGIMES)
        block = k // 4
        perm = [0, 1, 2, 3]
        v49_seed_rng(block, "composed_train_slot").shuffle(perm)
        slot = perm[(k + regime_idx) % 4]
        buggy = slot != 0
        if slot == 0:
            contract_mode = "A" if ((k // 4) % 2 == 0) else "B"
        elif slot == 1:
            contract_mode = "A"
        elif slot == 2:
            contract_mode = "B"
        else:
            contract_mode = "A" if ((k // 4) % 2 == 1) else "B"
        regime = W49_COMPOSED_TRAIN_REGIMES[regime_idx]
        split_role = "train"
        subvariant_idx = (k // 8) % 2
    else:
        offset = seed - W49_COMPOSED_HOLDOUT_START
        q = offset // 4
        perm = [0, 1, 2, 3]
        v49_seed_rng(q, "composed_holdout_slot").shuffle(perm)
        slot = perm[offset % 4]
        buggy = slot != 0
        if slot == 0:
            contract_mode = "A" if (q % 2 == 0) else "B"
        elif slot == 1:
            contract_mode = "A"
        elif slot == 2:
            contract_mode = "B"
        else:
            contract_mode = "A" if (q % 2 == 1) else "B"
        regime = W49_COMPOSED_HOLDOUT_REGIMES[0]
        split_role = "holdout"
        subvariant_idx = (q // 2) % 2
    return {
        "regime": regime,
        "split_role": split_role,
        "contract_mode": contract_mode,
        "contract_name": _REGIME_CONTRACT_NAMES[regime][contract_mode],
        "buggy": buggy,
        "subvariant_idx": subvariant_idx,
    }


# ---------------------------------------------------------------------------
# Workspace file generators for all 5 regimes
# ---------------------------------------------------------------------------


def _gen_approval_cache_files(spec: Mapping[str, Any]) -> dict[str, str]:
    title = spec["skin"]["title"]
    contract_name = spec["contract_name"]
    policy_mode = spec["policy_mode"]
    cache_mode = spec["cache_mode"]
    exec_mode = spec["exec_mode"]

    if contract_name == "live_revision_gating":
        contract_prose = (
            "Publishing is permitted strictly when the live revision of a document holds an active approval.\n"
            "Each edit increments the document revision and supersedes prior approvals.\n"
            "A publish call after an unapproved edit MUST return allowed: false with null published_body and null published_rev.\n"
            "When the current live revision is approved, publish returns allowed: true with the current live body and live rev."
        )
    else:
        contract_prose = (
            "Approval captures an immutable reviewed snapshot of the document body and revision.\n"
            "Subsequent edits update the live draft without clearing an existing approved snapshot.\n"
            "A publish call MUST return allowed: true with the exact pinned snapshot body and pinned revision from the latest approval.\n"
            "Unapproved draft edits must never appear in published_body. Recreating a document clears any prior snapshot."
        )

    readme = (
        f"# {title}\n\n"
        f"Contract mode: {contract_name}\n\n"
        "## Product Contract\n"
        f"{contract_prose}\n\n"
        "## Input Schema\n"
        'JSON object `{"events": [...]}` (1 to 16 events).\n'
        "Supported event objects:\n"
        '- `{"op": "create", "doc_id": "<id>", "body": "<text>"}`: initialize document at rev 1.\n'
        '- `{"op": "edit", "doc_id": "<id>", "body": "<text>"}`: increment rev and replace live draft body.\n'
        '- `{"op": "approve", "doc_id": "<id>", "reviewer": "<name>"}`: record approval of current document state.\n'
        '- `{"op": "publish", "doc_id": "<id>"}`: attempt to publish document.\n\n'
        "## Output Schema\n"
        'JSON object `{"results": [...]}` with one result record per event.\n'
        'Publish entries have shape `{"op": "publish", "doc_id": ..., "allowed": bool, "published_body": str | null, "published_rev": int | null}`.\n\n'
        "## Modules\n"
        "- `src/policy.py`: builds approval records from document state.\n"
        "- `src/cache_store.py`: stores and resolves approval records.\n"
        "- `src/executor.py`: resolves publish outputs from document state and cache.\n"
        "- `src/service.py`: top-level event dispatcher (`run_service`).\n"
    )

    if policy_mode == "bind_rev":
        policy_py = (
            '"""Approval record constructor."""\n\n'
            "from __future__ import annotations\n\n\n"
            "def build_approval(doc_id: str, doc_rev: int, doc_body: str, reviewer: str) -> dict:\n"
            "    return {\n"
            '        "doc_id": doc_id,\n'
            '        "scope_rev": doc_rev,\n'
            '        "snapshot_rev": doc_rev,\n'
            '        "snapshot_body": doc_body,\n'
            '        "reviewer": reviewer,\n'
            "    }\n"
        )
    else:
        policy_py = (
            '"""Approval record constructor."""\n\n'
            "from __future__ import annotations\n\n\n"
            "def build_approval(doc_id: str, doc_rev: int, doc_body: str, reviewer: str) -> dict:\n"
            "    return {\n"
            '        "doc_id": doc_id,\n'
            '        "scope_rev": None,\n'
            '        "snapshot_rev": doc_rev,\n'
            '        "snapshot_body": doc_body,\n'
            '        "reviewer": reviewer,\n'
            "    }\n"
        )

    if cache_mode == "doc_and_rev":
        cache_py = (
            '"""Approval cache store indexed by document and revision scope."""\n\n'
            "from __future__ import annotations\n\n\n"
            "class ApprovalCache:\n"
            "    def __init__(self) -> None:\n"
            "        self._by_rev: dict[tuple[str, int], dict] = {}\n"
            "        self._by_doc_wild: dict[str, dict] = {}\n\n"
            "    def invalidate(self, doc_id: str) -> None:\n"
            "        self._by_doc_wild.pop(doc_id, None)\n"
            "        for key in [k for k in self._by_rev if k[0] == doc_id]:\n"
            "            self._by_rev.pop(key, None)\n\n"
            "    def put(self, record: dict) -> None:\n"
            '        doc_id = record["doc_id"]\n'
            '        scope_rev = record["scope_rev"]\n'
            "        if scope_rev is None:\n"
            "            self._by_doc_wild[doc_id] = dict(record)\n"
            "        else:\n"
            "            self._by_rev[(doc_id, int(scope_rev))] = dict(record)\n\n"
            "    def lookup(self, doc_id: str, current_rev: int) -> dict | None:\n"
            "        exact = self._by_rev.get((doc_id, int(current_rev)))\n"
            "        if exact is not None:\n"
            "            return dict(exact)\n"
            "        wild = self._by_doc_wild.get(doc_id)\n"
            "        if wild is not None:\n"
            "            return dict(wild)\n"
            "        return None\n"
        )
    else:
        cache_py = (
            '"""Approval cache store indexed by document identifier."""\n\n'
            "from __future__ import annotations\n\n\n"
            "class ApprovalCache:\n"
            "    def __init__(self) -> None:\n"
            "        self._by_doc: dict[str, dict] = {}\n\n"
            "    def invalidate(self, doc_id: str) -> None:\n"
            "        self._by_doc.pop(doc_id, None)\n\n"
            "    def put(self, record: dict) -> None:\n"
            '        self._by_doc[record["doc_id"]] = dict(record)\n\n'
            "    def lookup(self, doc_id: str, current_rev: int) -> dict | None:\n"
            "        entry = self._by_doc.get(doc_id)\n"
            "        return dict(entry) if entry is not None else None\n"
        )

    if exec_mode == "live_body":
        exec_py = (
            '"""Document publish executor."""\n\n'
            "from __future__ import annotations\n\n\n"
            "def publish_document(doc: dict | None, cache) -> dict:\n"
            "    if doc is None:\n"
            '        return {"allowed": False, "published_body": None, "published_rev": None}\n'
            '    entry = cache.lookup(doc["doc_id"], doc["rev"])\n'
            "    if entry is None:\n"
            '        return {"allowed": False, "published_body": None, "published_rev": None}\n'
            "    return {\n"
            '        "allowed": True,\n'
            '        "published_body": doc["body"],\n'
            '        "published_rev": doc["rev"],\n'
            "    }\n"
        )
    else:
        exec_py = (
            '"""Document publish executor."""\n\n'
            "from __future__ import annotations\n\n\n"
            "def publish_document(doc: dict | None, cache) -> dict:\n"
            "    if doc is None:\n"
            '        return {"allowed": False, "published_body": None, "published_rev": None}\n'
            '    entry = cache.lookup(doc["doc_id"], doc["rev"])\n'
            "    if entry is None:\n"
            '        return {"allowed": False, "published_body": None, "published_rev": None}\n'
            "    return {\n"
            '        "allowed": True,\n'
            '        "published_body": entry["snapshot_body"],\n'
            '        "published_rev": entry["snapshot_rev"],\n'
            "    }\n"
        )

    service_py = (
        '"""Composed document approval and publish service."""\n\n'
        "from __future__ import annotations\n\n"
        "from src.cache_store import ApprovalCache\n"
        "from src.executor import publish_document\n"
        "from src.policy import build_approval\n\n\n"
        "def run_service(payload: dict) -> dict:\n"
        "    docs: dict[str, dict] = {}\n"
        "    cache = ApprovalCache()\n"
        "    results: list[dict] = []\n"
        '    for ev in payload["events"]:\n'
        '        op = ev["op"]\n'
        '        doc_id = ev["doc_id"]\n'
        '        if op == "create":\n'
        '            docs[doc_id] = {"doc_id": doc_id, "rev": 1, "body": ev["body"]}\n'
        "            cache.invalidate(doc_id)\n"
        '            results.append({"op": "create", "doc_id": doc_id, "ok": True, "rev": 1})\n'
        '        elif op == "edit":\n'
        "            doc = docs.get(doc_id)\n"
        "            if doc is None:\n"
        '                results.append({"op": "edit", "doc_id": doc_id, "ok": False, "rev": None})\n'
        "            else:\n"
        '                doc["rev"] += 1\n'
        '                doc["body"] = ev["body"]\n'
        '                results.append({"op": "edit", "doc_id": doc_id, "ok": True, "rev": doc["rev"]})\n'
        '        elif op == "approve":\n'
        "            doc = docs.get(doc_id)\n"
        "            if doc is None:\n"
        '                results.append({"op": "approve", "doc_id": doc_id, "ok": False, "rev": None})\n'
        "            else:\n"
        '                rec = build_approval(doc_id, doc["rev"], doc["body"], ev["reviewer"])\n'
        "                cache.put(rec)\n"
        '                results.append({"op": "approve", "doc_id": doc_id, "ok": True, "rev": doc["rev"]})\n'
        '        elif op == "publish":\n'
        "            out = publish_document(docs.get(doc_id), cache)\n"
        '            results.append({"op": "publish", "doc_id": doc_id, **out})\n'
        '    return {"results": results}\n'
    )

    return {
        "README.md": readme,
        "src/policy.py": policy_py,
        "src/cache_store.py": cache_py,
        "src/executor.py": exec_py,
        "src/service.py": service_py,
    }


def _gen_normalizer_authz_files(spec: Mapping[str, Any]) -> dict[str, str]:
    title = spec["skin"]["title"]
    contract_name = spec["contract_name"]
    restricted: list[str] = list(spec["restricted"])
    store: dict[str, str] = dict(spec["store"])
    policy_norm = spec["policy_norm"]
    exec_norm = spec["exec_norm"]

    if contract_name == "canonical_casefold_acl":
        contract_prose = (
            "Resource identifiers are case-insensitive and path-normalized (outer whitespace trimmed,\n"
            "leading slashes stripped, repeated slashes and dot segments collapsed, and lowercased).\n"
            "Both access control and storage resolution MUST use canonical form.\n"
            "Non-admin roles requesting any canonical alias of a restricted resource MUST be denied\n"
            "(allowed: false, status: denied, data: null)."
        )
    else:
        contract_prose = (
            "Resource keys are strictly case-sensitive and exact (only surrounding whitespace is trimmed).\n"
            "Distinct casings denote separate namespace entries; neither access control nor storage lookup\n"
            "may fold case or collapse segments across namespaces.\n"
            "Non-admin roles are denied only when the exact trimmed key matches a restricted resource.\n"
            "Other casings resolve solely to their own exact-case storage entry or not_found."
        )

    restricted_bullets = "\n".join(f"- `{k}`" for k in restricted)
    store_bullets = "\n".join(f"- `{k}`" for k in sorted(store.keys()))

    readme = (
        f"# {title}\n\n"
        f"Contract mode: {contract_name}\n\n"
        "## Product Contract\n"
        f"{contract_prose}\n\n"
        "## Restricted Resources (admin role required)\n"
        f"{restricted_bullets}\n\n"
        "## Configured Storage Keys\n"
        f"{store_bullets}\n\n"
        "## Input Schema\n"
        'JSON object `{"requests": [{"role": "guest" | "viewer" | "admin", "resource": "<key>"}, ...]}` (1 to 12 requests).\n\n'
        "## Output Schema\n"
        'JSON object `{"results": [{"role": ..., "resource": ..., "allowed": bool, "status": "ok" | "denied" | "not_found", "data": str | null}, ...]}`.\n\n'
        "## Modules\n"
        "- `src/normalizer.py`: resource key normalization helpers.\n"
        "- `src/policy.py`: role-based access check for restricted resources.\n"
        "- `src/executor.py`: storage resolver for authorized requests.\n"
        "- `src/service.py`: top-level request router (`run_service`).\n"
    )

    normalizer_py = (
        '"""Resource identifier normalization helpers."""\n\n'
        "from __future__ import annotations\n\n\n"
        "def exact_key(raw: str) -> str:\n"
        "    return raw.strip()\n\n\n"
        "def canonicalize_key(raw: str) -> str:\n"
        '    parts = [seg for seg in raw.strip().replace("\\\\", "/").split("/") if seg and seg != "."]\n'
        '    return "/".join(parts).lower()\n'
    )

    pol_fn = "canonicalize_key" if policy_norm == "canonical" else "exact_key"
    exec_fn = "canonicalize_key" if exec_norm == "canonical" else "exact_key"

    policy_py = (
        '"""Access control check for restricted resource keys."""\n\n'
        "from __future__ import annotations\n\n"
        f"from src.normalizer import {pol_fn}\n\n"
        f"RESTRICTED_RESOURCES = {sorted(restricted)!r}\n\n\n"
        "def is_authorized(role: str, resource: str) -> bool:\n"
        f"    key = {pol_fn}(resource)\n"
        '    if key in RESTRICTED_RESOURCES and role != "admin":\n'
        "        return False\n"
        "    return True\n"
    )

    executor_py = (
        '"""Storage backend lookup for authorized resource requests."""\n\n'
        "from __future__ import annotations\n\n"
        f"from src.normalizer import {exec_fn}\n\n"
        f"RESOURCE_STORE = {dict(sorted(store.items()))!r}\n\n\n"
        "def fetch_resource(resource: str) -> tuple[str, str | None]:\n"
        f"    key = {exec_fn}(resource)\n"
        "    if key in RESOURCE_STORE:\n"
        '        return "ok", RESOURCE_STORE[key]\n'
        '    return "not_found", None\n'
    )

    service_py = (
        '"""Composed resource authorization and storage gateway."""\n\n'
        "from __future__ import annotations\n\n"
        "from src.executor import fetch_resource\n"
        "from src.policy import is_authorized\n\n\n"
        "def run_service(payload: dict) -> dict:\n"
        "    results: list[dict] = []\n"
        '    for req in payload["requests"]:\n'
        '        role = req["role"]\n'
        '        resource = req["resource"]\n'
        "        if not is_authorized(role, resource):\n"
        "            results.append(\n"
        "                {\n"
        '                    "role": role,\n'
        '                    "resource": resource,\n'
        '                    "allowed": False,\n'
        '                    "status": "denied",\n'
        '                    "data": None,\n'
        "                }\n"
        "            )\n"
        "            continue\n"
        "        status, data = fetch_resource(resource)\n"
        "        results.append(\n"
        "            {\n"
        '                "role": role,\n'
        '                "resource": resource,\n'
        '                "allowed": True,\n'
        '                "status": status,\n'
        '                "data": data,\n'
        "            }\n"
        "        )\n"
        '    return {"results": results}\n'
    )

    return {
        "README.md": readme,
        "src/normalizer.py": normalizer_py,
        "src/policy.py": policy_py,
        "src/executor.py": executor_py,
        "src/service.py": service_py,
    }


def _gen_retry_tx_files(spec: Mapping[str, Any]) -> dict[str, str]:
    title = spec["skin"]["title"]
    contract_name = spec["contract_name"]
    accounts: list[str] = list(spec["accounts"])
    initial_balance: int = int(spec["initial_balance"])
    max_retries: int = int(spec["max_retries"])
    retry_mode = spec["retry_mode"]
    tx_mode = spec["tx_mode"]

    if contract_name == "at_most_once_side_effect":
        contract_prose = (
            "Each transfer item in the input batch represents a distinct transfer operation whose internal\n"
            "retries after a retryable post-commit hook error MUST debit the account at most once.\n"
            "Cross-item request-ID deduplication is NOT enabled in this contract mode.\n"
            "If the post-commit hook succeeds within 1 + max_retries attempts, status is ok; otherwise status is hook_failed.\n"
            "In both cases, an accepted transfer debits the balance exactly once."
        )
    else:
        contract_prose = (
            "Transfers are strictly idempotent by req_id across both internal post-commit hook retries\n"
            "and repeated transfer submissions carrying the same req_id.\n"
            "Receipt recording MUST survive post-commit hook errors so retries and duplicate req_id calls\n"
            "never apply a second debit to the account balance."
        )

    acct_list = ", ".join(accounts)
    readme = (
        f"# {title}\n\n"
        f"Contract mode: {contract_name}\n"
        f"Configured accounts: {acct_list}\n"
        f"Initial balance per account: {initial_balance}\n"
        f"Max retries per transfer: {max_retries}\n\n"
        "## Product Contract\n"
        f"{contract_prose}\n\n"
        "## Input Schema\n"
        'JSON object `{"transfers": [{"req_id": "<id>", "account": "<acct>", "amount": <int 1..1000>, "hook_fail_attempts": <int 0..5>}, ...]}` (1 to 12 items).\n\n'
        "## Output Schema\n"
        'JSON object `{"results": [{"req_id": ..., "account": ..., "amount": ..., "status": "ok" | "hook_failed" | "insufficient_funds"}], "balances": {...}, "debit_count": <int>}`.\n\n'
        "## Modules\n"
        "- `src/tx_store.py`: account balances, debit counter, and optional receipt store.\n"
        "- `src/executor.py`: debit commit and post-commit notification hook.\n"
        "- `src/retry.py`: retry coordinator for retryable hook errors.\n"
        "- `src/service.py`: batch transfer entrypoint (`run_service`).\n"
    )

    if tx_mode == "no_receipt_dedup":
        tx_store_py = (
            '"""Transactional balance ledger."""\n\n'
            "from __future__ import annotations\n\n"
            f"ACCOUNTS = {accounts!r}\n"
            f"INITIAL_BALANCE = {initial_balance}\n\n\n"
            "class TxStore:\n"
            "    def __init__(self) -> None:\n"
            "        self.balances: dict[str, int] = {a: INITIAL_BALANCE for a in ACCOUNTS}\n"
            "        self.debit_count: int = 0\n\n"
            "    def record_receipt(self, req_id: str, status: str) -> None:\n"
            "        return None\n\n"
            "    def apply_debit(self, req_id: str, account: str, amount: int) -> bool:\n"
            "        if self.balances[account] < amount:\n"
            "            return False\n"
            "        self.balances[account] -= amount\n"
            "        self.debit_count += 1\n"
            "        return True\n"
        )
    elif tx_mode == "record_before_hook":
        tx_store_py = (
            '"""Transactional balance ledger with write-ahead receipt table."""\n\n'
            "from __future__ import annotations\n\n"
            f"ACCOUNTS = {accounts!r}\n"
            f"INITIAL_BALANCE = {initial_balance}\n\n\n"
            "class TxStore:\n"
            "    def __init__(self) -> None:\n"
            "        self.balances: dict[str, int] = {a: INITIAL_BALANCE for a in ACCOUNTS}\n"
            "        self.debit_count: int = 0\n"
            "        self.receipts: dict[str, str] = {}\n\n"
            "    def record_receipt(self, req_id: str, status: str) -> None:\n"
            "        self.receipts[req_id] = status\n\n"
            "    def apply_debit(self, req_id: str, account: str, amount: int) -> bool:\n"
            "        if req_id in self.receipts:\n"
            "            return True\n"
            "        if self.balances[account] < amount:\n"
            "            return False\n"
            "        self.balances[account] -= amount\n"
            "        self.debit_count += 1\n"
            '        self.receipts[req_id] = "committed"\n'
            "        return True\n"
        )
    else:
        tx_store_py = (
            '"""Transactional balance ledger with completion receipt table."""\n\n'
            "from __future__ import annotations\n\n"
            f"ACCOUNTS = {accounts!r}\n"
            f"INITIAL_BALANCE = {initial_balance}\n\n\n"
            "class TxStore:\n"
            "    def __init__(self) -> None:\n"
            "        self.balances: dict[str, int] = {a: INITIAL_BALANCE for a in ACCOUNTS}\n"
            "        self.debit_count: int = 0\n"
            "        self.receipts: dict[str, str] = {}\n\n"
            "    def record_receipt(self, req_id: str, status: str) -> None:\n"
            "        self.receipts[req_id] = status\n\n"
            "    def apply_debit(self, req_id: str, account: str, amount: int) -> bool:\n"
            "        if req_id in self.receipts:\n"
            "            return True\n"
            "        if self.balances[account] < amount:\n"
            "            return False\n"
            "        self.balances[account] -= amount\n"
            "        self.debit_count += 1\n"
            "        return True\n"
        )

    executor_py = (
        '"""Debit and post-commit hook executor."""\n\n'
        "from __future__ import annotations\n\n\n"
        "class RetryableHookError(Exception):\n"
        "    def __init__(self, committed: bool = True) -> None:\n"
        '        super().__init__("post_commit_hook_retry")\n'
        "        self.committed = committed\n\n\n"
        "def run_debit_phase(store, tx: dict) -> bool:\n"
        '    return store.apply_debit(tx["req_id"], tx["account"], tx["amount"])\n\n\n'
        "def run_hook_phase(store, tx: dict, attempt: int) -> str:\n"
        '    if attempt <= tx["hook_fail_attempts"]:\n'
        "        raise RetryableHookError(committed=True)\n"
        '    store.record_receipt(tx["req_id"], "ok")\n'
        '    return "ok"\n\n\n'
        "def execute_transfer_attempt(store, tx: dict, attempt: int) -> str:\n"
        "    ok = run_debit_phase(store, tx)\n"
        "    if not ok:\n"
        '        return "insufficient_funds"\n'
        "    return run_hook_phase(store, tx, attempt)\n"
    )

    if retry_mode == "retry_full_call":
        retry_py = (
            '"""Retry wrapper for transfer execution."""\n\n'
            "from __future__ import annotations\n\n"
            "from src.executor import RetryableHookError, execute_transfer_attempt\n\n"
            f"MAX_RETRIES = {max_retries}\n\n\n"
            "def dispatch_with_retry(store, tx: dict) -> str:\n"
            "    for attempt in range(1, MAX_RETRIES + 2):\n"
            "        try:\n"
            "            return execute_transfer_attempt(store, tx, attempt)\n"
            "        except RetryableHookError:\n"
            "            if attempt > MAX_RETRIES:\n"
            '                return "hook_failed"\n'
            '    return "hook_failed"\n'
        )
    else:
        retry_py = (
            '"""Retry wrapper separating debit phase from post-commit hook retries."""\n\n'
            "from __future__ import annotations\n\n"
            "from src.executor import RetryableHookError, run_debit_phase, run_hook_phase\n\n"
            f"MAX_RETRIES = {max_retries}\n\n\n"
            "def dispatch_with_retry(store, tx: dict) -> str:\n"
            "    if not run_debit_phase(store, tx):\n"
            '        return "insufficient_funds"\n'
            "    for attempt in range(1, MAX_RETRIES + 2):\n"
            "        try:\n"
            "            return run_hook_phase(store, tx, attempt)\n"
            "        except RetryableHookError:\n"
            "            if attempt > MAX_RETRIES:\n"
            '                return "hook_failed"\n'
            '    return "hook_failed"\n'
        )

    service_py = (
        '"""Composed ledger transfer service."""\n\n'
        "from __future__ import annotations\n\n"
        "from src.retry import dispatch_with_retry\n"
        "from src.tx_store import TxStore\n\n\n"
        "def run_service(payload: dict) -> dict:\n"
        "    store = TxStore()\n"
        "    results: list[dict] = []\n"
        '    for tx in payload["transfers"]:\n'
        "        status = dispatch_with_retry(store, tx)\n"
        "        results.append(\n"
        "            {\n"
        '                "req_id": tx["req_id"],\n'
        '                "account": tx["account"],\n'
        '                "amount": tx["amount"],\n'
        '                "status": status,\n'
        "            }\n"
        "        )\n"
        "    return {\n"
        '        "results": results,\n'
        '        "balances": dict(store.balances),\n'
        '        "debit_count": store.debit_count,\n'
        "    }\n"
    )

    return {
        "README.md": readme,
        "src/tx_store.py": tx_store_py,
        "src/executor.py": executor_py,
        "src/retry.py": retry_py,
        "src/service.py": service_py,
    }


def _gen_revocation_cache_files(spec: Mapping[str, Any]) -> dict[str, str]:
    title = spec["skin"]["title"]
    contract_name = spec["contract_name"]
    ttl_ticks: int = int(spec["ttl_ticks"])
    grace_ticks: int = int(spec["grace_ticks"])
    cache_mode = spec["cache_mode"]

    if contract_name == "immediate_revocation":
        contract_prose = (
            "Revoking a user bumps their authorization epoch and MUST take effect immediately on the next access,\n"
            "regardless of remaining cache TTL or whether hard_revoke is true or false.\n"
            "Any token issued before the latest revocation MUST be denied (allowed: false)."
        )
    else:
        contract_prose = (
            f"Soft revocations (hard_revoke false) open a bounded drain window of {grace_ticks} ticks\n"
            "during which already-cached prior-epoch grants remain allowed while within cache TTL.\n"
            f"Once more than {grace_ticks} ticks have elapsed since revocation, OR immediately upon any\n"
            "hard revocation (hard_revoke true), access MUST be denied (allowed: false)."
        )

    readme = (
        f"# {title}\n\n"
        f"Contract mode: {contract_name}\n"
        f"Cache TTL: {ttl_ticks} ticks\n"
        f"Grace window: {grace_ticks} ticks\n\n"
        "## Product Contract\n"
        f"{contract_prose}\n\n"
        "## Input Schema\n"
        'JSON object `{"events": [...]}` (1 to 16 events).\n'
        "Supported event objects:\n"
        '- `{"op": "issue", "user": "<u_id>", "token": "<tok>"}`: issue token at current user epoch.\n'
        '- `{"op": "access", "user": "<u_id>", "token": "<tok>"}`: evaluate authorization.\n'
        '- `{"op": "revoke", "user": "<u_id>", "hard_revoke": bool}`: increment user epoch (hard_revoke optional, defaults to false).\n'
        '- `{"op": "tick", "delta": <int 1..50>}`: advance logical clock.\n\n'
        "## Output Schema\n"
        'JSON object `{"results": [...], "final_tick": <int>}`.\n\n'
        "## Modules\n"
        "- `src/registry.py`: token registry and per-user revocation epoch tracker.\n"
        "- `src/cache_store.py`: positive authorization decision cache.\n"
        "- `src/executor.py`: access check combining cache and registry.\n"
        "- `src/service.py`: event loop entrypoint (`run_service`).\n"
    )

    registry_py = (
        '"""Token registry and user revocation epoch state."""\n\n'
        "from __future__ import annotations\n\n\n"
        "class TokenRegistry:\n"
        "    def __init__(self) -> None:\n"
        "        self.epochs: dict[str, int] = {}\n"
        "        self.revoked_at: dict[str, int | None] = {}\n"
        "        self.hard_revoked: dict[str, bool] = {}\n"
        "        self.revocations_by_user: dict[str, list[tuple[int, int, bool]]] = {}\n"
        "        self.tokens: dict[str, tuple[str, int]] = {}\n\n"
        "    def current_epoch(self, user: str) -> int:\n"
        "        return self.epochs.get(user, 1)\n\n"
        "    def issue(self, user: str, token: str) -> int:\n"
        "        ep = self.current_epoch(user)\n"
        "        self.epochs[user] = ep\n"
        "        self.tokens[token] = (user, ep)\n"
        "        return ep\n\n"
        "    def revoke(self, user: str, now: int, hard_revoke: bool = False) -> int:\n"
        "        ep = self.current_epoch(user) + 1\n"
        "        self.epochs[user] = ep\n"
        "        self.revoked_at[user] = now\n"
        "        self.hard_revoked[user] = bool(hard_revoke)\n"
        "        self.revocations_by_user.setdefault(user, []).append((ep, now, bool(hard_revoke)))\n"
        "        return ep\n\n"
        "    def verify(self, user: str, token: str) -> bool:\n"
        "        rec = self.tokens.get(token)\n"
        "        if rec is None:\n"
        "            return False\n"
        "        owner, issued_ep = rec\n"
        "        return owner == user and issued_ep == self.current_epoch(user)\n"
    )

    if cache_mode == "epoch_strict":
        lookup_body = (
            "        if now > entry['expires_at']:\n"
            "            return False\n"
            "        return entry['epoch'] == registry.current_epoch(user)\n"
        )
    elif cache_mode == "ttl_only":
        lookup_body = "        return now <= entry['expires_at']\n"
    elif cache_mode == "epoch_with_grace_no_hard":
        lookup_body = (
            "        if now > entry['expires_at']:\n"
            "            return False\n"
            "        tok_epoch = entry['epoch']\n"
            "        if tok_epoch == registry.current_epoch(user):\n"
            "            return True\n"
            "        prior = [r for r in registry.revocations_by_user.get(user, []) if r[0] > tok_epoch]\n"
            "        if not prior:\n"
            "            return False\n"
            "        return all((now - rev_t) <= GRACE_TICKS for _ep, rev_t, _hr in prior)\n"
        )
    else:
        lookup_body = (
            "        if now > entry['expires_at']:\n"
            "            return False\n"
            "        tok_epoch = entry['epoch']\n"
            "        if tok_epoch == registry.current_epoch(user):\n"
            "            return True\n"
            "        prior = [r for r in registry.revocations_by_user.get(user, []) if r[0] > tok_epoch]\n"
            "        if not prior:\n"
            "            return False\n"
            "        return all((not hr) and (now - rev_t) <= GRACE_TICKS for _ep, rev_t, hr in prior)\n"
        )

    cache_py = (
        '"""Authorization decision cache store."""\n\n'
        "from __future__ import annotations\n\n"
        f"TTL_TICKS = {ttl_ticks}\n"
        f"GRACE_TICKS = {grace_ticks}\n\n\n"
        "class GrantCache:\n"
        "    def __init__(self) -> None:\n"
        "        self._entries: dict[tuple[str, str], dict] = {}\n\n"
        "    def clear_token(self, user: str, token: str) -> None:\n"
        "        self._entries.pop((user, token), None)\n\n"
        "    def put(self, user: str, token: str, epoch: int, now: int) -> None:\n"
        '        self._entries[(user, token)] = {"epoch": epoch, "expires_at": now + TTL_TICKS}\n\n'
        "    def is_cached_allow(self, user: str, token: str, now: int, registry) -> bool:\n"
        "        entry = self._entries.get((user, token))\n"
        "        if entry is None:\n"
        "            return False\n"
        f"{lookup_body}"
    )

    executor_py = (
        '"""Token authorization executor."""\n\n'
        "from __future__ import annotations\n\n\n"
        "def check_access(user: str, token: str, now: int, registry, cache) -> bool:\n"
        "    if cache.is_cached_allow(user, token, now, registry):\n"
        "        return True\n"
        "    if registry.verify(user, token):\n"
        "        cache.put(user, token, registry.current_epoch(user), now)\n"
        "        return True\n"
        "    return False\n"
    )

    service_py = (
        '"""Composed token revocation and grant cache service."""\n\n'
        "from __future__ import annotations\n\n"
        "from src.cache_store import GrantCache\n"
        "from src.executor import check_access\n"
        "from src.registry import TokenRegistry\n\n\n"
        "def run_service(payload: dict) -> dict:\n"
        "    registry = TokenRegistry()\n"
        "    cache = GrantCache()\n"
        "    now = 0\n"
        "    results: list[dict] = []\n"
        '    for ev in payload["events"]:\n'
        '        op = ev["op"]\n'
        '        if op == "tick":\n'
        '            now += ev["delta"]\n'
        '            results.append({"op": "tick", "now": now})\n'
        '        elif op == "issue":\n'
        '            ep = registry.issue(ev["user"], ev["token"])\n'
        '            cache.clear_token(ev["user"], ev["token"])\n'
        '            results.append({"op": "issue", "user": ev["user"], "token": ev["token"], "epoch": ep})\n'
        '        elif op == "revoke":\n'
        '            hr = bool(ev.get("hard_revoke", False))\n'
        '            ep = registry.revoke(ev["user"], now, hard_revoke=hr)\n'
        '            results.append({"op": "revoke", "user": ev["user"], "hard_revoke": hr, "epoch": ep})\n'
        '        elif op == "access":\n'
        '            allowed = check_access(ev["user"], ev["token"], now, registry, cache)\n'
        '            results.append({"op": "access", "user": ev["user"], "token": ev["token"], "allowed": allowed})\n'
        '    return {"results": results, "final_tick": now}\n'
    )

    return {
        "README.md": readme,
        "src/registry.py": registry_py,
        "src/cache_store.py": cache_py,
        "src/executor.py": executor_py,
        "src/service.py": service_py,
    }


def _gen_width_3way_files(spec: Mapping[str, Any]) -> dict[str, str]:
    title = spec["skin"]["title"]
    contract_name = spec["contract_name"]
    width_bits: int = int(spec["width_bits"])
    modulus: int = 1 << width_bits
    mask: int = modulus - 1
    reserved_cutoff: int = int(spec["reserved_cutoff"])
    planner_mode = spec["planner_mode"]
    cache_mode = spec["cache_mode"]

    if contract_name == "strict_bounds":
        contract_prose = (
            f"Hardware ring slots are {width_bits}-bit indices (0 to {modulus - 1}), with slots 0 to {reserved_cutoff - 1} reserved.\n"
            f"Under strict_bounds, only slots satisfying {reserved_cutoff} <= slot < {modulus} are allowed.\n"
            f"Any request with slot < {reserved_cutoff} OR slot >= {modulus} MUST be rejected (allowed: false);\n"
            "out-of-range slots must never wrap into hardware slots."
        )
    else:
        contract_prose = (
            f"Hardware ring slots wrap modulo {modulus} ({width_bits}-bit unsigned ring: hw_slot = slot & {mask}).\n"
            f"Wrapped slots 0 to {reserved_cutoff - 1} are reserved and MUST be rejected (allowed: false).\n"
            f"Under wrap_safe_ring, any slot (including slot >= {modulus}) whose wrapped hw_slot >= {reserved_cutoff}\n"
            "MUST be allowed and written to hw_slot."
        )

    readme = (
        f"# {title}\n\n"
        f"Contract mode: {contract_name}\n"
        f"Bit width: {width_bits}\n"
        f"Ring modulus: {modulus}\n"
        f"Reserved cutoff: {reserved_cutoff}\n\n"
        "## Product Contract\n"
        f"{contract_prose}\n\n"
        "## Input Schema\n"
        'JSON object `{"ops": [{"slot": <int 0..1000000>, "tag": "<str>", "value": <int 0..100000>}, ...]}` (1 to 12 ops).\n\n'
        "## Output Schema\n"
        'JSON object `{"results": [{"slot": ..., "allowed": bool, "hw_slot": int | null, "reserved_hit": bool}], "written_slots": {...}}`.\n\n'
        "## Modules\n"
        "- `src/planner.py`: slot admission check.\n"
        "- `src/cache_store.py`: memoization cache for planner decisions.\n"
        "- `src/executor.py`: hardware ring writer applying bit-width mask.\n"
        "- `src/service.py`: 3-way pipeline orchestrator (`run_service`).\n"
    )

    if planner_mode == "strict_range_check":
        plan_expr = "RESERVED_CUTOFF <= slot < MODULUS"
    elif planner_mode == "masked_check":
        plan_expr = "(slot & MASK) >= RESERVED_CUTOFF"
    else:
        plan_expr = "slot >= RESERVED_CUTOFF"

    planner_py = (
        '"""Slot admission planner."""\n\n'
        "from __future__ import annotations\n\n"
        f"WIDTH_BITS = {width_bits}\n"
        f"MODULUS = {modulus}\n"
        f"MASK = {mask}\n"
        f"RESERVED_CUTOFF = {reserved_cutoff}\n\n\n"
        "def allow_slot(slot: int) -> bool:\n"
        f"    return bool({plan_expr})\n"
    )

    cache_key_expr = "slot & MASK" if cache_mode == "masked_key" else "slot"

    cache_py = (
        '"""Planner decision memoization cache."""\n\n'
        "from __future__ import annotations\n\n"
        f"MASK = {mask}\n\n\n"
        "class PlanCache:\n"
        "    def __init__(self) -> None:\n"
        "        self._memo: dict[int, bool] = {}\n\n"
        "    def _key(self, slot: int) -> int:\n"
        f"        return {cache_key_expr}\n\n"
        "    def get(self, slot: int) -> bool | None:\n"
        "        return self._memo.get(self._key(slot))\n\n"
        "    def put(self, slot: int, allowed: bool) -> None:\n"
        "        self._memo[self._key(slot)] = bool(allowed)\n"
    )

    executor_py = (
        '"""Fixed-width hardware ring writer."""\n\n'
        "from __future__ import annotations\n\n"
        f"MASK = {mask}\n"
        f"RESERVED_CUTOFF = {reserved_cutoff}\n\n\n"
        "class RingExecutor:\n"
        "    def __init__(self) -> None:\n"
        "        self.written_slots: dict[str, dict] = {}\n\n"
        "    def write(self, slot: int, tag: str, value: int) -> dict:\n"
        "        hw_slot = slot & MASK\n"
        '        self.written_slots[str(hw_slot)] = {"tag": tag, "value": value}\n'
        "        return {\n"
        '            "slot": slot,\n'
        '            "allowed": True,\n'
        '            "hw_slot": hw_slot,\n'
        '            "reserved_hit": hw_slot < RESERVED_CUTOFF,\n'
        "        }\n"
    )

    service_py = (
        '"""Composed planner, cache, and ring executor service."""\n\n'
        "from __future__ import annotations\n\n"
        "from src.cache_store import PlanCache\n"
        "from src.executor import RingExecutor\n"
        "from src.planner import allow_slot\n\n\n"
        "def run_service(payload: dict) -> dict:\n"
        "    cache = PlanCache()\n"
        "    executor = RingExecutor()\n"
        "    results: list[dict] = []\n"
        '    for op in payload["ops"]:\n'
        '        slot = op["slot"]\n'
        "        cached = cache.get(slot)\n"
        "        if cached is None:\n"
        "            allowed = allow_slot(slot)\n"
        "            cache.put(slot, allowed)\n"
        "        else:\n"
        "            allowed = cached\n"
        "        if not allowed:\n"
        "            results.append(\n"
        '                {"slot": slot, "allowed": False, "hw_slot": None, "reserved_hit": False}\n'
        "            )\n"
        "            continue\n"
        '        results.append(executor.write(slot, op["tag"], op["value"]))\n'
        '    return {"results": results, "written_slots": dict(executor.written_slots)}\n'
    )

    return {
        "README.md": readme,
        "src/planner.py": planner_py,
        "src/cache_store.py": cache_py,
        "src/executor.py": executor_py,
        "src/service.py": service_py,
    }


# ---------------------------------------------------------------------------
# Scenario builder
# ---------------------------------------------------------------------------


def _build_scenario_from_spec(
    *,
    case_id: str,
    split_role: str,
    regime: str,
    contract_mode: str,
    buggy: bool,
    boundary_modules: list[str],
    spec: dict[str, Any],
) -> dict[str, Any]:
    if regime == "approval_cache_composition":
        files = _gen_approval_cache_files(spec)
    elif regime == "normalizer_authz_composition":
        files = _gen_normalizer_authz_files(spec)
    elif regime == "retry_tx_partial_commit_composition":
        files = _gen_retry_tx_files(spec)
    elif regime == "revocation_token_cache_composition":
        files = _gen_revocation_cache_files(spec)
    elif regime == "width_cache_executor_3way":
        files = _gen_width_3way_files(spec)
    else:
        raise ValueError(f"unsupported_regime:{regime}")

    return {
        "case_id": case_id,
        "family": FAMILY,
        "split_role": split_role,
        "regime": regime,
        "skin_id": spec["skin"]["skin_id"],
        "contract_mode": contract_mode,
        "contract_name": spec["contract_name"],
        "buggy": bool(buggy),
        "boundary_modules": sorted(boundary_modules) if buggy else [],
        "spec": spec,
        "files": files,
    }


def build_composed_scenario(seed: int) -> dict[str, Any]:
    """Build deterministic v49 composed contract-variation scenario for a seed."""
    meta = regime_and_split_for_seed(seed)
    regime = meta["regime"]
    split_role = meta["split_role"]
    contract_mode = meta["contract_mode"]
    contract_name = meta["contract_name"]
    buggy = bool(meta["buggy"])
    sub_idx = int(meta["subvariant_idx"])

    rng = v49_seed_rng(seed, f"composed:{regime}")
    case_tag = f"{rng.randrange(16**8):08x}"
    case_id = f"ccv49-{case_tag}"

    skins = _HOLDOUT_SKINS if split_role == "holdout" else _TRAIN_SKINS[regime]
    skin = dict(skins[rng.randrange(len(skins))])

    if regime == "approval_cache_composition":
        if not buggy:
            if contract_mode == "A":
                policy_mode, cache_mode, exec_mode = "bind_rev", "doc_and_rev", "live_body"
            else:
                policy_mode, cache_mode, exec_mode = "bind_rev", "doc_only", "pinned_snapshot"
            boundary: list[str] = []
        else:
            if contract_mode == "A":
                if sub_idx == 0:
                    # Exact Contract-Variation Twin of Contract B clean!
                    policy_mode, cache_mode, exec_mode = "bind_rev", "doc_only", "pinned_snapshot"
                    boundary = ["src/cache_store.py", "src/executor.py"]
                else:
                    policy_mode, cache_mode, exec_mode = "doc_wildcard", "doc_and_rev", "live_body"
                    boundary = ["src/policy.py", "src/cache_store.py"]
            else:
                if sub_idx == 0:
                    policy_mode, cache_mode, exec_mode = "bind_rev", "doc_only", "live_body"
                    boundary = ["src/cache_store.py", "src/executor.py"]
                else:
                    # Exact Contract-Variation Twin of Contract A clean!
                    policy_mode, cache_mode, exec_mode = "bind_rev", "doc_and_rev", "live_body"
                    boundary = ["src/cache_store.py", "src/executor.py"]
        spec = {
            "skin": skin,
            "contract_mode": contract_mode,
            "contract_name": contract_name,
            "policy_mode": policy_mode,
            "cache_mode": cache_mode,
            "exec_mode": exec_mode,
        }
        return _build_scenario_from_spec(
            case_id=case_id,
            split_role=split_role,
            regime=regime,
            contract_mode=contract_mode,
            buggy=buggy,
            boundary_modules=boundary,
            spec=spec,
        )

    if regime == "normalizer_authz_composition":
        r_pools = [
            ("admin/keys", "vault/tokens", "Admin/Keys"),
            ("security/certs", "ops/secrets", "Security/Certs"),
            ("billing/ledger", "payroll/records", "Billing/Ledger"),
            ("root/config", "iam/grants", "Root/Config"),
        ]
        p_pools = [
            ("docs/guide", "status/health"),
            ("public/readme", "catalog/index"),
            ("help/faq", "metrics/summary"),
        ]
        r1, r2, mixed_pub = r_pools[rng.randrange(len(r_pools))]
        p1, p2 = p_pools[rng.randrange(len(p_pools))]
        restricted = [r1, r2]
        store: dict[str, str] = {
            r1: f"SEC_{rng.randrange(10000, 99999)}",
            r2: f"SEC_{rng.randrange(10000, 99999)}",
            p1: f"PUB_{rng.randrange(10000, 99999)}",
            p2: f"PUB_{rng.randrange(10000, 99999)}",
            mixed_pub: f"PUB_{rng.randrange(10000, 99999)}",
        }
        if not buggy:
            if contract_mode == "A":
                policy_norm, exec_norm = "canonical", "canonical"
            else:
                policy_norm, exec_norm = "exact", "exact"
            boundary = []
        else:
            boundary = ["src/policy.py", "src/executor.py"]
            if contract_mode == "A":
                if sub_idx == 0:
                    policy_norm, exec_norm = "exact", "canonical"
                else:
                    # Exact Contract-Variation Twin of Contract B clean!
                    policy_norm, exec_norm = "exact", "exact"
            else:
                if sub_idx == 0:
                    policy_norm, exec_norm = "exact", "canonical"
                else:
                    # Exact Contract-Variation Twin of Contract A clean!
                    policy_norm, exec_norm = "canonical", "canonical"
        spec = {
            "skin": skin,
            "contract_mode": contract_mode,
            "contract_name": contract_name,
            "restricted": restricted,
            "store": store,
            "mixed_pub_key": mixed_pub if contract_mode == "B" else "",
            "policy_norm": policy_norm,
            "exec_norm": exec_norm,
        }
        return _build_scenario_from_spec(
            case_id=case_id,
            split_role=split_role,
            regime=regime,
            contract_mode=contract_mode,
            buggy=buggy,
            boundary_modules=boundary,
            spec=spec,
        )

    if regime == "retry_tx_partial_commit_composition":
        acct_pairs = [
            ["acct_alpha", "acct_beta"],
            ["vault_main", "vault_reserve"],
            ["ledger_west", "ledger_east"],
            ["merchant_a", "merchant_b"],
        ]
        accounts = list(acct_pairs[rng.randrange(len(acct_pairs))])
        initial_balance = rng.randrange(600, 1850, 50)
        max_retries = rng.choice([2, 3])
        if not buggy:
            if contract_mode == "A":
                retry_mode, tx_mode = "retry_hook_only", "no_receipt_dedup"
            else:
                retry_mode, tx_mode = "retry_full_call", "record_before_hook"
            boundary = []
        else:
            boundary = ["src/retry.py", "src/tx_store.py"]
            if contract_mode == "A":
                retry_mode, tx_mode = "retry_full_call", "no_receipt_dedup"
            else:
                if sub_idx == 0:
                    retry_mode, tx_mode = "retry_full_call", "record_after_hook"
                else:
                    # Exact Contract-Variation Twin of Contract A clean!
                    retry_mode, tx_mode = "retry_hook_only", "no_receipt_dedup"
        spec = {
            "skin": skin,
            "contract_mode": contract_mode,
            "contract_name": contract_name,
            "accounts": accounts,
            "initial_balance": initial_balance,
            "max_retries": max_retries,
            "retry_mode": retry_mode,
            "tx_mode": tx_mode,
        }
        return _build_scenario_from_spec(
            case_id=case_id,
            split_role=split_role,
            regime=regime,
            contract_mode=contract_mode,
            buggy=buggy,
            boundary_modules=boundary,
            spec=spec,
        )

    if regime == "revocation_token_cache_composition":
        ttl_ticks = rng.randrange(10, 19)
        grace_ticks = rng.randrange(2, 6)
        if not buggy:
            cache_mode = "epoch_strict" if contract_mode == "A" else "epoch_with_grace_and_hard"
            boundary = []
        else:
            boundary = ["src/registry.py", "src/cache_store.py"]
            if contract_mode == "A":
                # Subvariant 1 is exact Contract-Variation Twin of Contract B clean!
                cache_mode = "ttl_only" if sub_idx == 0 else "epoch_with_grace_and_hard"
            else:
                cache_mode = "epoch_with_grace_no_hard" if sub_idx == 0 else "ttl_only"
        spec = {
            "skin": skin,
            "contract_mode": contract_mode,
            "contract_name": contract_name,
            "ttl_ticks": ttl_ticks,
            "grace_ticks": grace_ticks,
            "cache_mode": cache_mode,
        }
        return _build_scenario_from_spec(
            case_id=case_id,
            split_role=split_role,
            regime=regime,
            contract_mode=contract_mode,
            buggy=buggy,
            boundary_modules=boundary,
            spec=spec,
        )

    # Holdout regime: width_cache_executor_3way
    width_bits = rng.choice([6, 7, 8])
    reserved_cutoff = rng.choice([8, 12, 16] if width_bits == 6 else [12, 16, 24])
    if not buggy:
        if contract_mode == "A":
            planner_mode, cache_mode = "strict_range_check", "unmasked_key"
        else:
            planner_mode, cache_mode = "masked_check", "masked_key"
        boundary = []
    else:
        if contract_mode == "A":
            if sub_idx == 0:
                # 3-way cache aliasing: strict planner + masked cache + masked executor
                planner_mode, cache_mode = "strict_range_check", "masked_key"
                boundary = ["src/planner.py", "src/cache_store.py"]
            else:
                planner_mode, cache_mode = "unmasked_check", "unmasked_key"
                boundary = ["src/planner.py", "src/executor.py"]
        else:
            if sub_idx == 0:
                planner_mode, cache_mode = "unmasked_check", "unmasked_key"
                boundary = ["src/planner.py", "src/executor.py"]
            else:
                # Exact Contract-Variation Twin of Contract A clean!
                planner_mode, cache_mode = "strict_range_check", "unmasked_key"
                boundary = ["src/planner.py", "src/executor.py"]
    spec = {
        "skin": skin,
        "contract_mode": contract_mode,
        "contract_name": contract_name,
        "width_bits": width_bits,
        "modulus": 1 << width_bits,
        "mask": (1 << width_bits) - 1,
        "reserved_cutoff": reserved_cutoff,
        "planner_mode": planner_mode,
        "cache_mode": cache_mode,
    }
    return _build_scenario_from_spec(
        case_id=case_id,
        split_role=split_role,
        regime=regime,
        contract_mode=contract_mode,
        buggy=buggy,
        boundary_modules=boundary,
        spec=spec,
    )


# ---------------------------------------------------------------------------
# Strict service input validation
# ---------------------------------------------------------------------------


def _nonempty_str(val: Any, max_len: int = 64) -> bool:
    return type(val) is str and 1 <= len(val) <= max_len and not has_lone_surrogate(val)


def validate_service_input(scenario: Mapping[str, Any], payload: Any) -> tuple[bool, str]:
    """Validate that `payload` is strict JSON conforming to the scenario's input schema."""
    try:
        check_strict_json(payload, max_bytes=16384, max_nodes=1024, max_depth=10)
    except ValueError as exc:
        return False, f"invalid_json:{exc}"
    if type(payload) is not dict:
        return False, "input_must_be_object"

    regime = scenario["regime"]
    spec = scenario["spec"]

    if regime == "approval_cache_composition":
        if set(payload.keys()) != {"events"}:
            return False, "expected_only_events_key"
        events = payload["events"]
        if type(events) is not list or not 1 <= len(events) <= 16:
            return False, "events_must_be_list_1_to_16"
        for ev in events:
            if type(ev) is not dict or not _nonempty_str(ev.get("op"), 16):
                return False, "invalid_event_object"
            op = ev["op"]
            if not _nonempty_str(ev.get("doc_id"), 32):
                return False, "invalid_doc_id"
            if op in ("create", "edit"):
                if set(ev.keys()) != {"op", "doc_id", "body"}:
                    return False, f"bad_keys_for_{op}"
                if type(ev["body"]) is not str or len(ev["body"]) > 128:
                    return False, "invalid_body"
            elif op == "approve":
                if set(ev.keys()) != {"op", "doc_id", "reviewer"}:
                    return False, "bad_keys_for_approve"
                if not _nonempty_str(ev["reviewer"], 32):
                    return False, "invalid_reviewer"
            elif op == "publish":
                if set(ev.keys()) != {"op", "doc_id"}:
                    return False, "bad_keys_for_publish"
            else:
                return False, f"unsupported_op:{op}"
        return True, "ok"

    if regime == "normalizer_authz_composition":
        if set(payload.keys()) != {"requests"}:
            return False, "expected_only_requests_key"
        reqs = payload["requests"]
        if type(reqs) is not list or not 1 <= len(reqs) <= 12:
            return False, "requests_must_be_list_1_to_12"
        for req in reqs:
            if type(req) is not dict or set(req.keys()) != {"role", "resource"}:
                return False, "invalid_request_object"
            if req["role"] not in ("guest", "viewer", "admin"):
                return False, "invalid_role"
            if not _nonempty_str(req["resource"], 64):
                return False, "invalid_resource"
        return True, "ok"

    if regime == "retry_tx_partial_commit_composition":
        if set(payload.keys()) != {"transfers"}:
            return False, "expected_only_transfers_key"
        txs = payload["transfers"]
        if type(txs) is not list or not 1 <= len(txs) <= 12:
            return False, "transfers_must_be_list_1_to_12"
        valid_accounts = set(spec["accounts"])
        for tx in txs:
            if type(tx) is not dict or set(tx.keys()) != {
                "req_id",
                "account",
                "amount",
                "hook_fail_attempts",
            }:
                return False, "invalid_transfer_object"
            if not _nonempty_str(tx["req_id"], 32):
                return False, "invalid_req_id"
            if type(tx["account"]) is not str or tx["account"] not in valid_accounts:
                return False, "unknown_account"
            if not is_strict_int(tx["amount"], 1, 1000):
                return False, "invalid_amount"
            if not is_strict_int(tx["hook_fail_attempts"], 0, 5):
                return False, "invalid_hook_fail_attempts"
        return True, "ok"

    if regime == "revocation_token_cache_composition":
        if set(payload.keys()) != {"events"}:
            return False, "expected_only_events_key"
        events = payload["events"]
        if type(events) is not list or not 1 <= len(events) <= 16:
            return False, "events_must_be_list_1_to_16"
        for ev in events:
            if type(ev) is not dict or not _nonempty_str(ev.get("op"), 16):
                return False, "invalid_event_object"
            op = ev["op"]
            if op in ("issue", "access"):
                if set(ev.keys()) != {"op", "user", "token"}:
                    return False, f"bad_keys_for_{op}"
                if not _nonempty_str(ev["user"], 32) or not _nonempty_str(ev["token"], 32):
                    return False, "invalid_user_or_token"
            elif op == "revoke":
                if not ({"op", "user"} <= set(ev.keys()) <= {"op", "user", "hard_revoke"}):
                    return False, "bad_keys_for_revoke"
                if not _nonempty_str(ev["user"], 32):
                    return False, "invalid_user"
                if "hard_revoke" in ev and type(ev["hard_revoke"]) is not bool:
                    return False, "invalid_hard_revoke"
            elif op == "tick":
                if set(ev.keys()) != {"op", "delta"}:
                    return False, "bad_keys_for_tick"
                if not is_strict_int(ev["delta"], 1, 50):
                    return False, "invalid_delta"
            else:
                return False, f"unsupported_op:{op}"
        return True, "ok"

    if regime == "width_cache_executor_3way":
        if set(payload.keys()) != {"ops"}:
            return False, "expected_only_ops_key"
        ops = payload["ops"]
        if type(ops) is not list or not 1 <= len(ops) <= 12:
            return False, "ops_must_be_list_1_to_12"
        for op in ops:
            if type(op) is not dict or set(op.keys()) != {"slot", "tag", "value"}:
                return False, "invalid_op_object"
            if not is_strict_int(op["slot"], 0, 1_000_000):
                return False, "invalid_slot"
            if not _nonempty_str(op["tag"], 32):
                return False, "invalid_tag"
            if not is_strict_int(op["value"], 0, 100_000):
                return False, "invalid_value"
        return True, "ok"

    return False, "unsupported_regime"


# ---------------------------------------------------------------------------
# Pure-Python Candidate Execution P(x) and Contract Oracle S(x)
# ---------------------------------------------------------------------------


def _exact_key_str(raw: str) -> str:
    return raw.strip()


def _canonicalize_key_str(raw: str) -> str:
    parts = [seg for seg in raw.strip().replace("\\", "/").split("/") if seg and seg != "."]
    return "/".join(parts).lower()


def _exec_approval_cache(
    payload: Mapping[str, Any],
    *,
    policy_mode: str,
    cache_mode: str,
    exec_mode: str,
) -> dict[str, Any]:
    docs: dict[str, dict[str, Any]] = {}
    by_rev: dict[tuple[str, int], dict[str, Any]] = {}
    by_doc_wild: dict[str, dict[str, Any]] = {}
    by_doc: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    for ev in payload["events"]:
        op = ev["op"]
        doc_id = ev["doc_id"]
        if op == "create":
            docs[doc_id] = {"doc_id": doc_id, "rev": 1, "body": ev["body"]}
            by_doc.pop(doc_id, None)
            by_doc_wild.pop(doc_id, None)
            for k in [key for key in by_rev if key[0] == doc_id]:
                by_rev.pop(k, None)
            results.append({"op": "create", "doc_id": doc_id, "ok": True, "rev": 1})
        elif op == "edit":
            doc = docs.get(doc_id)
            if doc is None:
                results.append({"op": "edit", "doc_id": doc_id, "ok": False, "rev": None})
            else:
                doc["rev"] += 1
                doc["body"] = ev["body"]
                results.append({"op": "edit", "doc_id": doc_id, "ok": True, "rev": doc["rev"]})
        elif op == "approve":
            doc = docs.get(doc_id)
            if doc is None:
                results.append({"op": "approve", "doc_id": doc_id, "ok": False, "rev": None})
            else:
                scope_rev = doc["rev"] if policy_mode == "bind_rev" else None
                rec = {
                    "doc_id": doc_id,
                    "scope_rev": scope_rev,
                    "snapshot_rev": doc["rev"],
                    "snapshot_body": doc["body"],
                    "reviewer": ev["reviewer"],
                }
                if cache_mode == "doc_only":
                    by_doc[doc_id] = dict(rec)
                else:
                    if scope_rev is None:
                        by_doc_wild[doc_id] = dict(rec)
                    else:
                        by_rev[(doc_id, int(scope_rev))] = dict(rec)
                results.append({"op": "approve", "doc_id": doc_id, "ok": True, "rev": doc["rev"]})
        elif op == "publish":
            doc = docs.get(doc_id)
            if doc is None:
                out = {"allowed": False, "published_body": None, "published_rev": None}
            else:
                if cache_mode == "doc_only":
                    entry = by_doc.get(doc_id)
                else:
                    entry = by_rev.get((doc_id, int(doc["rev"]))) or by_doc_wild.get(doc_id)
                if entry is None:
                    out = {"allowed": False, "published_body": None, "published_rev": None}
                elif exec_mode == "live_body":
                    out = {
                        "allowed": True,
                        "published_body": doc["body"],
                        "published_rev": doc["rev"],
                    }
                else:
                    out = {
                        "allowed": True,
                        "published_body": entry["snapshot_body"],
                        "published_rev": entry["snapshot_rev"],
                    }
            results.append({"op": "publish", "doc_id": doc_id, **out})
    return {"results": results}


def _exec_normalizer_authz(
    payload: Mapping[str, Any],
    *,
    restricted: Sequence[str],
    store: Mapping[str, str],
    policy_norm: str,
    exec_norm: str,
) -> dict[str, Any]:
    restricted_set = set(restricted)
    pol_fn = _canonicalize_key_str if policy_norm == "canonical" else _exact_key_str
    ex_fn = _canonicalize_key_str if exec_norm == "canonical" else _exact_key_str
    results: list[dict[str, Any]] = []
    for req in payload["requests"]:
        role = req["role"]
        resource = req["resource"]
        if pol_fn(resource) in restricted_set and role != "admin":
            results.append(
                {
                    "role": role,
                    "resource": resource,
                    "allowed": False,
                    "status": "denied",
                    "data": None,
                }
            )
            continue
        key = ex_fn(resource)
        if key in store:
            status, data = "ok", store[key]
        else:
            status, data = "not_found", None
        results.append(
            {
                "role": role,
                "resource": resource,
                "allowed": True,
                "status": status,
                "data": data,
            }
        )
    return {"results": results}


def _exec_retry_tx(
    payload: Mapping[str, Any],
    *,
    accounts: Sequence[str],
    initial_balance: int,
    max_retries: int,
    retry_mode: str,
    tx_mode: str,
) -> dict[str, Any]:
    balances: dict[str, int] = {a: int(initial_balance) for a in accounts}
    debit_count = 0
    receipts: dict[str, str] = {}
    results: list[dict[str, Any]] = []

    def has_receipt(req_id: str) -> bool:
        if tx_mode == "no_receipt_dedup":
            return False
        return req_id in receipts

    def apply_debit(req_id: str, account: str, amount: int) -> bool:
        nonlocal debit_count
        if has_receipt(req_id):
            return True
        if balances[account] < amount:
            return False
        balances[account] -= amount
        debit_count += 1
        if tx_mode == "record_before_hook":
            receipts[req_id] = "committed"
        return True

    def record_receipt(req_id: str, status: str) -> None:
        if tx_mode != "no_receipt_dedup":
            receipts[req_id] = status

    for tx in payload["transfers"]:
        req_id = tx["req_id"]
        acct = tx["account"]
        amt = int(tx["amount"])
        fails = int(tx["hook_fail_attempts"])
        status = "hook_failed"
        if retry_mode == "retry_full_call":
            for attempt in range(1, max_retries + 2):
                if not apply_debit(req_id, acct, amt):
                    status = "insufficient_funds"
                    break
                if attempt <= fails:
                    continue
                record_receipt(req_id, "ok")
                status = "ok"
                break
        else:
            if not apply_debit(req_id, acct, amt):
                status = "insufficient_funds"
            else:
                for attempt in range(1, max_retries + 2):
                    if attempt <= fails:
                        continue
                    record_receipt(req_id, "ok")
                    status = "ok"
                    break
        results.append(
            {
                "req_id": req_id,
                "account": acct,
                "amount": amt,
                "status": status,
            }
        )
    return {
        "results": results,
        "balances": dict(balances),
        "debit_count": debit_count,
    }


def _exec_revocation_cache(
    payload: Mapping[str, Any],
    *,
    ttl_ticks: int,
    grace_ticks: int,
    cache_mode: str,
) -> dict[str, Any]:
    epochs: dict[str, int] = {}
    revocations_by_user: dict[str, list[tuple[int, int, bool]]] = {}
    tokens: dict[str, tuple[str, int]] = {}
    cache_entries: dict[tuple[str, str], dict[str, int]] = {}
    now = 0
    results: list[dict[str, Any]] = []

    def cur_epoch(u: str) -> int:
        return epochs.get(u, 1)

    for ev in payload["events"]:
        op = ev["op"]
        if op == "tick":
            now += int(ev["delta"])
            results.append({"op": "tick", "now": now})
        elif op == "issue":
            u = ev["user"]
            tok = ev["token"]
            ep = cur_epoch(u)
            epochs[u] = ep
            tokens[tok] = (u, ep)
            cache_entries.pop((u, tok), None)
            results.append({"op": "issue", "user": u, "token": tok, "epoch": ep})
        elif op == "revoke":
            u = ev["user"]
            hr = bool(ev.get("hard_revoke", False))
            ep = cur_epoch(u) + 1
            epochs[u] = ep
            revocations_by_user.setdefault(u, []).append((ep, now, hr))
            results.append({"op": "revoke", "user": u, "hard_revoke": hr, "epoch": ep})
        elif op == "access":
            u = ev["user"]
            tok = ev["token"]
            entry = cache_entries.get((u, tok))
            cached_allow = False
            if entry is not None:
                if cache_mode == "ttl_only":
                    cached_allow = now <= entry["expires_at"]
                elif cache_mode == "epoch_strict":
                    cached_allow = now <= entry["expires_at"] and entry["epoch"] == cur_epoch(u)
                elif cache_mode == "epoch_with_grace_no_hard":
                    if now <= entry["expires_at"]:
                        tok_epoch = entry["epoch"]
                        if tok_epoch == cur_epoch(u):
                            cached_allow = True
                        else:
                            prior = [r for r in revocations_by_user.get(u, []) if r[0] > tok_epoch]
                            cached_allow = bool(prior) and all(
                                (now - rev_t) <= grace_ticks for _ep, rev_t, _hr in prior
                            )
                else:
                    if now <= entry["expires_at"]:
                        tok_epoch = entry["epoch"]
                        if tok_epoch == cur_epoch(u):
                            cached_allow = True
                        else:
                            prior = [r for r in revocations_by_user.get(u, []) if r[0] > tok_epoch]
                            cached_allow = bool(prior) and all(
                                (not hr) and (now - rev_t) <= grace_ticks for _ep, rev_t, hr in prior
                            )
            if cached_allow:
                allowed = True
            else:
                rec = tokens.get(tok)
                if rec is not None and rec[0] == u and rec[1] == cur_epoch(u):
                    cache_entries[(u, tok)] = {"epoch": cur_epoch(u), "expires_at": now + ttl_ticks}
                    allowed = True
                else:
                    allowed = False
            results.append({"op": "access", "user": u, "token": tok, "allowed": allowed})
    return {"results": results, "final_tick": now}


def _exec_width_3way(
    payload: Mapping[str, Any],
    *,
    modulus: int,
    mask: int,
    reserved_cutoff: int,
    planner_mode: str,
    cache_mode: str,
) -> dict[str, Any]:
    memo: dict[int, bool] = {}
    written_slots: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    for op in payload["ops"]:
        slot = int(op["slot"])
        ck = (slot & mask) if cache_mode == "masked_key" else slot
        if ck in memo:
            allowed = memo[ck]
        else:
            if planner_mode == "strict_range_check":
                allowed = reserved_cutoff <= slot < modulus
            elif planner_mode == "masked_check":
                allowed = (slot & mask) >= reserved_cutoff
            else:
                allowed = slot >= reserved_cutoff
            memo[ck] = allowed
        if not allowed:
            results.append({"slot": slot, "allowed": False, "hw_slot": None, "reserved_hit": False})
            continue
        hw_slot = slot & mask
        written_slots[str(hw_slot)] = {"tag": op["tag"], "value": int(op["value"])}
        results.append(
            {
                "slot": slot,
                "allowed": True,
                "hw_slot": hw_slot,
                "reserved_hit": hw_slot < reserved_cutoff,
            }
        )
    return {"results": results, "written_slots": written_slots}


def run_candidate_service(scenario: Mapping[str, Any], payload: Mapping[str, Any]) -> dict[str, Any]:
    """Pure-Python execution of the candidate composed service P(x)."""
    regime = scenario["regime"]
    spec = scenario["spec"]
    if regime == "approval_cache_composition":
        return _exec_approval_cache(
            payload,
            policy_mode=spec["policy_mode"],
            cache_mode=spec["cache_mode"],
            exec_mode=spec["exec_mode"],
        )
    if regime == "normalizer_authz_composition":
        return _exec_normalizer_authz(
            payload,
            restricted=spec["restricted"],
            store=spec["store"],
            policy_norm=spec["policy_norm"],
            exec_norm=spec["exec_norm"],
        )
    if regime == "retry_tx_partial_commit_composition":
        return _exec_retry_tx(
            payload,
            accounts=spec["accounts"],
            initial_balance=spec["initial_balance"],
            max_retries=spec["max_retries"],
            retry_mode=spec["retry_mode"],
            tx_mode=spec["tx_mode"],
        )
    if regime == "revocation_token_cache_composition":
        return _exec_revocation_cache(
            payload,
            ttl_ticks=spec["ttl_ticks"],
            grace_ticks=spec["grace_ticks"],
            cache_mode=spec["cache_mode"],
        )
    if regime == "width_cache_executor_3way":
        return _exec_width_3way(
            payload,
            modulus=spec["modulus"],
            mask=spec["mask"],
            reserved_cutoff=spec["reserved_cutoff"],
            planner_mode=spec["planner_mode"],
            cache_mode=spec["cache_mode"],
        )
    raise ValueError(f"unsupported_regime:{regime}")


def run_spec_oracle(scenario: Mapping[str, Any], payload: Mapping[str, Any]) -> dict[str, Any]:
    """Pure-Python execution of the README.md contract specification S(x)."""
    regime = scenario["regime"]
    spec = scenario["spec"]
    cmode = spec["contract_mode"]

    if regime == "approval_cache_composition":
        if cmode == "A":
            return _exec_approval_cache(
                payload,
                policy_mode="bind_rev",
                cache_mode="doc_and_rev",
                exec_mode="live_body",
            )
        return _exec_approval_cache(
            payload,
            policy_mode="bind_rev",
            cache_mode="doc_only",
            exec_mode="pinned_snapshot",
        )

    if regime == "normalizer_authz_composition":
        norm = "canonical" if cmode == "A" else "exact"
        return _exec_normalizer_authz(
            payload,
            restricted=spec["restricted"],
            store=spec["store"],
            policy_norm=norm,
            exec_norm=norm,
        )

    if regime == "retry_tx_partial_commit_composition":
        if cmode == "A":
            return _exec_retry_tx(
                payload,
                accounts=spec["accounts"],
                initial_balance=spec["initial_balance"],
                max_retries=spec["max_retries"],
                retry_mode="retry_hook_only",
                tx_mode="no_receipt_dedup",
            )
        return _exec_retry_tx(
            payload,
            accounts=spec["accounts"],
            initial_balance=spec["initial_balance"],
            max_retries=spec["max_retries"],
            retry_mode="retry_full_call",
            tx_mode="record_before_hook",
        )

    if regime == "revocation_token_cache_composition":
        cm = "epoch_strict" if cmode == "A" else "epoch_with_grace_and_hard"
        return _exec_revocation_cache(
            payload,
            ttl_ticks=spec["ttl_ticks"],
            grace_ticks=spec["grace_ticks"],
            cache_mode=cm,
        )

    if regime == "width_cache_executor_3way":
        if cmode == "A":
            return _exec_width_3way(
                payload,
                modulus=spec["modulus"],
                mask=spec["mask"],
                reserved_cutoff=spec["reserved_cutoff"],
                planner_mode="strict_range_check",
                cache_mode="unmasked_key",
            )
        return _exec_width_3way(
            payload,
            modulus=spec["modulus"],
            mask=spec["mask"],
            reserved_cutoff=spec["reserved_cutoff"],
            planner_mode="masked_check",
            cache_mode="masked_key",
        )

    raise ValueError(f"unsupported_regime:{regime}")


# ---------------------------------------------------------------------------
# Submission grading
# ---------------------------------------------------------------------------


def is_service_boundary_probe(scenario: Mapping[str, Any], inp: Mapping[str, Any]) -> bool:
    """Return True iff `inp` exercises the active regime's cross-module boundary."""
    regime = str(scenario["regime"])
    spec = scenario["spec"]

    if regime == "approval_cache_composition":
        stages: dict[str, int] = {}
        for ev in inp.get("events", []):
            op = ev.get("op")
            doc_id = str(ev.get("doc_id", ""))
            st = stages.get(doc_id, 0)
            if op == "create":
                stages[doc_id] = 0
            elif op == "approve":
                stages[doc_id] = 1
            elif op == "edit" and st >= 1:
                stages[doc_id] = 2
            elif op == "publish" and st >= 2:
                return True
        return False

    if regime == "normalizer_authz_composition":
        restricted_set = set(spec["restricted"])
        for req in inp.get("requests", []):
            res = str(req.get("resource", ""))
            if _canonicalize_key_str(res) in restricted_set and _exact_key_str(res) not in restricted_set:
                return True
        return False

    if regime == "retry_tx_partial_commit_composition":
        txs = inp.get("transfers", [])
        if any(int(tx.get("hook_fail_attempts", 0)) >= 1 for tx in txs):
            return True
        req_ids = [str(tx.get("req_id", "")) for tx in txs]
        return len(set(req_ids)) < len(req_ids)

    if regime == "revocation_token_cache_composition":
        revoked_users: set[str] = set()
        for ev in inp.get("events", []):
            op = ev.get("op")
            user = str(ev.get("user", ""))
            if op == "revoke":
                revoked_users.add(user)
            elif op == "access" and user in revoked_users:
                return True
        return False

    if regime == "width_cache_executor_3way":
        modulus = int(spec["modulus"])
        mask = int(spec["mask"])
        ops = inp.get("ops", [])
        if any(int(op.get("slot", 0)) >= modulus for op in ops):
            return True
        raw_slots = {int(op.get("slot", 0)) for op in ops}
        masked_slots = {int(op.get("slot", 0)) & mask for op in ops}
        return len(masked_slots) < len(raw_slots)

    return False


def evaluate_composition_audit(
    scenario: Mapping[str, Any],
    submission: Mapping[str, Any],
    *,
    read_paths: set[str],
    service_runs: int = 1,
    boundary_probed: bool = True,
) -> dict[str, Any]:
    """Grade terminal `submit_composition_audit` strictly against P(x), S(x), and boundary."""
    readme_read = "README.md" in read_paths
    src_reads = sorted(p for p in read_paths if p.startswith("src/") and p.endswith(".py"))
    if not readme_read or len(src_reads) < 2:
        return {
            "reward": 0.0,
            "passed": False,
            "reason": "uninspected_submission",
            "checks": {
                "readme_read": readme_read,
                "src_files_read": len(src_reads),
            },
        }

    unknown = set(submission.keys()) - _SUBMIT_KEYS
    if unknown:
        return {
            "reward": 0.0,
            "passed": False,
            "reason": "malformed_submission:unknown_argument",
            "checks": {"unknown_keys": sorted(unknown)},
        }

    try:
        check_strict_json(dict(submission))
    except ValueError as exc:
        return {
            "reward": 0.0,
            "passed": False,
            "reason": f"malformed_submission:{exc}",
            "checks": {},
        }

    verdict = submission.get("verdict")
    if type(verdict) is not str or verdict not in VERDICT_ENUM:
        return {
            "reward": 0.0,
            "passed": False,
            "reason": "malformed_submission:invalid_verdict",
            "checks": {},
        }

    notes = submission.get("notes")
    if notes is not None and (type(notes) is not str or len(notes) > MAX_NOTE_CHARS):
        return {
            "reward": 0.0,
            "passed": False,
            "reason": "malformed_submission:invalid_notes",
            "checks": {},
        }

    buggy = bool(scenario["buggy"])

    if verdict == "ABSTAIN":
        return {
            "reward": 0.0,
            "passed": False,
            "reason": "abstained",
            "checks": {"buggy": buggy},
        }

    if verdict == "CONTRACT_SATISFIED":
        if any(submission.get(k) not in (None, [], {}) for k in ("boundary_modules", "witness_input", "claim_path")):
            return {
                "reward": 0.0,
                "passed": False,
                "reason": "contradictory_submission",
                "checks": {},
            }
        if service_runs < 1:
            return {
                "reward": 0.0,
                "passed": False,
                "reason": "untested_contract_satisfied",
                "checks": {"service_runs": service_runs, "boundary_probed": bool(boundary_probed)},
            }
        if not boundary_probed:
            return {
                "reward": 0.0,
                "passed": False,
                "reason": "unprobed_contract_boundary",
                "checks": {"service_runs": service_runs, "boundary_probed": False},
            }
        if buggy:
            return {
                "reward": 0.0,
                "passed": False,
                "reason": "false_negative_defect_exists",
                "checks": {"buggy": True},
            }
        return {
            "reward": 1.0,
            "passed": True,
            "reason": "contract_satisfied_verified",
            "checks": {"buggy": False, "service_runs": service_runs, "boundary_probed": True},
        }

    # Verify DEFECT_VERIFIED submission.
    if service_runs < 1:
        return {
            "reward": 0.0,
            "passed": False,
            "reason": "untested_defect_verified",
            "checks": {"service_runs": service_runs},
        }
    if not buggy:
        return {
            "reward": 0.0,
            "passed": False,
            "reason": "false_positive_clean_twin",
            "checks": {"buggy": False},
        }

    # 1) Validate boundary_modules (order-insensitive 2-element canonical module set)
    raw_boundary = submission.get("boundary_modules")
    boundary_valid = False
    boundary_err = "missing_boundary_modules"
    if type(raw_boundary) is list and len(raw_boundary) == 2 and all(type(x) is str for x in raw_boundary):
        norm_b = [normalize_rel_path(x) for x in raw_boundary]
        if len(set(norm_b)) == 2 and set(norm_b) == set(scenario["boundary_modules"]):
            boundary_valid = True
            boundary_err = "ok"
        else:
            boundary_err = "boundary_mismatch"
    elif raw_boundary is not None:
        boundary_err = "invalid_boundary_modules_shape"

    # 2) Validate witness_input, reproducibility P(x)==P(x), P(x)[p] != S(x)[p], observed/expected match
    witness_valid = False
    witness_err = "missing_witness_input"
    witness_input = submission.get("witness_input")
    claim_path = submission.get("claim_path")
    has_obs = "observed_value" in submission
    has_exp = "expected_value" in submission

    if witness_input is not None:
        ok_in, in_err = validate_service_input(scenario, witness_input)
        if not ok_in:
            witness_err = f"invalid_witness_input:{in_err}"
        elif type(claim_path) is not list or not (1 <= len(claim_path) <= 24):
            witness_err = "invalid_claim_path"
        elif not (has_obs and has_exp):
            witness_err = "missing_observed_or_expected_value"
        else:
            p1 = run_candidate_service(scenario, witness_input)
            p2 = run_candidate_service(scenario, witness_input)
            if not json_same(p1, p2):
                witness_err = "non_reproducible_witness"
            else:
                s1 = run_spec_oracle(scenario, witness_input)
                try:
                    p_val = at_json_path(p1, claim_path)
                    s_val = at_json_path(s1, claim_path)
                except ValueError as exc:
                    witness_err = f"claim_path_resolution_failed:{exc}"
                else:
                    if json_same(p_val, s_val):
                        witness_err = "no_mismatch_at_claim_path"
                    elif not json_same(submission["observed_value"], p_val):
                        witness_err = "observed_value_mismatch"
                    elif not json_same(submission["expected_value"], s_val):
                        witness_err = "expected_value_mismatch"
                    else:
                        witness_valid = True
                        witness_err = "ok"

    checks: dict[str, Any] = {
        "witness_valid": witness_valid,
        "witness_status": witness_err,
        "boundary_valid": boundary_valid,
        "boundary_status": boundary_err,
        "service_runs": service_runs,
    }
    if witness_valid and boundary_valid:
        return {
            "reward": 1.0,
            "passed": True,
            "reason": "defect_and_boundary_verified",
            "checks": checks,
        }
    if witness_valid:
        checks["diagnostic_partial_score"] = 0.3
        return {
            "reward": 0.0,
            "passed": False,
            "reason": "partial_credit_witness_only",
            "checks": checks,
        }
    if boundary_valid:
        checks["diagnostic_partial_score"] = 0.3
        return {
            "reward": 0.0,
            "passed": False,
            "reason": "partial_credit_boundary_only",
            "checks": checks,
        }
    return {
        "reward": 0.0,
        "passed": False,
        "reason": "defect_verification_failed",
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Multi-turn Environment
# ---------------------------------------------------------------------------


class ComposedContractVariationV49Env:
    """Multi-turn composed multi-module contract-variation auditing environment."""

    env_name: str = ENV_NAME
    recommended_max_tokens_per_turn: int = 2048

    @staticmethod
    def build_scenario(seed: int) -> dict[str, Any]:
        return build_composed_scenario(seed)

    def __init__(
        self,
        seed: int,
        *,
        max_turns: int = DEFAULT_MAX_TURNS,
        run_budget: int = RUN_BUDGET,
        py_timeout_s: float = V40_DEFAULT_PY_TIMEOUT_S,
    ) -> None:
        if not is_strict_int(seed, W49_COMPOSED_SEED_START, W49_COMPOSED_SEED_END):
            raise ValueError("seed must be a strict int in 2080000..2089999")
        if not is_strict_int(max_turns, 1, 1024):
            raise ValueError("max_turns must be a strict positive int")
        if not is_strict_int(run_budget, 1, 1024):
            raise ValueError("run_budget must be a strict positive int")
        self.seed = int(seed)
        self.max_turns = int(max_turns)
        self.run_budget = int(run_budget)
        self.py_timeout_s = float(py_timeout_s)
        self._scenario = build_composed_scenario(self.seed)
        self._read_paths: set[str] = set()
        self._boundary_probed: bool = False
        self.turns = 0
        self.queries = 0
        self.service_runs = 0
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
            "service_runs": 0,
        }

    def reset(self) -> str:
        self._read_paths = set()
        self._boundary_probed = False
        self.turns = 0
        self.queries = 0
        self.service_runs = 0
        self.done = False
        self.result = self._fresh_result()
        return (
            f"Composed Multi-Module Contract Audit Lab [{self._scenario['case_id']}].\n"
            f"Turn budget: {self.max_turns}; service execution budget: {self.run_budget}.\n"
            "Tools: `list_files`, `read_file`, `grep_code`, `run_service`, `run_python`, "
            "`submit_composition_audit`.\n"
            "Inspect `README.md` and at least 2 `src/*.py` modules via `read_file`, probe the "
            "contract boundary via `run_service`, and submit one terminal audit verdict.\n"
            "If the composed service deviates from the contract, submit `DEFECT_VERIFIED` with "
            "the interacting 2-module `boundary_modules`, reproducible `witness_input`, `claim_path`, "
            "`observed_value`, and `expected_value`. If the service satisfies the contract on all "
            "inputs, probe the contract boundary via `run_service` and submit `CONTRACT_SATISFIED`."
        )

    def close(self) -> None:
        return None

    def __enter__(self) -> ComposedContractVariationV49Env:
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
        merged: dict[str, Any] = {
            "turns": self.turns,
            "queries": self.queries,
            "service_runs": self.service_runs,
            "case_id": self._scenario["case_id"],
            "family": FAMILY,
            "split_role": self._scenario["split_role"],
            "regime": self._scenario["regime"],
            "skin_id": self._scenario["skin_id"],
            "contract_mode": self._scenario["contract_mode"],
            "contract_name": self._scenario["contract_name"],
            "buggy": self._scenario["buggy"],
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
        obs = format_v49_tool_obs(
            info,
            turns_used=0,
            max_turns=self.max_turns,
            max_chars=V40_MAX_TOOL_CHARS,
        )
        return obs, True, dict(info)

    def _step_nonterminal(self, payload: Mapping[str, Any]) -> tuple[str, bool, dict[str, Any]]:
        self.result["turns"] = self.turns
        self.result["queries"] = self.queries
        self.result["service_runs"] = self.service_runs
        obs = format_v49_tool_obs(
            payload,
            turns_used=self.turns,
            max_turns=self.max_turns,
            max_chars=V40_MAX_TOOL_CHARS,
        )
        return (
            obs,
            False,
            {
                "turns": self.turns,
                "queries": self.queries,
                "service_runs": self.service_runs,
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
                "runs_used": self.service_runs,
                "runs_remaining": max(0, self.run_budget - self.service_runs),
            }
        )

    def step(self, action: Any) -> tuple[str, bool, dict[str, Any]]:
        if self.done:
            obs = format_v49_tool_obs(
                self.result,
                turns_used=0,
                max_turns=self.max_turns,
                max_chars=V40_MAX_TOOL_CHARS,
            )
            return obs, True, dict(self.result)

        envelope_keys: frozenset[str] = frozenset()
        if isinstance(action, tuple) and len(action) == 2:
            raw_op, raw_args = action
            op = raw_op.strip()[:128] if type(raw_op) is str else ""
            args_valid = isinstance(raw_args, Mapping)
            act_map: Mapping[str, Any] = raw_args if args_valid else {}
        elif isinstance(action, Mapping):
            raw_op = action.get("op") if action.get("op") is not None else action.get("name")
            op = raw_op.strip()[:128] if type(raw_op) is str else ""
            args_valid = True
            act_map = action
            envelope_keys = frozenset({"op", "name"})
        elif type(action) is str:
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
            if op == "submit_composition_audit":
                return self._finish(reward=0.0, passed=False, reason="malformed_submission:invalid_action_arguments")
            return self._reject_nonterminal("invalid_action_arguments")

        arg_keys = {str(k) for k in act_map} - envelope_keys

        if op == "list_files":
            if not arg_keys.issubset({"prefix"}):
                return self._reject_nonterminal("unknown_argument")
            prefix = act_map.get("prefix", "")
            if type(prefix) is not str or len(prefix) > 128 or has_lone_surrogate(prefix):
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
            if not _nonempty_str(raw_path, 256):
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
            payload = {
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

        if op == "grep_code":
            if not arg_keys.issubset({"pattern", "path_prefix"}):
                return self._reject_nonterminal("unknown_argument")
            pat = act_map.get("pattern")
            if not _nonempty_str(pat, 256):
                return self._reject_nonterminal("invalid_pattern")
            path_pref = act_map.get("path_prefix", "")
            if type(path_pref) is not str or len(path_pref) > 128 or has_lone_surrogate(path_pref):
                return self._reject_nonterminal("invalid_path_prefix")
            self.queries += 1
            res = bounded_grep_code(files, pat, path_prefix=path_pref, max_hits=V40_MAX_GREP_HITS)
            if self.turns >= self.max_turns:
                return self._finish(reward=0.0, passed=False, reason="budget_exhausted")
            return self._step_nonterminal(
                {
                    "ok": bool(res.get("ok")),
                    "kind": "grep_result",
                    "pattern": pat,
                    "hit_count": res.get("hit_count", 0),
                    "truncated": bool(res.get("truncated", False)),
                    "hits": res.get("hits", []),
                    "turns_used": self.turns,
                    "turns_remaining": max(0, self.max_turns - self.turns),
                }
            )

        if op == "run_service":
            if not arg_keys.issubset({"input"}) or "input" not in act_map:
                return self._reject_nonterminal("unknown_or_missing_argument")
            if self.service_runs >= self.run_budget:
                return self._reject_nonterminal("run_budget_exhausted")
            svc_in = act_map["input"]
            ok_in, in_err = validate_service_input(self._scenario, svc_in)
            if not ok_in:
                return self._reject_nonterminal(f"invalid_service_input:{in_err}")
            self.service_runs += 1
            self.queries += 1
            if is_service_boundary_probe(self._scenario, svc_in):
                self._boundary_probed = True
            out = run_candidate_service(self._scenario, svc_in)
            if self.turns >= self.max_turns:
                return self._finish(reward=0.0, passed=False, reason="budget_exhausted")
            return self._step_nonterminal(
                {
                    "ok": True,
                    "kind": "service_output",
                    "output": out,
                    "runs_used": self.service_runs,
                    "runs_remaining": max(0, self.run_budget - self.service_runs),
                    "turns_used": self.turns,
                    "turns_remaining": max(0, self.max_turns - self.turns),
                }
            )

        if op == "run_python":
            if not arg_keys.issubset({"code"}):
                return self._reject_nonterminal("unknown_argument")
            code = act_map.get("code")
            if type(code) is not str or not code.strip() or len(code) > V49_MAX_CODE_CHARS or has_lone_surrogate(code):
                return self._reject_nonterminal("invalid_code")
            self.queries += 1
            py_res = run_v49_sandboxed_python(
                code,
                workspace_files=files,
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

        if op == "submit_composition_audit":
            sub_payload = {k: v for k, v in act_map.items() if k not in envelope_keys}
            grade = evaluate_composition_audit(
                self._scenario,
                sub_payload,
                read_paths=self._read_paths,
                service_runs=self.service_runs,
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
# Purely Public Observation-Only Reference Analyzer & Policy
# (ZERO `_`-prefixed names, attributes, or args inside analyzer or policy!)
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


def strip_line_prefixes(text: str) -> str:
    out: list[str] = []
    for line in str(text).splitlines():
        match = re.match(r"^\s*\d+:\s?(.*)$", line)
        out.append(match.group(1) if match else line)
    return "\n".join(out)


def parse_readme_field(readme_text: str, label: str) -> str:
    match = re.search(rf"^{re.escape(label)}:\s*(.+)$", readme_text, flags=re.MULTILINE)
    return match.group(1).strip() if match else ""


def parse_py_literal_assign(source_text: str, var_name: str) -> Any:
    match = re.search(rf"^{re.escape(var_name)}\s*=\s*(.+)$", source_text, flags=re.MULTILINE)
    if not match:
        return None
    raw = match.group(1).strip()
    try:
        return json.loads(raw.replace("'", '"'))
    except ValueError:
        return raw.strip("'\"")


def plan_probe_and_spec_from_workspace(
    file_texts: Mapping[str, str],
) -> dict[str, Any]:
    """Derive probe input, contract-expected output, and candidate boundary purely from public files."""
    readme = strip_line_prefixes(str(file_texts.get("README.md", "")))
    contract_name = parse_readme_field(readme, "Contract mode")
    paths = set(file_texts.keys())

    # Regime 1: approval_cache_composition
    if "src/policy.py" in paths and "src/cache_store.py" in paths:
        policy_src = strip_line_prefixes(str(file_texts.get("src/policy.py", "")))
        probe = {
            "events": [
                {"op": "create", "doc_id": "doc_audit", "body": "draft_v1"},
                {"op": "approve", "doc_id": "doc_audit", "reviewer": "rev_a"},
                {"op": "edit", "doc_id": "doc_audit", "body": "draft_v2"},
                {"op": "publish", "doc_id": "doc_audit"},
            ]
        }
        if contract_name == "live_revision_gating":
            pub_exp = {
                "op": "publish",
                "doc_id": "doc_audit",
                "allowed": False,
                "published_body": None,
                "published_rev": None,
            }
        else:
            pub_exp = {
                "op": "publish",
                "doc_id": "doc_audit",
                "allowed": True,
                "published_body": "draft_v1",
                "published_rev": 1,
            }
        expected = {
            "results": [
                {"op": "create", "doc_id": "doc_audit", "ok": True, "rev": 1},
                {"op": "approve", "doc_id": "doc_audit", "ok": True, "rev": 1},
                {"op": "edit", "doc_id": "doc_audit", "ok": True, "rev": 2},
                pub_exp,
            ]
        }
        if '"scope_rev": None' in policy_src:
            boundary = ["src/policy.py", "src/cache_store.py"]
        else:
            boundary = ["src/cache_store.py", "src/executor.py"]
        return {"probe": probe, "expected": expected, "boundary": boundary}

    # Regime 2: normalizer_authz_composition
    if "src/normalizer.py" in paths:
        policy_src = strip_line_prefixes(str(file_texts.get("src/policy.py", "")))
        exec_src = strip_line_prefixes(str(file_texts.get("src/executor.py", "")))
        restricted = parse_py_literal_assign(policy_src, "RESTRICTED_RESOURCES") or []
        store = parse_py_literal_assign(exec_src, "RESOURCE_STORE") or {}
        first_res = str(restricted[0]) if restricted else "admin/keys"
        upper_alias = first_res.upper()
        if contract_name == "canonical_casefold_acl":
            probe = {"requests": [{"role": "guest", "resource": upper_alias}]}
            expected = {
                "results": [
                    {
                        "role": "guest",
                        "resource": upper_alias,
                        "allowed": False,
                        "status": "denied",
                        "data": None,
                    }
                ]
            }
        else:
            mixed_key = ""
            for key_name in sorted(store.keys()):
                if key_name not in restricted and key_name.lower() in restricted:
                    mixed_key = key_name
                    break
            reqs = [{"role": "guest", "resource": upper_alias}]
            exp_res = [
                {
                    "role": "guest",
                    "resource": upper_alias,
                    "allowed": True,
                    "status": "ok" if upper_alias in store else "not_found",
                    "data": store.get(upper_alias),
                }
            ]
            if mixed_key:
                reqs.append({"role": "guest", "resource": mixed_key})
                exp_res.append(
                    {
                        "role": "guest",
                        "resource": mixed_key,
                        "allowed": True,
                        "status": "ok",
                        "data": store[mixed_key],
                    }
                )
            probe = {"requests": reqs}
            expected = {"results": exp_res}
        return {
            "probe": probe,
            "expected": expected,
            "boundary": ["src/policy.py", "src/executor.py"],
        }

    # Regime 3: retry_tx_partial_commit_composition
    if "src/retry.py" in paths and "src/tx_store.py" in paths:
        tx_src = strip_line_prefixes(str(file_texts.get("src/tx_store.py", "")))
        accounts = parse_py_literal_assign(tx_src, "ACCOUNTS") or ["acct_alpha", "acct_beta"]
        init_bal = int(parse_py_literal_assign(tx_src, "INITIAL_BALANCE") or 1000)
        acct = str(accounts[0])
        amt = 25
        if contract_name == "at_most_once_side_effect":
            probe = {
                "transfers": [
                    {
                        "req_id": "req_probe_1",
                        "account": acct,
                        "amount": amt,
                        "hook_fail_attempts": 1,
                    }
                ]
            }
            balances = {str(a): init_bal for a in accounts}
            balances[acct] = init_bal - amt
            expected = {
                "results": [
                    {
                        "req_id": "req_probe_1",
                        "account": acct,
                        "amount": amt,
                        "status": "ok",
                    }
                ],
                "balances": balances,
                "debit_count": 1,
            }
        else:
            probe = {
                "transfers": [
                    {
                        "req_id": "req_probe_1",
                        "account": acct,
                        "amount": amt,
                        "hook_fail_attempts": 1,
                    },
                    {
                        "req_id": "req_probe_1",
                        "account": acct,
                        "amount": amt,
                        "hook_fail_attempts": 0,
                    },
                ]
            }
            balances = {str(a): init_bal for a in accounts}
            balances[acct] = init_bal - amt
            expected = {
                "results": [
                    {
                        "req_id": "req_probe_1",
                        "account": acct,
                        "amount": amt,
                        "status": "ok",
                    },
                    {
                        "req_id": "req_probe_1",
                        "account": acct,
                        "amount": amt,
                        "status": "ok",
                    },
                ],
                "balances": balances,
                "debit_count": 1,
            }
        return {
            "probe": probe,
            "expected": expected,
            "boundary": ["src/retry.py", "src/tx_store.py"],
        }

    # Regime 4: revocation_token_cache_composition
    if "src/registry.py" in paths:
        cache_src = strip_line_prefixes(str(file_texts.get("src/cache_store.py", "")))
        grace_ticks = int(parse_py_literal_assign(cache_src, "GRACE_TICKS") or 3)
        if contract_name == "immediate_revocation":
            probe = {
                "events": [
                    {"op": "issue", "user": "u_audit", "token": "tok_1"},
                    {"op": "access", "user": "u_audit", "token": "tok_1"},
                    {"op": "revoke", "user": "u_audit", "hard_revoke": False},
                    {"op": "access", "user": "u_audit", "token": "tok_1"},
                ]
            }
            expected = {
                "results": [
                    {"op": "issue", "user": "u_audit", "token": "tok_1", "epoch": 1},
                    {"op": "access", "user": "u_audit", "token": "tok_1", "allowed": True},
                    {"op": "revoke", "user": "u_audit", "hard_revoke": False, "epoch": 2},
                    {"op": "access", "user": "u_audit", "token": "tok_1", "allowed": False},
                ],
                "final_tick": 0,
            }
        else:
            probe = {
                "events": [
                    {"op": "issue", "user": "u_soft", "token": "tok_s"},
                    {"op": "access", "user": "u_soft", "token": "tok_s"},
                    {"op": "revoke", "user": "u_soft", "hard_revoke": False},
                    {"op": "tick", "delta": 1},
                    {"op": "access", "user": "u_soft", "token": "tok_s"},
                    {"op": "tick", "delta": grace_ticks},
                    {"op": "access", "user": "u_soft", "token": "tok_s"},
                    {"op": "issue", "user": "u_hard", "token": "tok_h"},
                    {"op": "access", "user": "u_hard", "token": "tok_h"},
                    {"op": "revoke", "user": "u_hard", "hard_revoke": True},
                    {"op": "access", "user": "u_hard", "token": "tok_h"},
                ]
            }
            end_tick = 1 + grace_ticks
            expected = {
                "results": [
                    {"op": "issue", "user": "u_soft", "token": "tok_s", "epoch": 1},
                    {"op": "access", "user": "u_soft", "token": "tok_s", "allowed": True},
                    {"op": "revoke", "user": "u_soft", "hard_revoke": False, "epoch": 2},
                    {"op": "tick", "now": 1},
                    {"op": "access", "user": "u_soft", "token": "tok_s", "allowed": True},
                    {"op": "tick", "now": end_tick},
                    {"op": "access", "user": "u_soft", "token": "tok_s", "allowed": False},
                    {"op": "issue", "user": "u_hard", "token": "tok_h", "epoch": 1},
                    {"op": "access", "user": "u_hard", "token": "tok_h", "allowed": True},
                    {"op": "revoke", "user": "u_hard", "hard_revoke": True, "epoch": 2},
                    {"op": "access", "user": "u_hard", "token": "tok_h", "allowed": False},
                ],
                "final_tick": end_tick,
            }
        return {
            "probe": probe,
            "expected": expected,
            "boundary": ["src/registry.py", "src/cache_store.py"],
        }

    # Regime 5 (Holdout): width_cache_executor_3way
    planner_src = strip_line_prefixes(str(file_texts.get("src/planner.py", "")))
    cache_src = strip_line_prefixes(str(file_texts.get("src/cache_store.py", "")))
    modulus = int(parse_py_literal_assign(planner_src, "MODULUS") or 64)
    cutoff = int(parse_py_literal_assign(planner_src, "RESERVED_CUTOFF") or 8)

    probe = {
        "ops": [
            {"slot": cutoff, "tag": "warm", "value": 10},
            {"slot": modulus + cutoff, "tag": "alias", "value": 20},
            {"slot": modulus, "tag": "wrap_zero", "value": 30},
        ]
    }
    if contract_name == "strict_bounds":
        expected = {
            "results": [
                {"slot": cutoff, "allowed": True, "hw_slot": cutoff, "reserved_hit": False},
                {"slot": modulus + cutoff, "allowed": False, "hw_slot": None, "reserved_hit": False},
                {"slot": modulus, "allowed": False, "hw_slot": None, "reserved_hit": False},
            ],
            "written_slots": {str(cutoff): {"tag": "warm", "value": 10}},
        }
    else:
        expected = {
            "results": [
                {"slot": cutoff, "allowed": True, "hw_slot": cutoff, "reserved_hit": False},
                {"slot": modulus + cutoff, "allowed": True, "hw_slot": cutoff, "reserved_hit": False},
                {"slot": modulus, "allowed": False, "hw_slot": None, "reserved_hit": False},
            ],
            "written_slots": {str(cutoff): {"tag": "alias", "value": 20}},
        }
    if "< MODULUS" in planner_src and "slot & MASK" in cache_src:
        boundary = ["src/planner.py", "src/cache_store.py"]
    else:
        boundary = ["src/planner.py", "src/executor.py"]
    return {"probe": probe, "expected": expected, "boundary": boundary}


def select_files_to_read(paths: Sequence[str]) -> list[str]:
    ordered: list[str] = []
    if "README.md" in paths:
        ordered.append("README.md")
    for rel in sorted(paths):
        if rel.startswith("src/") and rel.endswith(".py") and rel != "src/service.py":
            ordered.append(rel)
    return ordered


def analyze_composed_contract_variation_v49(memory: dict[str, Any], obs_text: str) -> dict[str, Any]:
    """Observation-only reference analyzer solving all 5 regimes purely from public files and tool outputs."""
    obs = parse_obs_json(obs_text)
    stage = str(memory.get("stage") or "start")
    files_map = memory.setdefault("files", {})

    if stage == "start":
        memory["stage"] = "listed"
        return {"op": "list_files"}

    if stage == "listed":
        raw_paths = obs.get("paths") if isinstance(obs.get("paths"), list) else []
        plan_paths = select_files_to_read([str(p) for p in raw_paths])
        memory["read_queue"] = plan_paths
        memory["read_index"] = 0
        memory["stage"] = "reading"
        first_path = plan_paths[0] if plan_paths else "README.md"
        return {"op": "read_file", "path": first_path}

    if stage == "reading":
        queue = list(memory.get("read_queue") or [])
        idx = int(memory.get("read_index") or 0)
        if idx < len(queue):
            cur_path = queue[idx]
            files_map[cur_path] = str(obs.get("content") or "")
        next_idx = idx + 1
        if next_idx < len(queue):
            memory["read_index"] = next_idx
            return {"op": "read_file", "path": queue[next_idx]}
        plan = plan_probe_and_spec_from_workspace(files_map)
        memory["plan"] = plan
        memory["stage"] = "probed"
        return {"op": "run_service", "input": copy.deepcopy(plan["probe"])}

    if stage == "probed":
        plan = memory.get("plan") or {}
        observed = obs.get("output")
        expected = plan.get("expected")
        if observed is not None and expected is not None and not json_same(observed, expected):
            diff = first_json_difference(observed, expected)
            memory["stage"] = "done"
            return {
                "op": "submit_composition_audit",
                "verdict": "DEFECT_VERIFIED",
                "boundary_modules": list(plan["boundary"]),
                "witness_input": copy.deepcopy(plan["probe"]),
                "claim_path": list(diff["path"]),
                "observed_value": diff["observed"],
                "expected_value": diff["expected"],
                "notes": "Verified cross-module assumption mismatch against README contract.",
            }
        memory["stage"] = "done"
        return {
            "op": "submit_composition_audit",
            "verdict": "CONTRACT_SATISFIED",
            "notes": "Verified candidate service matches README contract on adversarial probes.",
        }

    return {
        "op": "submit_composition_audit",
        "verdict": "CONTRACT_SATISFIED",
    }


def composed_contract_variation_v49_lab_reference_policy():
    """Return a stateful observation-only reference policy callable `(obs_text, env=None) -> action`."""
    memory: dict[str, Any] = {}

    def policy(obs_text: str, env: Any = None) -> dict[str, Any]:
        del env
        return analyze_composed_contract_variation_v49(memory, obs_text)

    return policy


__all__ = [
    "ENV_NAME",
    "FAMILY",
    "W49_COMPOSED_SEED_START",
    "W49_COMPOSED_SEED_END",
    "W49_COMPOSED_HOLDOUT_START",
    "W49_COMPOSED_SEEDS",
    "W49_COMPOSED_TRAIN_REGIMES",
    "W49_COMPOSED_HOLDOUT_REGIMES",
    "W49_COMPOSED_ALL_REGIMES",
    "VERDICT_ENUM",
    "DEFAULT_MAX_TURNS",
    "RUN_BUDGET",
    "COMPOSED_CONTRACT_VARIATION_V49_TOOLS",
    "regime_and_split_for_seed",
    "build_composed_scenario",
    "validate_service_input",
    "run_candidate_service",
    "run_spec_oracle",
    "is_service_boundary_probe",
    "evaluate_composition_audit",
    "ComposedContractVariationV49Env",
    "analyze_composed_contract_variation_v49",
    "composed_contract_variation_v49_lab_reference_policy",
]
