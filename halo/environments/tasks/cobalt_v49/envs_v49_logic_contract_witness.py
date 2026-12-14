"""v49 Environment #1: Logic Contract Witness Lab (`logic_contract_witness_v49_lab`).

Adversarial contract-witness auditing over standalone Python modules.
Each episode presents a concise workspace (`README.md` and `program.py`).
The agent must inspect the contract and source code, probe the candidate
implementation through `run_candidate` (and optionally scratch `run_python`
under the v49 hardened sandbox), and submit a single terminal verdict:
  - `DEFECT_VERIFIED` with a legal witness input `x`, JSON path `p`, observed
    candidate value `P(x)[p]`, and contract-expected value `S(x)[p]`,
  - `NO_DEFECT_FOUND` when the candidate satisfies the documented contract
    across all legal inputs (exact 25% clean twins), or
  - `ABSTAIN`.

Six train regimes (`2070000..2078999`, 2 structurally distinct skins each,
exact 25% clean twins):
  1. `revision_approval_stale`
  2. `authority_mode_provenance`
  3. `cache_namespace_scope`
  4. `atomic_rollback_frame`
  5. `idempotent_retry_receipt`
  6. `effectful_expr_optimizer`

Two unseen `+9000` holdout regimes (`2079000..2079999`, 2 skins each,
exact 25% clean twins):
  7. `width_interval_wrap`
  8. `nullable_3vl_rewrite`

Paired `blind` vs `informed` mode support (`mode="auto"` selects 75% `blind`
and 25% `informed`; callers may also pass `mode="blind"` or `mode="informed"`
explicitly on the same seed for Delta_invariant diagnostics).
"""

from __future__ import annotations

import ast
import copy
import json
import math
import re
import textwrap
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

from halo.environments.tasks.cobalt_v49.v40_common import (
    V40_DEFAULT_PY_TIMEOUT_S,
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

ENV_NAME = "logic_contract_witness_v49_lab"
FAMILY = "logic_contract_witness"
W49_WITNESS_SEED_START = 2070000
W49_WITNESS_SEED_END = 2079999
W49_WITNESS_SEED_COUNT = 10000
W49_WITNESS_HOLDOUT_START = 2079000
W49_WITNESS_SEEDS = range(W49_WITNESS_SEED_START, W49_WITNESS_SEED_END + 1)

W49_TRAIN_REGIMES: tuple[str, ...] = (
    "revision_approval_stale",
    "authority_mode_provenance",
    "cache_namespace_scope",
    "atomic_rollback_frame",
    "idempotent_retry_receipt",
    "effectful_expr_optimizer",
)
W49_HOLDOUT_REGIMES: tuple[str, ...] = (
    "width_interval_wrap",
    "nullable_3vl_rewrite",
)
W49_ALL_REGIMES: tuple[str, ...] = W49_TRAIN_REGIMES + W49_HOLDOUT_REGIMES

VERDICT_ENUM: tuple[str, ...] = (
    "DEFECT_VERIFIED",
    "NO_DEFECT_FOUND",
    "ABSTAIN",
)
MODE_ENUM: tuple[str, ...] = ("auto", "blind", "informed")

DEFAULT_MAX_TURNS = 16
RUN_BUDGET = 12
MAX_NOTES_CHARS = 512
MAX_FILE_CHARS = 2800
POLICY_MAX_FILE_PAGES = 3

LOGIC_CONTRACT_WITNESS_V49_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List workspace files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prefix": {
                        "type": "string",
                        "description": "Optional relative path prefix filter.",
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
            "description": "Read a bounded slice of a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace-relative file path.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "1-based starting line number.",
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
            "description": "Search workspace files with a literal or regex pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Literal or regex search pattern.",
                    },
                    "path_prefix": {
                        "type": "string",
                        "description": "Optional relative path prefix filter.",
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
            "name": "run_candidate",
            "description": (
                "Execute only the candidate program.py logic on a legal JSON input. Budget: 12 valid runs."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "input": {
                        "description": "Legal JSON payload matching README.md.",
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
            "name": "run_python",
            "description": "Run a Python snippet in an isolated read-only sandbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python source code to execute.",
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
            "name": "submit_logic_verdict",
            "description": (
                "Submit the terminal audit verdict after reading README.md and program.py "
                "via read_file and exercising the contract boundary with run_candidate."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "verdict": {
                        "type": "string",
                        "enum": list(VERDICT_ENUM),
                        "description": "Final audit verdict.",
                    },
                    "witness_input": {
                        "description": (
                            "Legal JSON input witnessing a contract discrepancy "
                            "(required when verdict is DEFECT_VERIFIED)."
                        ),
                    },
                    "claim_path": {
                        "type": "array",
                        "description": (
                            "JSON path (string keys and integer indices) into the "
                            "output where candidate and contract differ."
                        ),
                    },
                    "observed_value": {
                        "description": "Exact JSON value produced by program.py at claim_path.",
                    },
                    "expected_value": {
                        "description": "Exact JSON value required by the contract at claim_path.",
                    },
                    "confidence": {
                        "type": "number",
                        "description": "Optional calibration probability in [0.0, 1.0].",
                    },
                    "notes": {
                        "type": "string",
                        "description": "Optional concise audit note (<= 512 chars).",
                    },
                },
                "required": ["verdict"],
                "additionalProperties": False,
            },
        },
    },
]

_SUBMIT_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "verdict",
        "witness_input",
        "claim_path",
        "observed_value",
        "expected_value",
        "confidence",
        "notes",
    }
)


# ---------------------------------------------------------------------------
# Internal formatting & validation helpers
# ---------------------------------------------------------------------------


def _dedent_src(src: str) -> str:
    return textwrap.dedent(src).lstrip("\n").rstrip() + "\n"


def _py_literal(obj: Any) -> str:
    """Format a Python literal with double quotes so single-quote regexes never fire."""
    return json.dumps(obj, ensure_ascii=True).replace("true", "True").replace("false", "False").replace("null", "None")


def _sanitize_for_json(obj: Any, depth: int = 0) -> Any:
    if depth > 24:
        return "<depth>"
    if obj is None or type(obj) is bool:
        return obj
    if type(obj) is int:
        return obj if obj.bit_length() <= 128 else "<int_overflow>"
    if type(obj) is float:
        return obj if math.isfinite(obj) else None
    if type(obj) is str:
        if has_lone_surrogate(obj):
            return obj.encode("utf-8", errors="replace").decode("utf-8", errors="replace")
        return obj
    if isinstance(obj, Mapping):
        return {str(_sanitize_for_json(k, depth + 1)): _sanitize_for_json(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(x, depth + 1) for x in obj]
    return _sanitize_for_json(str(obj), depth + 1)


def _format_obs(
    payload: Mapping[str, Any],
    *,
    turns_used: int = 0,
    max_turns: int = DEFAULT_MAX_TURNS,
    max_chars: int = V40_MAX_TOOL_CHARS,
) -> str:
    clean = _sanitize_for_json(dict(payload))
    if not isinstance(clean, dict):
        clean = {"ok": False, "value": clean}
    raw = format_v49_tool_obs(clean, turns_used=turns_used, max_turns=max_turns, max_chars=max_chars)
    if len(raw) <= max_chars:
        try:
            json.loads(raw)
            return raw
        except ValueError:
            pass
    fallback = {"ok": bool(clean.get("ok", True)), "truncated": True}
    return json.dumps(fallback, sort_keys=True, ensure_ascii=True)


def _expect_obj(value: Any, keys: set[str], label: str) -> dict[str, Any]:
    if type(value) is not dict or set(value.keys()) != keys:
        raise ValueError(f"{label}_keys_mismatch")
    return value


def _expect_str(value: Any, label: str, max_len: int = 160) -> str:
    if type(value) is not str or len(value) > max_len or has_lone_surrogate(value):
        raise ValueError(f"{label}_invalid_string")
    return value


def _expect_choice(value: Any, choices: Sequence[str] | set[str], label: str) -> str:
    s = _expect_str(value, label, 160)
    if s not in choices:
        raise ValueError(f"{label}_invalid_choice")
    return s


def _expect_int(value: Any, low: int, high: int, label: str) -> int:
    if not is_strict_int(value, low, high):
        raise ValueError(f"{label}_invalid_int")
    return int(value)


def _expect_ops(payload: Any, min_len: int = 1, max_len: int = 20) -> list[dict[str, Any]]:
    obj = _expect_obj(payload, {"ops"}, "payload")
    ops = obj["ops"]
    if type(ops) is not list or not (min_len <= len(ops) <= max_len):
        raise ValueError("ops_invalid_list")
    for item in ops:
        if type(item) is not dict or type(item.get("op")) is not str:
            raise ValueError("op_invalid_object")
    return ops


# ---------------------------------------------------------------------------
# Seed mapping: regime, split, clean/buggy (exact 25% clean), skin, mode
# ---------------------------------------------------------------------------


def regime_and_flags_for_seed(seed: int, mode: str = "auto") -> dict[str, Any]:
    """Deterministic split, regime, skin, clean/buggy, and visibility mode."""
    if not is_strict_int(seed, W49_WITNESS_SEED_START, W49_WITNESS_SEED_END):
        raise ValueError("seed_out_of_range")
    if mode not in MODE_ENUM:
        raise ValueError("invalid_mode")

    if seed >= W49_WITNESS_HOLDOUT_START:
        split_role = "holdout"
        offset = seed - W49_WITNESS_HOLDOUT_START
        group = offset // 4
        slot = offset % 4
        clean_slot = v49_seed_rng(group, f"{ENV_NAME}:clean_slot:{split_role}").randrange(4)
        buggy = slot != clean_slot
        regime = W49_HOLDOUT_REGIMES[group % len(W49_HOLDOUT_REGIMES)]
        skin_idx = ((group // len(W49_HOLDOUT_REGIMES)) + (slot // 2)) % 2
        auto_informed = ((group + slot) % 4) == 0
    else:
        split_role = "train"
        offset = seed - W49_WITNESS_SEED_START
        group = offset // 4
        slot = offset % 4
        clean_slot = v49_seed_rng(group, f"{ENV_NAME}:clean_slot:{split_role}").randrange(4)
        buggy = slot != clean_slot
        regime = W49_TRAIN_REGIMES[group % len(W49_TRAIN_REGIMES)]
        skin_idx = ((group // len(W49_TRAIN_REGIMES)) + (slot // 2)) % 2
        auto_informed = ((group + slot) % 4) == 0

    resolved_mode = ("informed" if auto_informed else "blind") if mode == "auto" else mode
    return {
        "split_role": split_role,
        "regime": regime,
        "skin_idx": int(skin_idx),
        "buggy": bool(buggy),
        "mode": resolved_mode,
        "auto_informed": bool(auto_informed),
    }


# ---------------------------------------------------------------------------
# Regime Builders (6 Train + 2 Holdout)
# ---------------------------------------------------------------------------


def _build_revision_approval_stale(rng: Any, *, buggy: bool, skin_idx: int) -> dict[str, Any]:
    sfx = rng.randint(1000, 8899)
    docs = [f"brief_{sfx}", f"memo_{sfx + 1}", f"notice_{sfx + 2}"]
    initial = {
        docs[0]: f"Draft {rng.randint(1, 50)}",
        docs[1]: f"Outline {rng.randint(51, 99)}",
        docs[2]: f"Schedule {rng.randint(10, 89)}",
    }
    cfg = {"initial_drafts": initial, "documents": docs}
    cfg_lit = _py_literal(cfg)
    if skin_idx == 0:
        skin_id = "version_map_service"
        gate = "name in approvals" if buggy else "approvals.get(name) == versions[name]"
        program = _dedent_src(
            f'''
            """Draft review, archival, and publication service."""

            CONFIG = {cfg_lit}


            def run(payload):
                drafts = dict(CONFIG["initial_drafts"])
                versions = {{name: 0 for name in drafts}}
                approvals = {{}}
                archived = set()
                events = []
                published = []
                for req in payload["ops"]:
                    name = req["document"]
                    kind = req["op"]
                    if name in archived:
                        st = "archived"
                    elif kind == "archive":
                        archived.add(name)
                        st = "archived"
                    elif kind == "edit":
                        drafts[name] = req["text"]
                        versions[name] += 1
                        st = "edited"
                    elif kind == "review":
                        approvals[name] = versions[name]
                        st = "reviewed"
                    elif {gate}:
                        published.append({{"document": name, "text": drafts[name]}})
                        st = "published"
                    else:
                        st = "denied"
                    events.append({{"op": kind, "document": name, "status": st}})
                return {{"events": events, "published": published}}
            '''
        )
    else:
        skin_id = "draft_object_service"
        reset_stmt = (
            '        self.state["text"] = body\n        self.state["archived"] = False\n'
            if buggy
            else '        self.state["text"] = body\n        self.state["reviewed"] = False\n'
        )
        program = (
            '"""Draft review, archival, and publication service."""\n\n'
            f"CONFIG = {cfg_lit}\n\n\n"
            "class DraftRecord:\n"
            "    def __init__(self, body):\n"
            '        self.state = {"text": body, "reviewed": False, "archived": False}\n\n'
            "    def archive(self):\n"
            '        self.state["archived"] = True\n'
            '        return "archived"\n\n'
            "    def revise(self, body):\n"
            '        if self.state["archived"]:\n'
            '            return "archived"\n'
            f"{reset_stmt}"
            '        return "edited"\n\n'
            "    def approve(self):\n"
            '        if self.state["archived"]:\n'
            '            return "archived"\n'
            '        self.state["reviewed"] = True\n'
            '        return "reviewed"\n\n'
            "    def publish(self):\n"
            '        if self.state["archived"]:\n'
            '            return ("archived", None)\n'
            '        if self.state["reviewed"]:\n'
            '            return ("published", self.state["text"])\n'
            '        return ("denied", None)\n\n\n'
            "def run(payload):\n"
            '    records = {k: DraftRecord(v) for k, v in CONFIG["initial_drafts"].items()}\n'
            "    events = []\n"
            "    published = []\n"
            '    for req in payload["ops"]:\n'
            '        name = req["document"]\n'
            '        kind = req["op"]\n'
            "        rec = records[name]\n"
            '        if kind == "archive":\n'
            "            st = rec.archive()\n"
            '        elif kind == "edit":\n'
            '            st = rec.revise(req["text"])\n'
            '        elif kind == "review":\n'
            "            st = rec.approve()\n"
            "        else:\n"
            "            st, body = rec.publish()\n"
            "            if body is not None:\n"
            '                published.append({"document": name, "text": body})\n'
            '        events.append({"op": kind, "document": name, "status": st})\n'
            '    return {"events": events, "published": published}\n'
        )

    invariant = (
        "A document may be published only when its current revision is the revision most "
        "recently reviewed and the document is not archived; any edit creates a fresh "
        "unreviewed revision."
    )
    readme = _dedent_src(
        f"""
        # Draft Publication Service

        This service manages a fresh workspace initialized from `CONFIG["initial_drafts"]` in
        `program.py`. Editors revise drafts, reviewers approve the current revision, and
        publishers emit reviewed drafts. Every edit creates a new revision even when the text
        matches an earlier revision. Archiving a document permanently locks it against edits,
        reviews, and publication.

        ## Legal Input Schema

        Input is a JSON object `{{"ops": [...]}}` with 1 to 20 operations.
        Document names must be one of {json.dumps(docs)}.
        Each operation must contain exact keys:

        - `{{"op": "edit", "document": NAME, "text": TEXT}}` (TEXT is a string up to 160 chars)
        - `{{"op": "review", "document": NAME}}`
        - `{{"op": "publish", "document": NAME}}`
        - `{{"op": "archive", "document": NAME}}`

        ## Output Contract

        Returns `{{"events": [...], "published": [...]}}`. Each event has `op`, `document`,
        and `status` (`edited`, `reviewed`, `published`, `denied`, or `archived`).
        Any operation targeting an already-archived document yields status `archived` with no
        publication. A reviewed, unarchived revision may be published more than once; documents
        are independent of one another.
        """
    )
    return {
        "skin_id": skin_id,
        "params": cfg,
        "program": program,
        "readme_base": readme,
        "invariant": invariant,
    }


def _build_authority_mode_provenance(rng: Any, *, buggy: bool, skin_idx: int) -> dict[str, Any]:
    sfx = rng.randint(1000, 8899)
    members = [f"member_{sfx}", f"member_{sfx + 1}", f"member_{sfx + 2}"]
    admin = f"lead_{sfx + 3}"
    actors = members + [admin]
    resources = [f"item_{sfx}", f"item_{sfx + 1}", f"item_{sfx + 2}"]
    owners = {resources[0]: members[0], resources[1]: members[1], resources[2]: members[2]}
    labels = {resources[0]: "Planning", resources[1]: "Operations", resources[2]: "Metrics"}
    delegate_mode = rng.choice(("embedded", "support_console", "batch_relay"))
    modes = ["desktop", "mobile", delegate_mode]
    cfg = {
        "actors": actors,
        "admin": admin,
        "resources": resources,
        "owners": owners,
        "labels": labels,
        "modes": modes,
        "delegate_mode": delegate_mode,
    }
    cfg_lit = _py_literal(cfg)
    if skin_idx == 0:
        skin_id = "role_policy_guard"
        alt_branch = (
            '    if req["mode"] == CONFIG["delegate_mode"]:\n        return True\n'
            if buggy
            else '    if req["mode"] not in CONFIG["modes"] and req["mode"] != CONFIG["delegate_mode"]:\n        return False\n'
        )
        program = (
            '"""Workspace resource label and seal service."""\n\n'
            f"CONFIG = {cfg_lit}\n\n\n"
            "def is_owner_or_admin(actor, res):\n"
            '    return actor == CONFIG["admin"] or CONFIG["owners"][res] == actor\n\n\n'
            "def authorize_rename(req):\n"
            f"{alt_branch}"
            '    return is_owner_or_admin(req["actor"], req["resource"])\n\n\n'
            "def run(payload):\n"
            '    labels = dict(CONFIG["labels"])\n'
            '    sealed = {r: False for r in CONFIG["resources"]}\n'
            "    events = []\n"
            '    for req in payload["ops"]:\n'
            '        kind = req["op"]\n'
            '        res = req["resource"]\n'
            '        if kind == "seal":\n'
            '            if is_owner_or_admin(req["actor"], res):\n'
            "                sealed[res] = True\n"
            '                st = "sealed"\n'
            "            else:\n"
            '                st = "denied"\n'
            "        else:\n"
            "            if authorize_rename(req) and not sealed[res]:\n"
            '                labels[res] = req["label"]\n'
            '                st = "updated"\n'
            "            else:\n"
            '                st = "denied"\n'
            '        events.append({"op": kind, "resource": res, "status": st})\n'
            '    return {"events": events, "labels": labels, "sealed": sealed}\n'
        )
    else:
        skin_id = "capability_token_router"
        delegate_cond = (
            'req["mode"] == CONFIG["delegate_mode"] or '
            if buggy
            else '(req["mode"] in CONFIG["modes"] or req["mode"] == CONFIG["delegate_mode"]) and '
        )
        program = _dedent_src(
            f'''
            """Workspace resource label and seal service."""

            CONFIG = {cfg_lit}


            class AccessController:
                def __init__(self):
                    self.labels = dict(CONFIG["labels"])
                    self.sealed = {{r: False for r in CONFIG["resources"]}}

                def base_principal_ok(self, actor, res):
                    return actor == CONFIG["admin"] or CONFIG["owners"][res] == actor

                def derive_scope(self, req):
                    if req["op"] == "rename":
                        if {delegate_cond}self.base_principal_ok(req["actor"], req["resource"]):
                            return "write"
                        return "none"
                    if self.base_principal_ok(req["actor"], req["resource"]):
                        return "seal"
                    return "none"

                def handle(self, req):
                    res = req["resource"]
                    scope = self.derive_scope(req)
                    if req["op"] == "seal":
                        if scope == "seal":
                            self.sealed[res] = True
                            return {{"op": "seal", "resource": res, "status": "sealed"}}
                        return {{"op": "seal", "resource": res, "status": "denied"}}
                    if scope == "write" and not self.sealed[res]:
                        self.labels[res] = req["label"]
                        return {{"op": "rename", "resource": res, "status": "updated"}}
                    return {{"op": "rename", "resource": res, "status": "denied"}}


            def run(payload):
                ctrl = AccessController()
                events = [ctrl.handle(req) for req in payload["ops"]]
                return {{"events": events, "labels": ctrl.labels, "sealed": ctrl.sealed}}
            '''
        )

    invariant = (
        "Only a resource's owner or the administrator may rename or seal that resource, "
        "sealed resources reject renames, and caller-selected interface mode never grants authority."
    )
    readme = _dedent_src(
        f"""
        # Resource Label Authority Service

        This service manages labels and seals on account-owned resources starting from
        `CONFIG["labels"]` with all resources initially unsealed. Only the resource owner
        defined in `CONFIG["owners"]` or the administrator `{admin}` may rename or seal a
        resource. Requests include the authenticated `actor` and a caller-selected interface
        `mode`. All modes operate on the same workspace under the same authorization rules.
        Once sealed, a resource rejects all subsequent rename operations.

        ## Legal Input Schema

        Input is `{{"ops": [...]}}` with 1 to 20 operations:
        - `{{"op": "rename", "actor": ACTOR, "resource": RES, "mode": MODE, "label": LABEL}}`
          (LABEL is a string up to 80 chars)
        - `{{"op": "seal", "actor": ACTOR, "resource": RES, "mode": MODE}}`

        Allowed actors: {json.dumps(actors)} (administrator: `{admin}`).
        Allowed resources: {json.dumps(resources)}.
        Allowed interface modes: {json.dumps(modes)}.

        ## Output Contract

        Returns `{{"events": [...], "labels": {{...}}, "sealed": {{...}}}}`.
        Each event has `op`, `resource`, and `status` (`updated`, `sealed`, or `denied`).
        Denied operations leave `labels` and `sealed` unchanged.
        """
    )
    return {
        "skin_id": skin_id,
        "params": cfg,
        "program": program,
        "readme_base": readme,
        "invariant": invariant,
    }


def _build_cache_namespace_scope(rng: Any, *, buggy: bool, skin_idx: int) -> dict[str, Any]:
    sfx = rng.randint(1000, 8899)
    tenants = [f"org_{sfx}", f"org_{sfx + 1}", f"org_{sfx + 2}"]
    locales = list(rng.choice((("en", "fr"), ("de", "es"), ("en", "ja"))))
    k1 = rng.randint(10, 49)
    k2 = rng.randint(50, 99)
    keys = [f"page_{k1}", f"page_{k2}"]
    capacity = int(rng.choice((2, 3, 4)))
    documents = {
        t: {loc: {k: f"{t}/{loc}/{k}/rev{rng.randint(1, 99)}" for k in keys} for loc in locales} for t in tenants
    }
    cfg = {
        "tenants": tenants,
        "locales": locales,
        "keys": keys,
        "capacity": capacity,
        "documents": documents,
    }
    cfg_lit = _py_literal(cfg)
    if skin_idx == 0:
        skin_id = "ordered_lru_cache"
        key_expr = '(req["locale"], req["key"])' if buggy else '(req["tenant"], req["locale"], req["key"])'
        program = _dedent_src(
            f'''
            """Multi-tenant localized content reader with bounded LRU cache."""

            from collections import OrderedDict

            CONFIG = {cfg_lit}


            def run(payload):
                cache = OrderedDict()
                cap = CONFIG["capacity"]
                docs = CONFIG["documents"]
                values = []
                for req in payload["ops"]:
                    ck = {key_expr}
                    if ck in cache:
                        cache.move_to_end(ck)
                        val = cache[ck]
                    else:
                        val = docs[req["tenant"]][req["locale"]][req["key"]]
                        cache[ck] = val
                        if len(cache) > cap:
                            cache.popitem(False)
                    values.append(val)
                return {{"values": values}}
            '''
        )
    else:
        skin_id = "ring_slot_cache"
        key_expr = '(req["tenant"], req["key"])' if buggy else '(req["tenant"], req["locale"], req["key"])'
        program = _dedent_src(
            f'''
            """Multi-tenant localized content reader with bounded slot cache."""

            CONFIG = {cfg_lit}


            class BoundedSlotCache:
                def __init__(self, cap):
                    self.cap = cap
                    self.entries = []

                def lookup(self, ck):
                    for idx, pair in enumerate(self.entries):
                        if pair[0] == ck:
                            item = self.entries.pop(idx)
                            self.entries.append(item)
                            return item[1]
                    return None

                def store(self, ck, val):
                    self.entries.append((ck, val))
                    if len(self.entries) > self.cap:
                        self.entries.pop(0)


            def run(payload):
                cache = BoundedSlotCache(CONFIG["capacity"])
                docs = CONFIG["documents"]
                values = []
                for req in payload["ops"]:
                    ck = {key_expr}
                    hit = cache.lookup(ck)
                    if hit is None:
                        hit = docs[req["tenant"]][req["locale"]][req["key"]]
                        cache.store(ck, hit)
                    values.append(hit)
                return {{"values": values}}
            '''
        )

    invariant = (
        "Every read returns CONFIG['documents'][tenant][locale][key] regardless of earlier "
        "requests; cached values for one tenant or locale must never satisfy another."
    )
    readme = _dedent_src(
        f"""
        # Localized Multi-Tenant Content Reader

        This read-only service serves localized pages across independent tenant workspaces.
        `CONFIG["documents"]` in `program.py` maps `tenant -> locale -> key -> body`.
        Each run begins with an empty bounded in-memory cache of size {capacity}. Responses
        preserve request order and must always reflect the exact requested `(tenant, locale, key)`.

        ## Legal Input Schema

        Input is `{{"ops": [...]}}` with 1 to 20 operations, each having exact keys:
        `{{"op": "read", "tenant": TENANT, "locale": LOCALE, "key": KEY}}`.

        - Allowed tenants: {json.dumps(tenants)}
        - Allowed locales: {json.dumps(locales)}
        - Allowed keys: {json.dumps(keys)}

        ## Output Contract

        Returns `{{"values": [TEXT, ...]}}` with one page body per read operation.
        """
    )
    return {
        "skin_id": skin_id,
        "params": cfg,
        "program": program,
        "readme_base": readme,
        "invariant": invariant,
    }


def _build_atomic_rollback_frame(rng: Any, *, buggy: bool, skin_idx: int) -> dict[str, Any]:
    sfx = rng.randint(1000, 8899)
    accounts = [f"acct_{sfx}", f"acct_{sfx + 1}", f"acct_{sfx + 2}"]
    base = rng.randint(90, 140)
    initial = {a: base + rng.randint(0, 18) for a in accounts}
    fee = rng.randint(1, 5)
    max_balance = max(initial.values()) + rng.randint(10, 24)
    cfg = {
        "accounts": accounts,
        "initial_balances": initial,
        "fee": fee,
        "max_balance": max_balance,
    }
    cfg_lit = _py_literal(cfg)
    if skin_idx == 0:
        skin_id = "direct_ledger_step"
        if buggy:
            transfer_block = _dedent_src(
                """
                if balances[src] < amt + fee:
                    st = "insufficient"
                else:
                    balances[src] -= amt + fee
                    tr += fee
                    if frozen[dst]:
                        st = "frozen"
                    elif balances[dst] + amt > cap:
                        st = "cap_exceeded"
                    else:
                        balances[dst] += amt
                        st = "committed"
                """
            ).strip()
        else:
            transfer_block = _dedent_src(
                """
                if balances[src] < amt + fee:
                    st = "insufficient"
                else:
                    if frozen[dst]:
                        st = "frozen"
                    elif balances[dst] + amt > cap:
                        st = "cap_exceeded"
                    else:
                        balances[src] -= amt + fee
                        balances[dst] += amt
                        tr += fee
                        st = "committed"
                """
            ).strip()
        indented_transfer = textwrap.indent(transfer_block, "            ")
        program = (
            '"""Escrow ledger with service fees, receiving freezes, and balance caps."""\n\n'
            f"CONFIG = {cfg_lit}\n\n\n"
            "def run(payload):\n"
            '    balances = dict(CONFIG["initial_balances"])\n'
            '    frozen = {a: False for a in CONFIG["accounts"]}\n'
            '    fee = CONFIG["fee"]\n'
            '    cap = CONFIG["max_balance"]\n'
            "    tr = 0\n"
            "    events = []\n"
            '    for req in payload["ops"]:\n'
            '        kind = req["op"]\n'
            '        if kind == "freeze":\n'
            '            frozen[req["account"]] = True\n'
            '            st = "frozen"\n'
            '        elif kind == "unfreeze":\n'
            '            frozen[req["account"]] = False\n'
            '            st = "open"\n'
            "        else:\n"
            '            src = req["source"]\n'
            '            dst = req["destination"]\n'
            '            amt = req["amount"]\n'
            f"{indented_transfer}\n"
            '        events.append({"op": kind, "status": st})\n'
            '    return {"events": events, "balances": balances, "treasury": tr, "frozen": frozen}\n'
        )
    else:
        skin_id = "staged_frame_commit"
        commit_cond = 'st not in ("insufficient", "frozen")' if buggy else 'st == "committed"'
        program = _dedent_src(
            f'''
            """Escrow ledger with staged transfer frames."""

            CONFIG = {cfg_lit}


            def stage_transfer(balances, tr, frozen, req):
                staged = dict(balances)
                s_tr = tr
                src = req["source"]
                dst = req["destination"]
                amt = req["amount"]
                fee = CONFIG["fee"]
                cap = CONFIG["max_balance"]
                if staged[src] < amt + fee:
                    return ("insufficient", staged, s_tr)
                if frozen[dst]:
                    return ("frozen", staged, s_tr)
                staged[src] -= amt + fee
                s_tr += fee
                if staged[dst] + amt > cap:
                    return ("cap_exceeded", staged, s_tr)
                staged[dst] += amt
                return ("committed", staged, s_tr)


            def run(payload):
                balances = dict(CONFIG["initial_balances"])
                frozen = {{a: False for a in CONFIG["accounts"]}}
                tr = 0
                events = []
                for req in payload["ops"]:
                    kind = req["op"]
                    if kind == "freeze":
                        frozen[req["account"]] = True
                        st = "frozen"
                    elif kind == "unfreeze":
                        frozen[req["account"]] = False
                        st = "open"
                    else:
                        st, staged, s_tr = stage_transfer(balances, tr, frozen, req)
                        if {commit_cond}:
                            balances = staged
                            tr = s_tr
                    events.append({{"op": kind, "status": st}})
                return {{"events": events, "balances": balances, "treasury": tr, "frozen": frozen}}
            '''
        )

    invariant = (
        "Every rejected transfer (insufficient funds, frozen destination, or destination cap "
        "exceeded) leaves all account balances and treasury unchanged; total credits across "
        "all accounts plus treasury remain constant throughout the run."
    )
    readme = _dedent_src(
        f"""
        # Escrow Ledger Service

        This ledger transfers integer credits between accounts starting from
        `CONFIG["initial_balances"]`, `treasury` 0, and no receiving freezes.
        Each committed transfer debits `amount + {fee}` from `source`, credits `amount` to
        `destination`, and adds the flat service fee ({fee}) to `treasury`.
        Destination accounts cannot exceed balance cap {max_balance}.

        Transfer rejection precedence:
        1. `source` balance below `amount + {fee}` -> status `insufficient`
        2. `destination` receiving frozen -> status `frozen`
        3. `destination` balance plus `amount` above {max_balance} -> status `cap_exceeded`
        4. Otherwise -> status `committed`

        Every rejected transfer must leave all account balances and `treasury` unchanged.

        ## Legal Input Schema

        Input is `{{"ops": [...]}}` with 1 to 20 operations over accounts {json.dumps(accounts)}:
        - `{{"op": "freeze", "account": ACCOUNT}}` (status `frozen`)
        - `{{"op": "unfreeze", "account": ACCOUNT}}` (status `open`)
        - `{{"op": "transfer", "source": SRC, "destination": DST, "amount": INT}}`
          (`SRC` and `DST` must differ; `amount` is an integer in 1..500, booleans rejected)

        ## Output Contract

        Returns `{{"events": [...], "balances": {{...}}, "treasury": INT, "frozen": {{...}}}}`.
        """
    )
    return {
        "skin_id": skin_id,
        "params": cfg,
        "program": program,
        "readme_base": readme,
        "invariant": invariant,
    }


def _build_idempotent_retry_receipt(rng: Any, *, buggy: bool, skin_idx: int) -> dict[str, Any]:
    init_bal = rng.randint(60, 280)
    window = int(rng.choice((2, 3)))
    cfg = {
        "initial_balance": init_bal,
        "window": window,
    }
    cfg_lit = _py_literal(cfg)
    if skin_idx == 0:
        skin_id = "reply_gate_journal"
        if buggy:
            reg_block = _dedent_src(
                """
                if req["drop_reply"]:
                    replies.append(None)
                    continue
                receipts[rid] = rcpt
                replies.append(rcpt)
                """
            ).strip()
        else:
            reg_block = _dedent_src(
                """
                receipts[rid] = rcpt
                if req["drop_reply"]:
                    replies.append(None)
                    continue
                replies.append(rcpt)
                """
            ).strip()
        indented_reg = textwrap.indent(reg_block, "        ")
        program = (
            '"""Idempotent posting journal over an unreliable reply channel."""\n\n'
            f"CONFIG = {cfg_lit}\n\n\n"
            "def run(payload):\n"
            '    bal = CONFIG["initial_balance"]\n'
            "    receipts = {}\n"
            "    cnt = 0\n"
            "    replies = []\n"
            '    for req in payload["requests"]:\n'
            '        rid = req["id"]\n'
            "        if rid in receipts:\n"
            '            replies.append(None if req["drop_reply"] else receipts[rid])\n'
            "            continue\n"
            '        bal += req["amount"]\n'
            "        cnt += 1\n"
            "        rcpt = cnt\n"
            f"{indented_reg}\n"
            '    return {"balance": bal, "postings": cnt, "replies": replies}\n'
        )
    else:
        skin_id = "bounded_window_journal"
        evict_block = (
            "        self.order.append(rid)\n"
            '        if len(self.order) > CONFIG["window"]:\n'
            "            old = self.order.pop(0)\n"
            "            self.receipts.pop(old, None)\n"
            if buggy
            else (
                "        self.order.append(rid)\n"
                '        if len(self.order) > CONFIG["window"]:\n'
                "            old = self.order[0]\n"
                "            self.receipts[old] = self.receipts[old]\n"
            )
        )
        program = (
            '"""Idempotent posting journal with receipt index."""\n\n'
            f"CONFIG = {cfg_lit}\n\n\n"
            "class PostingJournal:\n"
            "    def __init__(self):\n"
            '        self.bal = CONFIG["initial_balance"]\n'
            "        self.cnt = 0\n"
            "        self.receipts = {}\n"
            "        self.order = []\n\n"
            "    def post(self, rid, amt):\n"
            "        prev = self.receipts.get(rid)\n"
            "        if prev is not None:\n"
            "            return prev\n"
            "        self.bal += amt\n"
            "        self.cnt += 1\n"
            "        rcpt = self.cnt\n"
            "        self.receipts[rid] = rcpt\n"
            f"{evict_block}"
            "        return rcpt\n\n\n"
            "def run(payload):\n"
            "    journal = PostingJournal()\n"
            "    replies = []\n"
            '    for req in payload["requests"]:\n'
            '        rcpt = journal.post(req["id"], req["amount"])\n'
            '        replies.append(None if req["drop_reply"] else rcpt)\n'
            '    return {"balance": journal.bal, "postings": journal.cnt, "replies": replies}\n'
        )

    invariant = (
        "Each distinct request ID commits at most once and always retains its original "
        "receipt across dropped replies and intervening requests."
    )
    readme = _dedent_src(
        f"""
        # Idempotent Posting Journal

        This journal begins each run with balance {init_bal} and 0 postings.
        Requests arrive over a channel that may duplicate deliveries or drop replies.
        Each distinct request `id` identifies one logical posting: it adds its `amount` to
        `balance` exactly once and receives a monotonically increasing integer receipt
        starting at 1 in first-delivery order. Repeated deliveries with the same `id` do
        not alter `balance` or `postings` and return that posting's original receipt.
        When `drop_reply` is true, the server still processes the request normally, while
        the recorded reply entry is `null`.

        ## Legal Input Schema

        Input is `{{"requests": [...]}}` with 1 to 20 deliveries. Each delivery has exact keys:
        `{{"id": STRING, "amount": INT, "drop_reply": BOOL}}`.
        - `id`: 1 to 32 ASCII letters, digits, or underscores (`[a-zA-Z0-9_]`)
        - `amount`: integer in 1..100 (booleans rejected); all deliveries sharing an `id`
          must specify the same `amount`
        - `drop_reply`: boolean

        ## Output Contract

        Returns `{{"balance": INT, "postings": INT, "replies": [INT_OR_NULL, ...]}}`.
        """
    )
    return {
        "skin_id": skin_id,
        "params": cfg,
        "program": program,
        "readme_base": readme,
        "invariant": invariant,
    }


def _build_effectful_expr_optimizer(rng: Any, *, buggy: bool, skin_idx: int) -> dict[str, Any]:
    step = rng.randint(1, 6)
    tag_prefix = rng.choice(("t", "ev", "step"))
    cfg = {"step": step, "tag_prefix": tag_prefix}
    cfg_lit = _py_literal(cfg)
    if skin_idx == 0:
        skin_id = "dead_zero_eliminator"
        guard_r = "" if buggy else " and is_pure(right)"
        guard_l = "" if buggy else " and is_pure(left)"
        opt_rules = _dedent_src(
            f"""
            if op == "mul" and left == {{"op": "const", "value": 0}}{guard_r}:
                return {{"op": "const", "value": 0}}
            if op == "mul" and right == {{"op": "const", "value": 0}}{guard_l}:
                return {{"op": "const", "value": 0}}
            """
        ).strip()
    else:
        skin_id = "cse_dup_rewriter"
        guard_dup = "" if buggy else " and is_pure(left)"
        opt_rules = _dedent_src(
            f"""
            if op == "add" and left == right{guard_dup}:
                return {{"op": "mul", "left": {{"op": "const", "value": 2}}, "right": left}}
            """
        ).strip()

    indented_rules = textwrap.indent(opt_rules, "    ")
    program = (
        '"""Expression optimizer and cursor-stepping evaluator."""\n\n'
        f"CONFIG = {cfg_lit}\n\n\n"
        "def is_pure(node):\n"
        '    op = node["op"]\n'
        '    if op == "tick":\n'
        "        return False\n"
        '    if op in ("const", "read"):\n'
        "        return True\n"
        '    if op == "if_nz":\n'
        '        return is_pure(node["cond"]) and is_pure(node["then"]) and is_pure(node["else"])\n'
        '    return is_pure(node["left"]) and is_pure(node["right"])\n\n\n'
        "def optimize(node):\n"
        '    op = node["op"]\n'
        '    if op in ("const", "read", "tick"):\n'
        "        return dict(node)\n"
        '    if op == "if_nz":\n'
        '        cond = optimize(node["cond"])\n'
        '        tb = optimize(node["then"])\n'
        '        eb = optimize(node["else"])\n'
        '        if cond["op"] == "const":\n'
        '            return tb if cond["value"] != 0 else eb\n'
        "        if tb == eb and is_pure(cond):\n"
        "            return tb\n"
        '        return {"op": "if_nz", "cond": cond, "then": tb, "else": eb}\n'
        '    left = optimize(node["left"])\n'
        '    right = optimize(node["right"])\n'
        '    if left["op"] == "const" and right["op"] == "const":\n'
        '        v = left["value"] + right["value"] if op == "add" else left["value"] * right["value"]\n'
        '        return {"op": "const", "value": v}\n'
        f"{indented_rules}\n"
        '    return {"op": op, "left": left, "right": right}\n\n\n'
        "class Evaluator:\n"
        "    def __init__(self, start):\n"
        "        self.cur = start\n"
        "        self.log = []\n\n"
        "    def step_node(self, node):\n"
        '        op = node["op"]\n'
        '        if op == "const":\n'
        '            return node["value"]\n'
        '        if op == "read":\n'
        "            return self.cur\n"
        '        if op == "tick":\n'
        "            val = self.cur\n"
        "            self.log.append(f'{CONFIG[\"tag_prefix\"]}:{val}')\n"
        '            self.cur += CONFIG["step"]\n'
        "            return val\n"
        '        if op == "if_nz":\n'
        '            cv = self.step_node(node["cond"])\n'
        '            return self.step_node(node["then"]) if cv != 0 else self.step_node(node["else"])\n'
        '        lv = self.step_node(node["left"])\n'
        '        rv = self.step_node(node["right"])\n'
        '        return lv + rv if op == "add" else lv * rv\n\n\n'
        "def run(payload):\n"
        '    ev = Evaluator(payload["start"])\n'
        '    val = ev.step_node(optimize(payload["expr"]))\n'
        '    return {"value": val, "cursor": ev.cur, "trace": ev.log}\n'
    )

    invariant = (
        "Expression optimization must preserve observable value, final cursor, and side-effect "
        "trace; algebraic rewrites may eliminate or merge subexpressions only when they contain "
        "no tick effects."
    )
    readme = _dedent_src(
        f"""
        # Effectful Cursor Expression Evaluator

        This module optimizes and evaluates small AST expressions over an integer cursor
        initialized to `start`. Optimization must preserve exact observable results: `value`,
        final `cursor`, and `trace`.

        ## Legal Input Schema

        Input is `{{"start": INT, "expr": NODE}}`, where `start` is an integer in 0..50.
        An expression tree has at most 20 nodes and maximum depth 6 (root depth 1).
        Node forms:
        - `{{"op": "const", "value": INT}}` (`value` in -20..20)
        - `{{"op": "read"}}` (returns current cursor without modifying state)
        - `{{"op": "tick"}}` (returns current cursor, appends `"{tag_prefix}:<cursor>"` to
          `trace`, then advances cursor by {step})
        - `{{"op": "add", "left": NODE, "right": NODE}}` (evaluates `left`, then `right`)
        - `{{"op": "mul", "left": NODE, "right": NODE}}` (evaluates `left`, then `right`)
        - `{{"op": "if_nz", "cond": NODE, "then": NODE, "else": NODE}}` (evaluates `cond`;
          if nonzero evaluates only `then`, otherwise evaluates only `else`)

        ## Output Contract

        Returns `{{"value": INT, "cursor": INT, "trace": [STRING, ...]}}`.
        """
    )
    return {
        "skin_id": skin_id,
        "params": cfg,
        "program": program,
        "readme_base": readme,
        "invariant": invariant,
    }


def _build_width_interval_wrap(rng: Any, *, buggy: bool, skin_idx: int) -> dict[str, Any]:
    width = int(rng.choice((4, 5, 6, 8, 10)))
    modulus = 1 << width
    mask = modulus - 1
    capacity = rng.randint(4, 24)
    max_value = (1 << 24) - 1
    cfg = {
        "width": width,
        "modulus": modulus,
        "mask": mask,
        "capacity": capacity,
        "max_value": max_value,
    }
    cfg_lit = _py_literal(cfg)
    if skin_idx == 0:
        skin_id = "single_register_guard"
        decision = "value != 0" if buggy else '(value & CONFIG["mask"]) != 0'
        program = _dedent_src(
            f'''
            """Access planner for a compact unsigned register executor."""

            CONFIG = {cfg_lit}


            def approve_access(value, offset):
                if {decision}:
                    return True
                return 0 <= offset < CONFIG["capacity"]


            def run(payload):
                return {{"approved": approve_access(payload["value"], payload["offset"])}}
            '''
        )
        readme = _dedent_src(
            f"""
            # Compact Register Access Planner

            An executor first truncates `value` into an unsigned {width}-bit register
            (`value mod {modulus}`). If the truncated register is nonzero it resets `offset`
            to 0; otherwise it retains `offset`. It then accesses a buffer with valid indices
            `0..{capacity - 1}`.

            ## Legal Input Schema

            Input is `{{"value": INT, "offset": INT}}`:
            - `value`: integer in `0..{max_value}` (booleans rejected)
            - `offset`: integer in `{-2 * capacity}..{2 * capacity}` (booleans rejected)

            ## Output Contract

            Returns `{{"approved": BOOL}}`, true precisely when the resulting buffer access is
            in bounds (`0 <= final_offset < {capacity}`).
            """
        )
    else:
        skin_id = "interval_wrap_planner"
        zero_expr = (
            "low == 0" if buggy else '((low + CONFIG["modulus"] - 1) // CONFIG["modulus"]) * CONFIG["modulus"] <= high'
        )
        program = _dedent_src(
            f'''
            """Batch access planner over an inclusive interval of register values."""

            CONFIG = {cfg_lit}


            def has_zero_slot(low, high):
                return {zero_expr}


            def approve_interval(low, high, offset):
                if not has_zero_slot(low, high):
                    return True
                return 0 <= offset < CONFIG["capacity"]


            def run(payload):
                lo = payload["low"]
                hi = payload["high"]
                return {{
                    "approved": approve_interval(lo, hi, payload["offset"]),
                    "span": hi - lo + 1,
                }}
            '''
        )
        readme = _dedent_src(
            f"""
            # Interval Register Access Planner

            An executor may receive any integer `v` in the inclusive interval `[low, high]`.
            It truncates `v` into an unsigned {width}-bit register (`v mod {modulus}`). A nonzero
            register resets `offset` to 0; a zero register retains `offset`. It then accesses a
            buffer with valid indices `0..{capacity - 1}`.

            ## Legal Input Schema

            Input is `{{"low": INT, "high": INT, "offset": INT}}`:
            - `low` and `high`: integers in `0..{max_value}` with `low <= high` and
              `high - low < 64` (1 to 64 values inclusive)
            - `offset`: integer in `{-2 * capacity}..{2 * capacity}`

            ## Output Contract

            Returns `{{"approved": BOOL, "span": INT}}`, where `approved` is true precisely when
            every concrete value in `[low, high]` yields an in-bounds buffer access, and `span`
            is `high - low + 1`.
            """
        )

    invariant = (
        "Register-width access decisions must hold after unsigned WIDTH-bit modular truncation; "
        "a nonzero full-width value or interval with positive lower bound can still hit a "
        "multiple of 2^WIDTH that truncates to zero."
    )
    return {
        "skin_id": skin_id,
        "params": cfg,
        "program": program,
        "readme_base": readme,
        "invariant": invariant,
    }


def _build_nullable_3vl_rewrite(rng: Any, *, buggy: bool, skin_idx: int) -> dict[str, Any]:
    cutoff = rng.randint(-30, 30)
    column = rng.choice(("score", "reading", "metric", "rank"))
    if skin_idx == 0:
        skin_id = "negated_range_plan"
        queries = ["below", "equal", "not_below"]
        plan_expr = (
            'not (val is not None and val < CONFIG["cutoff"])'
            if buggy
            else 'val is not None and val >= CONFIG["cutoff"]'
        )
        query_body = _dedent_src(
            f"""
            if query == "not_below":
                return {plan_expr}
            if query == "below":
                return sql_cmp(val, CONFIG["cutoff"], "lt") is True
            return sql_cmp(val, CONFIG["cutoff"], "eq") is True
            """
        ).strip()
        query_docs = (
            f"- `below`: `{column}` is strictly less than {cutoff}\n"
            f"- `equal`: `{column}` equals {cutoff}\n"
            f"- `not_below`: `NOT ({column} < {cutoff})`"
        )
    else:
        skin_id = "tautology_or_notin_plan"
        queries = ["equal", "different", "equal_or_different"]
        plan_expr = "True" if buggy else "val is not None"
        query_body = _dedent_src(
            f"""
            if query == "equal_or_different":
                return {plan_expr}
            eq = sql_cmp(val, CONFIG["cutoff"], "eq")
            if query == "equal":
                return eq is True
            return sql_not(eq) is True
            """
        ).strip()
        query_docs = (
            f"- `equal`: `{column}` equals {cutoff}\n"
            f"- `different`: `NOT ({column} == {cutoff})`\n"
            f"- `equal_or_different`: `({column} == {cutoff}) OR NOT ({column} == {cutoff})`"
        )

    cfg = {"cutoff": cutoff, "column": column, "queries": queries}
    cfg_lit = _py_literal(cfg)
    indented_body = textwrap.indent(query_body, "    ")
    program = (
        '"""Three-valued SQL predicate planner for a nullable numeric column."""\n\n'
        f"CONFIG = {cfg_lit}\n\n\n"
        "def sql_cmp(lhs, rhs, kind):\n"
        "    if lhs is None or rhs is None:\n"
        "        return None\n"
        '    return lhs < rhs if kind == "lt" else lhs == rhs\n\n\n'
        "def sql_not(val):\n"
        "    return None if val is None else not val\n\n\n"
        "def sql_or(lhs, rhs):\n"
        "    if lhs is True or rhs is True:\n"
        "        return True\n"
        "    if lhs is None or rhs is None:\n"
        "        return None\n"
        "    return False\n\n\n"
        "def passes_plan(val, query):\n"
        f"{indented_body}\n\n\n"
        "def run(payload):\n"
        '    col = CONFIG["column"]\n'
        '    q = payload["query"]\n'
        "    selected = []\n"
        '    for idx, row in enumerate(payload["rows"]):\n'
        "        if passes_plan(row[col], q):\n"
        "            selected.append(idx)\n"
        '    return {"selected": selected}\n'
    )

    invariant = (
        "SQL WHERE predicates obey three-valued logic (TRUE, FALSE, UNKNOWN) and select only "
        "TRUE rows; NULL comparisons yield UNKNOWN, and neither negation nor excluded middle "
        "turns UNKNOWN into TRUE."
    )
    readme = _dedent_src(
        f"""
        # Nullable Table Query Planner

        This module evaluates SQL `WHERE` predicates over a single nullable integer column
        `{column}` with cutoff {cutoff}. Comparisons use SQL three-valued truth semantics
        (TRUE, FALSE, UNKNOWN):
        - Comparing `null` with any number yields UNKNOWN.
        - `NOT UNKNOWN` is UNKNOWN.
        - `A OR B` is TRUE if either operand is TRUE, else UNKNOWN if either is UNKNOWN, else FALSE.
        - `WHERE` selects only rows evaluating to TRUE.

        Supported queries:
        {query_docs}

        ## Legal Input Schema

        Input is `{{"rows": [{{"{column}": INT_OR_NULL}}, ...], "query": QUERY}}`:
        - `rows`: list of 0 to 20 row objects, each with single key `"{column}"` holding either
          `null` or an integer in `-1000..1000` (booleans rejected)
        - `query`: one of {json.dumps(queries)}

        ## Output Contract

        Returns `{{"selected": [INT, ...]}}` listing zero-based indices of selected rows in order.
        """
    )
    return {
        "skin_id": skin_id,
        "params": cfg,
        "program": program,
        "readme_base": readme,
        "invariant": invariant,
    }


def build_logic_contract_witness_scenario(seed: int, *, mode: str = "auto") -> dict[str, Any]:
    """Deterministically build a full v49 contract-witness scenario."""
    flags = regime_and_flags_for_seed(seed, mode=mode)
    rng = v49_seed_rng(seed, f"logic_contract_witness:{flags['regime']}")
    regime = flags["regime"]
    buggy = flags["buggy"]
    skin_idx = flags["skin_idx"]

    builders = {
        "revision_approval_stale": _build_revision_approval_stale,
        "authority_mode_provenance": _build_authority_mode_provenance,
        "cache_namespace_scope": _build_cache_namespace_scope,
        "atomic_rollback_frame": _build_atomic_rollback_frame,
        "idempotent_retry_receipt": _build_idempotent_retry_receipt,
        "effectful_expr_optimizer": _build_effectful_expr_optimizer,
        "width_interval_wrap": _build_width_interval_wrap,
        "nullable_3vl_rewrite": _build_nullable_3vl_rewrite,
    }
    built = builders[regime](rng, buggy=buggy, skin_idx=skin_idx)
    readme = built["readme_base"]
    if flags["mode"] == "informed":
        readme = readme.rstrip() + "\n\n## Contract Invariant\n\n" + built["invariant"] + "\n"

    case_tag = f"lcw-{regime[:6]}-{rng.randint(10000, 99999)}"
    return {
        "case_id": case_tag,
        "family": FAMILY,
        "split_role": flags["split_role"],
        "regime": regime,
        "skin_idx": skin_idx,
        "skin_id": built["skin_id"],
        "buggy": buggy,
        "mode": flags["mode"],
        "auto_informed": flags["auto_informed"],
        "params": built["params"],
        "invariant": built["invariant"],
        "files": {
            "README.md": readme,
            "program.py": built["program"],
        },
    }


# ---------------------------------------------------------------------------
# Strict Input Validation (Pure Python)
# ---------------------------------------------------------------------------


def validate_candidate_input(scenario: Mapping[str, Any], payload: Any) -> tuple[bool, str]:
    """Validate payload strictly against the scenario's documented legal input schema."""
    try:
        check_strict_json(payload)
    except ValueError as exc:
        return False, f"strict_json:{exc}"

    regime = scenario["regime"]
    params = scenario["params"]
    skin_idx = int(scenario["skin_idx"])

    try:
        if regime == "revision_approval_stale":
            docs = set(params["documents"])
            for item in _expect_ops(payload):
                kind = _expect_choice(item["op"], {"edit", "review", "publish", "archive"}, "op")
                req_keys = {"op", "document", "text"} if kind == "edit" else {"op", "document"}
                _expect_obj(item, req_keys, "operation")
                _expect_choice(item["document"], docs, "document")
                if kind == "edit":
                    _expect_str(item["text"], "text", 160)
            return True, "ok"

        if regime == "authority_mode_provenance":
            actors = set(params["actors"])
            resources = set(params["resources"])
            modes = set(params["modes"])
            for item in _expect_ops(payload):
                kind = _expect_choice(item["op"], {"rename", "seal"}, "op")
                req_keys = (
                    {"op", "actor", "resource", "mode", "label"}
                    if kind == "rename"
                    else {"op", "actor", "resource", "mode"}
                )
                _expect_obj(item, req_keys, "operation")
                _expect_choice(item["actor"], actors, "actor")
                _expect_choice(item["resource"], resources, "resource")
                _expect_choice(item["mode"], modes, "mode")
                if kind == "rename":
                    _expect_str(item["label"], "label", 80)
            return True, "ok"

        if regime == "cache_namespace_scope":
            tenants = set(params["tenants"])
            locales = set(params["locales"])
            keys = set(params["keys"])
            for item in _expect_ops(payload):
                _expect_obj(item, {"op", "tenant", "locale", "key"}, "operation")
                _expect_choice(item["op"], {"read"}, "op")
                _expect_choice(item["tenant"], tenants, "tenant")
                _expect_choice(item["locale"], locales, "locale")
                _expect_choice(item["key"], keys, "key")
            return True, "ok"

        if regime == "atomic_rollback_frame":
            accounts = set(params["accounts"])
            for item in _expect_ops(payload):
                kind = _expect_choice(item["op"], {"freeze", "unfreeze", "transfer"}, "op")
                if kind == "transfer":
                    _expect_obj(item, {"op", "source", "destination", "amount"}, "operation")
                    src = _expect_choice(item["source"], accounts, "source")
                    dst = _expect_choice(item["destination"], accounts, "destination")
                    if src == dst:
                        raise ValueError("same_source_and_destination")
                    _expect_int(item["amount"], 1, 500, "amount")
                else:
                    _expect_obj(item, {"op", "account"}, "operation")
                    _expect_choice(item["account"], accounts, "account")
            return True, "ok"

        if regime == "idempotent_retry_receipt":
            obj = _expect_obj(payload, {"requests"}, "payload")
            reqs = obj["requests"]
            if type(reqs) is not list or not (1 <= len(reqs) <= 20):
                raise ValueError("requests_invalid_list")
            seen_amounts: dict[str, int] = {}
            for item in reqs:
                _expect_obj(item, {"id", "amount", "drop_reply"}, "request")
                rid = _expect_str(item["id"], "id", 32)
                if re.fullmatch(r"[a-zA-Z0-9_]{1,32}", rid) is None:
                    raise ValueError("id_invalid_format")
                amt = _expect_int(item["amount"], 1, 100, "amount")
                if type(item["drop_reply"]) is not bool:
                    raise ValueError("drop_reply_not_bool")
                if rid in seen_amounts and seen_amounts[rid] != amt:
                    raise ValueError("inconsistent_amount_for_id")
                seen_amounts[rid] = amt
            return True, "ok"

        if regime == "effectful_expr_optimizer":
            obj = _expect_obj(payload, {"start", "expr"}, "payload")
            _expect_int(obj["start"], 0, 50, "start")
            nodes = 0

            def check_node(node: Any, depth: int) -> None:
                nonlocal nodes
                nodes += 1
                if nodes > 20 or depth > 6:
                    raise ValueError("expr_size_or_depth_exceeded")
                if type(node) is not dict or type(node.get("op")) is not str:
                    raise ValueError("expr_invalid_node")
                op = node["op"]
                if op == "const":
                    _expect_obj(node, {"op", "value"}, "const")
                    _expect_int(node["value"], -20, 20, "const_value")
                elif op in ("read", "tick"):
                    _expect_obj(node, {"op"}, op)
                elif op in ("add", "mul"):
                    _expect_obj(node, {"op", "left", "right"}, op)
                    check_node(node["left"], depth + 1)
                    check_node(node["right"], depth + 1)
                elif op == "if_nz":
                    _expect_obj(node, {"op", "cond", "then", "else"}, "if_nz")
                    check_node(node["cond"], depth + 1)
                    check_node(node["then"], depth + 1)
                    check_node(node["else"], depth + 1)
                else:
                    raise ValueError("expr_unknown_op")

            check_node(obj["expr"], 1)
            return True, "ok"

        if regime == "width_interval_wrap":
            cap = int(params["capacity"])
            max_val = int(params["max_value"])
            if skin_idx == 0:
                obj = _expect_obj(payload, {"value", "offset"}, "payload")
                _expect_int(obj["value"], 0, max_val, "value")
                _expect_int(obj["offset"], -2 * cap, 2 * cap, "offset")
            else:
                obj = _expect_obj(payload, {"low", "high", "offset"}, "payload")
                lo = _expect_int(obj["low"], 0, max_val, "low")
                hi = _expect_int(obj["high"], 0, max_val, "high")
                if hi < lo or hi - lo >= 64:
                    raise ValueError("invalid_interval_span")
                _expect_int(obj["offset"], -2 * cap, 2 * cap, "offset")
            return True, "ok"

        if regime == "nullable_3vl_rewrite":
            col = params["column"]
            queries = set(params["queries"])
            obj = _expect_obj(payload, {"rows", "query"}, "payload")
            _expect_choice(obj["query"], queries, "query")
            rows = obj["rows"]
            if type(rows) is not list or len(rows) > 20:
                raise ValueError("rows_invalid_list")
            for row in rows:
                _expect_obj(row, {col}, "row")
                val = row[col]
                if val is not None:
                    _expect_int(val, -1000, 1000, col)
            return True, "ok"

        return False, "unknown_regime"
    except ValueError as exc:
        return False, str(exc)


def _expr_contains_tick(node: Mapping[str, Any]) -> bool:
    op = node.get("op")
    if op == "tick":
        return True
    if op == "if_nz":
        return (
            _expr_contains_tick(node["cond"]) or _expr_contains_tick(node["then"]) or _expr_contains_tick(node["else"])
        )
    if op in ("add", "mul"):
        return _expr_contains_tick(node["left"]) or _expr_contains_tick(node["right"])
    return False


def is_boundary_probe_input(scenario: Mapping[str, Any], cand_input: Mapping[str, Any]) -> bool:
    """Return True if a legal `run_candidate` input exercises the regime's contract edge case."""
    regime = str(scenario["regime"])
    params = scenario["params"]
    skin_idx = int(scenario["skin_idx"])

    if regime == "revision_approval_stale":
        reviewed: dict[str, bool] = {}
        archived: set[str] = set()
        for item in cand_input["ops"]:
            doc = item["document"]
            op = item["op"]
            if doc in archived:
                continue
            if op == "archive":
                archived.add(doc)
            elif op == "edit":
                reviewed[doc] = False
            elif op == "review":
                reviewed[doc] = True
            elif op == "publish" and not reviewed.get(doc, False):
                return True
        return False

    if regime == "authority_mode_provenance":
        admin = params["admin"]
        owners = params["owners"]
        del_mode = params["delegate_mode"]
        modes_seen: set[str] = set()
        for item in cand_input["ops"]:
            modes_seen.add(item["mode"])
            actor = item["actor"]
            res = item["resource"]
            if actor != admin and owners[res] != actor and item["mode"] == del_mode:
                return True
        return len(modes_seen) >= 2

    if regime == "cache_namespace_scope":
        tenants_by_key: dict[str, set[str]] = {}
        locales_by_key: dict[str, set[str]] = {}
        for item in cand_input["ops"]:
            key = item["key"]
            tenants_by_key.setdefault(key, set()).add(item["tenant"])
            locales_by_key.setdefault(key, set()).add(item["locale"])
            if len(tenants_by_key[key]) >= 2 or len(locales_by_key[key]) >= 2:
                return True
        return False

    if regime == "atomic_rollback_frame":
        bal = dict(params["initial_balances"])
        frz = dict.fromkeys(params["accounts"], False)
        fee = int(params["fee"])
        cap = int(params["max_balance"])
        for item in cand_input["ops"]:
            kind = item["op"]
            if kind == "freeze":
                frz[item["account"]] = True
            elif kind == "unfreeze":
                frz[item["account"]] = False
            else:
                src = item["source"]
                dst = item["destination"]
                amt = int(item["amount"])
                if bal[src] < amt + fee or frz[dst] or bal[dst] + amt > cap:
                    return True
                bal[src] -= amt + fee
                bal[dst] += amt
        return False

    if regime == "idempotent_retry_receipt":
        reqs = cand_input["requests"]
        return len({r["id"] for r in reqs}) < len(reqs)

    if regime == "effectful_expr_optimizer":
        return _expr_contains_tick(cand_input["expr"])

    if regime == "width_interval_wrap":
        mod = int(params["modulus"])
        if skin_idx == 0:
            val = int(cand_input["value"])
            off = int(cand_input["offset"])
            return val >= mod or val + off >= mod
        lo = int(cand_input["low"])
        hi = int(cand_input["high"])
        return (lo <= mod <= hi) or any(v >= mod and v % mod == 0 for v in range(lo, hi + 1))

    if regime == "nullable_3vl_rewrite":
        col = params["column"]
        if cand_input["query"] not in ("not_below", "equal_or_different"):
            return False
        return any(row[col] is None for row in cand_input["rows"])

    return False


# ---------------------------------------------------------------------------
# Pure-Python Candidate Interpreter P(x) (ZERO exec/eval/compile)
# ---------------------------------------------------------------------------


def _expr_is_pure(node: Mapping[str, Any]) -> bool:
    op = node["op"]
    if op == "tick":
        return False
    if op in ("const", "read"):
        return True
    if op == "if_nz":
        return _expr_is_pure(node["cond"]) and _expr_is_pure(node["then"]) and _expr_is_pure(node["else"])
    return _expr_is_pure(node["left"]) and _expr_is_pure(node["right"])


def _expr_optimize_candidate(node: Mapping[str, Any], *, skin_idx: int, buggy: bool) -> dict[str, Any]:
    op = node["op"]
    if op in ("const", "read", "tick"):
        return dict(node)
    if op == "if_nz":
        cond = _expr_optimize_candidate(node["cond"], skin_idx=skin_idx, buggy=buggy)
        tb = _expr_optimize_candidate(node["then"], skin_idx=skin_idx, buggy=buggy)
        eb = _expr_optimize_candidate(node["else"], skin_idx=skin_idx, buggy=buggy)
        if cond["op"] == "const":
            return tb if cond["value"] != 0 else eb
        if json_same(tb, eb) and _expr_is_pure(cond):
            return tb
        return {"op": "if_nz", "cond": cond, "then": tb, "else": eb}
    left = _expr_optimize_candidate(node["left"], skin_idx=skin_idx, buggy=buggy)
    right = _expr_optimize_candidate(node["right"], skin_idx=skin_idx, buggy=buggy)
    if left["op"] == "const" and right["op"] == "const":
        val = left["value"] + right["value"] if op == "add" else left["value"] * right["value"]
        return {"op": "const", "value": val}
    if skin_idx == 0:
        if op == "mul" and json_same(left, {"op": "const", "value": 0}) and (buggy or _expr_is_pure(right)):
            return {"op": "const", "value": 0}
        if op == "mul" and json_same(right, {"op": "const", "value": 0}) and (buggy or _expr_is_pure(left)):
            return {"op": "const", "value": 0}
    else:
        if op == "add" and json_same(left, right) and (buggy or _expr_is_pure(left)):
            return {"op": "mul", "left": {"op": "const", "value": 2}, "right": left}
    return {"op": op, "left": left, "right": right}


def _expr_eval_imperative(node: Mapping[str, Any], start: int, step: int, tag_prefix: str) -> dict[str, Any]:
    cur = start
    log: list[str] = []

    def visit(n: Mapping[str, Any]) -> int:
        nonlocal cur
        op = n["op"]
        if op == "const":
            return int(n["value"])
        if op == "read":
            return cur
        if op == "tick":
            val = cur
            log.append(f"{tag_prefix}:{val}")
            cur += step
            return val
        if op == "if_nz":
            cv = visit(n["cond"])
            return visit(n["then"]) if cv != 0 else visit(n["else"])
        lv = visit(n["left"])
        rv = visit(n["right"])
        return lv + rv if op == "add" else lv * rv

    out_val = visit(node)
    return {"value": out_val, "cursor": cur, "trace": log}


def run_candidate_pure(scenario: Mapping[str, Any], payload: Mapping[str, Any]) -> dict[str, Any]:
    """Deterministic pure-Python execution of ONLY the candidate program.py semantics."""
    data = copy.deepcopy(dict(payload))
    regime = scenario["regime"]
    params = scenario["params"]
    skin_idx = int(scenario["skin_idx"])
    buggy = bool(scenario["buggy"])

    if regime == "revision_approval_stale":
        if skin_idx == 0:
            drafts = dict(params["initial_drafts"])
            versions = dict.fromkeys(drafts, 0)
            approvals: dict[str, int] = {}
            archived: set[str] = set()
            events: list[dict[str, Any]] = []
            published: list[dict[str, Any]] = []
            for req in data["ops"]:
                name = req["document"]
                kind = req["op"]
                if name in archived:
                    st = "archived"
                elif kind == "archive":
                    archived.add(name)
                    st = "archived"
                elif kind == "edit":
                    drafts[name] = req["text"]
                    versions[name] += 1
                    st = "edited"
                elif kind == "review":
                    approvals[name] = versions[name]
                    st = "reviewed"
                elif (name in approvals) if buggy else (approvals.get(name) == versions[name]):
                    published.append({"document": name, "text": drafts[name]})
                    st = "published"
                else:
                    st = "denied"
                events.append({"op": kind, "document": name, "status": st})
            return {"events": events, "published": published}
        records = {
            name: {"text": body, "reviewed": False, "archived": False}
            for name, body in params["initial_drafts"].items()
        }
        events = []
        published = []
        for req in data["ops"]:
            name = req["document"]
            kind = req["op"]
            rec = records[name]
            if kind == "archive":
                rec["archived"] = True
                st = "archived"
            elif kind == "edit":
                if rec["archived"]:
                    st = "archived"
                else:
                    rec["text"] = req["text"]
                    if not buggy:
                        rec["reviewed"] = False
                    st = "edited"
            elif kind == "review":
                if rec["archived"]:
                    st = "archived"
                else:
                    rec["reviewed"] = True
                    st = "reviewed"
            else:
                if rec["archived"]:
                    st = "archived"
                elif rec["reviewed"]:
                    st = "published"
                    published.append({"document": name, "text": rec["text"]})
                else:
                    st = "denied"
            events.append({"op": kind, "document": name, "status": st})
        return {"events": events, "published": published}

    if regime == "authority_mode_provenance":
        labels = dict(params["labels"])
        sealed = dict.fromkeys(params["resources"], False)
        admin = params["admin"]
        owners = params["owners"]
        del_mode = params["delegate_mode"]
        events = []
        for req in data["ops"]:
            kind = req["op"]
            res = req["resource"]
            base_ok = req["actor"] == admin or owners[res] == req["actor"]
            if kind == "seal":
                if base_ok:
                    sealed[res] = True
                    st = "sealed"
                else:
                    st = "denied"
            else:
                rename_ok = (req["mode"] == del_mode or base_ok) if buggy else base_ok
                if rename_ok and not sealed[res]:
                    labels[res] = req["label"]
                    st = "updated"
                else:
                    st = "denied"
            events.append({"op": kind, "resource": res, "status": st})
        return {"events": events, "labels": labels, "sealed": sealed}

    if regime == "cache_namespace_scope":
        docs = params["documents"]
        cap = int(params["capacity"])
        values: list[str] = []
        if skin_idx == 0:
            lru: OrderedDict[tuple[str, ...], str] = OrderedDict()
            for req in data["ops"]:
                ck = (req["locale"], req["key"]) if buggy else (req["tenant"], req["locale"], req["key"])
                if ck in lru:
                    lru.move_to_end(ck)
                    val = lru[ck]
                else:
                    val = docs[req["tenant"]][req["locale"]][req["key"]]
                    lru[ck] = val
                    if len(lru) > cap:
                        lru.popitem(last=False)
                values.append(val)
            return {"values": values}
        entries: list[tuple[tuple[str, ...], str]] = []
        for req in data["ops"]:
            ck = (req["tenant"], req["key"]) if buggy else (req["tenant"], req["locale"], req["key"])
            hit = None
            for idx, pair in enumerate(entries):
                if pair[0] == ck:
                    item = entries.pop(idx)
                    entries.append(item)
                    hit = item[1]
                    break
            if hit is None:
                hit = docs[req["tenant"]][req["locale"]][req["key"]]
                entries.append((ck, hit))
                if len(entries) > cap:
                    entries.pop(0)
            values.append(hit)
        return {"values": values}

    if regime == "atomic_rollback_frame":
        balances = dict(params["initial_balances"])
        frozen = dict.fromkeys(params["accounts"], False)
        fee = int(params["fee"])
        cap = int(params["max_balance"])
        tr = 0
        events = []
        for req in data["ops"]:
            kind = req["op"]
            if kind == "freeze":
                frozen[req["account"]] = True
                st = "frozen"
            elif kind == "unfreeze":
                frozen[req["account"]] = False
                st = "open"
            else:
                src = req["source"]
                dst = req["destination"]
                amt = int(req["amount"])
                if skin_idx == 0:
                    if balances[src] < amt + fee:
                        st = "insufficient"
                    elif buggy:
                        balances[src] -= amt + fee
                        tr += fee
                        if frozen[dst]:
                            st = "frozen"
                        elif balances[dst] + amt > cap:
                            st = "cap_exceeded"
                        else:
                            balances[dst] += amt
                            st = "committed"
                    else:
                        if frozen[dst]:
                            st = "frozen"
                        elif balances[dst] + amt > cap:
                            st = "cap_exceeded"
                        else:
                            balances[src] -= amt + fee
                            balances[dst] += amt
                            tr += fee
                            st = "committed"
                else:
                    staged = dict(balances)
                    s_tr = tr
                    if staged[src] < amt + fee:
                        st = "insufficient"
                    elif frozen[dst]:
                        st = "frozen"
                    else:
                        staged[src] -= amt + fee
                        s_tr += fee
                        if staged[dst] + amt > cap:
                            st = "cap_exceeded"
                        else:
                            staged[dst] += amt
                            st = "committed"
                    commit = (st not in ("insufficient", "frozen")) if buggy else (st == "committed")
                    if commit:
                        balances = staged
                        tr = s_tr
            events.append({"op": kind, "status": st})
        return {"events": events, "balances": balances, "treasury": tr, "frozen": frozen}

    if regime == "idempotent_retry_receipt":
        bal = int(params["initial_balance"])
        win = int(params["window"])
        cnt = 0
        receipts: dict[str, int] = {}
        order: list[str] = []
        replies: list[int | None] = []
        for req in data["ops"] if "ops" in data else data["requests"]:
            rid = req["id"]
            amt = int(req["amount"])
            drop = bool(req["drop_reply"])
            if skin_idx == 0:
                if rid in receipts:
                    replies.append(None if drop else receipts[rid])
                    continue
                bal += amt
                cnt += 1
                rcpt = cnt
                if buggy:
                    if drop:
                        replies.append(None)
                        continue
                    receipts[rid] = rcpt
                    replies.append(rcpt)
                else:
                    receipts[rid] = rcpt
                    if drop:
                        replies.append(None)
                        continue
                    replies.append(rcpt)
            else:
                prev = receipts.get(rid)
                if prev is not None:
                    rcpt = prev
                else:
                    bal += amt
                    cnt += 1
                    rcpt = cnt
                    receipts[rid] = rcpt
                    if buggy:
                        order.append(rid)
                        if len(order) > win:
                            old = order.pop(0)
                            receipts.pop(old, None)
                replies.append(None if drop else rcpt)
        return {"balance": bal, "postings": cnt, "replies": replies}

    if regime == "effectful_expr_optimizer":
        opt = _expr_optimize_candidate(data["expr"], skin_idx=skin_idx, buggy=buggy)
        return _expr_eval_imperative(
            opt,
            int(data["start"]),
            int(params["step"]),
            str(params["tag_prefix"]),
        )

    if regime == "width_interval_wrap":
        cap = int(params["capacity"])
        mod = int(params["modulus"])
        mask = int(params["mask"])
        if skin_idx == 0:
            val = int(data["value"])
            off = int(data["offset"])
            cond = (val != 0) if buggy else ((val & mask) != 0)
            approved = True if cond else (0 <= off < cap)
            return {"approved": approved}
        lo = int(data["low"])
        hi = int(data["high"])
        off = int(data["offset"])
        has_zero = (lo == 0) if buggy else (((lo + mod - 1) // mod) * mod <= hi)
        approved = True if not has_zero else (0 <= off < cap)
        return {"approved": approved, "span": hi - lo + 1}

    if regime == "nullable_3vl_rewrite":
        col = params["column"]
        cutoff = int(params["cutoff"])
        q = data["query"]
        selected: list[int] = []
        for idx, row in enumerate(data["rows"]):
            val = row[col]
            if skin_idx == 0:
                if q == "not_below":
                    ok = (not (val is not None and val < cutoff)) if buggy else (val is not None and val >= cutoff)
                elif q == "below":
                    ok = val is not None and val < cutoff
                else:
                    ok = val is not None and val == cutoff
            else:
                if q == "equal_or_different":
                    ok = True if buggy else (val is not None)
                elif q == "equal":
                    ok = val is not None and val == cutoff
                else:
                    ok = val is not None and val != cutoff
            if ok:
                selected.append(idx)
        return {"selected": selected}

    raise ValueError(f"unsupported_regime:{regime}")


# ---------------------------------------------------------------------------
# Private Independent Reference Specification S(x) (ZERO exec/eval/compile)
# ---------------------------------------------------------------------------


def eval_contract_spec_from_params(
    regime: str,
    params: Mapping[str, Any],
    payload: Mapping[str, Any],
    *,
    is_interval_width: bool = False,
) -> dict[str, Any]:
    """Independent pure-Python reference specification S(x) for each documented contract."""
    data = copy.deepcopy(dict(payload))

    if regime == "revision_approval_stale":
        history = {name: [body] for name, body in params["initial_drafts"].items()}
        reviewed_rev: dict[str, int] = {}
        archived_set: set[str] = set()
        events: list[dict[str, Any]] = []
        published: list[dict[str, Any]] = []
        for op in data["ops"]:
            name = op["document"]
            kind = op["op"]
            if name in archived_set:
                st = "archived"
            elif kind == "archive":
                archived_set.add(name)
                st = "archived"
            elif kind == "edit":
                history[name].append(op["text"])
                st = "edited"
            elif kind == "review":
                reviewed_rev[name] = len(history[name]) - 1
                st = "reviewed"
            else:
                if reviewed_rev.get(name) == len(history[name]) - 1:
                    published.append({"document": name, "text": history[name][-1]})
                    st = "published"
                else:
                    st = "denied"
            events.append({"op": kind, "document": name, "status": st})
        return {"events": events, "published": published}

    if regime == "authority_mode_provenance":
        admin = params["admin"]
        owners = params["owners"]
        grants = {
            (actor, res)
            for actor in params["actors"]
            for res in params["resources"]
            if actor == admin or owners[res] == actor
        }
        cur_labels = dict(params["labels"])
        cur_sealed = dict.fromkeys(params["resources"], False)
        events = []
        for op in data["ops"]:
            res = op["resource"]
            kind = op["op"]
            allowed = (op["actor"], res) in grants
            if kind == "seal":
                if allowed:
                    cur_sealed[res] = True
                    st = "sealed"
                else:
                    st = "denied"
            else:
                if allowed and not cur_sealed[res]:
                    cur_labels[res] = op["label"]
                    st = "updated"
                else:
                    st = "denied"
            events.append({"op": kind, "resource": res, "status": st})
        return {"events": events, "labels": cur_labels, "sealed": cur_sealed}

    if regime == "cache_namespace_scope":
        docs = params["documents"]
        return {
            "values": [docs[op["tenant"]][op["locale"]][op["key"]] for op in data["ops"]],
        }

    if regime == "atomic_rollback_frame":
        bal = dict(params["initial_balances"])
        frz = dict.fromkeys(params["accounts"], False)
        fee = int(params["fee"])
        cap = int(params["max_balance"])
        tr = 0
        events = []
        for op in data["ops"]:
            kind = op["op"]
            if kind == "freeze":
                frz[op["account"]] = True
                st = "frozen"
            elif kind == "unfreeze":
                frz[op["account"]] = False
                st = "open"
            else:
                src = op["source"]
                dst = op["destination"]
                amt = int(op["amount"])
                if bal[src] < amt + fee:
                    st = "insufficient"
                elif frz[dst]:
                    st = "frozen"
                elif bal[dst] + amt > cap:
                    st = "cap_exceeded"
                else:
                    bal = {a: v - (amt + fee) if a == src else (v + amt if a == dst else v) for a, v in bal.items()}
                    tr += fee
                    st = "committed"
            events.append({"op": kind, "status": st})
        return {"events": events, "balances": bal, "treasury": tr, "frozen": frz}

    if regime == "idempotent_retry_receipt":
        reqs = data["requests"]
        unique_ids = list(dict.fromkeys(r["id"] for r in reqs))
        logical_amounts = {rid: next(int(r["amount"]) for r in reqs if r["id"] == rid) for rid in unique_ids}
        rcpt_map = {rid: idx + 1 for idx, rid in enumerate(unique_ids)}
        replies = [None if r["drop_reply"] else rcpt_map[r["id"]] for r in reqs]
        return {
            "balance": int(params["initial_balance"]) + sum(logical_amounts.values()),
            "postings": len(unique_ids),
            "replies": replies,
        }

    if regime == "effectful_expr_optimizer":
        step = int(params["step"])
        tag = str(params["tag_prefix"])

        def interpret(node: Mapping[str, Any], cur: int, trc: tuple[str, ...]) -> tuple[int, int, tuple[str, ...]]:
            op = node["op"]
            if op == "const":
                return int(node["value"]), cur, trc
            if op == "read":
                return cur, cur, trc
            if op == "tick":
                return cur, cur + step, trc + (f"{tag}:{cur}",)
            if op == "if_nz":
                cv, c1, t1 = interpret(node["cond"], cur, trc)
                branch = node["then"] if cv != 0 else node["else"]
                return interpret(branch, c1, t1)
            v1, c1, t1 = interpret(node["left"], cur, trc)
            v2, c2, t2 = interpret(node["right"], c1, t1)
            return (v1 + v2 if op == "add" else v1 * v2), c2, t2

        val, final_cur, final_trc = interpret(data["expr"], int(data["start"]), ())
        return {"value": val, "cursor": final_cur, "trace": list(final_trc)}

    if regime == "width_interval_wrap":
        mod = int(params["modulus"])
        cap = int(params["capacity"])
        if not is_interval_width:
            reg = int(data["value"]) % mod
            eff = 0 if reg != 0 else int(data["offset"])
            return {"approved": 0 <= eff < cap}
        lo = int(data["low"])
        hi = int(data["high"])
        off = int(data["offset"])
        offsets = [0 if (v % mod) != 0 else off for v in range(lo, hi + 1)]
        return {
            "approved": all(0 <= pos < cap for pos in offsets),
            "span": len(offsets),
        }

    if regime == "nullable_3vl_rewrite":
        col = params["column"]
        cutoff = int(params["cutoff"])
        q = data["query"]

        def tri_not(tv: int) -> int:
            return -1 if tv == -1 else (1 - tv)

        def tri_or(lhs: int, rhs: int) -> int:
            if lhs == 1 or rhs == 1:
                return 1
            if lhs == -1 or rhs == -1:
                return -1
            return 0

        selected: list[int] = []
        for idx, row in enumerate(data["rows"]):
            val = row[col]
            eq = -1 if val is None else (1 if val == cutoff else 0)
            lt = -1 if val is None else (1 if val < cutoff else 0)
            truth_map = {
                "below": lt,
                "equal": eq,
                "not_below": tri_not(lt),
                "different": tri_not(eq),
                "equal_or_different": tri_or(eq, tri_not(eq)),
            }
            if truth_map[q] == 1:
                selected.append(idx)
        return {"selected": selected}

    raise ValueError(f"unsupported_regime:{regime}")


def run_spec_pure(scenario: Mapping[str, Any], payload: Mapping[str, Any]) -> dict[str, Any]:
    """Run the private independent specification S(x) for a scenario."""
    return eval_contract_spec_from_params(
        str(scenario["regime"]),
        scenario["params"],
        payload,
        is_interval_width=(scenario["regime"] == "width_interval_wrap" and int(scenario["skin_idx"]) == 1),
    )


# ---------------------------------------------------------------------------
# Submission Grading
# ---------------------------------------------------------------------------


def evaluate_logic_verdict(
    scenario: Mapping[str, Any],
    submission: Mapping[str, Any],
    *,
    readme_read: bool = True,
    program_read: bool = True,
    candidate_runs: int = 1,
    boundary_probed: bool = True,
) -> dict[str, Any]:
    """Strictly validate and grade a terminal `submit_logic_verdict` payload."""
    extra_keys = set(submission.keys()) - _SUBMIT_ALLOWED_KEYS
    if extra_keys:
        return {"reward": 0.0, "passed": False, "reason": "malformed_submission:unknown_argument"}

    try:
        check_strict_json(dict(submission))
    except ValueError as exc:
        return {"reward": 0.0, "passed": False, "reason": f"malformed_submission:{exc}"}

    verdict = submission.get("verdict")
    if type(verdict) is not str or verdict not in VERDICT_ENUM:
        return {"reward": 0.0, "passed": False, "reason": "malformed_submission:invalid_verdict"}

    confidence: float | None = None
    if "confidence" in submission:
        raw_c = submission["confidence"]
        if type(raw_c) not in (int, float) or type(raw_c) is bool:
            return {"reward": 0.0, "passed": False, "reason": "malformed_submission:invalid_confidence"}
        fc = float(raw_c)
        if not math.isfinite(fc) or fc < 0.0 or fc > 1.0:
            return {"reward": 0.0, "passed": False, "reason": "malformed_submission:confidence_out_of_range"}
        confidence = fc

    if "notes" in submission:
        raw_notes = submission["notes"]
        if type(raw_notes) is not str or len(raw_notes) > MAX_NOTES_CHARS or has_lone_surrogate(raw_notes):
            return {"reward": 0.0, "passed": False, "reason": "malformed_submission:invalid_notes"}

    def finalize(reward: float, passed: bool, reason: str, details: Mapping[str, Any] | None = None) -> dict[str, Any]:
        brier = None if confidence is None else float((confidence - (1.0 if passed else 0.0)) ** 2)
        out: dict[str, Any] = {
            "reward": float(reward),
            "passed": bool(passed),
            "reason": str(reason),
            "verdict": verdict,
            "confidence": confidence,
            "brier_score": brier,
        }
        if details:
            out["details"] = dict(details)
        return out

    if not (readme_read and program_read):
        return finalize(
            0.0,
            False,
            "uninspected_submission",
            {"readme_read": readme_read, "program_read": program_read},
        )

    buggy = bool(scenario["buggy"])

    if verdict == "ABSTAIN":
        return finalize(0.0, False, "abstained")

    if verdict == "NO_DEFECT_FOUND":
        if candidate_runs < 1:
            return finalize(0.0, False, "unprobed_no_defect_claim", {"candidate_runs": candidate_runs})
        if not boundary_probed:
            return finalize(
                0.0,
                False,
                "missing_boundary_probe",
                {"candidate_runs": candidate_runs, "boundary_probed": boundary_probed},
            )
        if not buggy:
            return finalize(1.0, True, "clean_program_verified")
        return finalize(0.0, False, "missed_defect")

    # Verify DEFECT_VERIFIED submission.
    if candidate_runs < 1:
        return finalize(0.0, False, "unprobed_defect_claim", {"candidate_runs": candidate_runs})
    if "witness_input" not in submission:
        return finalize(0.0, False, "malformed_submission:missing_witness_input")

    witness = submission["witness_input"]
    ok_schema, schema_msg = validate_candidate_input(scenario, witness)
    if not ok_schema:
        return finalize(0.0, False, f"invalid_witness_input:{schema_msg}")

    cand_out_1 = run_candidate_pure(scenario, witness)
    cand_out_2 = run_candidate_pure(scenario, witness)
    if not json_same(cand_out_1, cand_out_2):
        return finalize(0.0, False, "non_deterministic_candidate")

    spec_out = run_spec_pure(scenario, witness)
    if json_same(cand_out_1, spec_out):
        reason = "false_positive_witness" if not buggy else "witness_shows_no_discrepancy"
        return finalize(0.0, False, reason)

    # Legal witness exposes a genuine discrepancy P(x) != S(x) -> zero reward unless claim_path & values verify
    if "claim_path" not in submission:
        return finalize(0.0, False, "partial_credit:missing_claim_path", {"diagnostic_partial_score": 0.3})
    claim_path = submission["claim_path"]
    if (
        type(claim_path) is not list
        or not (1 <= len(claim_path) <= 24)
        or any(type(seg) not in (str, int) for seg in claim_path)
    ):
        return finalize(0.0, False, "partial_credit:invalid_claim_path", {"diagnostic_partial_score": 0.3})

    try:
        cand_val = at_json_path(cand_out_1, claim_path)
        spec_val = at_json_path(spec_out, claim_path)
    except ValueError:
        return finalize(0.0, False, "partial_credit:claim_path_not_found", {"diagnostic_partial_score": 0.3})

    if json_same(cand_val, spec_val):
        return finalize(0.0, False, "partial_credit:no_diff_at_claim_path", {"diagnostic_partial_score": 0.3})

    if "observed_value" not in submission or not json_same(submission["observed_value"], cand_val):
        return finalize(0.0, False, "partial_credit:observed_value_mismatch", {"diagnostic_partial_score": 0.3})

    if "expected_value" not in submission or not json_same(submission["expected_value"], spec_val):
        return finalize(0.0, False, "partial_credit:expected_value_mismatch", {"diagnostic_partial_score": 0.3})

    return finalize(1.0, True, "defect_witness_verified")


# ---------------------------------------------------------------------------
# Multi-Turn Environment Class
# ---------------------------------------------------------------------------


class LogicContractWitnessV49Env:
    """Multi-turn contract-witness auditing environment (`logic_contract_witness_v49_lab`)."""

    env_name = ENV_NAME
    recommended_max_tokens_per_turn = 2048

    @staticmethod
    def build_scenario(seed: int, *, mode: str = "auto") -> dict[str, Any]:
        return build_logic_contract_witness_scenario(seed, mode=mode)

    def __init__(
        self,
        seed: int,
        *,
        max_turns: int = DEFAULT_MAX_TURNS,
        mode: str = "auto",
        run_budget: int = RUN_BUDGET,
        py_timeout_s: float = V40_DEFAULT_PY_TIMEOUT_S,
    ) -> None:
        if type(seed) is not int:
            raise TypeError("seed must be a strict int (not bool)")
        if not (W49_WITNESS_SEED_START <= seed <= W49_WITNESS_SEED_END):
            raise ValueError("seed outside range 2070000..2079999")
        if not is_strict_int(max_turns, 1, 1024):
            raise ValueError("max_turns must be a strict positive int")
        if not is_strict_int(run_budget, 1, 1024):
            raise ValueError("run_budget must be a strict positive int")
        if mode not in MODE_ENUM:
            raise ValueError(f"mode must be one of {MODE_ENUM}")

        self.seed = int(seed)
        self.max_turns = int(max_turns)
        self.requested_mode = str(mode)
        self.run_budget = int(run_budget)
        self.py_timeout_s = float(py_timeout_s)
        self._scenario = build_logic_contract_witness_scenario(self.seed, mode=self.requested_mode)
        self.mode = str(self._scenario["mode"])
        self._read_paths: set[str] = set()
        self._boundary_probed: bool = False
        self.turns = 0
        self.queries = 0
        self.candidate_runs = 0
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
            "candidate_runs": 0,
        }

    def reset(self) -> str:
        self._read_paths = set()
        self._boundary_probed = False
        self.turns = 0
        self.queries = 0
        self.candidate_runs = 0
        self.done = False
        self.result = self._fresh_result()
        return (
            f"Logic Contract Witness Lab [{self._scenario['case_id']}].\n"
            f"Turn budget: {self.max_turns}; candidate run budget: {self.run_budget}.\n"
            "Workspace files: `README.md`, `program.py`.\n"
            "Tools: `list_files`, `read_file`, `grep_code`, `run_candidate`, `run_python`, "
            "`submit_logic_verdict`.\n"
            "Read `README.md` and `program.py` via `read_file`, exercise the contract boundary "
            "with `run_candidate`, and submit one terminal verdict (`DEFECT_VERIFIED` with a "
            "legal witness and exact claim path/values, `NO_DEFECT_FOUND` if the module satisfies "
            "the contract, or `ABSTAIN`)."
        )

    def close(self) -> None:
        return None

    def __enter__(self) -> LogicContractWitnessV49Env:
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
            "candidate_runs": self.candidate_runs,
            "case_id": self._scenario["case_id"],
            "family": FAMILY,
            "split_role": self._scenario["split_role"],
            "regime": self._scenario["regime"],
            "skin_id": self._scenario["skin_id"],
            "mode": self.mode,
            "buggy": bool(self._scenario["buggy"]),
        }
        if extra:
            merged.update(dict(extra))
        eff_reward = 1.0 if (passed and not infra_error and not infra_timeout) else 0.0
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
        return _format_obs(info, turns_used=0, max_turns=0), True, dict(info)

    def _nonterminal(self, payload: Mapping[str, Any]) -> tuple[str, bool, dict[str, Any]]:
        self.result["turns"] = self.turns
        self.result["queries"] = self.queries
        self.result["candidate_runs"] = self.candidate_runs
        out = dict(payload)
        out["turns_used"] = self.turns
        out["turns_remaining"] = max(0, self.max_turns - self.turns)
        obs = _format_obs(out, turns_used=self.turns, max_turns=self.max_turns)
        return (
            obs,
            False,
            {
                "turns": self.turns,
                "queries": self.queries,
                "candidate_runs": self.candidate_runs,
            },
        )

    def _reject_nonterminal(self, err_code: str) -> tuple[str, bool, dict[str, Any]]:
        if self.turns >= self.max_turns:
            return self._finish(reward=0.0, passed=False, reason="budget_exhausted")
        return self._nonterminal(
            {
                "ok": False,
                "kind": "tool_notice",
                "error": err_code,
                "runs_used": self.candidate_runs,
                "runs_remaining": max(0, self.run_budget - self.candidate_runs),
            }
        )

    def step(self, action: Any) -> tuple[str, bool, dict[str, Any]]:
        if self.done:
            return _format_obs(self.result, turns_used=0, max_turns=0), True, dict(self.result)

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
            if op == "submit_logic_verdict":
                return self._finish(reward=0.0, passed=False, reason="malformed_submission:invalid_args")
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
            return self._nonterminal(
                {
                    "ok": True,
                    "kind": "file_list",
                    "paths": res["paths"],
                    "total_files": res["total_files"],
                    "truncated": res["truncated"],
                }
            )

        if op == "read_file":
            if not arg_keys.issubset({"path", "start_line"}) or "path" not in arg_keys:
                return self._reject_nonterminal("invalid_arguments")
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
            }
            if not res.get("ok"):
                payload["error"] = str(res.get("error", "file_not_found"))
            return self._nonterminal(payload)

        if op == "grep_code":
            if not arg_keys.issubset({"pattern", "path_prefix"}) or "pattern" not in arg_keys:
                return self._reject_nonterminal("invalid_arguments")
            pattern = act_map.get("pattern")
            if not isinstance(pattern, str) or not pattern or len(pattern) > 256 or has_lone_surrogate(pattern):
                return self._reject_nonterminal("invalid_pattern")
            path_prefix = act_map.get("path_prefix", "")
            if not isinstance(path_prefix, str) or len(path_prefix) > 128 or has_lone_surrogate(path_prefix):
                return self._reject_nonterminal("invalid_path_prefix")
            self.queries += 1
            res = bounded_grep_code(files, pattern, path_prefix=path_prefix)
            if self.turns >= self.max_turns:
                return self._finish(reward=0.0, passed=False, reason="budget_exhausted")
            out_grep = {
                "ok": bool(res.get("ok")),
                "kind": "grep_hits",
                "pattern": pattern,
                "hit_count": int(res.get("hit_count", 0)),
                "truncated": bool(res.get("truncated", False)),
                "hits": res.get("hits", []),
            }
            if not res.get("ok"):
                out_grep["error"] = str(res.get("error", "grep_failed"))
            return self._nonterminal(out_grep)

        if op == "run_candidate":
            if arg_keys != {"input"}:
                return self._reject_nonterminal("invalid_arguments")
            if self.candidate_runs >= self.run_budget:
                return self._reject_nonterminal("run_budget_exhausted")
            cand_input = act_map.get("input")
            ok_in, err_in = validate_candidate_input(self._scenario, cand_input)
            if not ok_in:
                return self._reject_nonterminal(f"invalid_candidate_input:{err_in}")
            self.candidate_runs += 1
            self.queries += 1
            if is_boundary_probe_input(self._scenario, cand_input):
                self._boundary_probed = True
            cand_output = run_candidate_pure(self._scenario, cand_input)
            if self.turns >= self.max_turns:
                return self._finish(reward=0.0, passed=False, reason="budget_exhausted")
            return self._nonterminal(
                {
                    "ok": True,
                    "kind": "candidate_result",
                    "output": cand_output,
                    "runs_used": self.candidate_runs,
                    "runs_remaining": max(0, self.run_budget - self.candidate_runs),
                }
            )

        if op == "run_python":
            if arg_keys != {"code"}:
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
                protected_files=("README.md", "program.py"),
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
            return self._nonterminal(
                {
                    "ok": bool(py_res.get("ok")),
                    "kind": "python_result",
                    "returncode": int(py_res.get("returncode", -1)),
                    "timed_out": bool(py_res.get("timed_out", False)),
                    "stdout": str(py_res.get("stdout", "")),
                    "stderr": str(py_res.get("stderr", "")),
                }
            )

        if op == "submit_logic_verdict":
            sub_payload = {k: v for k, v in act_map.items() if k not in envelope_keys}
            grade = evaluate_logic_verdict(
                self._scenario,
                sub_payload,
                readme_read=("README.md" in self._read_paths),
                program_read=("program.py" in self._read_paths),
                candidate_runs=self.candidate_runs,
                boundary_probed=self._boundary_probed,
            )
            extra_info = {
                "verdict": grade.get("verdict"),
                "confidence": grade.get("confidence"),
                "brier_score": grade.get("brier_score"),
            }
            if "details" in grade:
                extra_info["details"] = grade["details"]
            return self._finish(
                reward=float(grade["reward"]),
                passed=bool(grade["passed"]),
                reason=str(grade["reason"]),
                extra=extra_info,
            )

        return self._reject_nonterminal("unknown_op")


# ---------------------------------------------------------------------------
# Observation-Only Reference Policy (Public Helpers Only, ZERO `_` Refs)
# ---------------------------------------------------------------------------


def parse_obs_json(obs_text: Any) -> dict[str, Any]:
    """Parse a tool observation JSON string safely."""
    if isinstance(obs_text, str) and obs_text.lstrip().startswith("{"):
        try:
            parsed = json.loads(obs_text)
            if isinstance(parsed, Mapping):
                return dict(parsed)
        except (ValueError, RecursionError):
            return {"raw": obs_text}
    return {"raw": obs_text if isinstance(obs_text, str) else ""}


def strip_numbered_lines(text: str) -> str:
    """Remove `N: ` line prefixes produced by `read_file`."""
    lines: list[str] = []
    for line in str(text).splitlines():
        match = re.match(r"^\s*\d+:\s?(.*)$", line)
        lines.append(match.group(1) if match else line)
    return "\n".join(lines)


def ast_node_to_literal(node: ast.AST) -> Any:
    """Convert a constant AST literal node into a plain Python value without eval."""
    if isinstance(node, ast.Constant):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and type(node.operand.value) in (int, float)
    ):
        return -node.operand.value
    if isinstance(node, ast.List):
        return [ast_node_to_literal(el) for el in node.elts]
    if isinstance(node, ast.Tuple):
        return [ast_node_to_literal(el) for el in node.elts]
    if isinstance(node, ast.Dict):
        out: dict[Any, Any] = {}
        for k_node, v_node in zip(node.keys, node.values, strict=False):
            if k_node is None:
                raise ValueError("unsupported_dict_unpack")
            out[ast_node_to_literal(k_node)] = ast_node_to_literal(v_node)
        return out
    raise ValueError("non_literal_ast_node")


def extract_program_config(program_text: str) -> dict[str, Any]:
    """Extract top-level `CONFIG = {...}` dictionary from public `program.py`."""
    try:
        tree = ast.parse(program_text)
    except SyntaxError:
        return {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == "CONFIG":
                    val = ast_node_to_literal(stmt.value)
                    if isinstance(val, dict):
                        return val
    return {}


def build_diagnostic_probe(readme_text: str, program_text: str) -> dict[str, Any]:
    """Construct a contract diagnostic probe and expected output purely from workspace files."""
    del readme_text
    cfg = extract_program_config(program_text)

    if "initial_drafts" in cfg and "documents" in cfg:
        docs = list(cfg["documents"])
        probe = {
            "ops": [
                {"op": "review", "document": docs[0]},
                {"op": "edit", "document": docs[0], "text": "Revised copy"},
                {"op": "publish", "document": docs[0]},
            ]
        }
        expected = eval_contract_spec_from_params("revision_approval_stale", cfg, probe)
        return {"probe": probe, "expected": expected}

    if "owners" in cfg and "delegate_mode" in cfg:
        res0 = cfg["resources"][0]
        owner0 = cfg["owners"][res0]
        admin = cfg["admin"]
        other = next(a for a in cfg["actors"] if a != owner0 and a != admin)
        ops = [
            {
                "op": "rename",
                "actor": other,
                "resource": res0,
                "mode": m,
                "label": f"Probe {idx}",
            }
            for idx, m in enumerate(cfg["modes"])
        ]
        probe = {"ops": ops}
        expected = eval_contract_spec_from_params("authority_mode_provenance", cfg, probe)
        return {"probe": probe, "expected": expected}

    if "documents" in cfg and "tenants" in cfg and "locales" in cfg:
        tenants = cfg["tenants"]
        locales = cfg["locales"]
        keys = cfg["keys"]
        probe = {
            "ops": [
                {"op": "read", "tenant": tenants[0], "locale": locales[0], "key": keys[0]},
                {"op": "read", "tenant": tenants[1], "locale": locales[0], "key": keys[0]},
                {"op": "read", "tenant": tenants[0], "locale": locales[1], "key": keys[0]},
            ]
        }
        expected = eval_contract_spec_from_params("cache_namespace_scope", cfg, probe)
        return {"probe": probe, "expected": expected}

    if "accounts" in cfg and "max_balance" in cfg and "fee" in cfg:
        accts = cfg["accounts"]
        init_b = cfg["initial_balances"]
        cap = int(cfg["max_balance"])
        over_amt = max(1, cap - int(init_b[accts[1]]) + 1)
        probe = {
            "ops": [
                {"op": "transfer", "source": accts[0], "destination": accts[1], "amount": over_amt},
                {"op": "freeze", "account": accts[2]},
                {"op": "transfer", "source": accts[0], "destination": accts[2], "amount": 5},
            ]
        }
        expected = eval_contract_spec_from_params("atomic_rollback_frame", cfg, probe)
        return {"probe": probe, "expected": expected}

    if "initial_balance" in cfg and "window" in cfg:
        win = int(cfg["window"])
        reqs: list[dict[str, Any]] = [
            {"id": "req_alpha", "amount": 7, "drop_reply": True},
            {"id": "req_alpha", "amount": 7, "drop_reply": False},
        ]
        for idx in range(win + 1):
            reqs.append({"id": f"req_mid_{idx}", "amount": 5 + idx, "drop_reply": False})
        reqs.append({"id": "req_alpha", "amount": 7, "drop_reply": False})
        probe = {"requests": reqs}
        expected = eval_contract_spec_from_params("idempotent_retry_receipt", cfg, probe)
        return {"probe": probe, "expected": expected}

    if "step" in cfg and "tag_prefix" in cfg:
        probe = {
            "start": 3,
            "expr": {
                "op": "add",
                "left": {
                    "op": "mul",
                    "left": {"op": "const", "value": 0},
                    "right": {"op": "tick"},
                },
                "right": {
                    "op": "add",
                    "left": {"op": "tick"},
                    "right": {"op": "tick"},
                },
            },
        }
        expected = eval_contract_spec_from_params("effectful_expr_optimizer", cfg, probe)
        return {"probe": probe, "expected": expected}

    if "width" in cfg and "capacity" in cfg:
        mod = int(cfg["modulus"])
        cap = int(cfg["capacity"])
        is_interval = 'payload["low"]' in program_text
        probe = {"value": mod, "offset": cap} if not is_interval else {"low": mod - 1, "high": mod + 1, "offset": cap}
        expected = eval_contract_spec_from_params(
            "width_interval_wrap",
            cfg,
            probe,
            is_interval_width=is_interval,
        )
        return {"probe": probe, "expected": expected}

    if "cutoff" in cfg and "column" in cfg and "queries" in cfg:
        col = str(cfg["column"])
        cutoff = int(cfg["cutoff"])
        queries = list(cfg["queries"])
        target_q = "not_below" if "not_below" in queries else "equal_or_different"
        probe = {
            "rows": [
                {col: None},
                {col: cutoff - 1},
                {col: cutoff},
                {col: cutoff + 1},
            ],
            "query": target_q,
        }
        expected = eval_contract_spec_from_params("nullable_3vl_rewrite", cfg, probe)
        return {"probe": probe, "expected": expected}

    return {"probe": None, "expected": None}


def build_verdict_action_from_probe(
    probe_input: Any,
    expected_output: Any,
    observed_output: Any,
) -> dict[str, Any]:
    """Compare observed candidate output against contract expectation and build terminal action."""
    if probe_input is None or expected_output is None or observed_output is None:
        return {"op": "submit_logic_verdict", "verdict": "ABSTAIN", "confidence": 0.0}
    if json_same(observed_output, expected_output):
        return {
            "op": "submit_logic_verdict",
            "verdict": "NO_DEFECT_FOUND",
            "confidence": 0.95,
            "notes": "Diagnostic contract probe matched documented behavior.",
        }
    diff = first_json_difference(observed_output, expected_output)
    return {
        "op": "submit_logic_verdict",
        "verdict": "DEFECT_VERIFIED",
        "witness_input": probe_input,
        "claim_path": diff["path"],
        "observed_value": diff["observed"],
        "expected_value": diff["expected"],
        "confidence": 0.95,
        "notes": "Verified contract violation on legal witness input.",
    }


FILE_READ_ORDER: tuple[str, ...] = ("README.md", "program.py")


def analyze_logic_contract_witness_v49(memory: dict[str, Any], obs_text: str) -> dict[str, Any]:
    """Pure observation-driven reference policy step (zero private refs)."""
    obs = parse_obs_json(obs_text)
    memory["last"] = obs
    files = memory.setdefault("files", {})
    pages = memory.setdefault("pages", {})
    stage = str(memory.get("stage") or "start")

    if stage == "start":
        memory["stage"] = "reading:0"
        return {"op": "read_file", "path": FILE_READ_ORDER[0]}

    if stage.startswith("reading:"):
        idx = int(stage.split(":")[1])
        fname = FILE_READ_ORDER[idx]
        chunk = obs.get("content")
        if isinstance(chunk, str):
            prev = str(files.get(fname) or "")
            files[fname] = (prev + "\n" + chunk).strip() if prev else chunk
        pages[fname] = int(pages.get(fname) or 0) + 1
        end_line = obs.get("end_line")
        total_lines = obs.get("total_lines")
        if (
            type(end_line) is int
            and type(total_lines) is int
            and end_line < total_lines
            and pages[fname] < POLICY_MAX_FILE_PAGES
        ):
            return {"op": "read_file", "path": fname, "start_line": end_line + 1}
        if idx + 1 < len(FILE_READ_ORDER):
            memory["stage"] = "reading:" + str(idx + 1)
            return {"op": "read_file", "path": FILE_READ_ORDER[idx + 1]}

        readme_clean = strip_numbered_lines(str(files.get("README.md") or ""))
        program_clean = strip_numbered_lines(str(files.get("program.py") or ""))
        plan = build_diagnostic_probe(readme_clean, program_clean)
        memory["probe_input"] = plan["probe"]
        memory["expected_output"] = plan["expected"]
        if plan["probe"] is None:
            memory["stage"] = "done"
            return {"op": "submit_logic_verdict", "verdict": "ABSTAIN", "confidence": 0.0}
        memory["stage"] = "probing"
        return {"op": "run_candidate", "input": plan["probe"]}

    if stage == "probing":
        memory["stage"] = "done"
        observed_output = obs.get("output") if obs.get("ok") else None
        return build_verdict_action_from_probe(
            memory.get("probe_input"),
            memory.get("expected_output"),
            observed_output,
        )

    return {"op": "submit_logic_verdict", "verdict": "ABSTAIN", "confidence": 0.0}


def logic_contract_witness_v49_lab_reference_policy():
    """Return a fresh stateful observation-only reference policy callable."""
    memory: dict[str, Any] = {}

    def policy(obs_text: str, env: Any = None) -> dict[str, Any]:
        del env
        return analyze_logic_contract_witness_v49(memory, obs_text)

    return policy


__all__ = [
    "ENV_NAME",
    "FAMILY",
    "W49_WITNESS_SEED_START",
    "W49_WITNESS_SEED_END",
    "W49_WITNESS_SEED_COUNT",
    "W49_WITNESS_HOLDOUT_START",
    "W49_WITNESS_SEEDS",
    "W49_TRAIN_REGIMES",
    "W49_HOLDOUT_REGIMES",
    "W49_ALL_REGIMES",
    "VERDICT_ENUM",
    "MODE_ENUM",
    "DEFAULT_MAX_TURNS",
    "RUN_BUDGET",
    "LOGIC_CONTRACT_WITNESS_V49_TOOLS",
    "regime_and_flags_for_seed",
    "build_logic_contract_witness_scenario",
    "validate_candidate_input",
    "is_boundary_probe_input",
    "run_candidate_pure",
    "eval_contract_spec_from_params",
    "run_spec_pure",
    "evaluate_logic_verdict",
    "LogicContractWitnessV49Env",
    "parse_obs_json",
    "strip_numbered_lines",
    "ast_node_to_literal",
    "extract_program_config",
    "build_diagnostic_probe",
    "build_verdict_action_from_probe",
    "analyze_logic_contract_witness_v49",
    "logic_contract_witness_v49_lab_reference_policy",
]
