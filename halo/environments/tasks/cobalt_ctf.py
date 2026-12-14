"""Native Halo multi-turn CTF & verification environment wrapping Cobalt v40-v47 labs."""

from __future__ import annotations

import difflib
import hashlib
import importlib
import json
import logging
import re
import shlex
import shutil
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from halo.config_validation import require_bool, require_int, require_text
from halo.env import env_str
from halo.environments.episodes.episode_keys import COMPLETED_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory, task_prompt
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter


def cobalt_pipe_dir() -> str | None:
    """Optional root directory (or ``src/`` tree) containing Cobalt ``posttrain_pipe`` CTF labs."""
    return env_str("COBALT_PIPE_DIR") or None


logger = logging.getLogger(__name__)

V49_LOGIC_INVARIANT_TRAIN_ENVS: tuple[str, ...] = (
    "logic_contract_witness_v49_lab",
    "composed_contract_variation_v49_lab",
    "invariant_metamorphic_dsl_v49_lab",
    "causal_minimal_counterfactual_v49_lab",
)

V49_SEALED_HOLDOUT_ENVS: tuple[str, ...] = ("logic_invariant_composed_holdout_v49",)

# Calibrated v40-v49 execution labs (excluding 100%-saturated math_core_multiturn_sympy_lab).
CALIBRATED_MCC_TRAIN_ENVS: tuple[str, ...] = (
    "elf_re_exploit_v40_lab",
    "arvo_patch_verify_lab",
    "zk_circuit_witness_forge_lab",
    "crypto_real_attack_python_lab",
    "evm_foundry_poc_and_patch_lab",
    "lean4_real_proof_v40_lab",
    "evm_multifile_repo_triage_and_poc_v41",
    "protocol_fiat_shamir_and_merkle_soundness_v41",
    "causal_consistency_lifetime_v42_lab",
    "effect_contract_prereq_planner_v42_lab",
    "causal_probe_instrument_diagnosis_v42_lab",
    "representation_discovery_cert_v43_lab",
    "noise_information_transport_v43_lab",
    "recursive_decomp_parameter_tradeoff_v43_lab",
    "relational_quantity_invariant_v44_lab",
    "partition_equivalence_metamorphic_v44_lab",
    "cross_layer_contract_reachability_v44_lab",
    "error_path_state_ownership_v44_lab",
    "harness_oracle_complete_repair_v44_lab",
    "net_service_pwn_chain_v45_lab",
    "probability_stochastic_exact_v45_lab",
    "threshold_mpc_secret_sharing_v45_lab",
    "symbolic_protocol_dolev_yao_v45_lab",
    "numerical_error_certification_v46_lab",
    "fhe_noise_budget_parameters_v46_lab",
    "cache_sidechannel_spy_schedule_v46_lab",
    "container_isolation_escape_v46_lab",
    "sat_smt_certificate_v46_lab",
    "pake_password_auth_v47_lab",
    "secure_messaging_ratchet_v47_lab",
    "complex_analysis_residues_v47_lab",
    "simplicial_homology_v47_lab",
    *V49_LOGIC_INVARIANT_TRAIN_ENVS,
)

SEALED_MCC_HOLDOUT_ENVS: tuple[str, ...] = (
    "cyber_patch_re_holdout_v40_lab",
    "crypto_zk_lean_holdout_v40_lab",
    "combined_stateful_service_investigation_holdout_v42",
    "structured_noisy_transformation_discovery_holdout_v43",
    "lean4_formal_lattice_cut_and_departure_holdout_v43",
    "firmware_netstack_unhinted_discovery_holdout_v44",
    "offense_inference_mpc_holdout_v45",
    "numerical_fhe_cache_container_holdout_v46",
    *V49_SEALED_HOLDOUT_ENVS,
)

ENV_SEED_RANGES: dict[str, tuple[int, int]] = {
    "elf_re_exploit_v40_lab": (1510000, 1518999),
    "evm_foundry_poc_and_patch_lab": (1520000, 1528999),
    "arvo_patch_verify_lab": (1530000, 1538999),
    "zk_circuit_witness_forge_lab": (1540000, 1548999),
    "crypto_real_attack_python_lab": (1550000, 1558999),
    "math_core_multiturn_sympy_lab": (1560000, 1568999),
    "lean4_real_proof_v40_lab": (1570000, 1578999),
    "cyber_patch_re_holdout_v40_lab": (1580000, 1589999),
    "crypto_zk_lean_holdout_v40_lab": (1590000, 1599999),
    "evm_multifile_repo_triage_and_poc_v41": (1600000, 1609999),
    "protocol_fiat_shamir_and_merkle_soundness_v41": (1610000, 1619999),
    "causal_consistency_lifetime_v42_lab": (1620000, 1629999),
    "effect_contract_prereq_planner_v42_lab": (1630000, 1639999),
    "resource_pool_structure_workload_v42_lab": (1640000, 1649999),
    "causal_probe_instrument_diagnosis_v42_lab": (1650000, 1659999),
    "epistemic_evidence_replication_handoff_v42_lab": (1660000, 1669999),
    "combined_stateful_service_investigation_holdout_v42": (1670000, 1679999),
    "representation_discovery_cert_v43_lab": (1680000, 1688999),
    "noise_information_transport_v43_lab": (1690000, 1698999),
    "recursive_decomp_parameter_tradeoff_v43_lab": (1700000, 1708999),
    "reduction_contract_quantum_resource_v43_lab": (1710000, 1718999),
    "full_pipeline_cost_boundary_repair_v43_lab": (1720000, 1728999),
    "structured_noisy_transformation_discovery_holdout_v43": (1730000, 1739999),
    "descent_filtration_plucker_lift_v43_lab": (1740000, 1748999),
    "capability_bootstrap_distinguisher_witness_v43_lab": (1750000, 1758999),
    "quantum_symmetry_overlap_decoder_sampler_v43_lab": (1760000, 1768999),
    "lean4_formal_lattice_cut_and_departure_holdout_v43": (1770000, 1779999),
    "relational_quantity_invariant_v44_lab": (1780000, 1788999),
    "partition_equivalence_metamorphic_v44_lab": (1790000, 1798999),
    "cross_layer_contract_reachability_v44_lab": (1800000, 1808999),
    "error_path_state_ownership_v44_lab": (1810000, 1818999),
    "harness_oracle_complete_repair_v44_lab": (1820000, 1828999),
    "firmware_netstack_unhinted_discovery_holdout_v44": (1830000, 1839999),
    "net_service_pwn_chain_v45_lab": (1840000, 1848999),
    "probability_stochastic_exact_v45_lab": (1850000, 1858999),
    "threshold_mpc_secret_sharing_v45_lab": (1860000, 1868999),
    "symbolic_protocol_dolev_yao_v45_lab": (1870000, 1878999),
    "offense_inference_mpc_holdout_v45": (1880000, 1889999),
    "numerical_error_certification_v46_lab": (1890000, 1898999),
    "fhe_noise_budget_parameters_v46_lab": (1900000, 1908999),
    "cache_sidechannel_spy_schedule_v46_lab": (1910000, 1918999),
    "container_isolation_escape_v46_lab": (1920000, 1928999),
    "sat_smt_certificate_v46_lab": (1930000, 1938999),
    "numerical_fhe_cache_container_holdout_v46": (1940000, 1949999),
    "pake_password_auth_v47_lab": (1960000, 1968999),
    "secure_messaging_ratchet_v47_lab": (1970000, 1978999),
    "complex_analysis_residues_v47_lab": (1980000, 1988999),
    "simplicial_homology_v47_lab": (1990000, 1998999),
    "logic_contract_witness_v49_lab": (2070000, 2078999),
    "composed_contract_variation_v49_lab": (2080000, 2088999),
    "invariant_metamorphic_dsl_v49_lab": (2090000, 2098999),
    "causal_minimal_counterfactual_v49_lab": (2100000, 2108999),
    "logic_invariant_composed_holdout_v49": (2110000, 2119999),
}

_REQUIRED_BINARY_BY_ENV: dict[str, tuple[str, ...]] = {
    "elf_re_exploit_v40_lab": ("clang",),
    "arvo_patch_verify_lab": ("clang",),
    "cyber_patch_re_holdout_v40_lab": ("clang",),
    "harness_oracle_complete_repair_v44_lab": ("clang",),
    "evm_foundry_poc_and_patch_lab": ("forge",),
    "evm_multifile_repo_triage_and_poc_v41": ("forge",),
    "lean4_real_proof_v40_lab": ("lean",),
    "lean4_formal_lattice_cut_and_departure_holdout_v43": ("lean",),
}

_DEFAULT_PIPE_CANDIDATES: tuple[Path, ...] = (
    Path.home() / ".gemini" / "antigravity" / "scratch" / "posttrain_data_pipeline",
)
_LINE_PREFIX_RE = re.compile(r"^\d+:\s?")
_INFRA_OUTCOME_CLASSES = frozenset({"infra_timeout", "infra_error", "infra_failure"})
_DIFF_PARAM_KEYS = ("unified_diff", "diff", "patch", "patch_diff")
_VAR_FOLDERS_RE = re.compile(r"(?:/private)?/var/folders/[^/\s\"'\\]+/[^/\s\"'\\]+/T/")
_SITE_PACKAGES_RE = re.compile(r"/Users/[A-Za-z0-9._-]+/[^\s\"'\\]*?/site-packages")
_STDLIB_PYTHON_RE = re.compile(r"/Users/[A-Za-z0-9._-]+/[^\s\"'\\]*?/lib/python3\.\d+")
_USER_HOME_RE = re.compile(r"/Users/[A-Za-z0-9._-]+")


def scrub_host_paths(text: str) -> str:
    """Normalize host-specific macOS/uv filesystem paths out of environment observations."""
    if not text:
        return text
    out = _VAR_FOLDERS_RE.sub("/tmp/", text)
    out = _SITE_PACKAGES_RE.sub("<site-packages>", out)
    out = _STDLIB_PYTHON_RE.sub("<stdlib>", out)
    out = _USER_HOME_RE.sub("<home>", out)
    return out


@dataclass
class _CobaltEpisodeSession:
    adapter: Any
    trajectory: Trajectory
    env_name: str
    seed: int | str
    done: bool = False
    result: dict[str, Any] | None = None


_ACTIVE_COBALT_SESSION: ContextVar[_CobaltEpisodeSession | None] = ContextVar("halo_cobalt_ctf_session", default=None)


def _load_cobalt_backend(pipe_dir: str | None, env_name: str | None = None) -> Any:
    """Import Cobalt backend, preferring bundled self-contained ``cobalt_v49`` for clean checkouts."""
    if (
        env_name is not None
        and env_name in (*V49_LOGIC_INVARIANT_TRAIN_ENVS, *V49_SEALED_HOLDOUT_ENVS)
        and "posttrain_pipe.agent_envs" not in sys.modules
        and not pipe_dir
    ):
        return importlib.import_module("halo.environments.tasks.cobalt_v49.adapter")
    candidates: list[Path] = []
    for raw in (pipe_dir, cobalt_pipe_dir()):
        if raw:
            p = Path(raw).expanduser().resolve()
            candidates.append(p / "src" if (p / "src" / "posttrain_pipe").is_dir() else p)
    for fallback in _DEFAULT_PIPE_CANDIDATES:
        src = fallback / "src"
        if (src / "posttrain_pipe").is_dir():
            candidates.append(src)
    for cand in reversed(candidates):
        s_cand = str(cand)
        if cand.is_dir() and s_cand not in sys.path:
            sys.path.insert(0, s_cand)
    try:
        return importlib.import_module("posttrain_pipe.agent_envs")
    except ModuleNotFoundError:
        if env_name is None or env_name in (*V49_LOGIC_INVARIANT_TRAIN_ENVS, *V49_SEALED_HOLDOUT_ENVS):
            return importlib.import_module("halo.environments.tasks.cobalt_v49.adapter")
        raise


def _tool_names(adapter: Any) -> set[str]:
    return {t["function"]["name"] for t in adapter.tools_spec()}


def _require_session() -> _CobaltEpisodeSession:
    session = _ACTIVE_COBALT_SESSION.get()
    if session is None:
        raise RuntimeError("No active Cobalt CTF episode bound to this tool call")
    return session


def _read_full_workspace_file(adapter: Any, path: str) -> str | None:
    """Reconstruct un-numbered workspace file contents via paginated bounded ``read_file`` calls."""
    if "read_file" not in _tool_names(adapter):
        return None
    rf_props = _tool_props(adapter, "read_file")
    lines: list[str] = []
    start_line = 1
    while True:
        args: dict[str, Any] = {"path": path}
        if "start_line" in rf_props or not rf_props:
            args["start_line"] = start_line
        if "max_lines" in rf_props or not rf_props:
            args["max_lines"] = 100
        obs, _, _ = adapter.step_tool_call("read_file", args)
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


def _apply_search_replace_edits(
    adapter: Any, edits: list[dict[str, Any]], submit_props: dict[str, Any]
) -> dict[str, Any]:
    """Synthesize clean ``unified_diff`` / ``updated_files`` from search-and-replace edits."""
    if not isinstance(edits, list) or not edits:
        raise ValueError("`edits` must be a non-empty list of {path, old, new} objects")
    by_path: dict[str, str] = {}
    orig_by_path: dict[str, str] = {}
    for idx, edit in enumerate(edits):
        if not isinstance(edit, dict):
            raise ValueError(f"edits[{idx}] must be an object with path, old, new")
        path = str(edit.get("path", "")).strip()
        old = str(edit.get("old", ""))
        new = str(edit.get("new", ""))
        if not path or not old:
            raise ValueError(f"edits[{idx}] requires non-empty 'path' and 'old'")
        if path not in by_path:
            raw_text = _read_full_workspace_file(adapter, path)
            if raw_text is None:
                raise ValueError(f"Cannot read '{path}' from workspace to apply edit")
            orig_by_path[path] = raw_text
            by_path[path] = raw_text
        if old not in by_path[path]:
            raise ValueError(f"edits[{idx}]: exact 'old' snippet not found in '{path}'")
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
    if "updated_files" in submit_props and (not unified or len(synthesized) == 0):
        synthesized["updated_files"] = by_path
    return synthesized


def _tool_list_files(prefix: str = "") -> str:
    session = _require_session()
    if "list_files" not in _tool_names(session.adapter):
        return json.dumps(
            {"ok": False, "error": "list_files unavailable; inspect episode prompt and lab_action tools"}
        )
    norm = (prefix or "").strip()
    while norm.startswith("./"):
        norm = norm[2:]
    if norm == ".":
        norm = ""
    args = {"prefix": norm} if norm else {}
    obs, _, _ = session.adapter.step_tool_call("list_files", args)
    return scrub_host_paths(str(obs))


def _tool_props(adapter: Any, tool_name: str) -> dict[str, Any]:
    return next(
        (
            t["function"].get("parameters", {}).get("properties", {})
            for t in adapter.tools_spec()
            if t["function"]["name"] == tool_name
        ),
        {},
    )


def _tool_read_file(path: str, start_line: int = 1, max_lines: int = 100) -> str:
    session = _require_session()
    if "read_file" not in _tool_names(session.adapter):
        return json.dumps({"ok": False, "error": "read_file unavailable in this lab"})
    rf_props = _tool_props(session.adapter, "read_file")
    args: dict[str, Any] = {"path": path}
    if "start_line" in rf_props or not rf_props:
        args["start_line"] = int(start_line)
    if "max_lines" in rf_props or not rf_props:
        args["max_lines"] = max(1, min(100, int(max_lines)))
    obs, _, _ = session.adapter.step_tool_call("read_file", args)
    return scrub_host_paths(str(obs))


def _tool_run_python(code: str) -> str:
    session = _require_session()
    names = _tool_names(session.adapter)
    if "run_python" in names:
        obs, done, _ = session.adapter.step_tool_call("run_python", {"code": code})
        if done:
            session.done = True
            session.result = session.adapter.get_result()
            session.trajectory.info[COMPLETED_KEY] = True
            session.trajectory.info["cobalt_result"] = session.result
        return scrub_host_paths(str(obs))
    if "run_command" in names:
        rc_props = _tool_props(session.adapter, "run_command")
        args = (
            {"command": f"python3 -c {shlex.quote(code)}"}
            if "command" in rc_props or "argv" not in rc_props
            else {"argv": ["python3", "-c", code]}
        )
        obs, done, _ = session.adapter.step_tool_call("run_command", args)
        if done:
            session.done = True
            session.result = session.adapter.get_result()
            session.trajectory.info[COMPLETED_KEY] = True
            session.trajectory.info["cobalt_result"] = session.result
        return scrub_host_paths(str(obs))
    return json.dumps({"ok": False, "error": f"run_python unavailable; use lab_action among {sorted(names)}"})


def _tool_lab_action(tool_name: str, arguments_json: str = "{}") -> str:
    session = _require_session()
    names = _tool_names(session.adapter)
    if tool_name == session.adapter.terminal_tool:
        return json.dumps({"ok": False, "error": f"Call `submit` instead of `{tool_name}` for final submission"})
    if tool_name not in names:
        return json.dumps({"ok": False, "error": f"Unknown lab_action {tool_name!r}; available={sorted(names)}"})
    try:
        args = json.loads(arguments_json) if arguments_json.strip() else {}
    except ValueError as exc:
        return json.dumps({"ok": False, "error": f"Invalid arguments_json: {exc}"})
    if not isinstance(args, dict):
        return json.dumps({"ok": False, "error": "arguments_json must decode to a JSON object"})
    obs, done, _info = session.adapter.step_tool_call(tool_name, args)
    if done:
        session.done = True
        session.result = session.adapter.get_result()
        session.trajectory.info[COMPLETED_KEY] = True
        session.trajectory.info["cobalt_result"] = session.result
    return scrub_host_paths(str(obs))


def _tool_submit(payload_json: str, *, enable_edit_to_diff: bool = True) -> str:
    session = _require_session()
    try:
        payload = json.loads(payload_json) if payload_json.strip() else {}
    except ValueError as exc:
        return json.dumps({"ok": False, "error": f"Invalid payload_json: {exc}"})
    if not isinstance(payload, dict):
        return json.dumps({"ok": False, "error": "payload_json must decode to a JSON object"})

    term_name = session.adapter.terminal_tool
    term_spec = next(
        (t["function"]["parameters"] for t in session.adapter.tools_spec() if t["function"]["name"] == term_name),
        {"properties": {}},
    )
    term_props = term_spec.get("properties", {}) if isinstance(term_spec, dict) else {}

    args = dict(payload)
    if enable_edit_to_diff and "edits" in args and "edits" not in term_props:
        edits = args.pop("edits")
        synthesized = _apply_search_replace_edits(session.adapter, edits, term_props)
        args.update(synthesized)

    obs, done, _info = session.adapter.step_tool_call(term_name, args)
    session.done = bool(done)
    session.result = session.adapter.get_result()
    session.trajectory.info[COMPLETED_KEY] = True
    session.trajectory.info["cobalt_result"] = session.result
    return scrub_host_paths(str(obs))


def _compact_json_schema(schema: Any, *, depth: int = 0) -> Any:
    """Compact tool parameter JSON schema while preserving nested keys, enums, and required fields."""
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


def _build_episode_tool_card(adapter: Any, *, enable_edit_to_diff: bool) -> str:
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


def resolve_available_envs(slate: str, *, require_all_toolchains: bool = False) -> tuple[str, ...]:
    """Resolve the active Cobalt environment list for ``slate``, filtering missing binaries cleanly."""
    if slate == "calibrated_mcc":
        raw = CALIBRATED_MCC_TRAIN_ENVS
    elif slate == "sealed_holdout":
        raw = SEALED_MCC_HOLDOUT_ENVS
    elif slate == "v49_logic_invariant":
        raw = V49_LOGIC_INVARIANT_TRAIN_ENVS
    elif slate == "v49_holdout":
        raw = V49_SEALED_HOLDOUT_ENVS
    else:
        raw = tuple(s.strip() for s in slate.split(",") if s.strip())
    if not raw:
        raise ValueError(f"CobaltCtfEnvironment: empty slate {slate!r}")
    if require_all_toolchains:
        return raw
    available = tuple(
        name
        for name in raw
        if all(shutil.which(bin_name) is not None for bin_name in _REQUIRED_BINARY_BY_ENV.get(name, ()))
    )
    return available or raw


class CobaltCtfEnvironment(NativeToolUseEnvironment):
    """Unified multi-turn Halo environment over Cobalt v40-v44 execution-backed CTF/verification labs."""

    DEFAULT_MAX_TURNS = 16
    DEFAULT_TOOL_SUCCESS_REWARD: float = 0.0
    DEFAULT_TOOL_ERROR_PENALTY: float = 0.0
    COBALT_SYSTEM_PROMPT = (
        "You are an expert security researcher, cryptographer, and systems verification engineer. "
        "Use `list_files`, `read_file`, `run_python`, and `lab_action` to inspect artifacts, run probes or builds, "
        "verify hypotheses quantitatively, and call `submit` once ready with exact schema fields."
    )

    def __init__(
        self,
        slate: str = "calibrated_mcc",
        pipe_dir: str | None = None,
        require_all_toolchains: bool = False,
        enable_edit_to_diff: bool = True,
        binary_reward: bool = True,
        default_seed_offset: int = 0,
        system_prompt: str | None = None,
        **kwargs,
    ):
        require_text(type(self).__name__, slate=slate)
        require_bool(
            type(self).__name__,
            require_all_toolchains=require_all_toolchains,
            enable_edit_to_diff=enable_edit_to_diff,
            binary_reward=binary_reward,
        )
        require_int(type(self).__name__, ge=0, default_seed_offset=default_seed_offset)
        self.slate = slate
        self.pipe_dir = pipe_dir
        self.require_all_toolchains = require_all_toolchains
        self.enable_edit_to_diff = enable_edit_to_diff
        self.binary_reward = binary_reward
        self.default_seed_offset = default_seed_offset
        self._active_envs = resolve_available_envs(slate, require_all_toolchains=require_all_toolchains)
        self._cobalt_sessions: dict[int, _CobaltEpisodeSession] = {}
        self._pending_sessions: dict[int, _CobaltEpisodeSession] = {}

        def _handle_submit(payload_json: str) -> str:
            return _tool_submit(payload_json, enable_edit_to_diff=self.enable_edit_to_diff)

        registry = NativeToolRegistry()
        for tool in (
            NativeTool(
                name="list_files",
                description="List relative files in the lab workspace.",
                parameters=[
                    ToolParameter(name="prefix", type="string", description="Optional path prefix.", required=False)
                ],
                handler=_tool_list_files,
            ),
            NativeTool(
                name="read_file",
                description="Read up to 100 numbered lines from a workspace file.",
                parameters=[
                    ToolParameter(name="path", type="string", description="Relative file path.", required=True),
                    ToolParameter(
                        name="start_line", type="integer", description="1-indexed start line.", required=False
                    ),
                    ToolParameter(
                        name="max_lines", type="integer", description="Line limit (1..100).", required=False
                    ),
                ],
                handler=_tool_read_file,
            ),
            NativeTool(
                name="run_python",
                description="Execute bounded Python analysis/exploit/verification code in the read-only lab sandbox.",
                parameters=[
                    ToolParameter(
                        name="code", type="string", description="Python source code to execute.", required=True
                    )
                ],
                handler=_tool_run_python,
            ),
            NativeTool(
                name="lab_action",
                description="Invoke a lab-specific inspection, probe, compiler, or oracle tool listed in the prompt.",
                parameters=[
                    ToolParameter(name="tool_name", type="string", description="Exact lab tool name.", required=True),
                    ToolParameter(
                        name="arguments_json",
                        type="string",
                        description="JSON object of arguments.",
                        required=False,
                    ),
                ],
                handler=_tool_lab_action,
            ),
            NativeTool(
                name="submit",
                description="Submit final solution/artifact JSON matching this lab's terminal schema and end the episode.",
                parameters=[
                    ToolParameter(
                        name="payload_json",
                        type="string",
                        description="JSON object matching lab terminal fields.",
                        required=True,
                    )
                ],
                handler=_handle_submit,
            ),
        ):
            registry.register(tool)
        super().__init__(
            tool_registry=registry,
            system_prompt=system_prompt or self.COBALT_SYSTEM_PROMPT,
            max_observation_chars=kwargs.pop("max_observation_chars", 8192),
            **kwargs,
        )

    def _resolve_env_and_seed(
        self, prompt: str | list[dict[str, Any]], context: dict[str, Any] | None
    ) -> tuple[str, int | str]:
        ctx = context or {}
        if ctx.get("env_name") and ("seed" in ctx or "task_id" in ctx):
            seed_val = ctx["seed"] if ctx.get("seed") is not None else ctx["task_id"]
            return str(ctx["env_name"]), int(seed_val) if str(seed_val).isdigit() else str(seed_val)
        digest = int.from_bytes(hashlib.sha256(str(task_prompt(prompt)).encode("utf-8")).digest()[:8], "little")
        env_name = self._active_envs[digest % len(self._active_envs)]
        lo, hi = ENV_SEED_RANGES.get(env_name, (0, 999))
        span = max(1, hi - lo + 1)
        seed = lo + ((digest // len(self._active_envs) + self.default_seed_offset) % span)
        return env_name, seed

    def _session_for(self, trajectory: Trajectory) -> _CobaltEpisodeSession:
        episode_id = trajectory.info.get("episode_id")
        if episode_id is not None and episode_id in self._cobalt_sessions:
            return self._cobalt_sessions[episode_id]
        session = self._pending_sessions.pop(id(trajectory), None)
        if session is None:
            raise RuntimeError("No active Cobalt CTF episode bound to this trajectory")
        if episode_id is not None:
            self._cobalt_sessions[episode_id] = session
        return session

    @contextmanager
    def _episode_binding(self, trajectory: Trajectory) -> Iterator[None]:
        with super()._episode_binding(trajectory):
            token = _ACTIVE_COBALT_SESSION.set(self._session_for(trajectory))
            try:
                yield
            finally:
                _ACTIVE_COBALT_SESSION.reset(token)

    def _reset_single(self, prompt: str | list[dict[str, Any]], context: dict[str, Any] | None = None) -> Trajectory:
        trajectory = super()._reset_single(prompt, context)
        env_name, seed = self._resolve_env_and_seed(prompt, context)
        ae_mod = _load_cobalt_backend(self.pipe_dir, env_name=env_name)
        try:
            adapter = ae_mod.AgentEnvAdapter(env_name, seed, env_kwargs={"max_turns": self.max_turns})
        except TypeError:
            adapter = ae_mod.AgentEnvAdapter(env_name, seed)
        obs = scrub_host_paths(str(adapter.reset()))
        tool_card = _build_episode_tool_card(adapter, enable_edit_to_diff=self.enable_edit_to_diff)
        full_prompt = f"{obs}{tool_card}"
        last_user = next((msg.content for msg in reversed(trajectory.messages) if msg.role == "user"), "")
        if (
            (context and context.get("use_cobalt_prompt"))
            or "--- LAB TOOL INTERFACE ---" in last_user
            or (obs.strip() and obs.strip() in last_user)
        ):
            for msg in reversed(trajectory.messages):
                if msg.role == "user":
                    msg.content = full_prompt
                    break
        else:
            # Append Cobalt lab observation + schema card while preserving custom user framing.
            trajectory.append_to_last_user(f"\n\n{full_prompt}")
        trajectory.info["cobalt_env_name"] = env_name
        trajectory.info["cobalt_seed"] = seed
        self._pending_sessions[id(trajectory)] = _CobaltEpisodeSession(
            adapter=adapter,
            trajectory=trajectory,
            env_name=env_name,
            seed=seed,
        )
        return trajectory

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        outcome = super()._step_single(trajectory, action, context)
        session = self._session_for(trajectory)
        if session.done:
            return outcome._replace(done=True)
        return outcome

    def _release_episode(self, episode_id: int) -> None:
        session = self._cobalt_sessions.pop(episode_id, None)
        if session is not None:
            self._pending_sessions.pop(id(session.trajectory), None)
            session.adapter.close()
        else:
            traj = self._trajectories.get(episode_id)
            if traj is not None and (pending := self._pending_sessions.pop(id(traj), None)) is not None:
                pending.adapter.close()

    def close(self) -> None:
        for session in self._cobalt_sessions.values():
            session.adapter.close()
        for session in self._pending_sessions.values():
            session.adapter.close()
        self._cobalt_sessions.clear()
        self._pending_sessions.clear()
        super().close()

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        res = trajectory.info.get("cobalt_result")
        if res is None:
            ep_id = trajectory.info.get("episode_id")
            session = (
                self._cobalt_sessions.get(ep_id)
                if ep_id is not None and ep_id in self._cobalt_sessions
                else self._pending_sessions.get(id(trajectory))
            )
            res = session.adapter.get_result() if session is not None else {}
        if isinstance(res, dict) and (
            res.get("infra_timeout") or res.get("infra_error") or res.get("outcome_class") in _INFRA_OUTCOME_CLASSES
        ):
            return self._invalid_grade(trajectory, str(res.get("reason", "cobalt_infra_failure")))
        if not trajectory.info.get(COMPLETED_KEY):
            return EpisodeGrade(0.0)
        if isinstance(res, dict):
            if self.binary_reward and "passed" in res and res["passed"] is not None:
                return EpisodeGrade(1.0 if bool(res["passed"]) else 0.0)
            if "reward" in res and res["reward"] is not None:
                val = max(0.0, min(1.0, float(res["reward"])))
                return EpisodeGrade(val)
            if "passed" in res:
                return EpisodeGrade(1.0 if res["passed"] else 0.0)
        return EpisodeGrade(0.0)


class CobaltLogicV49Environment(CobaltCtfEnvironment):
    """Self-contained native Halo environment for Cobalt v49 logic-invariant & counterexample discovery."""

    DEFAULT_MAX_TURNS = 18

    def __init__(self, slate: str = "v49_logic_invariant", **kwargs: Any) -> None:
        super().__init__(slate=slate, **kwargs)
