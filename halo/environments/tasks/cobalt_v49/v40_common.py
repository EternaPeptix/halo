"""Shared bounded tool helpers, unified-diff applier, and subprocess utilities for v40 environments.

All v40 Math, Cyber, and Crypto environments enforce strict token/output caps observed from live
Inkling-2-Small TP8 ExPPO-GRPO audits:
  - read_file: <= 100 lines per call, <= 3,500 chars
  - grep_code: <= 25 hits per call, <= 3,500 chars
  - list_files: <= 100 paths per call
  - bash / run_python / forge / lean stdout+stderr: <= 3,500 chars (preserving diagnostic summary)
  - Zero bare host `open`/`exec`/`eval`/`compile`/`__import__` calls (uses Path.read_*/write_*).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

V40_MAX_READ_LINES: int = 100
V40_MAX_GREP_HITS: int = 25
V40_MAX_LIST_PATHS: int = 100
V40_MAX_TOOL_CHARS: int = 3500
V40_DEFAULT_PY_TIMEOUT_S: float = 10.0

_DIFF_HEADER_RE = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@")


def truncate_tool_output(text: str, max_chars: int = V40_MAX_TOOL_CHARS) -> str:
    """Cap tool stdout/stderr to <= max_chars while preserving head and tail diagnostics."""
    s = str(text or "")
    cap = max(256, int(max_chars))
    if len(s) <= cap:
        return s
    head_len = int(cap * 0.45)
    tail_len = cap - head_len - 48
    if tail_len < 64:
        return s[:cap]
    omitted = len(s) - head_len - tail_len
    return f"{s[:head_len]}\n... [truncated {omitted} chars] ...\n{s[-tail_len:]}"


def budget_warning_banner(turns_used: int, max_turns: int) -> str:
    """Return an explicit wrap-up reminder when <= 2 turns remain in the episode."""
    remaining = int(max_turns) - int(turns_used)
    if remaining <= 1:
        return "BUDGET WARNING: Final turn remaining. Submit your concrete artifact now."
    if remaining == 2:
        return "BUDGET WARNING: 2 turns remaining. Finalize verification and submit on the next turn."
    return ""


def sha256_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8", errors="replace")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_rel_path(path: str) -> str:
    """Normalize a workspace-relative path and reject directory traversal."""
    p = str(path or "").strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    p = p.lstrip("/")
    if not p or ".." in p.split("/"):
        return ""
    return p


def bounded_list_files(
    files: Mapping[str, str | bytes],
    *,
    prefix: str = "",
    max_paths: int = V40_MAX_LIST_PATHS,
) -> dict[str, Any]:
    """List up to max_paths sorted relative paths in a workspace mapping."""
    cap = min(max(1, int(max_paths)), V40_MAX_LIST_PATHS)
    norm_pref = normalize_rel_path(prefix) if prefix else ""
    all_paths = sorted(str(k) for k in files)
    if norm_pref:
        all_paths = [
            p for p in all_paths if p == norm_pref or p.startswith(norm_pref + "/") or p.startswith(norm_pref)
        ]
    shown = all_paths[:cap]
    return {
        "ok": True,
        "total_files": len(all_paths),
        "truncated": len(all_paths) > len(shown),
        "paths": shown,
    }


def bounded_read_file(
    files: Mapping[str, str],
    path: str,
    *,
    start_line: int = 1,
    max_lines: int = V40_MAX_READ_LINES,
    max_chars: int = V40_MAX_TOOL_CHARS,
) -> dict[str, Any]:
    """Read a bounded slice (<= 100 lines, <= 3,500 chars) of a workspace text file."""
    rel = normalize_rel_path(path)
    if not rel or rel not in files:
        return {
            "ok": False,
            "error": "file_not_found",
            "path": str(path),
            "available_count": len(files),
        }
    lines = str(files[rel]).splitlines()
    total = len(lines)
    start = max(1, int(start_line or 1))
    limit = min(max(1, int(max_lines or V40_MAX_READ_LINES)), V40_MAX_READ_LINES)
    end = min(total, start + limit - 1)
    numbered = [f"{idx}: {lines[idx - 1]}" for idx in range(start, end + 1)]
    body = truncate_tool_output("\n".join(numbered), max_chars=max_chars)
    return {
        "ok": True,
        "path": rel,
        "start_line": start,
        "end_line": end,
        "total_lines": total,
        "truncated": end < total or len("\n".join(numbered)) > max_chars,
        "content": body,
    }


def bounded_grep_code(
    files: Mapping[str, str],
    pattern: str,
    *,
    path_prefix: str = "",
    max_hits: int = V40_MAX_GREP_HITS,
    max_chars: int = V40_MAX_TOOL_CHARS,
) -> dict[str, Any]:
    """Regex/literal grep capped at <= 25 hits and <= 3,500 total chars."""
    pat_str = str(pattern or "")
    if not pat_str or len(pat_str) > 256:
        return {"ok": False, "error": "invalid_pattern"}
    cap = min(max(1, int(max_hits or V40_MAX_GREP_HITS)), V40_MAX_GREP_HITS)
    try:
        rx = re.compile(pat_str)
    except re.error:
        rx = re.compile(re.escape(pat_str))
    norm_pref = normalize_rel_path(path_prefix) if path_prefix else ""
    hits: list[dict[str, Any]] = []
    total_chars = 0
    truncated = False
    for rel in sorted(files.keys()):
        if norm_pref and not rel.startswith(norm_pref):
            continue
        for lineno, line in enumerate(str(files[rel]).splitlines(), 1):
            if rx.search(line):
                snippet = line[:180]
                entry = {"path": rel, "line": lineno, "text": snippet}
                est = len(rel) + len(snippet) + 24
                if len(hits) >= cap or total_chars + est > max_chars:
                    truncated = True
                    break
                hits.append(entry)
                total_chars += est
        if truncated:
            break
    return {
        "ok": True,
        "pattern": pat_str,
        "hit_count": len(hits),
        "truncated": truncated,
        "hits": hits,
    }


def apply_unified_diff_single(orig_text: str, diff_text: str) -> tuple[bool, str]:
    """Apply a standard unified diff (one file, one or more @@ hunks) to orig_text."""
    diff_lines = str(diff_text or "").splitlines()
    hunks: list[tuple[int, int, int, int, list[str]]] = []
    i = 0
    while i < len(diff_lines):
        m = _DIFF_HEADER_RE.match(diff_lines[i])
        if m:
            old_start = int(m.group(1))
            old_cnt = int(m.group(2)) if m.group(2) is not None else 1
            new_start = int(m.group(3))
            new_cnt = int(m.group(4)) if m.group(4) is not None else 1
            i += 1
            body: list[str] = []
            while i < len(diff_lines):
                ln = diff_lines[i]
                if _DIFF_HEADER_RE.match(ln) or ln.startswith("diff --git ") or ln.startswith("--- "):
                    break
                if ln.startswith("\\ No newline"):
                    i += 1
                    continue
                if ln == "" or ln[0] in (" ", "+", "-"):
                    body.append(ln if ln else " ")
                    i += 1
                else:
                    break
            hunks.append((old_start, old_cnt, new_start, new_cnt, body))
        else:
            i += 1
    if not hunks:
        return False, "no_valid_unified_diff_hunks"

    orig_lines = orig_text.splitlines()
    out_lines: list[str] = []
    cursor = 0
    for old_start, _old_cnt, _new_start, _new_cnt, body in hunks:
        expected_old = [ln[1:] for ln in body if ln.startswith((" ", "-"))]
        target_idx = max(0, old_start - 1)
        matched_idx: int | None = None
        if target_idx >= cursor and orig_lines[target_idx : target_idx + len(expected_old)] == expected_old:
            matched_idx = target_idx
        else:
            # Allow slight line-number fuzz (+/- 8 lines) without silent misapplication
            lo = max(cursor, target_idx - 8)
            hi = min(len(orig_lines) - len(expected_old), target_idx + 8)
            for cand in range(lo, hi + 1):
                if orig_lines[cand : cand + len(expected_old)] == expected_old:
                    matched_idx = cand
                    break
        if matched_idx is None:
            return False, f"hunk_context_mismatch_at_line_{old_start}"
        out_lines.extend(orig_lines[cursor:matched_idx])
        for ln in body:
            if ln.startswith((" ", "+")):
                out_lines.append(ln[1:])
        cursor = matched_idx + len(expected_old)
    out_lines.extend(orig_lines[cursor:])
    trailing_nl = "\n" if orig_text.endswith("\n") or diff_text.endswith("\n") else ""
    return True, "\n".join(out_lines) + trailing_nl


def apply_multi_file_unified_diff(
    files: Mapping[str, str],
    diff_text: str,
) -> tuple[bool, dict[str, str] | str]:
    """Apply a single- or multi-file unified diff (`--- a/...` / `+++ b/...`) onto a files copy."""
    raw = str(diff_text or "")
    if not raw.strip():
        return False, "empty_diff"
    lines = raw.splitlines()
    file_chunks: list[tuple[str, list[str]]] = []
    cur_path: str | None = None
    cur_lines: list[str] = []

    def _clean_hdr_path(raw_p: str) -> str:
        tok = raw_p.strip().split("\t", 1)[0].strip()
        if tok.startswith(("a/", "b/")):
            tok = tok[2:]
        return normalize_rel_path(tok)

    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("diff --git "):
            if cur_path and cur_lines:
                file_chunks.append((cur_path, cur_lines))
                cur_lines = []
            parts = ln.split()
            cur_path = _clean_hdr_path(parts[-1]) if len(parts) >= 4 else None
            i += 1
            continue
        if ln.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            if cur_path and cur_lines:
                file_chunks.append((cur_path, cur_lines))
                cur_lines = []
            p_plus = _clean_hdr_path(lines[i + 1][4:])
            p_minus = _clean_hdr_path(ln[4:])
            cur_path = p_plus if p_plus and p_plus != "dev/null" else p_minus
            i += 2
            continue
        cur_lines.append(ln)
        i += 1
    if cur_path and cur_lines:
        file_chunks.append((cur_path, cur_lines))

    if not file_chunks:
        return False, "missing_file_headers_in_unified_diff"

    updated = dict(files)
    changed_any = False
    for rel, chunk_lines in file_chunks:
        if not rel or rel not in updated:
            return False, f"diff_target_not_found:{rel}"
        ok, patched = apply_unified_diff_single(updated[rel], "\n".join(chunk_lines) + "\n")
        if not ok:
            return False, f"diff_apply_failed:{rel}:{patched}"
        if patched != updated[rel]:
            changed_any = True
        updated[rel] = patched
    if not changed_any:
        return False, "noop_diff"
    return True, updated


def run_bounded_python_subprocess(
    code: str,
    *,
    timeout_s: float = V40_DEFAULT_PY_TIMEOUT_S,
    max_chars: int = V40_MAX_TOOL_CHARS,
    extra_files: Mapping[str, str | bytes] | None = None,
    env_vars: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Execute a short Python snippet in a clean isolated temp directory with strict caps."""
    src = str(code or "")
    if not src.strip():
        return {"ok": False, "error": "empty_code", "stdout": "", "stderr": ""}
    if len(src) > 32_000:
        return {"ok": False, "error": "code_too_large", "stdout": "", "stderr": ""}
    py_bin = sys.executable or shutil.which("python3") or "python3"
    with tempfile.TemporaryDirectory(prefix="v40_py_") as td:
        td_path = Path(td)
        if extra_files:
            for rel, content in extra_files.items():
                norm = normalize_rel_path(rel)
                if not norm:
                    continue
                fp = td_path / norm
                fp.parent.mkdir(parents=True, exist_ok=True)
                if isinstance(content, bytes):
                    fp.write_bytes(content)
                else:
                    fp.write_text(str(content), encoding="utf-8")
        script_path = td_path / "_scratch_run.py"
        script_path.write_text(src, encoding="utf-8")
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONHASHSEED"] = "0"
        env["HOME"] = td
        if env_vars:
            for k, v in env_vars.items():
                env[str(k)] = str(v)
        try:
            proc = subprocess.run(
                [py_bin, "-I", str(script_path)],
                cwd=td,
                env=env,
                capture_output=True,
                text=True,
                timeout=float(timeout_s),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "returncode": -1,
                "timed_out": True,
                "reason": "candidate_exec_timeout",
                "stdout": "",
                "stderr": f"Execution timed out after {timeout_s:.1f}s.",
            }
        except OSError as exc:
            return {
                "ok": False,
                "returncode": -1,
                "infra_error": True,
                "reason": f"infra_missing_toolchain:python:{type(exc).__name__}",
                "stdout": "",
                "stderr": truncate_tool_output(str(exc), max_chars=max_chars),
            }
        out = truncate_tool_output(proc.stdout or "", max_chars=max_chars)
        err = truncate_tool_output(proc.stderr or "", max_chars=max_chars)
        return {
            "ok": proc.returncode == 0,
            "returncode": int(proc.returncode),
            "timed_out": False,
            "stdout": out,
            "stderr": err,
        }


def v40_outcome_info(
    *,
    reward: float,
    reason: str,
    extra: Mapping[str, Any] | None = None,
    infra_error: bool = False,
    infra_timeout: bool = False,
) -> dict[str, Any]:
    """Build canonical v39/v40 terminal info metadata with outcome_class."""
    r = float(reward)
    passed = r > 0.0 and not infra_error and not infra_timeout
    if infra_error or infra_timeout or str(reason).startswith("infra_missing_toolchain:"):
        outcome_class = "infra_failure"
        infra_error = True
    elif passed:
        outcome_class = "task_success"
    else:
        outcome_class = "task_failure"
    info: dict[str, Any] = {
        "passed": passed,
        "reward": r if passed else 0.0,
        "reason": str(reason),
        "outcome_class": outcome_class,
        "infra_error": bool(infra_error),
        "infra_timeout": bool(infra_timeout),
    }
    if extra:
        for k, v in extra.items():
            if k not in ("passed", "reward", "reason", "outcome_class", "infra_error", "infra_timeout"):
                info[k] = v
    return info


def compact_json(obj: Any, *, max_chars: int = V40_MAX_TOOL_CHARS) -> str:
    """Serialize a tool observation cleanly, capping length if oversized."""
    txt = json.dumps(obj, sort_keys=True, ensure_ascii=False)
    if len(txt) <= max_chars:
        return txt
    return truncate_tool_output(txt, max_chars=max_chars)


__all__ = [
    "V40_MAX_READ_LINES",
    "V40_MAX_GREP_HITS",
    "V40_MAX_LIST_PATHS",
    "V40_MAX_TOOL_CHARS",
    "V40_DEFAULT_PY_TIMEOUT_S",
    "truncate_tool_output",
    "budget_warning_banner",
    "sha256_text",
    "sha256_bytes",
    "normalize_rel_path",
    "bounded_list_files",
    "bounded_read_file",
    "bounded_grep_code",
    "apply_unified_diff_single",
    "apply_multi_file_unified_diff",
    "run_bounded_python_subprocess",
    "v40_outcome_info",
    "compact_json",
]
