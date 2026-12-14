"""Trajectory identity and atomic file writes shared by the grading audit and the flagged-row filter."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def canonical_trajectory_sha256(messages: list[dict[str, Any]]) -> str:
    """Stable digest over wire fields of a trajectory conversation (excluding private reasoning metadata)."""
    compact = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        item: dict[str, Any] = {"role": m.get("role", ""), "content": m.get("content") or ""}
        for k in ("name", "tool_call_id", "tool_calls"):
            if m.get(k):
                item[k] = m[k]
        compact.append(item)
    return hashlib.sha256(json.dumps(compact, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def save_text_atomic(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` through a temp file in the same directory and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
