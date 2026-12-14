#!/usr/bin/env python3
"""Drop trajectory rows the grading audit flagged, by trajectory hash or task id, keeping every other row byte-for-byte."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts.before_training.trajectory_files import canonical_trajectory_sha256, save_text_atomic


def load_flagged_entries(path: Path) -> list[dict[str, str]]:
    """Unique flagged entries (``cohort``, ``task_id``, ``traj_sha256``; absent keys are ``""``); empty file = none.

    Raises ``SystemExit`` on a missing file or an entry carrying neither a hash nor a task id.
    """
    if not path.is_file():
        raise SystemExit(f"flagged file not found: {path}")
    entries: dict[tuple[str, str, str], dict[str, str]] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise SystemExit(f"{path}:{number}: flagged record is not an object")
        entry = {key: str(record.get(key) or "") for key in ("cohort", "task_id", "traj_sha256")}
        if not entry["traj_sha256"] and not entry["task_id"]:
            raise SystemExit(f"{path}:{number}: flagged record has neither traj_sha256 nor task_id")
        entries[(entry["cohort"], entry["task_id"], entry["traj_sha256"])] = entry
    return list(entries.values())


def filter_rows(lines: list[str], flagged: list[dict[str, str]]) -> tuple[list[str], dict[str, Any]]:
    """Split JSONL ``lines`` into kept lines (unchanged, in order) and a report.

    A row is dropped when its trajectory hash or its non-empty ``task_id`` equals a flagged entry's. Raises on a
    row without a messages list.
    """
    by_hash: dict[str, list[int]] = defaultdict(list)
    by_task: dict[str, list[int]] = defaultdict(list)
    for index, entry in enumerate(flagged):
        if entry["traj_sha256"]:
            by_hash[entry["traj_sha256"]].append(index)
        if entry["task_id"]:
            by_task[entry["task_id"]].append(index)
    kept: list[str] = []
    matched: set[int] = set()
    dropped_by_cohort: Counter[str] = Counter()
    dropped_by_env: Counter[str] = Counter()
    dropped_by_match: Counter[str] = Counter()
    rows = 0
    for line in lines:
        if not line.strip():
            continue
        rows += 1
        row = json.loads(line)
        messages = row.get("messages") if isinstance(row, dict) else None
        if not isinstance(messages, list):
            raise SystemExit(f"input row {rows} has no messages list")
        task_id = row.get("task_id")
        hash_hits = by_hash.get(canonical_trajectory_sha256(messages), [])
        task_hits = by_task.get(task_id, []) if isinstance(task_id, str) and task_id else []
        if not hash_hits and not task_hits:
            kept.append(line)
            continue
        hits = {*hash_hits, *task_hits}
        matched |= hits
        dropped_by_match["both" if hash_hits and task_hits else "hash" if hash_hits else "task_id"] += 1
        dropped_by_cohort["+".join(sorted({flagged[i]["cohort"] for i in hits}))] += 1
        dropped_by_env[str(row.get("env_name") or row.get("family") or "")] += 1
    report = {
        "input_rows": rows,
        "dropped_rows": rows - len(kept),
        "dropped_by_cohort": dict(sorted(dropped_by_cohort.items())),
        "dropped_by_env_name": dict(sorted(dropped_by_env.items())),
        "output_rows": len(kept),
        "flagged_entries": len(flagged),
        "flagged_entries_matched": len(matched),
        "dropped_by_match": {key: dropped_by_match[key] for key in ("hash", "task_id", "both")},
    }
    return kept, report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input_jsonl", type=Path, required=True)
    ap.add_argument("--flagged_jsonl", type=Path, required=True)
    ap.add_argument("--output_jsonl", type=Path, required=True)
    ap.add_argument("--report_json", type=Path)
    ap.add_argument(
        "--require_all_matched",
        action="store_true",
        help="Exit non-zero, writing nothing, when a flagged entry matches no input row",
    )
    args = ap.parse_args()
    if not args.input_jsonl.is_file():
        raise SystemExit(f"input file not found: {args.input_jsonl}")

    flagged = load_flagged_entries(args.flagged_jsonl)
    with args.input_jsonl.open(encoding="utf-8", newline="") as handle:
        lines = handle.readlines()
    kept, report = filter_rows(lines, flagged)
    unmatched = report["flagged_entries"] - report["flagged_entries_matched"]
    if args.require_all_matched and unmatched:
        raise SystemExit(f"{unmatched} of {report['flagged_entries']} flagged entries matched no input row")
    save_text_atomic(args.output_jsonl, "".join(line if line.endswith("\n") else line + "\n" for line in kept))
    if args.report_json:
        save_text_atomic(args.report_json, json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
