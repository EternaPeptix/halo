#!/usr/bin/env python3
"""Keep the rows of a JSONL file whose `source` starts with one of the given prefixes, byte-for-byte."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.before_training.trajectory_files import save_text_atomic


def filter_rows(lines: list[str], prefixes: list[str]) -> tuple[list[str], dict[str, Any]]:
    """Split JSONL ``lines`` into kept lines (unchanged, in order, blank lines dropped) and a report.

    A row is kept when ``str(row.get("source") or "")`` starts with any of ``prefixes``. Raises on a non-object row.
    """
    kept: list[str] = []
    kept_by_source: Counter[str] = Counter()
    dropped_by_source: Counter[str] = Counter()
    rows = 0
    for line in lines:
        if not line.strip():
            continue
        rows += 1
        row = json.loads(line)
        if not isinstance(row, dict):
            raise SystemExit(f"input row {rows} is not an object")
        source = str(row.get("source") or "")
        if source.startswith(tuple(prefixes)):
            kept.append(line)
            kept_by_source[source] += 1
        else:
            dropped_by_source[source] += 1
    report = {
        "input_rows": rows,
        "kept_rows": len(kept),
        "kept_by_source": dict(sorted(kept_by_source.items())),
        "dropped_by_source": dict(sorted(dropped_by_source.items())),
    }
    return kept, report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input_jsonl", type=Path, required=True)
    ap.add_argument("--output_jsonl", type=Path, required=True)
    ap.add_argument(
        "--keep_source_prefix", action="append", required=True, help="Repeatable; a row is kept on any match"
    )
    ap.add_argument("--report_json", type=Path)
    args = ap.parse_args()
    if not args.input_jsonl.is_file():
        raise SystemExit(f"input file not found: {args.input_jsonl}")

    with args.input_jsonl.open(encoding="utf-8", newline="") as handle:
        lines = handle.readlines()
    kept, report = filter_rows(lines, args.keep_source_prefix)
    if not kept:
        raise SystemExit(
            f"no row of {args.input_jsonl} has a source starting with {args.keep_source_prefix}; "
            f"sources present: {sorted(report['dropped_by_source'])}"
        )
    save_text_atomic(args.output_jsonl, "".join(line if line.endswith("\n") else line + "\n" for line in kept))
    if args.report_json:
        save_text_atomic(args.report_json, json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
