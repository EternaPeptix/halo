"""Concatenate teacher trajectory files, dropping repeated (env_name, seed, teacher_model) rows.

A row without a seed is identified by its ``task_id`` in place of the seed, so distinct seedless tasks never collapse.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.before_training.expand_cobalt_sft_turn_rows import load_jsonl_rows
from scripts.before_training.trajectory_files import save_text_atomic

IDENTITY_FIELDS = ("env_name", "teacher_model")


def merge_teacher_rows(paths: list[Path]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rows of ``paths`` in order without repeated identities, and a report of what each file and teacher gave.

    Raises ``FileNotFoundError`` naming a missing file and ``ValueError`` for a row lacking an identity field
    (``env_name``, ``teacher_model``, and ``seed`` or else ``task_id``).
    """
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"teacher file(s) not found: {', '.join(missing)}")
    seen: set[tuple[Any, ...]] = set()
    merged: list[dict[str, Any]] = []
    per_file: dict[str, dict[str, int]] = {}
    for path in paths:
        rows = load_jsonl_rows([path])
        kept = 0
        for index, row in enumerate(rows, start=1):
            seed_field = "seed" if row.get("seed") is not None else "task_id"
            absent = [name for name in (*IDENTITY_FIELDS, seed_field) if row.get(name) is None]
            if absent:
                raise ValueError(f"{path} row {index} lacks {absent}")
            identity = (row["env_name"], seed_field, row[seed_field], row["teacher_model"])
            if identity in seen:
                continue
            seen.add(identity)
            merged.append(row)
            kept += 1
        per_file[str(path)] = {"rows": len(rows), "kept": kept, "duplicates_dropped": len(rows) - kept}
    return merged, {
        "per_file": per_file,
        "rows_written": len(merged),
        "rows_by_teacher_model": dict(sorted(Counter(row["teacher_model"] for row in merged).items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_jsonl", type=Path, action="append", required=True)
    parser.add_argument("--output_jsonl", type=Path, required=True)
    args = parser.parse_args()
    merged, report = merge_teacher_rows(args.input_jsonl)
    save_text_atomic(args.output_jsonl, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in merged))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
