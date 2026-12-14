"""Teacher merge: identity de-duplication across files, per-file and per-teacher counts, loud refusals."""

from __future__ import annotations

import json

import pytest

from tests.common.repo import load_script_module

merger = load_script_module("scripts/before_training/merge_teacher_jsonls.py", register=True)


def row(env: str, seed: int, teacher: str) -> dict:
    return {"env_name": env, "seed": seed, "teacher_model": teacher, "messages": []}


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_repeated_identities_are_dropped_and_counted_per_file_and_teacher(tmp_path):
    write(tmp_path / "a.jsonl", [row("e", 1, "k"), row("e", 2, "k"), row("e", 1, "k")])
    write(tmp_path / "b.jsonl", [row("e", 2, "k"), row("e", 2, "q"), row("f", 1, "k")])
    merged, report = merger.merge_teacher_rows([tmp_path / "a.jsonl", tmp_path / "b.jsonl"])
    assert [(r["env_name"], r["seed"], r["teacher_model"]) for r in merged] == [
        ("e", 1, "k"),
        ("e", 2, "k"),
        ("e", 2, "q"),
        ("f", 1, "k"),
    ]
    assert report["per_file"][str(tmp_path / "a.jsonl")] == {"rows": 3, "kept": 2, "duplicates_dropped": 1}
    assert report["per_file"][str(tmp_path / "b.jsonl")] == {"rows": 3, "kept": 2, "duplicates_dropped": 1}
    assert report["rows_by_teacher_model"] == {"k": 3, "q": 1}


def test_missing_file_and_missing_identity_field_are_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.jsonl"):
        merger.merge_teacher_rows([tmp_path / "nope.jsonl"])
    write(tmp_path / "bad.jsonl", [{"env_name": "e", "seed": 1}])
    with pytest.raises(ValueError, match="teacher_model"):
        merger.merge_teacher_rows([tmp_path / "bad.jsonl"])


def test_seedless_rows_are_told_apart_by_task_id(tmp_path):
    def seedless(task_id: str) -> dict:
        return {"env_name": "e", "seed": None, "teacher_model": "k", "task_id": task_id, "messages": []}

    write(tmp_path / "a.jsonl", [seedless("t1"), seedless("t2"), seedless("t1"), {**seedless("t3"), "seed": 5}])
    merged, report = merger.merge_teacher_rows([tmp_path / "a.jsonl"])
    assert [r["task_id"] for r in merged] == ["t1", "t2", "t3"]
    assert report["per_file"][str(tmp_path / "a.jsonl")] == {"rows": 4, "kept": 3, "duplicates_dropped": 1}


def test_seedless_row_without_task_id_is_refused(tmp_path):
    write(tmp_path / "bad.jsonl", [{"env_name": "e", "teacher_model": "k"}])
    with pytest.raises(ValueError, match="task_id"):
        merger.merge_teacher_rows([tmp_path / "bad.jsonl"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
