"""Dropping audit-flagged trajectories: hash match, byte-identical survivors, counts and refusals."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.before_training.trajectory_files import canonical_trajectory_sha256
from tests.common.repo import load_script_module

flt = load_script_module("scripts/before_training/filter_flagged_trajectories.py", register=True)


def messages(tag: str) -> list[dict]:
    return [{"role": "user", "content": f"q-{tag}"}, {"role": "assistant", "content": f"a-{tag}"}]


def row_line(tag: str, task_id: str | None = None, env: str = "env_a") -> str:
    # Spacing and key order that json.dumps would not reproduce.
    body = json.dumps(messages(tag), ensure_ascii=False)
    return f'{{"task_id":  "{task_id or f"t-{tag}"}", "env_name": "{env}",  "messages": {body}}}\n'


def flagged_line(tag: str | None, cohort: str = "fresh", task_id: str = "x") -> str:
    record = {
        "cohort": cohort,
        "task_id": task_id,
        "env_name": "e",
        "traj_sha256": canonical_trajectory_sha256(messages(tag)) if tag else "",
        "flagged_policies": ["p"],
    }
    return json.dumps(record) + "\n"


def run_filter(tmp_path: Path, rows: list[str], flagged: str) -> tuple[list[str], dict]:
    flagged_path = tmp_path / "flagged.jsonl"
    flagged_path.write_text(flagged, encoding="utf-8")
    return flt.filter_rows(rows, flt.load_flagged_entries(flagged_path))


def test_flagged_row_dropped_others_kept_byte_identical_in_order(tmp_path):
    rows = [row_line("a"), row_line("b", env="env_b"), row_line("c")]
    kept, report = run_filter(tmp_path, rows, flagged_line("b"))
    assert kept == [rows[0], rows[2]]
    assert report == {
        "input_rows": 3,
        "dropped_rows": 1,
        "dropped_by_cohort": {"fresh": 1},
        "dropped_by_env_name": {"env_b": 1},
        "output_rows": 2,
        "flagged_entries": 1,
        "flagged_entries_matched": 1,
        "dropped_by_match": {"hash": 1, "task_id": 0, "both": 0},
    }


def test_same_trajectory_under_two_task_ids_both_dropped(tmp_path):
    rows = [row_line("a", "t1"), row_line("a", "t2"), row_line("c")]
    kept, report = run_filter(tmp_path, rows, flagged_line("a"))
    assert kept == [rows[2]]
    assert report["dropped_rows"] == 2


def test_match_by_task_id_when_messages_were_rewritten(tmp_path):
    rows = [row_line("rewritten", "t-orig"), row_line("c")]
    kept, report = run_filter(tmp_path, rows, flagged_line("original", task_id="t-orig"))
    assert kept == [rows[1]]
    assert report["dropped_by_match"] == {"hash": 0, "task_id": 1, "both": 0}
    assert report["flagged_entries_matched"] == 1


def test_match_by_hash_when_task_id_differs(tmp_path):
    rows = [row_line("a", "other"), row_line("c")]
    kept, report = run_filter(tmp_path, rows, flagged_line("a", task_id="t-gone"))
    assert kept == [rows[1]]
    assert report["dropped_by_match"] == {"hash": 1, "task_id": 0, "both": 0}


def test_both_keys_on_one_row_counted_once_as_both(tmp_path):
    rows = [row_line("a", "t-a")]
    kept, report = run_filter(tmp_path, rows, flagged_line("a", task_id="t-a"))
    assert kept == []
    assert report["dropped_rows"] == 1
    assert report["dropped_by_match"] == {"hash": 0, "task_id": 0, "both": 1}


def test_entry_without_task_id_matches_by_hash_only(tmp_path):
    rows = [row_line("a", "t-a"), row_line("c")]
    kept, _ = run_filter(tmp_path, rows, flagged_line("a", task_id=""))
    assert kept == [rows[1]]


def test_unmatched_entry_is_reported(tmp_path):
    rows = [row_line("a")]
    kept, report = run_filter(tmp_path, rows, flagged_line("zzz", task_id="nope"))
    assert kept == rows
    assert (report["flagged_entries"], report["flagged_entries_matched"]) == (1, 0)


def test_empty_flagged_file_keeps_everything(tmp_path):
    rows = [row_line("a"), row_line("b")]
    kept, report = run_filter(tmp_path, rows, "")
    assert kept == rows
    assert report["dropped_rows"] == 0
    assert report["flagged_entries"] == 0


def test_missing_flagged_file_is_an_error(tmp_path):
    with pytest.raises(SystemExit, match="flagged file not found"):
        flt.load_flagged_entries(tmp_path / "absent.jsonl")


def test_flagged_record_without_any_key_is_an_error(tmp_path):
    path = tmp_path / "flagged.jsonl"
    path.write_text('{"cohort": "c"}\n', encoding="utf-8")
    with pytest.raises(SystemExit, match="neither"):
        flt.load_flagged_entries(path)


def run_main(tmp_path: Path, monkeypatch, rows: list[str], flagged: str, *extra: str) -> None:
    (tmp_path / "in.jsonl").write_text("".join(rows), encoding="utf-8")
    (tmp_path / "flagged.jsonl").write_text(flagged, encoding="utf-8")
    argv = ["x", "--input_jsonl", str(tmp_path / "in.jsonl"), "--flagged_jsonl", str(tmp_path / "flagged.jsonl")]
    argv += ["--output_jsonl", str(tmp_path / "out.jsonl"), "--report_json", str(tmp_path / "rep.json"), *extra]
    monkeypatch.setattr("sys.argv", argv)
    flt.main()


def test_main_writes_output_file_byte_for_byte_and_report(tmp_path, monkeypatch):
    rows = [row_line("a"), row_line("b"), row_line("c")]
    run_main(tmp_path, monkeypatch, rows, flagged_line("b"))
    assert (tmp_path / "out.jsonl").read_bytes() == (rows[0] + rows[2]).encode("utf-8")
    assert json.loads((tmp_path / "rep.json").read_text())["output_rows"] == 2
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


def test_require_all_matched_exits_and_writes_nothing(tmp_path, monkeypatch):
    flagged = flagged_line("b") + flagged_line("zzz", task_id="nope")
    with pytest.raises(SystemExit, match="1 of 2 flagged entries"):
        run_main(tmp_path, monkeypatch, [row_line("a"), row_line("b")], flagged, "--require_all_matched")
    assert not (tmp_path / "out.jsonl").exists()
    assert not (tmp_path / "rep.json").exists()


def test_unmatched_entry_without_the_flag_still_writes_output(tmp_path, monkeypatch):
    run_main(tmp_path, monkeypatch, [row_line("a")], flagged_line("zzz", task_id="nope"))
    assert (tmp_path / "out.jsonl").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
