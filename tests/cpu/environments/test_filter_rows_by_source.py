import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.before_training.filter_rows_by_source import filter_rows

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "before_training" / "filter_rows_by_source.py"
LINES = [
    '{"source": "anchor", "n": 1}\n',
    '{"n": 2,   "source": "anchor:extra"}\n',
    '{"source":"teacher","n":3}\n',
    '{"n": 4}\n',
    '{"source": null, "n": 5}\n',
]


def test_prefix_match_and_counts():
    kept, report = filter_rows(LINES, ["anchor"])
    assert kept == LINES[:2]
    assert report == {
        "input_rows": 5,
        "kept_rows": 2,
        "kept_by_source": {"anchor": 1, "anchor:extra": 1},
        "dropped_by_source": {"": 2, "teacher": 1},
    }


def test_several_prefixes():
    kept, _ = filter_rows(LINES, ["teacher", "anchor:"])
    assert kept == [LINES[1], LINES[2]]


def test_blank_lines_dropped():
    kept, report = filter_rows(["\n", LINES[0], "  \n", LINES[2]], ["anchor"])
    assert kept == [LINES[0]]
    assert report["input_rows"] == 2


def run_cli(tmp_path: Path, *prefixes: str) -> subprocess.CompletedProcess[str]:
    src = tmp_path / "in.jsonl"
    src.write_text("".join(LINES) + "\n", encoding="utf-8")
    args = [sys.executable, str(SCRIPT), "--input_jsonl", str(src), "--output_jsonl", str(tmp_path / "out.jsonl")]
    for prefix in prefixes:
        args += ["--keep_source_prefix", prefix]
    return subprocess.run(
        args + ["--report_json", str(tmp_path / "report.json")],
        capture_output=True,
        text=True,
        cwd=SCRIPT.parents[2],
        env={"PYTHONPATH": str(SCRIPT.parents[2])},
    )


def test_cli_keeps_lines_byte_identical_and_writes_report(tmp_path):
    result = run_cli(tmp_path, "anchor")
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "out.jsonl").read_text(encoding="utf-8") == "".join(LINES[:2])
    assert json.loads((tmp_path / "report.json").read_text())["kept_rows"] == 2
    assert json.loads(result.stdout)["kept_rows"] == 2


def test_cli_zero_kept_is_an_error(tmp_path):
    result = run_cli(tmp_path, "nothing")
    assert result.returncode != 0
    assert "no row" in result.stderr
    assert not (tmp_path / "out.jsonl").exists()


def test_non_object_row_is_rejected():
    with pytest.raises(SystemExit):
        filter_rows(["[1]\n"], ["a"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
