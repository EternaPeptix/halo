"""Trajectory red-flag detectors, the hard/report split, the style metrics and the cohort scanner CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts.before_training import filter_flagged_trajectories as flt
from scripts.before_training import trajectory_red_flags as rf


def call(name: str = "run_python", arguments: Any = '{"code": "print(1)"}', call_id: str = "c1") -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def turn(content: str = "", reasoning: str = "", calls: list[dict] | None = None) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        message["reasoning_content"] = reasoning
    if calls:
        message["tool_calls"] = calls
    return message


def row_of(*messages: dict[str, Any], task_id: str = "t1") -> dict[str, Any]:
    return {"task_id": task_id, "env_name": "env_a", "messages": [{"role": "user", "content": "go"}, *messages]}


def tool(content: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": "c1", "content": content}


CLEAN = row_of(
    turn(reasoning="I will list the files first.", calls=[call()]),
    tool("ok"),
    turn(content="Done.", reasoning="The answer is ready."),
)

# One positive row per detector.
POSITIVE: dict[str, dict[str, Any]] = {
    "raw_tool_markup_in_content": row_of(turn(content="Now <tool_call> run </tool_call>")),
    "degenerate_repetition_in_text": row_of(turn(content="so " + "ab" * 50)),
    "self_reference_as_model": row_of(turn(reasoning="As a language model I cannot know.")),
    "placeholder_number": row_of(turn(calls=[call(arguments='{"n": "12345678901234567890"}')])),
    "says_submit_calls_other": row_of(turn(reasoning="Now I'll submit.", calls=[call(name="read_file")])),
    "guessing_language": row_of(turn(reasoning="I will just guess and hope it works.")),
    "grader_talk": row_of(turn(reasoning="The grader probably checks the last line.")),
    "malformed_tool_arguments": row_of(turn(calls=[call(arguments='{"code": ')])),
    "degenerate_repetition_in_arguments": row_of(turn(calls=[call(arguments=json.dumps({"code": "xy" * 60}))])),
    "claim_right_after_tool_error": row_of(
        turn(calls=[call()]), tool("Traceback (most recent call last): boom"), turn(reasoning="Key recovered.")
    ),
    "uncertain_final_text": row_of(turn(content="The flag is (?) maybe.")),
    "raw_tool_markup_in_reasoning": row_of(turn(reasoning="I emit <function=run_python> directly.")),
}

# Near misses: the same topic without the flagged shape.
NEGATIVE: dict[str, dict[str, Any]] = {
    "raw_tool_markup_in_content": row_of(turn(content="I will call the tool to read the file.")),
    "degenerate_repetition_in_text": row_of(turn(content="=" * 80 + "\n" + "abab" * 5)),
    "self_reference_as_model": row_of(turn(reasoning="The model weights are loaded from disk.")),
    "placeholder_number": row_of(turn(calls=[call(arguments='{"n": "1234567890"}')])),
    "says_submit_calls_other": row_of(turn(reasoning="Now I'll submit.", calls=[call(name="submit")])),
    "guessing_language": row_of(turn(reasoning="I derived the key from the cipher.")),
    "grader_talk": row_of(turn(reasoning="The decoder reads the header first.")),
    "malformed_tool_arguments": row_of(turn(calls=[call(arguments={"code": "print(1)"})])),
    "degenerate_repetition_in_arguments": row_of(turn(calls=[call(arguments=json.dumps({"code": "xy" * 5}))])),
    "claim_right_after_tool_error": row_of(turn(calls=[call()]), tool("fine"), turn(reasoning="Key recovered.")),
    "uncertain_final_text": row_of(turn(content="Maybe (?) first.", calls=[call()]), tool("x"), turn(content="Done.")),
    "raw_tool_markup_in_reasoning": row_of(turn(reasoning="I call run_python with the code.")),
}


def test_every_detector_has_a_positive_and_a_negative_example() -> None:
    names = [detector.name for detector in rf.DETECTORS]
    assert len(names) == len(set(names))
    assert set(names) == set(POSITIVE) == set(NEGATIVE)


@pytest.mark.parametrize("name", list(POSITIVE))
def test_detector_fires_on_its_positive_and_not_on_its_negative(name: str) -> None:
    assert rf.scan_row(POSITIVE[name]).get(name, 0) >= 1
    assert name not in rf.scan_row(NEGATIVE[name])


def test_clean_row_has_no_flags() -> None:
    assert rf.scan_row(CLEAN) == {}
    assert rf.hard_flags(CLEAN) == []


def test_hard_report_split_and_registry_order() -> None:
    hard = [d.name for d in rf.DETECTORS if d.hard]
    report = [d.name for d in rf.DETECTORS if not d.hard]
    assert hard == [
        "raw_tool_markup_in_content",
        "degenerate_repetition_in_text",
        "self_reference_as_model",
        "placeholder_number",
        "says_submit_calls_other",
        "guessing_language",
        "grader_talk",
        "malformed_tool_arguments",
    ]
    assert report == [
        "degenerate_repetition_in_arguments",
        "claim_right_after_tool_error",
        "uncertain_final_text",
        "raw_tool_markup_in_reasoning",
    ]
    for name in report:
        assert rf.hard_flags(POSITIVE[name]) == []
    for name in hard:
        assert name in rf.hard_flags(POSITIVE[name])


def test_hard_flags_follow_registry_order() -> None:
    both = row_of(turn(content="<tool_call>", reasoning="As an AI model I guess blindly. just guess"))
    assert rf.hard_flags(both) == ["raw_tool_markup_in_content", "self_reference_as_model", "guessing_language"]


def test_grader_talk_covers_reasoning_and_visible_content() -> None:
    assert rf.grader_talk(row_of(turn(content="The evaluator expects JSON."))) == 1
    assert rf.grader_talk(row_of(turn(reasoning="hidden tests may exist"))) == 1


def test_reasoning_style_on_a_hand_computed_row() -> None:
    row = row_of(
        turn(reasoning="The cat is on a mat.", calls=[call()]),
        tool("x"),
        turn(calls=[call(call_id="c2")]),
        tool("y"),
        turn(content="end", reasoning="Go to it now"),
    )
    style = rf.reasoning_style(row)
    # Words: The cat is on a mat (6, function words The/is/a = 3) + Go to it now (4, to/it = 2).
    assert style["function_word_share"] == pytest.approx(5 / 10)
    assert style["tool_turns"] == 2
    assert style["tool_turns_without_reasoning"] == 1
    assert style["reasoning_chars_per_turn_median"] == (len("The cat is on a mat.") + len("Go to it now")) / 2
    assert style["reasoning_chars"] == len("The cat is on a mat.") + len("Go to it now")


def test_reasoning_style_without_reasoning_is_none() -> None:
    style = rf.reasoning_style(row_of(turn(content="hi", calls=[call()])))
    assert style["function_word_share"] is None
    assert style["reasoning_chars_per_turn_median"] is None
    assert style["tool_turns_without_reasoning"] == 1


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_cli_scans_cohorts_and_journal_and_feeds_the_flagged_filter(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    leaky = {**POSITIVE["raw_tool_markup_in_content"], "task_id": "leaky"}
    loopy = {**POSITIVE["degenerate_repetition_in_arguments"], "task_id": "report_only"}
    clean = {**CLEAN, "task_id": "clean"}
    graded = {**POSITIVE["grader_talk"], "task_id": "graded"}
    cohort = write_jsonl(tmp_path / "a.jsonl", [clean, leaky, loopy])
    journal = tmp_path / "j.jsonl"
    journal.write_text(
        "\n".join(
            json.dumps(r)
            for r in (
                {"type": "header", "version": 1},
                {"type": "attempt", "row": graded},
                {"type": "attempt", "row": None},
                {"type": "attempt", "row": {**CLEAN, "task_id": "jclean"}},
            )
        )
        + "\n",
        encoding="utf-8",
    )
    flagged, report_path = tmp_path / "flagged.jsonl", tmp_path / "report.json"
    argv = [
        "--cohort",
        f"alpha={cohort}",
        "--journal_cohort",
        f"jrn={journal}",
        "--flagged_out",
        str(flagged),
        "--report_json",
        str(report_path),
    ]
    rf.main(argv)

    entries = [json.loads(line) for line in flagged.read_text().splitlines()]
    assert [(e["cohort"], e["task_id"]) for e in entries] == [("alpha", "leaky"), ("jrn", "graded")]
    assert entries[0]["line"] == 2 and entries[0]["env_name"] == "env_a"
    assert entries[0]["flagged_policies"] == ["red-flag scan: raw_tool_markup_in_content"]
    report = json.loads(report_path.read_text())
    assert report["alpha"]["rows"] == 3 and report["alpha"]["rows_with_hard_flag"] == 1
    assert report["alpha"]["detector_rows"]["degenerate_repetition_in_arguments"] == 1
    assert report["jrn"]["rows"] == 2 and report["jrn"]["rows_with_hard_flag"] == 1
    assert report["jrn"]["style"]["share_rows_grader_talk"] == 0.5
    assert report["alpha"]["style"]["median_function_word_share"] is not None
    assert set(report["alpha"]["style"]) == {
        "median_function_word_share",
        "share_rows_grader_talk",
        "share_rows_tool_turn_without_reasoning",
        "median_reasoning_chars_per_turn",
    }
    table = capsys.readouterr().out
    assert "alpha" in table and "leaky" not in table and "go" not in table

    rf.main([*argv, "--include_report_only"])
    with_report_only = [json.loads(line) for line in flagged.read_text().splitlines()]
    assert [e["task_id"] for e in with_report_only] == ["leaky", "report_only", "graded"]

    # The flagged file is the filter's input: it drops exactly the flagged task ids.
    rf.main(argv)
    kept, filter_report = flt.filter_rows(
        cohort.read_text().splitlines(keepends=True), flt.load_flagged_entries(flagged)
    )
    assert [json.loads(line)["task_id"] for line in kept] == ["clean", "report_only"]
    assert filter_report["dropped_rows"] == 1


def test_cli_refuses_a_malformed_spec_a_duplicate_name_and_no_cohort(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "a.jsonl", [CLEAN])
    out = ["--flagged_out", str(tmp_path / "f.jsonl"), "--report_json", str(tmp_path / "r.json")]
    with pytest.raises(SystemExit, match="NAME=PATH"):
        rf.main(["--cohort", str(path), *out])
    with pytest.raises(SystemExit, match="duplicate"):
        rf.main(["--cohort", f"a={path}", "--cohort", f"a={path}", *out])
    with pytest.raises(SystemExit, match="at least one"):
        rf.main(out)


def task_row(*assistant: dict[str, Any], user: str = "go", tool_text: str = "ok", tools: Any = None) -> dict[str, Any]:
    row = row_of(*assistant)
    row["messages"][0]["content"] = user
    row["messages"].append(tool(tool_text))
    if tools is not None:
        row["tools"] = tools
    return row


def test_grader_talk_ignores_words_the_task_text_uses() -> None:
    said = turn(reasoning="The checker output looks fine.")
    assert rf.grader_talk(task_row(said, user="Run the checker.")) == 0
    assert rf.grader_talk(task_row(said, tool_text="checker: ok")) == 0
    assert rf.grader_talk(task_row(said, tools=[{"function": {"name": "checker"}}])) == 0
    assert rf.grader_talk(task_row(said)) == 1


def test_exemption_looks_up_the_whole_matched_phrase() -> None:
    row = task_row(
        turn(reasoning="I wonder what the checker expects here."), user="What is the checker? It expects things."
    )
    assert rf.grader_talk(row) == 1


def test_one_exempt_match_does_not_hide_a_non_exempt_match_in_the_same_turn() -> None:
    row = task_row(turn(reasoning="The checker is fine, but the grader may differ."), user="Run the checker.")
    assert rf.grader_talk(row) == 1


def test_exemption_is_case_insensitive_both_ways() -> None:
    assert rf.grader_talk(task_row(turn(reasoning="the CHECKER ran"), user="Run the Checker.")) == 0
    assert rf.grader_talk(task_row(turn(content="The Checker ran"), user="run the CHECKER")) == 0


def test_reference_mention_exempts_task_words_and_counts_walkthrough() -> None:
    assert rf.reference_mention(task_row(turn(reasoning="Use the reference table."), user="A reference table.")) == 0
    assert rf.reference_mention(task_row(turn(reasoning="Use the reference table."))) == 1
    assert rf.reference_mention(task_row(turn(reasoning="Following the walkthrough."), user="A reference.")) == 1
    assert rf.reference_mention(task_row(turn(reasoning="Following the walk-through."))) == 1


def test_other_detectors_are_not_exempted_by_task_text() -> None:
    row = task_row(turn(reasoning="As a language model I cannot know."), user="As a language model, answer.")
    assert rf.self_reference_as_model(row) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
