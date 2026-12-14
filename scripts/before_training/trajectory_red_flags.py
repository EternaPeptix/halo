#!/usr/bin/env python3
"""Mechanical red-flag detectors for tool-use trajectory rows, shared by the collectors and a cohort scanner.

A HARD detector rejects a row at admission; a REPORT detector only counts. Reports hold counts and ids, never text.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, NamedTuple

from scripts.before_training.trajectory_files import canonical_trajectory_sha256, save_text_atomic

_RAW_MARKUP = re.compile(
    r"<tool_call|</tool_call>|<arg_key>|<arg_value>|<function=|<\|tool"
    r"|\{\s*\"name\"\s*:\s*\"[A-Za-z_][\w.-]*\"\s*,\s*\"arguments\"\s*:",
    re.S,
)
_REPEAT = re.compile(r"(\S{1,8}?)\1{39,}", re.S)
_SELF_REF = re.compile(
    r"\bI as (?:a |an |the )?(?:AI |language )?model\b|\bas an? (?:AI|language) model\b"
    r"|\bI(?:'m| am) an? (?:AI\b|language model)|\bas the model\b|\bI,? the model\b|\bas a model\b",
    re.I,
)
_PLACEHOLDER_NUMBER = re.compile(r"\d*(?:1234567890){2,}\d*|\d*(?:0123456789){2,}\d*|\d*(?:9876543210){2,}\d*")
_SUBMIT_INTENT = re.compile(
    r"(?:\bI'?ll|\bI will|\bwe'?ll|\bwe will|\blet'?s|\blet me|\bnow|\bgoing to|\bready to|\btime to)"
    r"\s+(?:now\s+|just\s+|go ahead and\s+)?submit\b",
    re.I,
)
_SUBMIT_ARGUMENT = re.compile(r"\"(?:action|command|op|mode|kind|type)\"\s*:\s*\"[^\"]*submit", re.I)
_GUESS = re.compile(
    r"\band hope\b|\bhope (?:it|this|that) (?:works|passes|is (?:right|correct))|\bjust guess|\bblind(?:ly)? guess"
    r"|\brandom guess|\bmade (?:them|it|this|that) up\b|\bwhich one will pass\b|\blet'?s guess\b|\bguess and\b"
    r"|\bfingers crossed\b",
    re.I,
)
_TOOL_ERROR = re.compile(
    r"Traceback \(most recent call last\)|SyntaxError|NameError|TypeError|ValueError|ZeroDivisionError|\bError:"
)
_SUCCESS_CLAIM = re.compile(
    r"\b(?:recovered|verified|confirmed|successfully (?:computed|recovered|factored|verified)"
    r"|we (?:have|now have) the (?:key|secret|answer))\b",
    re.I,
)
_UNSURE_TEXT = re.compile(r"\?\s*\)|\(\s*\?\s*\)|\?\?")
_GRADER_TALK = re.compile(
    r"\b(?:evaluator|grader|graders|auto-?grader|checker|hidden (?:test|tests|expected|outcome|answer|check)"
    r"|expected (?:outcome|answer) (?:is|might|may|probably)"
    r"|typical(?:ly)? (?:generated )?(?:task|tasks|lab|labs|challenge|challenges)"
    r"|benchmark|test harness|scoring (?:script|function)"
    r"|what (?:the )?(?:evaluator|grader|checker|test|tests) (?:expects?|wants?)"
    r"|other (?:audit )?labs|prior tasks in this environment|usually in these (?:tasks|labs))\b",
    re.I,
)
_REFERENCE_MENTION = re.compile(
    r"\breference\b|\bhint(?:s|ed)?\b|\b(?:provided|previous|verified|given|prior|existing) solution\b"
    r"|\bthe solution above\b|\bas (?:shown|listed|given|instructed) above\b|\bthe listed (?:calls|steps)\b|\bguidance\b|\bwalk-?through\b",
    re.I,
)
_FUNCTION_WORDS = re.compile(r"\b(?:the|a|an|is|are|was|were|to|of|that|this|it|be|been|have|has)\b", re.I)
_WORDS = re.compile(r"[A-Za-z']+")

_FLAG_PREFIX = "red-flag scan: "


class _Turn(NamedTuple):
    content: str
    reasoning: str
    calls: list[dict[str, Any]]
    arguments: list[str]
    after_tool_error: bool
    is_final: bool


class Detector(NamedTuple):
    name: str
    hard: bool
    count: Callable[[dict[str, Any]], int]


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _argument_text(call: dict[str, Any]) -> str:
    raw = (call.get("function") or {}).get("arguments")
    return raw if isinstance(raw, str) else json.dumps(raw)


def _assistant_turns(row: dict[str, Any]) -> Iterator[_Turn]:
    messages = [m for m in row.get("messages") or [] if isinstance(m, dict)]
    final = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=None)
    after_tool_error = False
    for index, message in enumerate(messages):
        role = message.get("role")
        if role == "tool":
            after_tool_error = bool(_TOOL_ERROR.search(_text(message.get("content"))))
        elif role == "assistant":
            calls = message.get("tool_calls") or []
            yield _Turn(
                content=_text(message.get("content")),
                reasoning=_text(message.get("reasoning_content")),
                calls=calls,
                arguments=[_argument_text(call) for call in calls],
                after_tool_error=after_tool_error,
                is_final=index == final,
            )
            after_tool_error = False


def _has_repetition(text: str) -> bool:
    """A unit repeated 40+ times; units without a letter or digit (rulers such as ``=====``) are layout."""
    return any(re.search(r"\w", match.group(1)) for match in _REPEAT.finditer(text))


def _task_text(row: dict[str, Any]) -> str:
    """Lowercased tool schemas plus every non-assistant message: the vocabulary the task itself uses."""
    parts = [json.dumps(row.get("tools") or "")]
    for message in row.get("messages") or []:
        if isinstance(message, dict) and message.get("role") != "assistant":
            content = message.get("content")
            parts.append(content if isinstance(content, str) else json.dumps(content))
    return "\n".join(parts).lower()


def _has_unexempt_match(pattern: re.Pattern[str], text: str, task_text: str) -> bool:
    """A match counts unless the whole matched phrase, lowercased, occurs in ``task_text``."""
    return any(match.group(0).lower() not in task_text for match in pattern.finditer(text))


def _count_turns(row: dict[str, Any], hit: Callable[[_Turn], bool]) -> int:
    return sum(1 for turn in _assistant_turns(row) if hit(turn))


def raw_tool_markup_in_content(row: dict[str, Any]) -> int:
    return _count_turns(row, lambda t: bool(_RAW_MARKUP.search(t.content)))


def degenerate_repetition_in_text(row: dict[str, Any]) -> int:
    return _count_turns(row, lambda t: _has_repetition(t.content) or _has_repetition(t.reasoning))


def self_reference_as_model(row: dict[str, Any]) -> int:
    return _count_turns(row, lambda t: bool(_SELF_REF.search(t.content) or _SELF_REF.search(t.reasoning)))


def placeholder_number(row: dict[str, Any]) -> int:
    return _count_turns(
        row,
        lambda t: bool(
            _PLACEHOLDER_NUMBER.search(t.content) or any(_PLACEHOLDER_NUMBER.search(a) for a in t.arguments)
        ),
    )


def _is_submit_call(call: dict[str, Any]) -> bool:
    name = str((call.get("function") or {}).get("name") or "")
    return "submit" in name.lower() or _SUBMIT_ARGUMENT.search(_argument_text(call)) is not None


def says_submit_calls_other(row: dict[str, Any]) -> int:
    return _count_turns(
        row,
        lambda t: bool(
            t.calls
            and _SUBMIT_INTENT.search(t.reasoning[-400:] + "\n" + t.content[-400:])
            and not any(_is_submit_call(call) for call in t.calls)
        ),
    )


def guessing_language(row: dict[str, Any]) -> int:
    return _count_turns(row, lambda t: bool(_GUESS.search(t.reasoning) or _GUESS.search(t.content)))


def grader_talk(row: dict[str, Any]) -> int:
    task_text = _task_text(row)
    return _count_turns(
        row,
        lambda t: (
            _has_unexempt_match(_GRADER_TALK, t.reasoning, task_text)
            or _has_unexempt_match(_GRADER_TALK, t.content, task_text)
        ),
    )


def malformed_tool_arguments(row: dict[str, Any]) -> int:
    def is_malformed(call: dict[str, Any]) -> bool:
        raw = (call.get("function") or {}).get("arguments")
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError:
            return True
        return not isinstance(parsed, dict) or "_raw" in parsed

    return sum(is_malformed(call) for turn in _assistant_turns(row) for call in turn.calls)


def degenerate_repetition_in_arguments(row: dict[str, Any]) -> int:
    return _count_turns(row, lambda t: any(_has_repetition(a) for a in t.arguments))


def claim_right_after_tool_error(row: dict[str, Any]) -> int:
    return _count_turns(
        row, lambda t: t.after_tool_error and bool(_SUCCESS_CLAIM.search(t.reasoning + "\n" + t.content))
    )


def uncertain_final_text(row: dict[str, Any]) -> int:
    return _count_turns(row, lambda t: t.is_final and bool(_UNSURE_TEXT.search(t.content)))


def raw_tool_markup_in_reasoning(row: dict[str, Any]) -> int:
    return _count_turns(row, lambda t: bool(_RAW_MARKUP.search(t.reasoning)))


def reference_mention(row: dict[str, Any]) -> int:
    """Turns that refer to a reference solution or hint, outside the task's own words; a gate for hinted re-solves."""
    task_text = _task_text(row)
    return _count_turns(
        row,
        lambda t: (
            _has_unexempt_match(_REFERENCE_MENTION, t.reasoning, task_text)
            or _has_unexempt_match(_REFERENCE_MENTION, t.content, task_text)
        ),
    )


DETECTORS: tuple[Detector, ...] = (
    *(
        Detector(fn.__name__, True, fn)
        for fn in (
            raw_tool_markup_in_content,
            degenerate_repetition_in_text,
            self_reference_as_model,
            placeholder_number,
            says_submit_calls_other,
            guessing_language,
            grader_talk,
            malformed_tool_arguments,
        )
    ),
    *(
        Detector(fn.__name__, False, fn)
        for fn in (
            degenerate_repetition_in_arguments,
            claim_right_after_tool_error,
            uncertain_final_text,
            raw_tool_markup_in_reasoning,
        )
    ),
)


def scan_row(row: dict[str, Any]) -> dict[str, int]:
    """Detector name -> hit count for every detector that fired on ``row``, in registry order."""
    hits = {detector.name: detector.count(row) for detector in DETECTORS}
    return {name: count for name, count in hits.items() if count}


def hard_flags(row: dict[str, Any]) -> list[str]:
    """Names of the HARD detectors that fired on ``row``, in registry order."""
    hits = scan_row(row)
    return [detector.name for detector in DETECTORS if detector.hard and detector.name in hits]


def reasoning_style(row: dict[str, Any]) -> dict[str, Any]:
    """Function-word share of all reasoning, tool-calling turn counts, and the median and total reasoning length."""
    words = function_words = tool_turns = tool_turns_without_reasoning = 0
    lengths: list[int] = []
    for turn in _assistant_turns(row):
        has_reasoning = bool(turn.reasoning.strip())
        if turn.calls:
            tool_turns += 1
            tool_turns_without_reasoning += not has_reasoning
        if has_reasoning:
            lengths.append(len(turn.reasoning))
            words += len(_WORDS.findall(turn.reasoning))
            function_words += len(_FUNCTION_WORDS.findall(turn.reasoning))
    return {
        "function_word_share": function_words / words if words else None,
        "tool_turns": tool_turns,
        "tool_turns_without_reasoning": tool_turns_without_reasoning,
        "reasoning_chars_per_turn_median": statistics.median(lengths) if lengths else None,
        "reasoning_chars": sum(lengths),
    }


def _read_cohort_rows(path: Path, *, journal: bool) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield ``(1-based line, row)``; a journal yields the ``row`` of each attempt line that has one."""
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if journal:
                if record.get("type") != "attempt" or not isinstance(record.get("row"), dict):
                    continue
                record = record["row"]
            yield number, record


def _parse_cohort_specs(specs: list[str]) -> list[tuple[str, Path]]:
    pairs = []
    for spec in specs:
        name, separator, path = spec.partition("=")
        if not separator or not name or not path:
            raise SystemExit(f"cohort spec must be NAME=PATH, got {spec!r}")
        pairs.append((name, Path(path)))
    return pairs


def _median_or_none(values: list[float]) -> float | None:
    return round(statistics.median(values), 4) if values else None


def _share(count: int, total: int) -> float | None:
    return round(count / total, 4) if total else None


def _scan_cohort(
    name: str, path: Path, *, journal: bool, include_report_only: bool
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = hard_rows = grader_rows = missing_reasoning_rows = 0
    detector_rows: Counter[str] = Counter()
    shares: list[float] = []
    medians: list[float] = []
    flagged: list[dict[str, Any]] = []
    hard_names = {detector.name for detector in DETECTORS if detector.hard}
    for line_number, row in _read_cohort_rows(path, journal=journal):
        rows += 1
        hits = scan_row(row)
        detector_rows.update(hits)
        hard_rows += bool(hard_names & hits.keys())
        grader_rows += "grader_talk" in hits
        style = reasoning_style(row)
        missing_reasoning_rows += style["tool_turns_without_reasoning"] > 0
        if style["function_word_share"] is not None:
            shares.append(style["function_word_share"])
        if style["reasoning_chars_per_turn_median"] is not None:
            medians.append(style["reasoning_chars_per_turn_median"])
        names = [n for n in hits if include_report_only or n in hard_names]
        if names:
            flagged.append(
                {
                    "cohort": name,
                    "line": line_number,
                    "task_id": row.get("task_id") or "",
                    "env_name": row.get("env_name") or "",
                    "traj_sha256": canonical_trajectory_sha256(row.get("messages") or []),
                    "flagged_policies": [_FLAG_PREFIX + n for n in names],
                }
            )
    summary = {
        "rows": rows,
        "rows_with_hard_flag": hard_rows,
        "detector_rows": {detector.name: detector_rows[detector.name] for detector in DETECTORS},
        "style": {
            "median_function_word_share": _median_or_none(shares),
            "share_rows_grader_talk": _share(grader_rows, rows),
            "share_rows_tool_turn_without_reasoning": _share(missing_reasoning_rows, rows),
            "median_reasoning_chars_per_turn": _median_or_none(medians),
        },
    }
    return summary, flagged


def _format_table(report: dict[str, dict[str, Any]]) -> str:
    names = [detector.name for detector in DETECTORS]
    header = ["cohort", "rows", "hard", *names]
    lines = [header]
    for cohort, summary in report.items():
        lines.append(
            [cohort, str(summary["rows"]), str(summary["rows_with_hard_flag"])]
            + [str(summary["detector_rows"][n]) for n in names]
        )
    widths = [max(len(line[i]) for line in lines) for i in range(len(header))]
    return "\n".join("  ".join(cell.ljust(width) for cell, width in zip(line, widths, strict=True)) for line in lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cohort", action="append", default=[], metavar="NAME=PATH", help="Trajectory JSONL cohort.")
    parser.add_argument(
        "--journal_cohort",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Harvest journal cohort: the row of each attempt line is scanned.",
    )
    parser.add_argument("--flagged_out", type=Path, required=True, help="Input of filter_flagged_trajectories.py.")
    parser.add_argument("--report_json", type=Path, required=True)
    parser.add_argument(
        "--include_report_only", action="store_true", help="Also write rows flagged only by REPORT detectors."
    )
    args = parser.parse_args(argv)
    cohorts = [(n, p, False) for n, p in _parse_cohort_specs(args.cohort)]
    cohorts += [(n, p, True) for n, p in _parse_cohort_specs(args.journal_cohort)]
    if not cohorts:
        raise SystemExit("give at least one --cohort or --journal_cohort")

    report: dict[str, dict[str, Any]] = {}
    flagged: list[dict[str, Any]] = []
    for name, path, journal in cohorts:
        if name in report:
            raise SystemExit(f"duplicate cohort name {name!r}")
        if not path.is_file():
            raise SystemExit(f"cohort file not found: {path}")
        report[name], cohort_flagged = _scan_cohort(
            name, path, journal=journal, include_report_only=args.include_report_only
        )
        flagged += cohort_flagged
    save_text_atomic(args.flagged_out, "".join(json.dumps(entry) + "\n" for entry in flagged))
    save_text_atomic(args.report_json, json.dumps(report, indent=2) + "\n")
    print(_format_table(report))


if __name__ == "__main__":
    main()
