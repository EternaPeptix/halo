"""Per-turn SFT expansion: row count, reasoning placement, turn cap, refusals and the atomic write."""

from __future__ import annotations

import json
import sys

import pytest

from tests.common.repo import load_script_module

expander = load_script_module("scripts/before_training/expand_cobalt_sft_turn_rows.py", register=True)

REASONING_KEYS = ("reasoning_content", "reasoning", "thinking")


def assistant(content: str, call_id: str | None = None, reasoning: str | None = "") -> dict:
    message: dict = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    if call_id:
        message["tool_calls"] = [
            {"id": call_id, "type": "function", "function": {"name": "run", "arguments": '{"cmd": "ls"}'}}
        ]
    return message


def tool(call_id: str) -> dict:
    return {"role": "tool", "content": f"out-{call_id}", "name": "run", "tool_call_id": call_id}


def build_row(task_id: str = "task", turns: int = 3) -> dict:
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}]
    for k in range(turns):
        last = k == turns - 1
        messages.append(
            assistant(
                "done" if last else "", None if last else f"c{k}", reasoning=f"reasoning number {k} of {task_id}"
            )
        )
        if not last:
            messages.append(tool(f"c{k}"))
    return {"task_id": task_id, "messages": messages, "tools": "[]", "domain": "d", "reasoning_effort": "high"}


def expand(rows: list[dict], **overrides) -> tuple[list[dict], dict]:
    options = {
        "max_turn_rows_per_trajectory": 0,
        "seed": 1,
        "require_reasoning_on_target": False,
        "tokenizer": None,
        "max_row_tokens": 0,
    } | overrides
    return expander.expand_rows(rows, **options)


def has_reasoning(message: dict) -> bool:
    return any(key in message for key in REASONING_KEYS)


def test_one_row_per_target_turn_with_target_reasoning_intact():
    row = build_row(turns=4)
    written, report = expand([row])
    assert len(written) == report["rows_written"] == report["target_turns_found"] == 4
    for out in written:
        final = out["messages"][-1]
        assert final["role"] == "assistant"
        assert final in row["messages"]
        assert final["reasoning_content"].startswith("reasoning number")


def test_earlier_assistants_lose_reasoning_and_other_fields_are_byte_identical():
    row = build_row(turns=4)
    written, _ = expand([row])
    for out in written:
        history = out["messages"][:-1]
        assert not any(has_reasoning(m) for m in history)
        for sent, original in zip(history, row["messages"], strict=False):
            kept = {k: v for k, v in original.items() if k not in REASONING_KEYS}
            assert json.dumps(sent) == json.dumps(kept)


def test_nothing_follows_the_target_and_tool_call_ids_are_consistent():
    written, _ = expand([build_row(turns=4)])
    for out in written:
        issued = set()
        for message in out["messages"]:
            issued.update(call["id"] for call in message.get("tool_calls") or [])
            if message["role"] == "tool":
                assert message["tool_call_id"] in issued
        assert out["messages"][-1]["role"] == "assistant"


def test_orphan_tool_message_is_refused_naming_the_row():
    row = build_row("orphan-row")
    row["messages"].insert(3, tool("never-issued"))
    with pytest.raises(ValueError, match="orphan-row"):
        expand([row])


def test_empty_assistant_turns_are_skipped():
    row = build_row(turns=3)
    row["messages"].insert(3, assistant("", reasoning="thinking only"))
    written, report = expand([row])
    assert report["target_turns_found"] == len(written) == 3
    assert [out["turn_index"] for out in written] == [1, 2, 3]
    assert all(out["messages"][-1]["content"] or out["messages"][-1].get("tool_calls") for out in written)


def test_turn_cap_keeps_first_and_last_and_is_deterministic_and_order_independent():
    rows = [build_row(f"t{i}", turns=12) for i in range(4)]
    first, _ = expand(rows, max_turn_rows_per_trajectory=5, seed=7)
    again, _ = expand(rows, max_turn_rows_per_trajectory=5, seed=7)
    shuffled, report = expand(rows[::-1], max_turn_rows_per_trajectory=5, seed=7)
    assert first == again

    def chosen(written):
        picked: dict[str, list[int]] = {}
        for out in written:
            picked.setdefault(out["source_task_id"], []).append(out["turn_index"])
        return picked

    picked = chosen(first)
    assert picked == chosen(shuffled)
    for turns in picked.values():
        assert len(turns) == 5 and turns[0] == 1 and turns[-1] == 12
    assert report["rows_dropped"]["turn_cap"] == 4 * 7
    assert len({tuple(t) for t in picked.values()}) > 1


def test_require_reasoning_on_target_skips_bare_turns_but_keeps_numbering():
    row = build_row(turns=3)
    row["messages"][2]["reasoning_content"] = ""
    written, report = expand([row], require_reasoning_on_target=True)
    assert [out["turn_index"] for out in written] == [2, 3]
    assert report["rows_dropped"]["no_reasoning"] == 1
    assert all(out["num_target_turns"] == 3 for out in written)


def test_expanding_twice_is_refused():
    written, _ = expand([build_row("twice")])
    with pytest.raises(ValueError, match="twice"):
        expand(written)


def test_top_level_fields_are_kept_and_new_fields_are_set():
    row = build_row("keep", turns=3)
    written, _ = expand([row])
    for k, out in enumerate(written, start=1):
        assert out["task_id"] == f"keep#t{k}"
        assert out["source_task_id"] == "keep"
        assert out["turn_index"] == k
        assert out["num_target_turns"] == 3
        for field in ("tools", "domain", "reasoning_effort"):
            assert out[field] == row[field]


def test_changes_beyond_reasoning_are_refused():
    row = build_row("lossy")
    row["messages"][3]["tool_calls"] = []
    with pytest.raises(ValueError, match="lossy"):
        expand([row])


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def run_main(monkeypatch, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", ["expand", *args])
    expander.main()


def test_several_input_files_are_concatenated_and_the_write_leaves_no_temp_file(tmp_path, monkeypatch):
    write_jsonl(tmp_path / "a.jsonl", [build_row("a", turns=2)])
    write_jsonl(tmp_path / "b.jsonl", [build_row("b", turns=3)])
    out_dir = tmp_path / "out"
    run_main(
        monkeypatch,
        "--input_jsonl",
        str(tmp_path / "a.jsonl"),
        "--input_jsonl",
        str(tmp_path / "b.jsonl"),
        "--output_jsonl",
        str(out_dir / "o.jsonl"),
        "--report_json",
        str(out_dir / "r.json"),
    )
    written = [json.loads(line) for line in (out_dir / "o.jsonl").read_text().splitlines()]
    assert [w["task_id"] for w in written] == ["a#t1", "a#t2", "b#t1", "b#t2", "b#t3"]
    assert json.loads((out_dir / "r.json").read_text())["rows_written"] == 5
    assert sorted(p.name for p in out_dir.iterdir()) == ["o.jsonl", "r.json"]


def test_a_failed_expansion_writes_nothing(tmp_path, monkeypatch):
    bad = build_row("bad")
    bad["turn_index"] = 1
    write_jsonl(tmp_path / "in.jsonl", [bad])
    with pytest.raises(ValueError, match="bad"):
        run_main(
            monkeypatch,
            "--input_jsonl",
            str(tmp_path / "in.jsonl"),
            "--output_jsonl",
            str(tmp_path / "o.jsonl"),
            "--report_json",
            str(tmp_path / "r.json"),
        )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in.jsonl"]


def sourced_row(task_id: str, source: str, effort: str, turns: int = 2) -> dict:
    return {**build_row(task_id, turns=turns), "source": source, "reasoning_effort": effort}


def test_set_reasoning_effort_relabels_all_but_kept_sources_and_reports_counts():
    rows = [
        sourced_row("t1", "nebius_teacher", "medium"),
        sourced_row("t2", "inkling_iter6_anchor", "high"),
        sourced_row("t3", "raft_onpolicy:m1", "none", turns=3),
    ]
    written, report = expand(rows, set_reasoning_effort="low", keep_effort_sources=("iter6_anchor",))
    by_source = {out["source"]: out["reasoning_effort"] for out in written}
    assert by_source == {"nebius_teacher": "low", "inkling_iter6_anchor": "high", "raft_onpolicy:m1": "low"}
    assert report["rows_by_reasoning_effort"] == {"high": 2, "low": 5}
    assert report["rows_by_source"] == {"inkling_iter6_anchor": 2, "nebius_teacher": 2, "raft_onpolicy:m1": 3}
    assert report["trajectories_by_source"] == {"inkling_iter6_anchor": 1, "nebius_teacher": 1, "raft_onpolicy:m1": 1}
    assert report["rows_relabelled"] == 5


def test_without_the_flag_labels_are_untouched_and_nothing_counts_as_relabelled():
    rows = [sourced_row("t1", "a", "medium"), sourced_row("t2", "b", "none")]
    written, report = expand(rows, keep_effort_sources=("a",))
    assert [out["reasoning_effort"] for out in written] == ["medium", "medium", "none", "none"]
    assert report["rows_relabelled"] == 0
    assert report["rows_by_reasoning_effort"] == {"medium": 2, "none": 2}


def test_invalid_effort_is_refused():
    with pytest.raises(ValueError, match="reasoning_effort must be one of"):
        expand([build_row()], set_reasoning_effort="extreme")


def test_cli_flags_relabel_the_written_file_and_the_report(tmp_path, monkeypatch):
    write_jsonl(
        tmp_path / "in.jsonl",
        [sourced_row("a", "nebius_teacher", "medium"), sourced_row("b", "inkling_iter6_anchor", "medium")],
    )
    run_main(
        monkeypatch,
        "--input_jsonl",
        str(tmp_path / "in.jsonl"),
        "--output_jsonl",
        str(tmp_path / "o.jsonl"),
        "--report_json",
        str(tmp_path / "r.json"),
        "--set_reasoning_effort",
        "high",
        "--keep_effort_source",
        "iter6_anchor",
    )
    written = [json.loads(line) for line in (tmp_path / "o.jsonl").read_text().splitlines()]
    assert {w["source"]: w["reasoning_effort"] for w in written} == {
        "nebius_teacher": "high",
        "inkling_iter6_anchor": "medium",
    }
    assert json.loads((tmp_path / "r.json").read_text())["rows_relabelled"] == 2


def fake_render(_tokenizer, _row, messages, *, generation_prompt=False):
    parts = [f"{m['role']}: {m['content']} {' '.join(c['id'] for c in m.get('tool_calls') or [])}" for m in messages]
    return " ".join(parts) + (" assistant:" if generation_prompt else "")


class FakeTokenizer:
    """Counts words; records whether special tokens were requested."""

    special_requests: list = []

    def __call__(self, text, add_special_tokens=True):
        self.special_requests.append(add_special_tokens)
        return {"input_ids": text.split()}


@pytest.fixture
def fake_tokens(monkeypatch):
    monkeypatch.setattr(expander, "render_text", fake_render)
    monkeypatch.setattr(expander, "token_count", lambda _tokenizer, text: len(text.split()))
    return FakeTokenizer()


def long_turn_row(task_id: str, turns: int, long_turns: tuple[int, ...]) -> dict:
    row = build_row(task_id, turns=turns)
    assistants = [m for m in row["messages"] if m["role"] == "assistant"]
    for k in long_turns:
        assistants[k]["content"] = "word " * 50
    return row


def test_too_long_target_turn_is_dropped_but_stays_as_context(fake_tokens):
    row = long_turn_row("long", turns=4, long_turns=(1,))
    written, report = expand([row], tokenizer=fake_tokens, max_target_turn_tokens=20)
    assert [out["turn_index"] for out in written] == [1, 3, 4]
    assert report["rows_dropped"]["target_turn_tokens"] == 1
    assert report["trajectories_lost_final_turn"] == 0
    assert "word word" in json.dumps(written[1]["messages"])
    assert report["target_turn_tokens"]["max"] <= 20


def test_rows_under_the_cap_are_unchanged_and_without_the_flag_nothing_is_added(fake_tokens):
    rows = [build_row("a", turns=3), build_row("b", turns=2)]
    capped, report = expand(rows, tokenizer=fake_tokens, max_target_turn_tokens=1000)
    plain, plain_report = expand(rows, tokenizer=fake_tokens)
    assert capped == plain
    assert report["rows_dropped"]["target_turn_tokens"] == 0
    assert "target_turn_tokens" not in plain_report and "trajectories_lost_final_turn" not in plain_report
    assert "target_turn_tokens" not in plain_report["rows_dropped"]


def test_final_turn_that_is_too_long_is_not_a_row_and_is_counted(fake_tokens):
    row = long_turn_row("final", turns=3, long_turns=(2,))
    written, report = expand([row], tokenizer=fake_tokens, max_target_turn_tokens=20)
    assert [out["turn_index"] for out in written] == [1, 2]
    assert report["trajectories_lost_final_turn"] == 1


def test_turn_cap_chooses_among_turns_that_fit(fake_tokens):
    row = long_turn_row("cap", turns=12, long_turns=(0, 5, 11))
    written, _ = expand(
        [row], tokenizer=fake_tokens, max_target_turn_tokens=20, max_turn_rows_per_trajectory=4, seed=3
    )
    turns = [out["turn_index"] for out in written]
    assert len(turns) == 4 and turns[0] == 2 and turns[-1] == 11
    assert not {1, 6, 12} & set(turns)


def test_target_turn_limit_without_a_tokenizer_is_refused(tmp_path, monkeypatch):
    write_jsonl(tmp_path / "in.jsonl", [build_row("a")])
    with pytest.raises(SystemExit):
        run_main(
            monkeypatch,
            "--input_jsonl",
            str(tmp_path / "in.jsonl"),
            "--output_jsonl",
            str(tmp_path / "o.jsonl"),
            "--report_json",
            str(tmp_path / "r.json"),
            "--max_target_turn_tokens",
            "10",
        )
    assert not (tmp_path / "o.jsonl").exists()
    with pytest.raises(ValueError, match="tokenizer"):
        expand([build_row()], max_target_turn_tokens=10)


def test_non_prefix_generation_render_is_refused_naming_the_row(monkeypatch):
    monkeypatch.setattr(
        expander, "render_text", lambda *a, generation_prompt=False, **k: "X" if generation_prompt else "full text"
    )
    monkeypatch.setattr(expander, "token_count", lambda _t, text: len(text))
    with pytest.raises(ValueError, match="bad-row"):
        expand([build_row("bad-row")], tokenizer=object(), max_target_turn_tokens=5)


def sized_row(task_id: str, source: str, sizes: tuple[int, ...], effort: str = "medium") -> dict:
    """A trajectory whose k-th assistant turn is ``sizes[k]`` words long; the fake tokenizer counts words."""
    messages: list[dict] = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}]
    for k, size in enumerate(sizes):
        last = k == len(sizes) - 1
        message = assistant("w " * size, None if last else f"{task_id}c{k}", reasoning=f"r{k}")
        messages.append(message)
        if not last:
            messages.append(tool(f"{task_id}c{k}"))
    return {
        "task_id": task_id,
        "source": source,
        "messages": messages,
        "tools": "[]",
        "reasoning_effort": effort,
    }


def own_tokens(fake_tokens, row: dict, index: int) -> int:
    """Target-turn tokens of message ``index`` of ``row`` as the expander counts them."""
    history = expander.build_history_without_reasoning(row)
    return expander.target_turn_tokens(fake_tokens, {**row, "messages": [*history[:index], row["messages"][index]]})


SPLIT_ROWS = [
    sized_row("t1", "teacher_a", (5, 40, 5)),
    sized_row("t2", "teacher_b", (30,)),
    sized_row("s1", "raft_onpolicy:m", (3, 8, 10)),
    sized_row("k1", "inkling_iter6_anchor", (60, 4), effort="low"),
]


def test_fixed_split_labels_rows_by_target_turn_length_and_keeps_kept_sources(fake_tokens):
    written, report = expand(
        SPLIT_ROWS,
        tokenizer=fake_tokens,
        set_reasoning_effort="medium",
        keep_effort_sources=("iter6_anchor",),
        effort_split_tokens=20,
    )
    counted = {out["task_id"]: out["reasoning_effort"] for out in written}
    assert counted == {
        "t1#t1": "medium",
        "t1#t2": "high",
        "t1#t3": "medium",
        "t2#t1": "high",
        "s1#t1": "medium",
        "s1#t2": "medium",
        "s1#t3": "medium",
        "k1#t1": "low",
        "k1#t2": "low",
    }
    assert report["rows_by_reasoning_effort"] == {"high": 2, "low": 2, "medium": 5}
    assert report["rows_relabelled"] == 7
    assert report["effort_split"] == {
        "split_tokens": 20,
        "derived_from": "fixed",
        "measure": "turn",
        "label_at_or_below": "medium",
        "label_above": "high",
        "exempt_sources": [],
    }


def test_a_turn_exactly_at_the_split_keeps_the_base_label_and_effort_above_is_configurable(fake_tokens):
    row = sized_row("edge", "teacher_a", (10,))
    at = own_tokens(fake_tokens, row, 2)  # the only turn
    written, _ = expand([row], tokenizer=fake_tokens, set_reasoning_effort="low", effort_split_tokens=at)
    assert {out["reasoning_effort"] for out in written} == {"low"}
    written, report = expand(
        [row], tokenizer=fake_tokens, set_reasoning_effort="low", effort_split_tokens=at - 1, effort_above="medium"
    )
    assert {out["reasoning_effort"] for out in written} == {"medium"}
    assert report["effort_split"]["label_above"] == "medium"


def test_the_report_gives_length_statistics_by_label_and_by_source(fake_tokens):
    written, report = expand(
        SPLIT_ROWS,
        tokenizer=fake_tokens,
        set_reasoning_effort="medium",
        keep_effort_sources=("iter6_anchor",),
        effort_split_tokens=20,
    )
    stats = report["target_turn_token_stats"]
    assert set(stats["by_label"]) == {"high", "low", "medium"}
    assert set(stats["by_source"]) == {"teacher_a", "teacher_b", "raft_onpolicy:m", "inkling_iter6_anchor"}
    assert sum(v["count"] for v in stats["by_label"].values()) == len(written)
    assert sum(v["count"] for v in stats["by_source"].values()) == len(written)
    high = stats["by_label"]["high"]
    assert set(high) == {
        "count",
        "mean",
        "median",
        "p75",
        "p90",
        "p95",
        "p99",
        "max",
        "share_above_1024",
        "share_above_1536",
    }
    assert high["count"] == 2 and high["max"] > 20 and high["share_above_1024"] == 0.0


def test_length_stats_values():
    stats = expander.length_stats([100, 200, 300, 1100, 1600])
    assert stats["count"] == 5 and stats["mean"] == 660.0 and stats["median"] == 300 and stats["max"] == 1600
    assert stats["p90"] == 1100 and stats["share_above_1024"] == 0.4 and stats["share_above_1536"] == 0.2
    assert expander.length_stats([]) == {"count": 0}


def test_reference_quantile_derives_the_split_and_clamps_it(fake_tokens):
    reference = [sized_row(f"r{k}", "raft_onpolicy:m", (4, 4 + k)) for k in range(10)]
    teacher = [sized_row("big", "teacher_a", (4, 200, 300))]
    reference_tokens = sorted(
        own_tokens(fake_tokens, row, index)
        for row in reference
        for index, message in enumerate(row["messages"])
        if message["role"] == "assistant"
    )
    raw = reference_tokens[int(0.9 * (len(reference_tokens) - 1))]
    options = {
        "tokenizer": fake_tokens,
        "set_reasoning_effort": "medium",
        "effort_reference_sources": ("raft_onpolicy",),
        "effort_split_min": 1,
        "effort_split_max": 10_000,
    }
    written, report = expand([*reference, *teacher], **options)
    info = report["effort_split"]
    assert info["split_tokens"] == info["raw_quantile_tokens"] == raw and info["clamped"] is False
    assert info["reference_sources"] == ["raft_onpolicy"] and info["reference_trajectories"] == 10
    assert info["reference_turns"] == len(reference_tokens) and info["reference_quantile"] == 0.9
    assert info["bounds"] == [1, 10_000] and info["derived_from"] == "reference_sources"
    assert {out["task_id"]: out["reasoning_effort"] for out in written if out["source"] == "teacher_a"} == {
        "big#t1": "medium",
        "big#t2": "high",
        "big#t3": "high",
    }
    _, report = expand([*reference, *teacher], **options | {"effort_split_min": raw + 7})
    assert report["effort_split"]["split_tokens"] == raw + 7 and report["effort_split"]["raw_quantile_tokens"] == raw
    assert report["effort_split"]["clamped"] is True
    _, report = expand([*reference, *teacher], **options | {"effort_split_max": raw - 1})
    assert report["effort_split"]["split_tokens"] == raw - 1


def test_reference_turns_are_counted_before_turn_sampling_and_after_the_cap(fake_tokens):
    reference = sized_row("ref", "raft_onpolicy:m", (4,) * 6 + (500,) + (6,) * 3)
    kwargs = {
        "tokenizer": fake_tokens,
        "set_reasoning_effort": "medium",
        "effort_reference_sources": ("raft_onpolicy",),
        "effort_split_min": 1,
        "effort_split_max": 10_000,
        "max_target_turn_tokens": 100,
    }
    _, sampled = expand([reference], **kwargs, max_turn_rows_per_trajectory=3)
    _, whole = expand([reference], **kwargs)
    assert sampled["effort_split"] == whole["effort_split"]
    assert whole["effort_split"]["reference_turns"] == 9
    assert whole["effort_split"]["raw_quantile_tokens"] < 100


def test_split_only_changes_labels_not_the_chosen_turns(fake_tokens):
    plain, plain_report = expand(
        SPLIT_ROWS, tokenizer=fake_tokens, set_reasoning_effort="medium", max_turn_rows_per_trajectory=2, seed=5
    )
    split, split_report = expand(
        SPLIT_ROWS,
        tokenizer=fake_tokens,
        set_reasoning_effort="medium",
        max_turn_rows_per_trajectory=2,
        seed=5,
        effort_split_tokens=20,
    )
    assert [r["task_id"] for r in plain] == [r["task_id"] for r in split]
    assert [r["messages"] for r in plain] == [r["messages"] for r in split]
    assert plain_report["rows_dropped"] == split_report["rows_dropped"]
    assert "effort_split" not in plain_report


def test_each_turn_is_measured_once(fake_tokens, monkeypatch):
    calls = []
    real = expander.target_turn_tokens
    monkeypatch.setattr(
        expander, "target_turn_tokens", lambda tok, row: calls.append(row["task_id"]) or real(tok, row)
    )
    expand(
        SPLIT_ROWS,
        tokenizer=fake_tokens,
        set_reasoning_effort="medium",
        effort_reference_sources=("raft_onpolicy",),
        max_target_turn_tokens=1000,
    )
    assert len(calls) == sum(1 for row in SPLIT_ROWS for m in row["messages"] if m["role"] == "assistant")


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"effort_split_tokens": 5, "effort_reference_sources": ("raft",)}, "contradict"),
        ({"effort_reference_sources": ("raft_onpolicy",), "effort_reference_quantile": 0.0}, r"inside \(0, 1\)"),
        ({"effort_reference_sources": ("raft_onpolicy",), "effort_reference_quantile": 1.0}, r"inside \(0, 1\)"),
        ({"effort_reference_sources": ("raft_onpolicy",), "effort_reference_quantile": 1.5}, r"inside \(0, 1\)"),
        ({"effort_reference_sources": ("no_such_source",)}, "matches no trajectory"),
        ({"effort_reference_sources": ("raft_onpolicy",), "effort_split_min": 900, "effort_split_max": 100}, "min"),
        ({"effort_split_tokens": 0}, "at least 1"),
        ({"effort_split_tokens": 5, "effort_reference_quantile": 0.5}, "belong to --effort_reference_source"),
        ({"effort_above": "high"}, "need --effort_split_tokens"),
        ({"effort_split_min": 100}, "need --effort_split_tokens"),
        ({"effort_split_tokens": 5, "effort_above": "extreme"}, "reasoning_effort must be one of"),
    ],
)
def test_contradictory_split_options_are_refused_with_a_message(fake_tokens, options, message):
    with pytest.raises(ValueError, match=message):
        expand(SPLIT_ROWS, tokenizer=fake_tokens, set_reasoning_effort="medium", **options)


def test_split_needs_a_base_label_and_a_tokenizer(fake_tokens):
    with pytest.raises(ValueError, match="needs --set_reasoning_effort"):
        expand(SPLIT_ROWS, tokenizer=fake_tokens, effort_split_tokens=5)
    with pytest.raises(ValueError, match="needs a tokenizer"):
        expand(SPLIT_ROWS, set_reasoning_effort="medium", effort_split_tokens=5)


def test_cli_split_flags_label_the_file_and_refusals_write_nothing(tmp_path, monkeypatch, fake_tokens):
    monkeypatch.setattr(expander.AutoTokenizer, "from_pretrained", lambda *_a, **_k: fake_tokens)
    write_jsonl(tmp_path / "in.jsonl", SPLIT_ROWS)
    common = [
        "--input_jsonl",
        str(tmp_path / "in.jsonl"),
        "--output_jsonl",
        str(tmp_path / "o.jsonl"),
        "--report_json",
        str(tmp_path / "r.json"),
        "--tokenizer_path",
        str(tmp_path),
        "--set_reasoning_effort",
        "medium",
        "--keep_effort_source",
        "iter6_anchor",
    ]
    with pytest.raises(SystemExit):
        run_main(monkeypatch, *common, "--effort_split_tokens", "20", "--effort_reference_source", "raft_onpolicy")
    with pytest.raises(SystemExit):
        run_main(monkeypatch, *common, "--effort_reference_source", "nothing_like_this")
    assert not (tmp_path / "o.jsonl").exists() and not (tmp_path / "r.json").exists()
    run_main(monkeypatch, *common, "--effort_split_tokens", "20")
    labels = {json.loads(line)["reasoning_effort"] for line in (tmp_path / "o.jsonl").read_text().splitlines()}
    assert labels == {"medium", "high", "low"}
    assert json.loads((tmp_path / "r.json").read_text())["effort_split"]["split_tokens"] == 20


def reasoned_row(task_id: str, source: str, turns: tuple[tuple[int, int], ...], effort: str = "medium") -> dict:
    """Turn k has ``turns[k][0]`` content words and ``turns[k][1]`` reasoning words."""
    row = sized_row(task_id, source, tuple(words for words, _ in turns), effort)
    assistants = [m for m in row["messages"] if m["role"] == "assistant"]
    for message, (_, reasoning_words) in zip(assistants, turns, strict=True):
        message["reasoning_content"] = "r " * reasoning_words
    return row


REASONING_ROWS = [
    reasoned_row("ref1", "raft_onpolicy:m", ((30, 2), (30, 4), (30, 6), (30, 8), (30, 10))),
    reasoned_row("hint", "inkling_hinted_resolve", ((60, 90), (60, 3))),
    reasoned_row("tea", "teacher_a", ((5, 3), (5, 200), (80, 7))),
    reasoned_row("keep", "inkling_iter6_anchor", ((5, 300),), effort="low"),
]


def labels_of(written):
    return {out["task_id"]: out["reasoning_effort"] for out in written}


def test_reasoning_measure_counts_the_reasoning_text_alone_without_special_tokens(fake_tokens):
    expander_calls = FakeTokenizer.special_requests
    expander_calls.clear()
    message = {"role": "assistant", "content": "x y z", "reasoning_content": "a b c d"}
    assert expander.reasoning_tokens(fake_tokens, message) == 4
    assert expander.reasoning_tokens(fake_tokens, {"role": "assistant", "content": "x"}) == 0
    assert expander_calls == [False]


def test_reasoning_measure_splits_on_reasoning_tokens_not_turn_tokens(fake_tokens):
    options = {"tokenizer": fake_tokens, "set_reasoning_effort": "medium", "keep_effort_sources": ("iter6_anchor",)}
    by_turn, _ = expand(REASONING_ROWS, effort_split_tokens=20, **options)
    by_reasoning, report = expand(REASONING_ROWS, effort_split_tokens=20, effort_split_measure="reasoning", **options)
    assert labels_of(by_turn)["tea#t2"] == "medium" and labels_of(by_turn)["tea#t3"] == "high"
    assert labels_of(by_reasoning)["tea#t2"] == "high" and labels_of(by_reasoning)["tea#t3"] == "medium"
    assert labels_of(by_reasoning)["hint#t1"] == "high" and labels_of(by_reasoning)["hint#t2"] == "medium"
    assert labels_of(by_reasoning)["keep#t1"] == "low"
    assert report["effort_split"]["measure"] == "reasoning"
    assert report["target_turn_token_stats"]["measure"] == "reasoning"
    assert [r["messages"] for r in by_turn] == [r["messages"] for r in by_reasoning]


def test_default_bounds_follow_the_measure(fake_tokens):
    options = {
        "tokenizer": fake_tokens,
        "set_reasoning_effort": "medium",
        "effort_reference_sources": ("raft_onpolicy",),
    }
    _, turn = expand(REASONING_ROWS, **options)
    _, reasoning = expand(REASONING_ROWS, effort_split_measure="reasoning", **options)
    assert turn["effort_split"]["bounds"] == [512, 1024] and turn["effort_split"]["measure"] == "turn"
    assert turn["effort_split"]["split_tokens"] == 512 and turn["effort_split"]["clamped"] is True
    info = reasoning["effort_split"]
    assert info["bounds"] == [150, 400] and info["split_tokens"] == 150 and info["raw_quantile_tokens"] < 150
    _, explicit = expand(
        REASONING_ROWS, effort_split_measure="reasoning", effort_split_min=2, effort_split_max=50, **options
    )
    assert explicit["effort_split"]["bounds"] == [2, 50] and explicit["effort_split"]["split_tokens"] == 8
    assert expander.split_bounds("reasoning", None, None) == (150, 400)
    assert expander.split_bounds("turn", None, 700) == (512, 700)


def test_the_reference_quantile_uses_the_chosen_measure_and_the_cap_still_uses_the_whole_turn(fake_tokens):
    rows = [reasoned_row("ref", "raft_onpolicy:m", ((10, 1), (10, 2), (10, 3), (10, 4), (500, 300)))]
    kwargs = {
        "tokenizer": fake_tokens,
        "set_reasoning_effort": "medium",
        "effort_reference_sources": ("raft_onpolicy",),
        "effort_split_measure": "reasoning",
        "effort_split_min": 1,
        "effort_split_max": 1000,
    }
    _, report = expand(rows, max_target_turn_tokens=100, **kwargs)
    info = report["effort_split"]
    assert info["reference_turns"] == 4 and info["raw_quantile_tokens"] == 3
    _, uncapped = expand(rows, **kwargs)
    assert uncapped["effort_split"]["reference_turns"] == 5 and uncapped["effort_split"]["raw_quantile_tokens"] == 4


def test_exempt_sources_always_take_the_base_label_and_may_also_be_reference_sources(fake_tokens):
    options = {
        "tokenizer": fake_tokens,
        "set_reasoning_effort": "medium",
        "keep_effort_sources": ("iter6_anchor",),
        "effort_split_measure": "reasoning",
        "effort_split_tokens": 20,
    }
    written, report = expand(REASONING_ROWS, effort_split_exempt_sources=("inkling_hinted",), **options)
    assert labels_of(written)["hint#t1"] == "medium" and labels_of(written)["tea#t2"] == "high"
    assert report["effort_split"]["exempt_sources"] == ["inkling_hinted"]
    both, report = expand(
        REASONING_ROWS,
        effort_split_exempt_sources=("raft_onpolicy",),
        **(options | {"effort_split_tokens": None, "effort_reference_sources": ("raft_onpolicy",)}),
    )
    assert report["effort_split"]["split_tokens"] == 150
    assert {v for k, v in labels_of(both).items() if k.startswith("ref1")} == {"medium"}
    big = reasoned_row("big", "raft_onpolicy:m", ((5, 1000),))
    written, _ = expand(
        [big], **(options | {"effort_split_tokens": 20}), effort_split_exempt_sources=("raft_onpolicy",)
    )
    assert labels_of(written) == {"big#t1": "medium"}
    written, _ = expand([big], **(options | {"effort_split_tokens": 20}))
    assert labels_of(written) == {"big#t1": "high"}
    kept = reasoned_row("kept", "inkling_iter6_anchor", ((5, 1000),), effort="low")
    written, _ = expand([kept], **options, effort_split_exempt_sources=("nothing",))
    assert labels_of(written) == {"kept#t1": "low"}


def test_the_report_gives_both_measures_for_every_label_and_source(fake_tokens):
    written, report = expand(
        REASONING_ROWS,
        tokenizer=fake_tokens,
        set_reasoning_effort="medium",
        effort_split_tokens=20,
        effort_split_measure="reasoning",
    )
    composition = report["token_composition"]
    assert set(composition) == {"turn", "reasoning"}
    for table in composition.values():
        assert sum(v["count"] for v in table["by_label"].values()) == len(written)
        assert set(table["by_source"]) == {r["source"] for r in REASONING_ROWS}
    assert report["target_turn_token_stats"]["by_label"] == composition["reasoning"]["by_label"]
    assert composition["reasoning"]["by_label"]["high"]["max"] == 300
    assert composition["turn"]["by_label"]["high"]["max"] != 300
    _, plain = expand(REASONING_ROWS, tokenizer=fake_tokens, set_reasoning_effort="medium", max_target_turn_tokens=50)
    assert plain["target_turn_token_stats"]["measure"] == "turn" and "effort_split" not in plain


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"effort_split_measure": "words", "effort_split_tokens": 5}, "must be one of"),
        ({"effort_split_measure": "reasoning"}, "need --effort_split_tokens"),
        ({"effort_split_exempt_sources": ("raft",)}, "need --effort_split_tokens"),
        ({"effort_split_measure": "reasoning", "effort_split_tokens": 5, "effort_split_min": 9}, "belong to"),
        (
            {"effort_split_measure": "reasoning", "effort_reference_sources": ("raft",), "effort_split_min": 500},
            "1 <= min <= max",
        ),
    ],
)
def test_contradictory_measure_and_exemption_options_are_refused(fake_tokens, options, message):
    with pytest.raises(ValueError, match=message):
        expand(REASONING_ROWS, tokenizer=fake_tokens, set_reasoning_effort="medium", **options)


def test_cli_measure_and_exempt_flags(tmp_path, monkeypatch, fake_tokens):
    monkeypatch.setattr(expander.AutoTokenizer, "from_pretrained", lambda *_a, **_k: fake_tokens)
    write_jsonl(tmp_path / "in.jsonl", REASONING_ROWS)
    common = [
        "--input_jsonl",
        str(tmp_path / "in.jsonl"),
        "--output_jsonl",
        str(tmp_path / "o.jsonl"),
        "--report_json",
        str(tmp_path / "r.json"),
        "--tokenizer_path",
        str(tmp_path),
        "--set_reasoning_effort",
        "medium",
        "--keep_effort_source",
        "iter6_anchor",
    ]
    with pytest.raises(SystemExit):
        run_main(monkeypatch, *common, "--effort_split_measure", "reasoning")
    run_main(
        monkeypatch,
        *common,
        "--effort_reference_source",
        "raft_onpolicy",
        "--effort_split_measure",
        "reasoning",
        "--effort_split_exempt_source",
        "inkling_hinted_resolve",
        "--effort_split_exempt_source",
        "raft_onpolicy",
    )
    written = [json.loads(line) for line in (tmp_path / "o.jsonl").read_text().splitlines()]
    assert labels_of(written)["hint#t1"] == "medium" and labels_of(written)["tea#t2"] == "high"
    info = json.loads((tmp_path / "r.json").read_text())["effort_split"]
    assert info["measure"] == "reasoning" and info["exempt_sources"] == ["inkling_hinted_resolve", "raft_onpolicy"]


def match_rows(sizes: list[int], source: str = "teacher_a", prefix: str = "t") -> list[dict]:
    """One single-turn trajectory per entry; its reasoning is that many words long."""
    return [reasoned_row(f"{prefix}{k}", source, ((3, size),)) for k, size in enumerate(sizes)]


# 100 reference turns with reasoning tokens 1..100: split (q 0.9) = 90, edges 90 < 95 < 99 < 100.
MATCH_REFERENCE = [reasoned_row(f"ref{k}", "raft_onpolicy:m", ((3, k + 1),)) for k in range(100)]
MATCH_OPTIONS = {
    "set_reasoning_effort": "medium",
    "effort_reference_sources": ("raft_onpolicy",),
    "effort_split_measure": "reasoning",
    "effort_split_min": 1,
    "effort_split_max": 1000,
    "effort_split_exempt_sources": ("raft_onpolicy",),
    "effort_split_match_reference": True,
}


def match_expand(teachers: list[dict], tokenizer, **overrides):
    return expand([*MATCH_REFERENCE, *teachers], tokenizer=tokenizer, **(MATCH_OPTIONS | overrides))


def teacher_labels(written):
    return {k: v for k, v in labels_of(written).items() if k.startswith("t")}


def test_bins_keep_the_reference_share_at_the_base_label(fake_tokens):
    # 180 rows at or below the split (reasoning 1..90, twice), 40 in (90, 95], 20 in (95, 99], 10 in (99, 100].
    sizes = list(range(1, 91)) * 2 + [92] * 40 + [97] * 20 + [100] * 10 + [150] * 5
    written, report = match_expand(match_rows(sizes), fake_tokens)
    info = report["effort_split"]["match_reference"]
    assert info["edges"] == [90, 95, 99, 100] and info["rows_at_or_below_split"] == 180
    assert info["reference_share_at_or_below_split"] == 0.9
    assert [b["reference_share"] for b in info["bins"]] == [0.05, 0.04, 0.01]
    # n0 * s_b / s0 = 180 * 0.05 / 0.9 = 10, 180 * 0.04 / 0.9 = 8, 180 * 0.01 / 0.9 = 2
    assert [b["target"] for b in info["bins"]] == [10, 8, 2]
    assert [b["kept_at_base_label"] for b in info["bins"]] == [10, 8, 2]
    assert [b["rows_available"] for b in info["bins"]] == [40, 20, 10]
    assert info["rows_above_reference_max"] == 5
    labels = teacher_labels(written)
    by_size = {f"t{k}#t1": size for k, size in enumerate(sizes)}
    assert all(labels[k] == "high" for k, size in by_size.items() if size == 150)
    assert sum(1 for k, v in labels.items() if v == "medium" and by_size[k] > 90) == 20
    assert info["base_label_rows"] == 200
    assert info["quantiles"]["reference"] == [50, 75, 90, 95, 99]
    assert report["rows_by_reasoning_effort"]["medium"] == 100 + 200


def test_the_choice_is_deterministic_under_the_seed_and_independent_of_input_order(fake_tokens):
    sizes = list(range(1, 91)) * 2 + [92] * 40 + [97] * 20
    rows = match_rows(sizes)
    first, _ = match_expand(rows, fake_tokens, seed=3)
    again, _ = match_expand(rows, fake_tokens, seed=3)
    shuffled, _ = match_expand(list(reversed(rows)), fake_tokens, seed=3)
    other, _ = match_expand(rows, fake_tokens, seed=4)
    assert teacher_labels(first) == teacher_labels(again) == teacher_labels(shuffled)
    assert teacher_labels(first) != teacher_labels(other)


def test_a_bin_with_fewer_rows_than_its_target_keeps_them_all(fake_tokens):
    sizes = list(range(1, 91)) * 2 + [92] * 3
    written, report = match_expand(match_rows(sizes), fake_tokens)
    first = report["effort_split"]["match_reference"]["bins"][0]
    assert first["target"] == 10 and first["rows_available"] == 3 and first["kept_at_base_label"] == 3
    assert {v for k, v in teacher_labels(written).items() if int(k[1:].split("#")[0]) >= 180} == {"medium"}


def test_rows_above_the_reference_maximum_are_always_high_and_kept_or_exempt_rows_are_untouched(fake_tokens):
    rows = [
        *match_rows(list(range(1, 91)) * 2 + [101, 500, 100]),
        reasoned_row("keep", "inkling_iter6_anchor", ((3, 900),), effort="low"),
        reasoned_row("hint", "inkling_hinted_resolve", ((3, 900),)),
    ]
    written, report = match_expand(
        rows,
        fake_tokens,
        keep_effort_sources=("iter6_anchor",),
        effort_split_exempt_sources=("raft_onpolicy", "inkling_hinted_resolve"),
    )
    labels = labels_of(written)
    assert labels["t180#t1"] == "high" and labels["t181#t1"] == "high"
    assert labels["keep#t1"] == "low" and labels["hint#t1"] == "medium"
    assert report["effort_split"]["match_reference"]["rows_above_reference_max"] == 2
    assert report["effort_split"]["match_reference"]["rows_at_or_below_split"] == 180


def test_matching_changes_only_labels_and_the_plain_split_is_its_upper_bound(fake_tokens):
    sizes = list(range(1, 91)) * 2 + [92] * 40 + [150] * 3
    plain, plain_report = match_expand(match_rows(sizes), fake_tokens, effort_split_match_reference=False)
    matched, _ = match_expand(match_rows(sizes), fake_tokens)
    assert [r["task_id"] for r in plain] == [r["task_id"] for r in matched]
    assert [r["messages"] for r in plain] == [r["messages"] for r in matched]
    high = sum(1 for r in matched if r["reasoning_effort"] == "high")
    assert 0 < high < sum(1 for r in plain if r["reasoning_effort"] == "high")
    assert "match_reference" not in plain_report["effort_split"]


def test_match_reference_needs_a_reference_source(fake_tokens):
    with pytest.raises(ValueError, match="needs --effort_reference_source"):
        expand(
            SPLIT_ROWS,
            tokenizer=fake_tokens,
            set_reasoning_effort="medium",
            effort_split_tokens=20,
            effort_split_match_reference=True,
        )
    with pytest.raises(ValueError, match="need --effort_split_tokens"):
        expand(SPLIT_ROWS, tokenizer=fake_tokens, set_reasoning_effort="medium", effort_split_match_reference=True)


def test_cli_match_flag(tmp_path, monkeypatch, fake_tokens):
    monkeypatch.setattr(expander.AutoTokenizer, "from_pretrained", lambda *_a, **_k: fake_tokens)
    write_jsonl(tmp_path / "in.jsonl", [*MATCH_REFERENCE, *match_rows(list(range(1, 91)) * 2 + [92] * 40)])
    common = [
        "--input_jsonl", str(tmp_path / "in.jsonl"),
        "--output_jsonl", str(tmp_path / "o.jsonl"),
        "--report_json", str(tmp_path / "r.json"),
        "--tokenizer_path", str(tmp_path),
        "--set_reasoning_effort", "medium",
        "--effort_split_measure", "reasoning",
        "--effort_split_min", "1",
        "--effort_split_max", "1000",
    ]  # fmt: skip
    with pytest.raises(SystemExit):
        run_main(monkeypatch, *common, "--effort_split_tokens", "5", "--effort_split_match_reference")
    run_main(
        monkeypatch,
        *common,
        "--effort_reference_source", "raft_onpolicy",
        "--effort_split_exempt_source", "raft_onpolicy",
        "--effort_split_match_reference",
    )  # fmt: skip
    info = json.loads((tmp_path / "r.json").read_text())["effort_split"]["match_reference"]
    assert info["bins"][0]["kept_at_base_label"] == 10


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
