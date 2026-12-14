"""External teacher row conversion: schema mapping, drop reasons, pass-through and report counts."""

from __future__ import annotations

import json

import pytest

from tests.common.repo import load_script_module

converter = load_script_module("scripts/before_training/convert_external_teacher_rows.py", register=True)

TOOLS = [{"type": "function", "function": {"name": "run_python", "parameters": {"type": "object"}}}]
CALL = {"id": "c1", "type": "function", "function": {"name": "run_python", "arguments": '{"code": "1"}'}}
MESSAGES = [
    {"role": "system", "content": "s"},
    {"role": "user", "content": "u"},
    {"role": "assistant", "content": "", "reasoning_content": "r", "tool_calls": [CALL]},
    {"role": "tool", "content": "1", "tool_call_id": "c1"},
    {"role": "assistant", "content": "done", "reasoning_content": "r"},
]


def external(task_id: str, group: str = "e1", **overrides) -> dict:
    row = {
        "task_id": task_id,
        "env_group": group,
        "source": "hf/e1/muse",
        "teacher_alias": "muse",
        "teacher_model": "muse-model",
        "prompt": "p",
        "messages": MESSAGES,
        "tools": TOOLS,
        "reward": 1.0,
        "verified": True,
    }
    return {**row, **overrides}


def collector(task_id: str) -> dict:
    return {"task_id": task_id, "env_name": "lab", "seed": 3, "teacher_model": "k", "messages": [], "tools": "[]"}


def convert(rows: list[dict], **kwargs):
    return converter.convert_rows(
        rows,
        source_label=kwargs.get("source_label", "external_teacher"),
        reasoning_effort=kwargs.get("reasoning_effort", "medium"),
        env_prefix=kwargs.get("env_prefix", "external"),
    )


def test_external_row_maps_to_collector_schema():
    (out,), _ = convert([external("task_seed12_x")], source_label="hf", reasoning_effort="high", env_prefix="ext")
    assert out == {
        "task_id": "hf:task_seed12_x",
        "env_name": "ext:e1:task_seed12_x",
        "seed": 12,
        "family": "ext:e1",
        "domain": "general",
        "source": "hf",
        "teacher_model": "muse-model",
        "teacher_provider": "hf/e1/muse",
        "reasoning_effort": "high",
        "messages": MESSAGES,
        "tools": json.dumps(TOOLS, separators=(",", ":")),
    }


def test_seed_is_null_without_a_seed_token_and_env_names_are_unique_per_task():
    rows, _ = convert([external("a_1"), external("b_seed7"), external("c")])
    assert [r["seed"] for r in rows] == [None, 7, None]
    assert len({r["env_name"] for r in rows}) == 3
    assert all(":" in r["env_name"] for r in rows)


def test_rows_failing_a_gate_are_dropped_by_reason():
    no_call = [m for m in MESSAGES if m["role"] != "tool"]
    no_call = [{k: v for k, v in m.items() if k != "tool_calls"} for m in no_call]
    rows, report = convert(
        [
            external("ok"),
            external("unverified", verified=False),
            external("low", reward=0.5),
            external("missing_reward", reward=None),
            external("plain", messages=no_call),
        ]
    )
    assert [r["task_id"] for r in rows] == ["external_teacher:ok"]
    assert report["dropped"] == {"not_verified": 1, "reward_below_one": 2, "no_tool_call": 1}
    assert report["input_rows"] == 5
    assert report["rows_written"] == 1


def test_collector_rows_pass_through_unchanged_and_counts_cover_all_kept_rows():
    passed = collector("x")
    rows, report = convert([external("a", group="e1"), passed, external("b", group="e2", teacher_model="q")])
    assert rows[1] is passed
    assert report["passed_through"] == 1
    assert report["kept_by_env_group"] == {"e1": 1, "e2": 1}
    assert report["kept_by_teacher_model"] == {"k": 1, "muse-model": 1, "q": 1}


def test_row_in_neither_schema_is_refused():
    with pytest.raises(ValueError, match="row 1"):
        convert([{"task_id": "t", "messages": []}])


def test_main_writes_output_and_report(tmp_path, monkeypatch, capsys):
    source = tmp_path / "in.jsonl"
    source.write_text(json.dumps(external("t_seed1")) + "\n" + json.dumps(collector("x")) + "\n", encoding="utf-8")
    out, report = tmp_path / "out" / "o.jsonl", tmp_path / "rep.json"
    argv = ["convert", "--input_jsonl", str(source), "--output_jsonl", str(out), "--report_json", str(report)]
    monkeypatch.setattr("sys.argv", argv)
    converter.main()
    written = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["task_id"] for r in written] == ["external_teacher:t_seed1", "x"]
    assert json.loads(report.read_text(encoding="utf-8"))["rows_written"] == 2
    assert "rows_written" in capsys.readouterr().out


ENV_GROUP_LINES = (
    '{"task_id": "hf:task_seed12_x", "env_name": "ext:e1:task_seed12_x", "seed": 12, "family": "ext:e1", '
    '"domain": "general", "source": "hf", "teacher_model": "muse-model", "teacher_provider": "hf/e1/muse", '
    '"reasoning_effort": "high", "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, '
    '{"role": "assistant", "content": "", "reasoning_content": "r", "tool_calls": [{"id": "c1", "type": "function", '
    '"function": {"name": "run_python", "arguments": "{\\"code\\": \\"1\\"}"}}]}, '
    '{"role": "tool", "content": "1", "tool_call_id": "c1"}, '
    '{"role": "assistant", "content": "done", "reasoning_content": "r"}], '
    '"tools": "[{\\"type\\":\\"function\\",\\"function\\":{\\"name\\":\\"run_python\\",\\"parameters\\":'
    '{\\"type\\":\\"object\\"}}}]"}\n'
    '{"task_id": "x", "env_name": "lab", "seed": 3, "teacher_model": "k", "messages": [], "tools": "[]"}\n'
)
ENV_GROUP_REPORT = (
    '{\n  "input_rows": 2,\n  "rows_written": 2,\n  "passed_through": 1,\n  "dropped": {\n    "not_verified": 0,\n'
    '    "reward_below_one": 0,\n    "no_tool_call": 0\n  },\n  "kept_by_env_group": {\n    "e1": 1\n  },\n'
    '  "kept_by_teacher_model": {\n    "k": 1,\n    "muse-model": 1\n  }\n}\n'
)


def run_main(tmp_path, monkeypatch, rows: list[dict], *flags: str) -> tuple[list[dict], dict, str]:
    source = tmp_path / "in.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    out, report = tmp_path / "o.jsonl", tmp_path / "rep.json"
    argv = ["convert", "--input_jsonl", str(source), "--output_jsonl", str(out), "--report_json", str(report), *flags]
    monkeypatch.setattr("sys.argv", argv)
    converter.main()
    text = out.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()], json.loads(report.read_text(encoding="utf-8")), text


def test_env_group_default_output_and_report_are_byte_identical_to_before(tmp_path, monkeypatch):
    flags = ["--source_label", "hf", "--reasoning_effort", "high", "--env_prefix", "ext"]
    _, _, text = run_main(tmp_path, monkeypatch, [external("task_seed12_x"), collector("x")], *flags)
    assert text == ENV_GROUP_LINES
    assert (tmp_path / "rep.json").read_text(encoding="utf-8") == ENV_GROUP_REPORT


def test_origin_is_refused_for_env_group_and_required_for_new_schemas(tmp_path, monkeypatch):
    for flags in (
        ["--origin", "dsh"],
        ["--schema", "toolcall_session"],
        ["--schema", "agenttracer", "--origin", "a-b"],
    ):
        with pytest.raises(SystemExit):
            run_main(tmp_path, monkeypatch, [], *flags)


# --- session schemas ---------------------------------------------------------------------------------------------


def call(call_id="c1", name="grep", arguments='{"q": "x"}', **extra) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}, **extra}


def asst(*calls: dict, content="a", **extra) -> dict:
    message = {"role": "assistant", "content": content, **extra}
    return {**message, "tool_calls": list(calls)} if calls else message


def tool(call_id="c1", content="r") -> dict:
    return {"role": "tool", "tool_call_id": call_id, "name": "grep", "content": content}


def user(content="u") -> dict:
    return {"role": "user", "content": content}


GOOD = [user(), asst(call(), reasoning_content="r"), tool(), asst(content="done")]


def session(task_id="t1", messages=None, **overrides) -> dict:
    row = {"task_id": task_id, "source": "dsh_local", "category": "coding", "teacher_model": "m1"}
    return {**row, "messages": GOOD if messages is None else messages, **overrides}


def convert_sessions(rows: list[dict], schema="toolcall_session", origin="dsh", **kwargs):
    return converter.convert_session_rows(
        rows,
        schema=schema,
        origin=origin,
        source_label=kwargs.get("source_label", "external_teacher"),
        reasoning_effort=kwargs.get("reasoning_effort", "medium"),
        link_empty_tool_ids=kwargs.get("link_empty_tool_ids", False),
    )


def embedded(name="grep", arguments=None, output="out", **extra) -> dict:
    return {"name": name, "arguments": {"q": "x"} if arguments is None else arguments, "output": output, **extra}


def test_toolcall_session_row_fields_and_inferred_definition():
    (out,), report = convert_sessions([session()])
    definition = {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
        },
    }
    assert out == {
        "task_id": "dsh:t1",
        "env_name": "dsh:coding:t1",
        "seed": None,
        "family": "dsh:coding",
        "domain": "general",
        "source": "external_teacher_dsh",
        "teacher_model": "m1",
        "teacher_provider": "dsh_local",
        "reasoning_effort": "medium",
        "messages": GOOD,
        "tools": json.dumps([definition], separators=(",", ":")),
        "tools_inferred": True,
    }
    assert report["dropped"] == dict.fromkeys(converter.SESSION_DROP_REASONS, 0)
    assert report["inferred_tools"] == {"grep": {"properties": 1, "required": 1}}
    assert report["rows_by_teacher_model"] == {"m1": 1}
    assert (report["input_rows"], report["rows_written"]) == (1, 1)


def test_family_falls_back_to_session_without_a_category_and_label_flows_into_source():
    row = session()
    del row["category"]
    (out,), _ = convert_sessions([row], origin="hermes", source_label="lab", reasoning_effort="high")
    assert (out["family"], out["env_name"], out["source"], out["reasoning_effort"]) == (
        "hermes:session",
        "hermes:session:t1",
        "lab_hermes",
        "high",
    )


def test_agenttracer_row_passes_messages_through_and_declares_given_tools():
    messages = [{"role": "system", "content": "s"}, user(), asst(call()), tool(), user("again"), asst(content="ok")]
    row = {
        "task_id": "a1",
        "source": {"provider": "pv", "name": "nm", "split": "train", "subset": "sub/x"},
        "category": "memory",
        "teacher_model": "m2",
        "messages": messages,
        "tools": TOOLS_FOR_GREP,
    }
    (out,), report = convert_sessions([row], schema="agenttracer", origin="agenttracer")
    assert out["messages"] == messages
    assert out["tools"] == json.dumps(TOOLS_FOR_GREP, separators=(",", ":"))
    assert out["tools_inferred"] is False
    assert out["teacher_provider"] == "pv/nm/sub/x"
    assert (out["task_id"], out["env_name"], out["source"]) == (
        "agenttracer:a1",
        "agenttracer:memory:a1",
        "external_teacher_agenttracer",
    )
    assert report["inferred_tools"] == {}


TOOLS_FOR_GREP = [{"type": "function", "function": {"name": "grep", "parameters": {"type": "object"}}}]


def test_embedded_row_becomes_call_and_result_pairs_with_matching_ids_in_order():
    messages = [
        {"role": "assistant", "content": "lead"},
        user(),
        asst(
            embedded(output="first"),
            embedded(name="read", arguments={"path": "p"}, output={"n": 1}),
            content="x",
            reasoning_content="r",
        ),
        asst(embedded(output="third")),
        {"role": "assistant", "content": "end"},
    ]
    (out,), report = convert_sessions([session(messages=messages)], schema="embedded_output_session", origin="zcode")
    roles = [m["role"] for m in out["messages"]]
    assert roles == ["user", "assistant", "tool", "tool", "assistant", "tool", "assistant"]
    first, tool_a, tool_b, second, tool_c = (out["messages"][i] for i in (1, 2, 3, 4, 5))
    assert [c["id"] for c in first["tool_calls"]] == ["call_1", "call_2"]
    assert first["tool_calls"][1] == {
        "id": "call_2",
        "type": "function",
        "function": {"name": "read", "arguments": '{"path":"p"}'},
    }
    assert (first["content"], first["reasoning_content"]) == ("x", "r")
    assert [(t["tool_call_id"], t["name"], t["content"]) for t in (tool_a, tool_b, tool_c)] == [
        ("call_1", "grep", "first"),
        ("call_2", "read", '{"n":1}'),
        ("call_3", "grep", "third"),
    ]
    assert second["tool_calls"][0]["id"] == "call_3"
    assert report["messages_removed_before_first_user"] == 1
    assert out["tools_inferred"] is True
    assert [json.loads(out["tools"])[i]["function"]["name"] for i in (0, 1)] == ["grep", "read"]


def test_assistant_without_calls_merges_into_the_next_assistant():
    messages = [
        user(),
        {"role": "assistant", "content": "one", "reasoning_content": "r1"},
        {"role": "assistant", "content": "", "reasoning_content": "r2"},
        {"role": "assistant", "content": "two", "tool_calls": [embedded()]},
        {"role": "assistant", "content": "tail"},
    ]
    (out,), report = convert_sessions([session(messages=messages)], schema="embedded_output_session", origin="zcode")
    merged = out["messages"][1]
    assert merged["content"] == "one\n\ntwo"
    assert merged["reasoning_content"] == "r1\n\nr2"
    assert [c["id"] for c in merged["tool_calls"]] == ["call_1"]
    assert [m["role"] for m in out["messages"]] == ["user", "assistant", "tool", "assistant"]
    assert report["assistant_merges"] == 2


def test_embedded_call_without_output_drops_the_row_and_leading_trim_precedes_it():
    bad = [user(), {"role": "assistant", "content": "a", "tool_calls": [embedded(output=None)]}]
    missing_key = [user(), {"role": "assistant", "content": "a", "tool_calls": [{"name": "g", "arguments": {}}]}]
    trimmed_only = [{"role": "assistant", "content": "a", "tool_calls": [embedded(output=None)]}, user(), asst()]
    no_user = [{"role": "assistant", "content": "a", "tool_calls": [embedded()]}]
    rows = [session(messages=m) for m in (bad, missing_key, no_user)]
    out, report = convert_sessions(rows, schema="embedded_output_session", origin="zcode")
    assert out == []
    assert report["dropped"]["tool_output_missing"] == 2
    assert report["dropped"]["no_user_message"] == 1
    out, report = convert_sessions([session(messages=trimmed_only)], schema="embedded_output_session", origin="zcode")
    assert out == [] and report["dropped"]["no_tool_call"] == 1
    assert report["messages_removed_before_first_user"] == 1


def drop_reasons(messages, **kwargs) -> dict[str, int]:
    rows, report = convert_sessions([session(messages=messages)], **kwargs)
    assert rows == []
    return {k: v for k, v in report["dropped"].items() if v}


def test_each_drop_reason_is_reported_and_nothing_is_written():
    assert drop_reasons([asst(call()), tool()]) == {"no_user_message": 1}
    assert drop_reasons([user(), asst(content="x")]) == {"no_tool_call": 1}
    assert drop_reasons([user(), asst(call(arguments='{"q": 1')), tool()]) == {"bad_tool_arguments": 1}
    assert drop_reasons([user(), asst(call(arguments="[1]")), tool()]) == {"bad_tool_arguments": 1}
    assert drop_reasons([user(), asst(call()), asst(content="x")]) == {"tool_result_missing": 1}
    assert drop_reasons([user(), asst(call())]) == {"tool_result_missing": 1}
    assert drop_reasons([user(), asst(call()), tool("zz")]) == {"tool_result_missing": 1}
    assert drop_reasons([user(), asst(call(), call("c2")), tool(), tool(), asst(content="x")]) == {
        "tool_result_missing": 1
    }
    assert drop_reasons([user(), asst(call()), tool(), tool(), asst(content="x")]) == {"tool_result_missing": 1}
    assert drop_reasons([user(), asst(call()), tool(), user("again")]) == {"last_message_not_assistant_or_tool": 1}
    assert drop_reasons([user(), asst(call()), tool(), {"role": "system", "content": "s"}]) == {
        "last_message_not_assistant_or_tool": 1
    }
    assert drop_reasons([user(), asst({"id": "c1", "function": {}}), tool()]) == {"malformed_tool_call": 1}


def test_agenttracer_call_to_an_undeclared_tool_is_its_own_drop_reason():
    row = {**session(), "source": {"provider": "p", "name": "n", "subset": "s"}, "tools": []}
    rows, report = convert_sessions([row], schema="agenttracer", origin="agenttracer")
    assert rows == [] and {k: v for k, v in report["dropped"].items() if v} == {"undeclared_tool_called": 1}
    row["tools"] = TOOLS_FOR_GREP
    rows, _ = convert_sessions([row], schema="agenttracer", origin="agenttracer")
    assert len(rows) == 1


def test_agenttracer_row_without_a_tool_call_is_written_but_session_schemas_still_drop_it():
    answer = [user(), asst(content="no tool needed")]
    row = {**session(messages=answer), "source": {"provider": "p", "name": "n", "subset": "s"}, "tools": []}
    (out,), report = convert_sessions([row], schema="agenttracer", origin="agenttracer")
    assert out["messages"] == answer and out["tools"] == "[]"
    assert report["written_without_tool_call"] == 1
    assert drop_reasons(answer) == {"no_tool_call": 1}
    assert drop_reasons(answer, schema="embedded_output_session", origin="z") == {"no_tool_call": 1}


def test_agenttracer_row_without_calls_still_needs_a_user_a_closing_assistant_and_no_stray_results():
    source = {"provider": "p", "name": "n", "subset": "s"}
    for messages, reason in (
        ([asst(content="x")], "no_user_message"),
        ([user(), asst(content="x"), user("more")], "last_message_not_assistant_or_tool"),
        ([user(), asst(content="x"), tool()], "tool_result_missing"),
    ):
        rows, report = convert_sessions(
            [{**session(messages=messages), "source": source, "tools": []}], schema="agenttracer", origin="a"
        )
        assert rows == [] and report["dropped"][reason] == 1


def test_first_failing_rule_wins():
    assert drop_reasons([asst(content="x")]) == {"no_user_message": 1}
    assert drop_reasons([user(), asst(call(arguments="nope"))]) == {"bad_tool_arguments": 1}
    assert drop_reasons([user(), asst(call())]) == {"tool_result_missing": 1}


def test_extra_keys_on_tool_call_items_are_removed():
    extra = {**call("c1"), "call_id": "c1", "response_item_id": "r1"}
    messages = [user(), asst(extra), tool(), asst(content="x")]
    (out,), _ = convert_sessions([session(messages=messages)])
    (item,) = out["messages"][1]["tool_calls"]
    assert item == {"id": "c1", "type": "function", "function": {"name": "grep", "arguments": '{"q": "x"}'}}
    assert list(item) == ["id", "type", "function"]


def test_object_arguments_are_dumped_to_a_json_string():
    item = {**call(), "function": {"name": "grep", "arguments": {"q": "x"}}}
    (out,), _ = convert_sessions([session(messages=[user(), asst(item), tool()])])
    assert out["messages"][1]["tool_calls"][0]["function"]["arguments"] == '{"q":"x"}'


def inferred(*argument_sets: str, name: str = "t") -> dict:
    messages = [user()]
    for number, arguments in enumerate(argument_sets):
        messages += [asst(call(f"c{number}", name, arguments)), tool(f"c{number}")]
    (out,), _ = convert_sessions([session(messages=messages)])
    (definition,) = json.loads(out["tools"])
    return definition["function"]["parameters"]


def test_inferred_properties_are_the_sorted_union_and_types_follow_the_values():
    parameters = inferred('{"b": 1, "a": "s"}', '{"c": 1.5, "d": true, "e": [1], "f": {"k": 1}}')
    assert list(parameters["properties"]) == ["a", "b", "c", "d", "e", "f"]
    assert [p["type"] for p in parameters["properties"].values()] == [
        "string",
        "integer",
        "number",
        "boolean",
        "array",
        "object",
    ]


def test_mixed_type_and_null_only_keys_get_an_untyped_property():
    parameters = inferred(
        '{"m": 1, "n": null, "k": 1}', '{"m": "s", "n": null, "k": 2}', '{"k": 3, "z": null, "y": 1}'
    )
    assert parameters["properties"]["m"] == {}
    assert parameters["properties"]["n"] == {}
    assert parameters["properties"]["z"] == {}
    assert parameters["properties"]["k"] == {"type": "integer"}
    assert parameters["properties"]["y"] == {"type": "integer"}


def test_required_holds_only_the_keys_present_in_every_call():
    parameters = inferred('{"b": 1, "a": 1}', '{"a": 2}', '{"a": 3, "c": 1}')
    assert parameters["required"] == ["a"]
    assert inferred('{"b": 1, "a": 1}', '{"a": 2, "b": 2}')["required"] == ["a", "b"]


def test_one_definition_is_shared_by_all_rows_and_a_row_lists_only_its_own_tools_in_first_use_order():
    r1 = [user(), asst(call("c1", "beta", '{"x": 1}')), tool("c1"), asst(call("c2", "alpha", '{"y": 1}')), tool("c2")]
    r2 = [user(), asst(call("c1", "alpha", '{"z": "s"}')), tool("c1")]
    r3 = [user(), asst(call("c1", "beta", '{"w": 1}')), tool("c1")]
    rows, report = convert_sessions([session("a", r1), session("b", r2), session("c", r3)])
    names = [[t["function"]["name"] for t in json.loads(r["tools"])] for r in rows]
    assert names == [["beta", "alpha"], ["alpha"], ["beta"]]
    alpha = [next(t for t in json.loads(r["tools"]) if t["function"]["name"] == "alpha") for r in rows[:2]]
    assert alpha[0] == alpha[1]
    assert list(alpha[0]["function"]["parameters"]["properties"]) == ["y", "z"]
    assert alpha[0]["function"]["parameters"]["required"] == []
    assert report["inferred_tools"] == {
        "alpha": {"properties": 2, "required": 0},
        "beta": {"properties": 2, "required": 0},
    }
    assert report["inferred_tool_count"] == 2


def test_rows_per_teacher_model_and_main_wiring(tmp_path, monkeypatch):
    rows = [session("a"), session("b", teacher_model="m2"), session("c", messages=[user()])]
    written, report, _ = run_main(tmp_path, monkeypatch, rows, "--schema", "toolcall_session", "--origin", "hermes")
    assert [r["task_id"] for r in written] == ["hermes:a", "hermes:b"]
    assert report["rows_by_teacher_model"] == {"m1": 1, "m2": 1}
    assert report["dropped"]["no_tool_call"] == 1


def unlinked(content="r") -> dict:
    return {"role": "tool", "tool_call_id": "", "name": "", "content": content}


def link(rows: list[dict]):
    return convert_sessions(rows, link_empty_tool_ids=True)


def test_blocks_with_empty_result_ids_are_linked_by_position_and_validate():
    messages = [
        user(),
        asst(call("a1", "alpha", '{"x": 1}'), call("b2", "beta", '{"y": 1}')),
        unlinked("first"),
        unlinked("second"),
        asst(call("a3", "alpha", '{"x": 2}')),
        {"role": "tool", "content": "third"},
        asst(content="end"),
    ]
    (out,), report = link([session(messages=messages)])
    linked = [m for m in out["messages"] if m["role"] == "tool"]
    assert [(m["tool_call_id"], m["name"], m["content"]) for m in linked] == [
        ("a1", "alpha", "first"),
        ("b2", "beta", "second"),
        ("a3", "alpha", "third"),
    ]
    assert (report["linked_blocks"], report["linked_tool_messages"], report["linked_rows"]) == (2, 3, 1)


def test_calls_without_ids_get_row_numbered_ids_before_linking():
    messages = [
        user(),
        asst(call("c1", "alpha"), call("", "beta")),
        tool("c1"),
        tool("c1"),
        asst(call("", "alpha"), call(None, "beta")),
        unlinked("x"),
        unlinked("y"),
        asst(content="end"),
    ]
    messages[2], messages[3] = unlinked("p"), unlinked("q")
    (out,), _ = link([session(messages=messages)])
    assert [c["id"] for c in out["messages"][4]["tool_calls"]] == ["call_3", "call_4"]
    assert [c["id"] for c in out["messages"][1]["tool_calls"]] == ["c1", "call_2"]
    assert [(m["tool_call_id"], m["name"]) for m in out["messages"] if m["role"] == "tool"] == [
        ("c1", "alpha"),
        ("call_2", "beta"),
        ("call_3", "alpha"),
        ("call_4", "beta"),
    ]


def test_a_block_with_fewer_results_than_calls_is_not_linked_and_the_row_drops():
    messages = [user(), asst(call("a", "alpha"), call("b", "beta")), unlinked(), asst(content="end")]
    rows, report = link([session(messages=messages)])
    assert rows == []
    assert report["dropped"]["tool_result_missing"] == 1
    assert (report["linked_blocks"], report["linked_tool_messages"], report["linked_rows"]) == (0, 0, 0)


def test_a_block_with_more_results_than_calls_is_not_linked():
    messages = [user(), asst(call("a", "alpha")), unlinked(), unlinked(), asst(content="end")]
    rows, report = link([session(messages=messages)])
    assert rows == [] and report["linked_blocks"] == 0


def test_a_block_where_one_result_already_has_an_id_is_left_untouched():
    messages = [
        user(),
        asst(call("a", "alpha"), call("b", "beta")),
        {"role": "tool", "tool_call_id": "b", "name": "beta", "content": "r"},
        unlinked(),
        asst(content="end"),
    ]
    rows, report = link([session(messages=messages)])
    assert rows == [] and report["dropped"]["tool_result_missing"] == 1
    assert report["linked_blocks"] == 0


def test_without_the_flag_empty_result_ids_are_not_linked():
    messages = [user(), asst(call("a", "alpha")), unlinked(), asst(content="end")]
    rows, report = convert_sessions([session(messages=messages)])
    assert rows == [] and report["dropped"]["tool_result_missing"] == 1
    assert report["linked_blocks"] == 0
    assert len(link([session(messages=messages)])[0]) == 1


def test_link_flag_is_refused_for_other_schemas(tmp_path, monkeypatch):
    for flags in (
        ["--schema", "agenttracer", "--origin", "a"],
        ["--schema", "embedded_output_session", "--origin", "z"],
        [],
    ):
        with pytest.raises(SystemExit):
            run_main(tmp_path, monkeypatch, [], *flags, "--link-empty-tool-ids")
    with pytest.raises(ValueError, match="toolcall_session"):
        convert_sessions([], schema="agenttracer", origin="a", link_empty_tool_ids=True)


def test_main_links_with_the_flag(tmp_path, monkeypatch):
    messages = [user(), asst(call("a", "alpha")), unlinked(), asst(content="end")]
    flags = ("--schema", "toolcall_session", "--origin", "dsh", "--link-empty-tool-ids")
    written, report, _ = run_main(tmp_path, monkeypatch, [session(messages=messages)], *flags)
    assert len(written) == 1 and report["linked_tool_messages"] == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
