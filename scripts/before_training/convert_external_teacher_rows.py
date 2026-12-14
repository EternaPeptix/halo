"""Convert externally collected teacher rows into the collector's SFT row schema.

``env_group`` rows carry verdicts and tool definitions; the ``agenttracer``, ``toolcall_session`` and
``embedded_output_session`` schemas are recorded conversations that are validated here instead.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from functools import partial
from pathlib import Path
from typing import Any

from scripts.before_training.expand_cobalt_sft_turn_rows import load_jsonl_rows
from scripts.before_training.trajectory_files import save_text_atomic

SEED_PATTERN = re.compile(r"seed(\d+)")
DROP_REASONS = ("not_verified", "reward_below_one", "no_tool_call")
SESSION_SCHEMAS = ("agenttracer", "toolcall_session", "embedded_output_session")
SESSION_DROP_REASONS = (
    "no_user_message",
    "malformed_tool_call",
    "tool_output_missing",
    "no_tool_call",
    "bad_tool_arguments",
    "tool_result_missing",
    "undeclared_tool_called",
    "last_message_not_assistant_or_tool",
)
ORIGIN_PATTERN = re.compile(r"[A-Za-z0-9_]+")


def is_collector_row(row: dict[str, Any]) -> bool:
    return "env_name" in row and isinstance(row.get("tools"), str)


def find_drop_reason(row: dict[str, Any]) -> str | None:
    """The first of ``DROP_REASONS`` that applies to an external row, else ``None``."""
    if row.get("verified") is not True:
        return "not_verified"
    if not isinstance(row.get("reward"), (int, float)) or row["reward"] < 1.0:
        return "reward_below_one"
    if not any(m.get("tool_calls") for m in row["messages"] if m.get("role") == "assistant"):
        return "no_tool_call"
    return None


def convert_external_row(row: dict[str, Any], *, source_label: str, reasoning_effort: str, env_prefix: str) -> dict:
    task_id = str(row["task_id"])
    seed = SEED_PATTERN.search(task_id)
    return {
        "task_id": f"{source_label}:{task_id}",
        "env_name": f"{env_prefix}:{row['env_group']}:{task_id}",
        "seed": int(seed.group(1)) if seed else None,
        "family": f"{env_prefix}:{row['env_group']}",
        "domain": "general",
        "source": source_label,
        "teacher_model": row["teacher_model"],
        "teacher_provider": row["source"],
        "reasoning_effort": reasoning_effort,
        "messages": row["messages"],
        "tools": json.dumps(row["tools"], separators=(",", ":"), ensure_ascii=False),
    }


def convert_rows(
    rows: list[dict[str, Any]], *, source_label: str, reasoning_effort: str, env_prefix: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collector-schema rows (external rows converted, collector rows unchanged) and a report of the drops.

    Raises ``ValueError`` for a row in neither schema.
    """
    converted: list[dict[str, Any]] = []
    dropped: Counter[str] = Counter()
    kept_by_env_group: Counter[str] = Counter()
    passed_through = 0
    for index, row in enumerate(rows, start=1):
        if is_collector_row(row):
            converted.append(row)
            passed_through += 1
            continue
        if "env_group" not in row:
            raise ValueError(f"row {index} has neither an env_name with string tools nor an env_group")
        if (reason := find_drop_reason(row)) is not None:
            dropped[reason] += 1
            continue
        kept_by_env_group[row["env_group"]] += 1
        converted.append(
            convert_external_row(
                row, source_label=source_label, reasoning_effort=reasoning_effort, env_prefix=env_prefix
            )
        )
    return converted, {
        "input_rows": len(rows),
        "rows_written": len(converted),
        "passed_through": passed_through,
        "dropped": {reason: dropped[reason] for reason in DROP_REASONS},
        "kept_by_env_group": dict(sorted(kept_by_env_group.items())),
        "kept_by_teacher_model": dict(sorted(Counter(row["teacher_model"] for row in converted).items())),
    }


class RowDropped(Exception):
    """A row that cannot become a training row; ``reason`` is the key counted in the report."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def dump_json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def get_row_messages(row: dict[str, Any], index: int) -> list[dict[str, Any]]:
    messages = row.get("messages")
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise ValueError(f"row {index} has no list of message objects")
    return messages


def get_assistant_calls(message: dict[str, Any]) -> list[Any]:
    if message.get("role") != "assistant":
        return []
    calls = message.get("tool_calls") or []
    if not isinstance(calls, list):
        raise RowDropped("malformed_tool_call")
    return calls


def normalize_tool_call(item: Any) -> dict[str, Any]:
    """An OpenAI tool call with exactly ``id``, ``type`` and ``function{name, arguments}``; arguments become a string."""
    function = item.get("function") if isinstance(item, dict) else None
    if not isinstance(function, dict) or not isinstance(function.get("name"), str) or not function["name"]:
        raise RowDropped("malformed_tool_call")
    arguments = function.get("arguments")
    if not isinstance(arguments, str):
        arguments = dump_json(arguments)
    return {"id": item.get("id"), "type": "function", "function": {"name": function["name"], "arguments": arguments}}


def stage_agenttracer(row: dict[str, Any], index: int) -> tuple[list[dict[str, Any]], int, int]:
    messages = get_row_messages(row, index)
    for message in messages:
        get_assistant_calls(message)
    return messages, 0, 0


def has_empty_id(message: dict[str, Any]) -> bool:
    return message.get("tool_call_id") in (None, "")


def link_blocks_by_position(messages: list[dict[str, Any]], link_stats: Counter[str]) -> list[dict[str, Any]]:
    """Give each result of a block its call's id and name when k calls are followed by exactly k results, all unlinked.

    Calls with an empty id get ``call_<n>``, numbered through the row, before their block is linked.
    """
    messages = list(messages)
    call_number = 0
    row_touched = False
    for position, message in enumerate(messages):
        calls = get_assistant_calls(message)
        first_call_number = call_number + 1
        call_number += len(calls)
        if not calls:
            continue
        end = position + 1
        while end < len(messages) and messages[end].get("role") == "tool":
            end += 1
        results = messages[position + 1 : end]
        if len(results) != len(calls) or not all(has_empty_id(result) for result in results):
            continue
        calls = [
            call if call["id"] else {**call, "id": f"call_{first_call_number + i}"} for i, call in enumerate(calls)
        ]
        messages[position] = {**message, "tool_calls": calls}
        for offset, (call, result) in enumerate(zip(calls, results, strict=True), start=1):
            messages[position + offset] = {**result, "tool_call_id": call["id"], "name": call["function"]["name"]}
        link_stats["linked_blocks"] += 1
        link_stats["linked_tool_messages"] += len(results)
        row_touched = True
    link_stats["linked_rows"] += row_touched
    return messages


def stage_toolcall_session(
    row: dict[str, Any], index: int, link_stats: Counter[str] | None = None
) -> tuple[list[dict[str, Any]], int, int]:
    messages = []
    for message in get_row_messages(row, index):
        calls = get_assistant_calls(message)
        if calls:
            message = {**message, "tool_calls": [normalize_tool_call(call) for call in calls]}
        messages.append(message)
    if link_stats is not None:
        messages = link_blocks_by_position(messages, link_stats)
    return messages, 0, 0


def join_nonempty(first: Any, second: Any) -> str:
    return "\n\n".join(part for part in (first, second) if isinstance(part, str) and part)


def merge_assistants(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    merged = {**first, **second, "content": join_nonempty(first.get("content"), second.get("content"))}
    if "reasoning_content" in first or "reasoning_content" in second:
        merged["reasoning_content"] = join_nonempty(first.get("reasoning_content"), second.get("reasoning_content"))
    return merged


def is_plain_assistant(message: dict[str, Any]) -> bool:
    return message.get("role") == "assistant" and not message.get("tool_calls")


def stage_embedded_output_session(row: dict[str, Any], index: int) -> tuple[list[dict[str, Any]], int, int]:
    """Messages with embedded call outputs rewritten into call/result pairs, the trimmed count and the merge count."""
    source = get_row_messages(row, index)
    first_user = next((i for i, m in enumerate(source) if m.get("role") == "user"), None)
    if first_user is None:
        raise RowDropped("no_user_message")
    messages: list[dict[str, Any]] = []
    merges = 0
    call_number = 0
    for message in source[first_user:]:
        calls = get_assistant_calls(message)
        results: list[dict[str, Any]] = []
        if calls:
            normalized = []
            for item in calls:
                if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"]:
                    raise RowDropped("malformed_tool_call")
                if item.get("output") is None:
                    raise RowDropped("tool_output_missing")
                call_number += 1
                call_id = f"call_{call_number}"
                arguments = item.get("arguments")
                normalized.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": item["name"],
                            "arguments": arguments if isinstance(arguments, str) else dump_json(arguments),
                        },
                    }
                )
                output = item["output"]
                results.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": item["name"],
                        "content": output if isinstance(output, str) else dump_json(output),
                    }
                )
            message = {**message, "tool_calls": normalized}
        if message.get("role") == "assistant" and messages and is_plain_assistant(messages[-1]):
            messages[-1] = merge_assistants(messages[-1], message)
            merges += 1
        else:
            messages.append(message)
        messages.extend(results)
    return messages, first_user, merges


SESSION_STAGES = {
    "agenttracer": stage_agenttracer,
    "toolcall_session": stage_toolcall_session,
    "embedded_output_session": stage_embedded_output_session,
}


def has_object_arguments(call: Any) -> bool:
    function = call.get("function") if isinstance(call, dict) else None
    if not isinstance(function, dict) or not isinstance(function.get("arguments"), str):
        return False
    try:
        return isinstance(json.loads(function["arguments"]), dict)
    except ValueError:
        return False


def has_complete_tool_results(messages: list[dict[str, Any]]) -> bool:
    """Whether every assistant call is answered by one tool message before the next non-tool message, and vice versa."""
    window: list[Any] = []
    answered: set[str] = set()
    for message in messages:
        if message.get("role") == "tool":
            call_id = message.get("tool_call_id")
            if call_id not in window or call_id in answered:
                return False
            answered.add(call_id)
            continue
        if len(answered) != len(window):
            return False
        window, answered = [], set()
        if message.get("role") == "assistant":
            window = [call.get("id") for call in message.get("tool_calls") or []]
            if not all(isinstance(i, str) for i in window) or len(set(window)) != len(window):
                return False
    return len(answered) == len(window)


def find_session_drop_reason(
    messages: list[dict[str, Any]], declared: set[str] | None = None, *, allow_no_tool_call: bool = False
) -> str | None:
    """The first failing validation rule for a converted row, else ``None``.

    ``declared`` limits callable tool names; ``allow_no_tool_call`` accepts a row that answers without calling.
    """
    if not any(m.get("role") == "user" for m in messages):
        return "no_user_message"
    calls = [call for m in messages for call in get_assistant_calls(m)]
    if not calls and not allow_no_tool_call:
        return "no_tool_call"
    if not all(has_object_arguments(call) for call in calls):
        return "bad_tool_arguments"
    if not has_complete_tool_results(messages):
        return "tool_result_missing"
    if declared is not None and any(call["function"].get("name") not in declared for call in calls):
        return "undeclared_tool_called"
    if messages[-1].get("role") not in ("assistant", "tool"):
        return "last_message_not_assistant_or_tool"
    return None


def get_json_type(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    return {str: "string", list: "array", dict: "object", type(None): "null"}[type(value)]


def infer_tool_definitions(rows_messages: list[list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """One definition per tool called in the file: union of argument keys, observed types, keys present in every call.

    Calls whose arguments are not a JSON object name the tool but add no keys and do not count toward ``required``.
    """
    called: dict[str, dict[str, Any]] = {}
    for messages in rows_messages:
        for message in messages:
            for call in get_assistant_calls(message):
                name = call["function"]["name"]
                stats = called.setdefault(name, {"calls": 0, "present": Counter(), "types": {}})
                try:
                    arguments = json.loads(call["function"]["arguments"])
                except (TypeError, ValueError):
                    continue
                if not isinstance(arguments, dict):
                    continue
                stats["calls"] += 1
                for key, value in arguments.items():
                    stats["present"][key] += 1
                    stats["types"].setdefault(key, set()).add(get_json_type(value))
    definitions = {}
    for name, stats in called.items():
        properties = {}
        for key in sorted(stats["types"]):
            types = stats["types"][key]
            properties[key] = {"type": next(iter(types))} if len(types) == 1 and "null" not in types else {}
        required = sorted(key for key, count in stats["present"].items() if count == stats["calls"])
        parameters = {"type": "object", "properties": properties, "required": required}
        definitions[name] = {
            "type": "function",
            "function": {"name": name, "description": "", "parameters": parameters},
        }
    return definitions


def list_called_tools(messages: list[dict[str, Any]], definitions: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    names = dict.fromkeys(call["function"]["name"] for m in messages for call in get_assistant_calls(m))
    return [definitions[name] for name in names]


def build_session_provider(row: dict[str, Any], schema: str, index: int) -> str:
    if schema != "agenttracer":
        return row["source"]
    source = row.get("source")
    if not isinstance(source, dict) or not all(isinstance(source.get(k), str) for k in ("provider", "name", "subset")):
        raise ValueError(f"row {index} needs a source object with string provider, name and subset")
    return f"{source['provider']}/{source['name']}/{source['subset']}"


def convert_session_rows(
    rows: list[dict[str, Any]],
    *,
    schema: str,
    origin: str,
    source_label: str,
    reasoning_effort: str,
    link_empty_tool_ids: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validated collector rows for a recorded-conversation schema and a report of the drops.

    ``agenttracer`` rows may answer without a tool call; ``link_empty_tool_ids`` (``toolcall_session`` only) links
    results to calls by position in blocks whose results all lack an id. Raises ``ValueError`` for a row missing a
    required field or for ``link_empty_tool_ids`` on another schema.
    """
    if link_empty_tool_ids and schema != "toolcall_session":
        raise ValueError("link_empty_tool_ids applies only to the toolcall_session schema")
    link_stats: Counter[str] = Counter()
    stage = partial(stage_toolcall_session, link_stats=link_stats) if link_empty_tool_ids else SESSION_STAGES[schema]
    dropped: Counter[str] = Counter()
    trimmed = merges = 0
    staged = []
    for index, row in enumerate(rows, start=1):
        try:
            messages, row_trimmed, row_merges = stage(row, index)
        except RowDropped as error:
            dropped[error.reason] += 1
            continue
        trimmed += row_trimmed
        merges += row_merges
        staged.append((index, row, messages))
    definitions = infer_tool_definitions([messages for _, _, messages in staged]) if schema != "agenttracer" else {}
    converted: list[dict[str, Any]] = []
    for index, row, messages in staged:
        if schema == "agenttracer":
            if not isinstance(row.get("tools"), list):
                raise ValueError(f"row {index} has no tools list")
            tools = row["tools"]
            declared = {
                t["function"]["name"] for t in tools if isinstance(t, dict) and isinstance(t.get("function"), dict)
            }
        else:
            tools, declared = list_called_tools(messages, definitions), None
        if (
            reason := find_session_drop_reason(messages, declared, allow_no_tool_call=schema == "agenttracer")
        ) is not None:
            dropped[reason] += 1
            continue
        task_id = str(row["task_id"])
        family = f"{origin}:{row.get('category') or 'session'}"
        converted.append(
            {
                "task_id": f"{origin}:{task_id}",
                "env_name": f"{family}:{task_id}",
                "seed": None,
                "family": family,
                "domain": "general",
                "source": f"{source_label}_{origin}",
                "teacher_model": row["teacher_model"],
                "teacher_provider": build_session_provider(row, schema, index),
                "reasoning_effort": reasoning_effort,
                "messages": messages,
                "tools": dump_json(tools),
                "tools_inferred": schema != "agenttracer",
            }
        )
    inferred = {
        name: {
            "properties": len(d["function"]["parameters"]["properties"]),
            "required": len(d["function"]["parameters"]["required"]),
        }
        for name, d in sorted(definitions.items())
    }
    return converted, {
        "schema": schema,
        "origin": origin,
        "input_rows": len(rows),
        "rows_written": len(converted),
        "dropped": {reason: dropped[reason] for reason in SESSION_DROP_REASONS},
        "messages_removed_before_first_user": trimmed,
        "assistant_merges": merges,
        "linked_blocks": link_stats["linked_blocks"],
        "linked_tool_messages": link_stats["linked_tool_messages"],
        "linked_rows": link_stats["linked_rows"],
        "written_without_tool_call": sum(not any(get_assistant_calls(m) for m in r["messages"]) for r in converted),
        "inferred_tool_count": len(inferred),
        "inferred_tools": inferred,
        "rows_by_teacher_model": dict(sorted(Counter(row["teacher_model"] for row in converted).items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_jsonl", type=Path, action="append", required=True)
    parser.add_argument("--output_jsonl", type=Path, required=True)
    parser.add_argument("--report_json", type=Path)
    parser.add_argument("--source_label", default="external_teacher")
    parser.add_argument("--reasoning_effort", default="medium")
    parser.add_argument("--env_prefix", default="external")
    parser.add_argument("--schema", choices=("env_group", *SESSION_SCHEMAS), default="env_group")
    parser.add_argument("--origin")
    parser.add_argument("--link-empty-tool-ids", action="store_true")
    args = parser.parse_args()
    rows = load_jsonl_rows(args.input_jsonl)
    if args.schema == "env_group":
        if args.link_empty_tool_ids:
            parser.error("--link-empty-tool-ids applies only to the toolcall_session schema")
        if args.origin is not None:
            parser.error(
                "--origin applies only to the agenttracer, toolcall_session and embedded_output_session schemas"
            )
        converted, report = convert_rows(
            rows, source_label=args.source_label, reasoning_effort=args.reasoning_effort, env_prefix=args.env_prefix
        )
    else:
        if args.origin is None or not ORIGIN_PATTERN.fullmatch(args.origin):
            parser.error("--origin is required for this schema and may hold only letters, digits and _")
        if args.link_empty_tool_ids and args.schema != "toolcall_session":
            parser.error("--link-empty-tool-ids applies only to the toolcall_session schema")
        converted, report = convert_session_rows(
            rows,
            schema=args.schema,
            origin=args.origin,
            source_label=args.source_label,
            reasoning_effort=args.reasoning_effort,
            link_empty_tool_ids=args.link_empty_tool_ids,
        )
    save_text_atomic(args.output_jsonl, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in converted))
    if args.report_json:
        save_text_atomic(args.report_json, json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
