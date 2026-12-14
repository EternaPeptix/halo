"""OpenAI-shaped chat client over the OpenAI Responses API (``/v1/responses``).

Some models refuse function tools on chat completions. This module translates chat ``messages``/``tools`` into a
Responses request and the response back into the completion attributes the trajectory collector reads. The raw
``output`` items of each turn come back on ``message.reasoning_details`` and are replayed (reasoning items with their
encrypted content, before the calls and text they precede) when the collector echoes that field on later turns, which
is how reasoning state survives with ``store`` off. Calls are stateless, so one client is safe to share across threads.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Any

from scripts.before_training.chat_adapter_common import (
    BLOCK_JOIN,
    AdapterError,
    Choice,
    Completion,
    Message,
    ToolCall,
    ToolCallFunction,
    Usage,
    compact_json,
)
from scripts.before_training.chat_adapter_common import post_json as _post_json

RESPONSES_PATH = "/v1/responses"
REASONING_EFFORTS = ("low", "medium", "high", "xhigh")

PostJson = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


_POLICY_CODE_RE = re.compile(r'"code"\s*:\s*"([A-Za-z0-9_]+_policy)"')


class OpenAIResponsesError(AdapterError):
    """A failed Responses call."""


class OpenAIPolicyBlockError(OpenAIResponsesError):
    """The provider refused the request under a content policy (HTTP 400, error code ending ``_policy``)."""

    def __init__(self, message: str, status_code: int | None, code: str) -> None:
        super().__init__(message, status_code)
        self.code = code


def normalize_base_url(base_url: str) -> str:
    """Strip a trailing slash plus ``/v1/responses`` or ``/v1``, leaving e.g. ``https://api.openai.com``."""
    url = base_url.rstrip("/")
    for suffix in (RESPONSES_PATH, "/v1"):
        if url.endswith(suffix):
            return url.removesuffix(suffix)
    return url


def _function_call_item(call: dict[str, Any]) -> dict[str, Any]:
    fn = call["function"]
    arguments = fn.get("arguments")
    return {
        "type": "function_call",
        "call_id": call["id"],
        "name": fn["name"],
        "arguments": arguments if isinstance(arguments, str) else compact_json(arguments or {}),
    }


def _assistant_items(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Replay the turn's raw output items in order; calls without a recorded result and unsigned reasoning drop."""
    calls = message.get("tool_calls") or []
    raw = message.get("reasoning_details") or []
    if raw:
        call_ids = {c["id"] for c in calls}
        items = [
            item
            for item in raw
            if (item["type"] == "reasoning" and item.get("encrypted_content"))
            or (item["type"] == "function_call" and item.get("call_id") in call_ids)
            or item["type"] == "message"
        ]
        if any(item["type"] != "reasoning" for item in items) or not calls:
            return items
        return [*items, *(_function_call_item(c) for c in calls)]
    items = []
    if str(message.get("content") or "").strip():
        items.append({"role": "assistant", "content": message["content"]})
    items.extend(_function_call_item(c) for c in calls)
    return items


def build_input(messages: Sequence[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """Translate chat messages into ``(instructions, input items)``."""
    instructions: list[str] = []
    items: list[dict[str, Any]] = []
    for message in messages:
        role = message["role"]
        if role == "system":
            instructions.append(str(message["content"]))
        elif role == "assistant":
            items.extend(_assistant_items(message))
        elif role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message["tool_call_id"],
                    "output": str(message.get("content") or ""),
                }
            )
        else:
            items.append({"role": "user", "content": str(message["content"])})
    return BLOCK_JOIN.join(instructions), items


def build_tools(tools: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    specs = []
    for tool in tools:
        fn = tool["function"]
        spec: dict[str, Any] = {
            "type": "function",
            "name": fn["name"],
            "parameters": fn.get("parameters") or {"type": "object"},
        }
        if fn.get("description"):
            spec["description"] = fn["description"]
        specs.append(spec)
    return specs


def build_request(
    *,
    model: str,
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]] | None,
    max_tokens: int | None,
    reasoning_effort: str | None,
) -> dict[str, Any]:
    """Build the Responses body; sampling fields (``temperature``, ``seed``) never reach it."""
    instructions, items = build_input(messages)
    body: dict[str, Any] = {"model": model, "input": items, "store": False}
    if instructions:
        body["instructions"] = instructions
    if tools:
        body["tools"] = build_tools(tools)
    if max_tokens is not None:
        body["max_output_tokens"] = max_tokens
    if reasoning_effort is not None:
        body["reasoning"] = {"effort": reasoning_effort}
    return body


def _finish_reason(response: dict[str, Any], has_calls: bool) -> str:
    status = response.get("status") or "completed"
    if status == "incomplete":
        reason = (response.get("incomplete_details") or {}).get("reason") or ""
        return "length" if reason == "max_output_tokens" else reason or "length"
    if status == "completed":
        return "tool_calls" if has_calls else "stop"
    return status


def parse_response(response: dict[str, Any]) -> Completion:
    items = response.get("output") or []
    reasoning: list[str] = []
    texts: list[str] = []
    tool_calls: list[ToolCall] = []
    for item in items:
        kind = item.get("type")
        if kind == "reasoning":
            reasoning.extend(p["text"] for p in item.get("summary") or [] if p.get("text"))
        elif kind == "message":
            texts.extend(p["text"] for p in item.get("content") or [] if p.get("type") == "output_text")
        elif kind == "function_call":
            arguments = item.get("arguments")
            tool_calls.append(
                ToolCall(
                    id=item["call_id"],
                    function=ToolCallFunction(
                        item["name"], arguments if isinstance(arguments, str) else compact_json(arguments or {})
                    ),
                )
            )
    usage = response.get("usage") or {}
    prompt = int(usage.get("input_tokens") or 0)
    completion = int(usage.get("output_tokens") or 0)
    message = Message(
        content="".join(texts),
        reasoning_content=BLOCK_JOIN.join(reasoning),
        tool_calls=tool_calls,
        reasoning_details=list(items),
    )
    return Completion(
        choices=[Choice(message=message, finish_reason=_finish_reason(response, bool(tool_calls)))],
        usage=Usage(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=int(usage.get("total_tokens") or prompt + completion),
        ),
    )


def post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    return _post_json(url, headers, payload, timeout, error_cls=OpenAIResponsesError, label="OpenAI Responses")


def classify_error(exc: OpenAIResponsesError) -> OpenAIResponsesError:
    """Return a policy-block error for an HTTP 400 whose error code ends ``_policy``, else ``exc`` itself."""
    found = _POLICY_CODE_RE.search(str(exc)) if exc.status_code == 400 else None
    return OpenAIPolicyBlockError(str(exc), exc.status_code, found.group(1)) if found else exc


class OpenAIResponsesClient:
    """Exposes ``chat.completions.create`` like the OpenAI client, backed by the Responses endpoint."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout: float = 180.0,
        post: PostJson = post_json,
        reasoning_effort: str | None = None,
    ) -> None:
        if reasoning_effort is not None and reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"reasoning_effort must be one of {REASONING_EFFORTS}, got {reasoning_effort!r}")
        self.base_url = normalize_base_url(base_url)
        self.timeout = timeout
        self.reasoning_effort = reasoning_effort
        self._headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
        self._post = post
        self.chat = SimpleNamespace(completions=self)

    def create(
        self,
        *,
        model: str,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        **_ignored: Any,
    ) -> Completion:
        """``temperature``, ``top_p``, ``seed`` and ``extra_body`` arrive as ``_ignored`` and are never sent."""
        body = build_request(
            model=model,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
            reasoning_effort=self.reasoning_effort,
        )
        try:
            raw = self._post(self.base_url + RESPONSES_PATH, self._headers, body, self.timeout)
        except OpenAIResponsesError as exc:
            raise classify_error(exc) from exc
        return parse_response(raw)
