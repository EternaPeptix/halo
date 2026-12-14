"""OpenAI-shaped chat client over the Anthropic Messages wire format (used by MiniMax's own endpoint).

Translates chat ``messages``/``tools`` into a Messages request and the response back into the completion attributes
the trajectory collector reads. Thinking blocks come back on ``message.reasoning_details`` and are replayed unchanged
(signatures included, before text and tool calls) when the collector echoes that field on later turns. Calls are
stateless, so one client is safe to share across threads.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Any

from scripts.before_training.chat_adapter_common import (
    BLOCK_JOIN,
    EMPTY_TEXT,
    FINISH_REASONS,
    AdapterError,
    Choice,
    Completion,
    Message,
    ToolCall,
    ToolCallFunction,
    Usage,
    compact_json,
    tool_use_input,
)
from scripts.before_training.chat_adapter_common import post_json as _post_json

ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_MAX_TOKENS = 4096
_ECHOED_THINKING_TYPES = ("thinking", "redacted_thinking")
_USAGE_PROMPT_KEYS = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")

PostJson = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


class AnthropicMessagesError(AdapterError):
    """A failed Messages call."""


def normalize_base_url(base_url: str) -> str:
    """Strip a trailing slash plus ``/v1/messages`` or ``/v1``, leaving e.g. ``https://api.minimax.io/anthropic``."""
    url = base_url.rstrip("/")
    for suffix in ("/v1/messages", "/v1"):
        if url.endswith(suffix):
            return url.removesuffix(suffix)
    return url


def _text_block(text: str) -> dict[str, str]:
    return {"type": "text", "text": text if text.strip() else EMPTY_TEXT}


def _assistant_blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = [
        dict(block)
        for block in message.get("reasoning_details") or []
        if isinstance(block, dict) and block.get("type") in _ECHOED_THINKING_TYPES
    ]
    if str(message.get("content") or "").strip():
        blocks.append({"type": "text", "text": message["content"]})
    for call in message.get("tool_calls") or []:
        fn = call["function"]
        blocks.append(
            {"type": "tool_use", "id": call["id"], "name": fn["name"], "input": tool_use_input(fn.get("arguments"))}
        )
    return blocks or [_text_block("")]


def _add_blocks(converse: list[dict[str, Any]], role: str, blocks: list[dict[str, Any]]) -> None:
    """Append to the last message when roles match (keeping roles alternating); tool results stay ahead of text."""
    if not converse or converse[-1]["role"] != role:
        converse.append({"role": role, "content": list(blocks)})
        return
    content = converse[-1]["content"]
    if blocks[0]["type"] == "tool_result":
        at = next((i for i, b in enumerate(content) if b["type"] != "tool_result"), len(content))
        content[at:at] = blocks
    else:
        content.extend(blocks)


def build_messages(messages: Sequence[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """Translate chat messages into ``(system, messages)``."""
    system: list[str] = []
    converse: list[dict[str, Any]] = []
    for message in messages:
        role = message["role"]
        if role == "system":
            system.append(str(message["content"]))
        elif role == "assistant":
            _add_blocks(converse, "assistant", _assistant_blocks(message))
        elif role == "tool":
            text = str(message.get("content") or "")
            result = {
                "type": "tool_result",
                "tool_use_id": message["tool_call_id"],
                "content": text if text.strip() else EMPTY_TEXT,
            }
            _add_blocks(converse, "user", [result])
        else:
            _add_blocks(converse, "user", [_text_block(str(message["content"]))])
    return BLOCK_JOIN.join(system), converse


def build_tools(tools: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    specs = []
    for tool in tools:
        fn = tool["function"]
        spec: dict[str, Any] = {"name": fn["name"], "input_schema": fn.get("parameters") or {"type": "object"}}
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
    temperature: float | None,
) -> dict[str, Any]:
    """Build the Messages body; ``seed`` and ``extra_body`` have no wire equivalent and never reach it."""
    system, converse = build_messages(messages)
    body: dict[str, Any] = {"model": model, "max_tokens": max_tokens or DEFAULT_MAX_TOKENS, "messages": converse}
    if system:
        body["system"] = system
    if tools:
        body["tools"] = build_tools(tools)
    if temperature is not None:
        body["temperature"] = temperature
    return body


def parse_response(response: dict[str, Any]) -> Completion:
    thinking: list[str] = []
    details: list[dict[str, Any]] = []
    texts: list[str] = []
    tool_calls: list[ToolCall] = []
    for block in response.get("content") or []:
        kind = block.get("type")
        if kind in _ECHOED_THINKING_TYPES:
            details.append(block)
            if block.get("thinking"):
                thinking.append(block["thinking"])
        elif kind == "text":
            texts.append(block["text"])
        elif kind == "tool_use":
            arguments = compact_json(block.get("input") or {})
            tool_calls.append(ToolCall(id=block["id"], function=ToolCallFunction(block["name"], arguments)))
    stop_reason = response.get("stop_reason") or ""
    usage = response.get("usage") or {}
    prompt = sum(int(usage.get(key) or 0) for key in _USAGE_PROMPT_KEYS)
    completion = int(usage.get("output_tokens") or 0)
    message = Message(
        content=BLOCK_JOIN.join(texts),
        reasoning_content=BLOCK_JOIN.join(thinking),
        tool_calls=tool_calls,
        reasoning_details=details,
    )
    return Completion(
        choices=[Choice(message=message, finish_reason=FINISH_REASONS.get(stop_reason, stop_reason))],
        usage=Usage(prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion),
    )


def post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    return _post_json(url, headers, payload, timeout, error_cls=AnthropicMessagesError, label="Anthropic Messages")


class AnthropicMessagesClient:
    """Exposes ``chat.completions.create`` like the OpenAI client, backed by a Messages endpoint."""

    def __init__(self, *, base_url: str, api_key: str, timeout: float = 180.0, post: PostJson = post_json) -> None:
        self.base_url = normalize_base_url(base_url)
        self.timeout = timeout
        self._headers = {
            "content-type": "application/json",
            "anthropic-version": ANTHROPIC_VERSION,
            "x-api-key": api_key,
        }
        self._post = post
        self.chat = SimpleNamespace(completions=self)

    def create(
        self,
        *,
        model: str,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        **_ignored: Any,
    ) -> Completion:
        body = build_request(
            model=model, messages=messages, tools=tools, max_tokens=max_tokens, temperature=temperature
        )
        return parse_response(self._post(f"{self.base_url}/v1/messages", self._headers, body, self.timeout))
