"""OpenAI-shaped chat client over the official ``anthropic`` SDK for Claude Opus 5.5.

Three backends share this code: the first-party API, ``bedrock-mantle`` and ``bedrock-runtime``. They differ only in
SDK client construction and a feature mask: neither Bedrock endpoint supports server-side fallback, and
``bedrock-runtime`` also lacks top-level ``cache_control``, so it gets one explicit breakpoint on the sent copy only.

Each assistant turn's raw ``response.content`` rides on ``message.reasoning_details`` and is sent back as that turn's
content, so thinking, fallback, text and tool_use blocks are never rebuilt. Tool results of one turn go back in one
user message. The SDK retries transient failures itself; failures that reach this module raise non-retryable
``ClaudeAPIError`` subclasses. Calls are stateless, so one client is safe to share across threads.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import anthropic

from scripts.before_training.chat_adapter_common import (
    BLOCK_JOIN,
    EMPTY_TEXT,
    AdapterError,
    Choice,
    Completion,
    Message,
    ToolCall,
    ToolCallFunction,
    Usage,
    compact_json,
    is_error_reply,
)

MAX_TOKENS = 16000
EFFORTS = ("low", "medium", "high", "xhigh", "max")
FALLBACK_BETA = "server-side-fallback-2026-07-01"
MAX_PAUSE_CONTINUATIONS = 3
BACKENDS = ("anthropic", "mantle", "runtime")
EPHEMERAL = {"type": "ephemeral"}


@dataclass(frozen=True)
class Prices:
    """USD per million tokens."""

    input: float
    output: float
    cache_write: float
    cache_read: float


OPUS_PRICES = Prices(input=4.0, output=20.0, cache_write=4.0 * 1.25, cache_read=0.2)
FABLE_PRICES = Prices(input=8.0, output=40.0, cache_write=10.0, cache_read=0.2)
BINDING_ERROR_TEXT = "bound to a different conversation"
MODEL_ACCESS_ERROR_TEXT = "is not available for this account"
FINISH_REASONS = {"tool_use": "tool_calls", "end_turn": "stop", "max_tokens": "length", "stop_sequence": "stop"}
_DROP_BEFORE_FALLBACK = ("thinking", "redacted_thinking", "tool_use")


@dataclass(frozen=True)
class ClaudeUsage(Usage):
    cost: float = 0.0


class ClaudeAPIError(AdapterError):
    """An Anthropic API failure that survived the SDK's own retries."""

    @property
    def is_retryable(self) -> bool:
        return False


class ClaudeThinkingBindingError(ClaudeAPIError):
    """A thinking block was replayed after an earlier message, ``system`` or ``tools`` changed; retrying cannot help."""


class BedrockModelAccessError(ClaudeAPIError):
    """The account has no access to the requested model."""


class ClaudeRateLimitError(ClaudeAPIError):
    pass


class ClaudeAuthError(ClaudeAPIError):
    pass


class ClaudeBadRequestError(ClaudeAPIError):
    pass


class ClaudeAPIStatusError(ClaudeAPIError):
    pass


class ClaudeConnectionError(ClaudeAPIError):
    pass


def _raise_typed(exc: Exception) -> None:
    """Re-raise an SDK exception as the matching ``ClaudeAPIError`` subclass, most specific first."""
    status = getattr(exc, "status_code", None)
    if isinstance(exc, anthropic.RateLimitError):
        raise ClaudeRateLimitError(str(exc), status) from exc
    if isinstance(exc, anthropic.PermissionDeniedError) and MODEL_ACCESS_ERROR_TEXT in str(exc):
        raise BedrockModelAccessError(str(exc), status) from exc
    if isinstance(exc, (anthropic.AuthenticationError, anthropic.PermissionDeniedError)):
        raise ClaudeAuthError(str(exc), status) from exc
    if isinstance(exc, anthropic.BadRequestError) and BINDING_ERROR_TEXT in str(exc):
        raise ClaudeThinkingBindingError(str(exc), status) from exc
    if isinstance(exc, (anthropic.BadRequestError, anthropic.NotFoundError)):
        raise ClaudeBadRequestError(str(exc), status) from exc
    if isinstance(exc, anthropic.APIStatusError):
        raise ClaudeAPIStatusError(str(exc), status) from exc
    if isinstance(exc, anthropic.APIConnectionError):
        raise ClaudeConnectionError(str(exc)) from exc
    raise exc


def _echo_blocks(content: Sequence[Any]) -> list[Any]:
    """The turn's content unchanged, except what the API requires omitting before the last ``fallback`` block."""
    blocks = list(content)
    boundary = max((i for i, b in enumerate(blocks) if b.type == "fallback"), default=-1)
    if boundary < 0:
        return blocks
    return [b for i, b in enumerate(blocks) if i > boundary or b.type not in _DROP_BEFORE_FALLBACK]


def build_sdk_client(backend: str, *, api_key: str | None, region: str | None) -> Any:
    """Construct the SDK client; Bedrock backends always get the explicit bearer key, never the AWS credential chain."""
    if backend == "mantle":
        return anthropic.AnthropicBedrockMantle(api_key=api_key, aws_region=region)
    if backend == "runtime":
        return anthropic.AnthropicBedrock(api_key=api_key, aws_region=region)
    return anthropic.Anthropic(api_key=api_key)


def with_cache_breakpoint(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copy ``messages`` with one ephemeral breakpoint on the last content block of the last user message.

    Any block type, ``tool_result`` included, may carry ``cache_control``, and caching the prefix up to the final
    ``tool_result`` is what the next loop iteration re-reads. Only the copy is marked, so the stored conversation and
    the echoed assistant content never accumulate breakpoints.
    """
    marked = list(messages)
    at = max(i for i, m in enumerate(marked) if m["role"] == "user")
    content = list(marked[at]["content"])
    content[-1] = {**content[-1], "cache_control": EPHEMERAL}
    marked[at] = {**marked[at], "content": content}
    return marked


def _text_block(text: str) -> dict[str, str]:
    return {"type": "text", "text": text if text.strip() else EMPTY_TEXT}


def _assistant_content(message: dict[str, Any]) -> tuple[list[Any], list[str]]:
    """Return the assistant content and the ids of the tool_use blocks it carries."""
    raw = message.get("reasoning_details")
    if raw:
        blocks = _echo_blocks(raw)
        return blocks, [b.id for b in blocks if b.type == "tool_use"]
    blocks = []
    if str(message.get("content") or "").strip():
        blocks.append({"type": "text", "text": message["content"]})
    ids = []
    for call in message.get("tool_calls") or []:
        fn = call["function"]
        arguments = fn.get("arguments")
        blocks.append(
            {
                "type": "tool_use",
                "id": call["id"],
                "name": fn["name"],
                "input": arguments if isinstance(arguments, dict) else _parse_object(arguments),
            }
        )
        ids.append(call["id"])
    return blocks or [_text_block("")], ids


def _parse_object(arguments: Any) -> dict[str, Any]:
    try:
        parsed = json.loads(arguments)
    except (TypeError, ValueError):
        return {"_raw": str(arguments)}
    return parsed if isinstance(parsed, dict) else {"_raw": str(arguments)}


def build_messages(messages: Sequence[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """Translate chat messages into ``(system, messages)``; one user message carries all of a turn's tool results."""
    system: list[str] = []
    converse: list[dict[str, Any]] = []
    pending: list[str] = []

    def add_user(blocks: list[Any]) -> None:
        if converse and converse[-1]["role"] == "user":
            content = converse[-1]["content"]
            if blocks[0]["type"] == "tool_result":
                at = next((i for i, b in enumerate(content) if b["type"] != "tool_result"), len(content))
                content[at:at] = blocks
            else:
                content.extend(blocks)
        else:
            converse.append({"role": "user", "content": list(blocks)})

    def close_turn() -> None:
        if pending:
            add_user(
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": i,
                        "content": "Error: tool call was not executed.",
                        "is_error": True,
                    }
                    for i in pending
                ]
            )
            pending.clear()

    for message in messages:
        role = message["role"]
        if role == "system":
            system.append(str(message["content"]))
        elif role == "assistant":
            close_turn()
            blocks, ids = _assistant_content(message)
            converse.append({"role": "assistant", "content": blocks})
            pending.extend(ids)
        elif role == "tool":
            text = str(message.get("content") or "")
            call_id = message["tool_call_id"]
            if call_id in pending:
                pending.remove(call_id)
            result: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": call_id,
                "content": text if text.strip() else EMPTY_TEXT,
            }
            if is_error_reply(text):
                result["is_error"] = True
            add_user([result])
        else:
            close_turn()
            add_user([_text_block(str(message["content"]))])
    close_turn()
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


def prices_for(model: str) -> Prices:
    return FABLE_PRICES if "claude-fable" in model else OPUS_PRICES


def usage_cost(usage: Any, model: str = "") -> tuple[int, int, float]:
    """Return ``(prompt_tokens, completion_tokens, usd)`` with cached tokens counted in the prompt."""
    price = prices_for(model)
    fresh = int(getattr(usage, "input_tokens", 0) or 0)
    read = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
    write = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
    out = int(getattr(usage, "output_tokens", 0) or 0)
    usd = (fresh * price.input + read * price.cache_read + write * price.cache_write + out * price.output) / 1_000_000
    return fresh + read + write, out, usd


def _fallback_ran(response: Any) -> bool:
    iterations = getattr(getattr(response, "usage", None), "iterations", None) or []
    return any(b.type == "fallback" for b in response.content) or any(
        getattr(entry, "type", None) == "fallback_message" for entry in iterations
    )


def parse_responses(responses: Sequence[Any], model: str = "") -> Completion:
    """Fold a response and its ``pause_turn`` continuations into one completion."""
    last = responses[-1]
    blocks = [b for r in responses for b in r.content]
    texts = [b.text for b in blocks if b.type == "text"]
    thinking = [b.thinking for b in blocks if b.type == "thinking" and b.thinking]
    tool_calls = [
        ToolCall(id=b.id, function=ToolCallFunction(b.name, compact_json(b.input or {})))
        for b in blocks
        if b.type == "tool_use"
    ]
    prompt = completion = 0
    usd = 0.0
    for r in responses:
        p, c, u = usage_cost(r.usage, model)
        prompt, completion, usd = prompt + p, completion + c, usd + u
    stop = last.stop_reason or ""
    details = getattr(last, "stop_details", None)
    message = Message(
        content="".join(texts),
        reasoning_content=BLOCK_JOIN.join(thinking),
        tool_calls=tool_calls,
        reasoning_details=blocks,
    )
    return Completion(
        choices=[Choice(message=message, finish_reason=FINISH_REASONS.get(stop, stop))],
        usage=ClaudeUsage(
            prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion, cost=usd
        ),
        model=str(getattr(last, "model", "") or ""),
        fallback_used=any(_fallback_ran(r) for r in responses),
        stop_category=(getattr(details, "category", None) or "unknown") if stop == "refusal" else None,
    )


class ClaudeMessagesClient:
    """Exposes ``chat.completions.create`` like the OpenAI client, backed by the Anthropic SDK."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        client: Any = None,
        effort: str = "high",
        fallback: bool = True,
        backend: str = "anthropic",
        region: str | None = None,
    ) -> None:
        if effort not in EFFORTS:
            raise ValueError(f"effort must be one of {EFFORTS}, got {effort!r}")
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
        self.effort = effort
        self.backend = backend
        self.fallback = fallback and backend == "anthropic"
        self._client = client if client is not None else build_sdk_client(backend, api_key=api_key, region=region)
        self.chat = SimpleNamespace(completions=self)

    def _send(self, kwargs: dict[str, Any]) -> Any:
        try:
            if self.fallback:
                return self._client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **kwargs)
            return self._client.messages.create(**kwargs)
        except Exception as exc:
            _raise_typed(exc)

    def create(
        self,
        *,
        model: str,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
        **_ignored: Any,
    ) -> Completion:
        """``max_tokens`` is fixed; ``temperature``, ``top_p``, ``seed`` and ``extra_body`` are never sent."""
        system, converse = build_messages(messages)
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": MAX_TOKENS,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": self.effort},
            "messages": with_cache_breakpoint(converse) if self.backend == "runtime" else converse,
        }
        if self.backend != "runtime":
            kwargs["cache_control"] = EPHEMERAL
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = build_tools(tools)
        responses = [self._send(kwargs)]
        while responses[-1].stop_reason == "pause_turn" and len(responses) <= MAX_PAUSE_CONTINUATIONS:
            kwargs = {
                **kwargs,
                "messages": [
                    *kwargs["messages"],
                    {"role": "assistant", "content": _echo_blocks(responses[-1].content)},
                ],
            }
            responses.append(self._send(kwargs))
        return parse_responses(responses, model)
