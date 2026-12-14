"""OpenAI-shaped chat client for Mistral's own API.

Mistral is OpenAI-chat shaped except that ``seed`` is spelled ``random_seed`` and reasoning arrives as ``thinking``
chunks inside a list-valued ``message.content``. Thinking chunks come back on ``message.reasoning_details`` and are
replayed unchanged as the assistant ``content`` list when the collector echoes that field on later turns. Calls are
stateless, so one client is safe to share across threads.
"""

from __future__ import annotations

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

CHAT_PATH = "/v1/chat/completions"
_PASS_THROUGH_PARAMS = ("temperature", "top_p")
REASONING_EFFORTS = ("low", "medium", "high")
TOOL_CHOICES = ("auto", "any")

PostJson = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


class MistralChatError(AdapterError):
    """A failed Mistral chat call."""


def normalize_base_url(base_url: str) -> str:
    """Strip a trailing slash plus ``/v1/chat/completions`` or ``/v1``, leaving e.g. ``https://api.mistral.ai``."""
    url = base_url.rstrip("/")
    for suffix in (CHAT_PATH, "/v1"):
        if url.endswith(suffix):
            return url.removesuffix(suffix)
    return url


def _wire_message(message: dict[str, Any]) -> dict[str, Any]:
    """Keep only wire fields; an assistant turn with thinking chunks sends them back as its ``content`` list."""
    wire = {k: v for k, v in message.items() if k not in ("reasoning_content", "reasoning", "reasoning_details")}
    details = message.get("reasoning_details") if message["role"] == "assistant" else None
    if details:
        text = str(message.get("content") or "")
        wire["content"] = [*details, {"type": "text", "text": text}] if text else list(details)
    return wire


def build_request(
    *,
    model: str,
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]] | None,
    max_tokens: int | None,
    seed: int | None,
    params: dict[str, Any],
) -> dict[str, Any]:
    """Build the chat body; ``seed`` becomes ``random_seed`` and ``extra_body`` never reaches it."""
    body: dict[str, Any] = {"model": model, "messages": [_wire_message(m) for m in messages]}
    if tools:
        body["tools"] = list(tools)
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if seed is not None:
        body["random_seed"] = seed
    body.update({k: params[k] for k in _PASS_THROUGH_PARAMS if params.get(k) is not None})
    return body


def parse_response(response: dict[str, Any]) -> Completion:
    choice = response["choices"][0]
    raw = choice["message"]
    content = raw.get("content")
    chunks = [{"type": "text", "text": content}] if isinstance(content, str) else list(content or [])
    texts: list[str] = []
    thinking: list[str] = []
    details: list[dict[str, Any]] = []
    for chunk in chunks:
        if chunk.get("type") == "thinking":
            details.append(chunk)
            thinking.extend(p["text"] for p in chunk.get("thinking") or [] if p.get("text"))
        elif chunk.get("type") == "text":
            texts.append(chunk["text"])
    tool_calls = []
    for call in raw.get("tool_calls") or []:
        fn = call["function"]
        arguments = fn.get("arguments")
        tool_calls.append(
            ToolCall(
                id=call["id"],
                function=ToolCallFunction(
                    fn["name"], arguments if isinstance(arguments, str) else compact_json(arguments or {})
                ),
            )
        )
    usage = response.get("usage") or {}
    message = Message(
        content="".join(texts),
        reasoning_content=BLOCK_JOIN.join(thinking),
        tool_calls=tool_calls,
        reasoning_details=details,
    )
    return Completion(
        choices=[Choice(message=message, finish_reason=choice.get("finish_reason") or "")],
        usage=Usage(
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            total_tokens=int(usage.get("total_tokens") or 0),
        ),
    )


def post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    return _post_json(url, headers, payload, timeout, error_cls=MistralChatError, label="Mistral chat")


class MistralChatClient:
    """Exposes ``chat.completions.create`` like the OpenAI client, backed by Mistral's chat endpoint."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout: float = 180.0,
        post: PostJson = post_json,
        reasoning_effort: str | None = None,
        tool_choice: str | None = None,
    ) -> None:
        if reasoning_effort is not None and reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"reasoning_effort must be one of {REASONING_EFFORTS}, got {reasoning_effort!r}")
        if tool_choice is not None and tool_choice not in TOOL_CHOICES:
            raise ValueError(f"tool_choice must be one of {TOOL_CHOICES}, got {tool_choice!r}")
        self.reasoning_effort = reasoning_effort
        self.tool_choice = tool_choice
        self.base_url = normalize_base_url(base_url)
        self.timeout = timeout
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
        seed: int | None = None,
        **params: Any,
    ) -> Completion:
        """``extra_body`` and any other keyword arrive in ``params`` and are dropped unless on the pass-through list."""
        body = build_request(
            model=model, messages=messages, tools=tools, max_tokens=max_tokens, seed=seed, params=params
        )
        body.update(
            {
                k: v
                for k, v in (("reasoning_effort", self.reasoning_effort), ("tool_choice", self.tool_choice))
                if v is not None
            }
        )
        return parse_response(self._post(self.base_url + CHAT_PATH, self._headers, body, self.timeout))
