"""Pieces shared by the OpenAI-shaped chat adapters (Bedrock Converse, Anthropic Messages)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

BLOCK_JOIN = "\n\n"
EMPTY_TEXT = " "
FINISH_REASONS = {"tool_use": "tool_calls", "end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length"}
_ERROR_BODY_CHARS = 500
_RETRYABLE_STATUS = 429


class AdapterError(Exception):
    """A failed adapter call; ``status_code`` is the HTTP status, or ``None`` for a timeout or connection failure."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code

    @property
    def is_retryable(self) -> bool:
        return self.status_code is None or self.status_code == _RETRYABLE_STATUS or self.status_code >= 500


@dataclass(frozen=True)
class ToolCallFunction:
    name: str
    arguments: str


@dataclass(frozen=True)
class ToolCall:
    id: str
    function: ToolCallFunction
    type: str = "function"


@dataclass(frozen=True)
class Message:
    content: str
    reasoning_content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning_details: list[dict[str, Any]] = field(default_factory=list)
    role: str = "assistant"


@dataclass(frozen=True)
class Choice:
    message: Message
    finish_reason: str
    index: int = 0


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass(frozen=True)
class Completion:
    choices: list[Choice]
    usage: Usage
    model: str = ""
    fallback_used: bool = False
    stop_category: str | None = None


def tool_use_input(arguments: Any) -> dict[str, Any]:
    """Parse OpenAI tool-call arguments into the object the wire formats require."""
    if isinstance(arguments, dict):
        return arguments
    try:
        parsed = json.loads(arguments)
    except (TypeError, ValueError):
        return {"_raw": str(arguments)}
    return parsed if isinstance(parsed, dict) else {"_raw": str(arguments)}


def is_error_reply(text: str) -> bool:
    """True when a tool reply reports a failure (the collector's convention)."""
    return text.startswith("Error:") or '"ok": false' in text.lower()


def compact_json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"))


def post_json(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: float,
    *,
    error_cls: type[AdapterError],
    label: str,
) -> dict[str, Any]:
    """POST ``payload`` and return the decoded JSON; failures raise ``error_cls`` carrying the HTTP status."""
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - https URL from config
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")[:_ERROR_BODY_CHARS]
        raise error_cls(f"{label} HTTP {exc.code}: {body}", exc.code) from exc
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise error_cls(f"{label} connection failure: {exc}") from exc
