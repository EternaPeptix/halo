"""OpenAI-shaped chat client over Amazon Bedrock's native Converse API.

The OpenAI-compatible Bedrock endpoint hides reasoning text; Converse returns a reasoning summary. This module
translates chat ``messages``/``tools`` into a Converse request and the response back into the completion attributes the
trajectory collector reads. Calls are stateless, so one client is safe to share across threads.
"""

from __future__ import annotations

import urllib.parse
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

OPENAI_COMPAT_PATH_SUFFIX = "/openai/v1"

PostJson = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


class BedrockConverseError(AdapterError):
    """A failed Converse call."""


def normalize_base_url(base_url: str) -> str:
    """Strip a trailing slash and the OpenAI-compatible ``/openai/v1`` suffix, leaving the runtime host URL."""
    url = base_url.rstrip("/")
    return url.removesuffix(OPENAI_COMPAT_PATH_SUFFIX)


def _text_block(text: str) -> dict[str, str]:
    return {"text": text if text.strip() else EMPTY_TEXT}


def _assistant_blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    if str(message.get("content") or "").strip():
        blocks.append({"text": message["content"]})
    for call in message.get("tool_calls") or []:
        fn = call["function"]
        blocks.append(
            {"toolUse": {"toolUseId": call["id"], "name": fn["name"], "input": tool_use_input(fn.get("arguments"))}}
        )
    return blocks or [_text_block("")]


def build_converse_messages(messages: Sequence[dict[str, Any]]) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Translate chat messages into ``(system, messages)``; same-role neighbours merge to keep roles alternating."""
    system: list[dict[str, str]] = []
    converse: list[dict[str, Any]] = []
    for message in messages:
        role = message["role"]
        if role == "system":
            system.append(_text_block(str(message["content"])))
            continue
        if role == "assistant":
            target, blocks = "assistant", _assistant_blocks(message)
        elif role == "tool":
            result = {
                "toolUseId": message["tool_call_id"],
                "content": [_text_block(str(message.get("content") or ""))],
            }
            target, blocks = "user", [{"toolResult": result}]
        else:
            target, blocks = "user", [_text_block(str(message["content"]))]
        if converse and converse[-1]["role"] == target:
            converse[-1]["content"].extend(blocks)
        else:
            converse.append({"role": target, "content": blocks})
    return system, converse


def build_tool_config(tools: Sequence[dict[str, Any]]) -> dict[str, Any]:
    specs = []
    for tool in tools:
        fn = tool["function"]
        spec: dict[str, Any] = {
            "name": fn["name"],
            "inputSchema": {"json": fn.get("parameters") or {"type": "object"}},
        }
        if fn.get("description"):
            spec["description"] = fn["description"]
        specs.append({"toolSpec": spec})
    return {"tools": specs}


def build_converse_request(
    *,
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]] | None,
    max_tokens: int | None,
    reasoning_effort: str,
    reasoning_summary: str,
) -> dict[str, Any]:
    """Build the Converse body. The model rejects ``temperature``/``topP``, so no sampling field is ever sent."""
    system, converse = build_converse_messages(messages)
    body: dict[str, Any] = {
        "messages": converse,
        "additionalModelRequestFields": {"reasoning": {"effort": reasoning_effort, "summary": reasoning_summary}},
    }
    if system:
        body["system"] = system
    if max_tokens is not None:
        body["inferenceConfig"] = {"maxTokens": max_tokens}
    if tools:
        body["toolConfig"] = build_tool_config(tools)
    return body


def parse_converse_response(response: dict[str, Any]) -> Completion:
    reasoning: list[str] = []
    texts: list[str] = []
    tool_calls: list[ToolCall] = []
    for block in response["output"]["message"]["content"]:
        if "reasoningContent" in block:
            summary = block["reasoningContent"].get("reasoningText", {}).get("text")
            if summary:
                reasoning.append(summary)
        elif "text" in block:
            texts.append(block["text"])
        elif "toolUse" in block:
            use = block["toolUse"]
            arguments = compact_json(use.get("input") or {})
            tool_calls.append(ToolCall(id=use["toolUseId"], function=ToolCallFunction(use["name"], arguments)))
    stop_reason = response.get("stopReason", "")
    usage = response.get("usage") or {}
    message = Message(
        content=BLOCK_JOIN.join(texts), reasoning_content=BLOCK_JOIN.join(reasoning), tool_calls=tool_calls
    )
    return Completion(
        choices=[Choice(message=message, finish_reason=FINISH_REASONS.get(stop_reason, stop_reason))],
        usage=Usage(
            prompt_tokens=int(usage.get("inputTokens", 0)),
            completion_tokens=int(usage.get("outputTokens", 0)),
            total_tokens=int(usage.get("totalTokens", 0)),
        ),
    )


def post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    return _post_json(url, headers, payload, timeout, error_cls=BedrockConverseError, label="Bedrock Converse")


class BedrockConverseClient:
    """Exposes ``chat.completions.create`` like the OpenAI client, backed by the Converse endpoint."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        reasoning_effort: str = "medium",
        reasoning_summary: str = "auto",
        timeout: float = 180.0,
        post: PostJson = post_json,
    ) -> None:
        self.base_url = normalize_base_url(base_url)
        self.reasoning_effort = reasoning_effort
        self.reasoning_summary = reasoning_summary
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
        **_ignored: Any,
    ) -> Completion:
        """``temperature``, ``top_p``, ``seed`` and ``extra_body`` arrive as ``_ignored``: the model rejects them."""
        body = build_converse_request(
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
            reasoning_effort=self.reasoning_effort,
            reasoning_summary=self.reasoning_summary,
        )
        url = f"{self.base_url}/model/{urllib.parse.quote(model, safe='')}/converse"
        return parse_converse_response(self._post(url, self._headers, body, self.timeout))
