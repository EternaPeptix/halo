"""CPU unit tests for Nebius Token Factory Cobalt trajectory collection and admission gates."""

from __future__ import annotations

import hashlib
import json
import signal
import sys
import threading
import time
import types
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

import scripts.before_training.build_cobalt_iter2_datasets as iter2_datasets
import scripts.before_training.collect_nebius_cobalt_trajectories as collector
from halo.environments.registry import build_environment
from halo.environments.tasks.cobalt_ctf import ENV_SEED_RANGES
from scripts.before_training.anthropic_messages_client import AnthropicMessagesClient
from scripts.before_training.bedrock_converse_client import BedrockConverseClient
from scripts.before_training.build_cobalt_iter2_datasets import DigestContaminationMatcher
from scripts.before_training.claude_messages_client import ClaudeMessagesClient
from scripts.before_training.collect_nebius_cobalt_trajectories import (
    _PERSONA_LEAK_RE,
    BudgetTracker,
    CollectionGates,
    _load_inkling_tokenizer,
    _render_inkling_tokens,
    build_curriculum_plan,
    build_interleaved_seed_tasks,
    check_admission_gates,
    is_approved_teacher_model,
    load_env_targets,
    merge_challenger_caches,
    normalize_assistant_turn,
    requeue_quarantined_rows,
    resolve_teacher_models,
    run_single_episode,
    sanitize_teacher_persona,
    trajectory_quality_key,
    unpack_digest_13grams,
)
from scripts.before_training.mistral_chat_client import MistralChatClient
from scripts.before_training.openai_responses_client import OpenAIResponsesClient, OpenAIResponsesError


def test_normalize_assistant_turn_strips_think_tags_and_preserves_reasoning() -> None:
    msg = SimpleNamespace(
        content="<think>Step 1: inspect src/bug.c\nStep 2: patch line 4</think>\nCalling read_file.",
        reasoning_content=None,
        tool_calls=[
            {
                "id": "call_0",
                "type": "function",
                "function": {"name": "read_file", "arguments": {"path": "src/bug.c"}},
            }
        ],
    )
    norm = normalize_assistant_turn(msg, 0)
    assert "<think>" not in norm["content"]
    assert norm["content"] == "Calling read_file."
    assert norm["reasoning_content"] == "Step 1: inspect src/bug.c\nStep 2: patch line 4"
    assert norm["tool_calls"][0]["function"]["arguments"] == '{"path":"src/bug.c"}'


def test_admission_gates_reject_one_turn_guess_rambling_and_contamination() -> None:
    gates = CollectionGates(max_thinking_chars_per_turn=50, min_max_reasoning_chars=10)
    base = {
        "non_submit_success_calls": 1,
        "messages": [
            {"role": "user", "content": "Solve."},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Inspect first",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.c"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "code"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Submit fix",
                "tool_calls": [
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "submit", "arguments": '{"payload_json":"{}"}'},
                    }
                ],
            },
        ],
    }
    assert check_admission_gates(base, objective=1.0, episode_invalid=False, gates=gates, contaminated_13grams=set())[
        0
    ]

    one_turn = {**base, "non_submit_success_calls": 0}
    ok, reason, _ = check_admission_gates(
        one_turn, objective=1.0, episode_invalid=False, gates=gates, contaminated_13grams=set()
    )
    assert not ok and reason == "no_inspection_before_submit"

    too_long = {
        **base,
        "messages": [
            base["messages"][0],
            {**base["messages"][1], "reasoning_content": "x" * 60},
            base["messages"][2],
            base["messages"][3],
        ],
    }
    ok, reason, _ = check_admission_gates(
        too_long, objective=1.0, episode_invalid=False, gates=gates, contaminated_13grams=set()
    )
    assert not ok and reason == "thinking_too_long_per_turn"


class _FakeAdapter:
    terminal_tool = "submit_patch"

    def __init__(self, env_name: str, seed: int):
        self.env_name = env_name
        self.seed = seed
        self._result = {"passed": False, "reward": 0.0}

    def tools_spec(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": "list_files",
                    "description": "list",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "read",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "submit_patch",
                    "description": "submit",
                    "parameters": {
                        "type": "object",
                        "properties": {"unified_diff": {"type": "string"}},
                        "required": ["unified_diff"],
                    },
                },
            },
        ]

    def reset(self):
        return "Fix bug() to check n > 1024."

    def step_tool_call(self, name: str, args: dict):
        if name == "read_file":
            return (
                json.dumps(
                    {
                        "ok": True,
                        "path": "src/bug.c",
                        "start_line": 1,
                        "end_line": 1,
                        "total_lines": 1,
                        "truncated": False,
                        "content": "1: int bug(int n) { if (n < 0) return -1; return n; }",
                    }
                ),
                False,
                {},
            )
        if name == "submit_patch":
            ok = "n > 1024" in args.get("unified_diff", "")
            self._result = {"passed": ok, "reward": 1.0 if ok else 0.0}
            return json.dumps(self._result), True, dict(self._result)
        return "{}", False, {}

    def get_result(self):
        return self._result

    def close(self):
        return None


def _install_fake_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_mod = types.ModuleType("posttrain_pipe.agent_envs")
    fake_mod.AgentEnvAdapter = _FakeAdapter  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "posttrain_pipe.agent_envs", fake_mod)


def test_tiered_curriculum_and_mock_nebius_rollout(monkeypatch) -> None:
    _install_fake_adapter(monkeypatch)

    turns = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        reasoning_content="Read src/bug.c first to verify exact context lines.",
                        tool_calls=[
                            {
                                "id": "t0",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path": "src/bug.c"}'},
                            }
                        ],
                    )
                )
            ]
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        reasoning_content="Apply structured edits for n > 1024 guard.",
                        tool_calls=[
                            {
                                "id": "t1",
                                "type": "function",
                                "function": {
                                    "name": "submit",
                                    "arguments": json.dumps(
                                        {
                                            "payload_json": json.dumps(
                                                {
                                                    "edits": [
                                                        {
                                                            "path": "src/bug.c",
                                                            "old": "if (n < 0) return -1;",
                                                            "new": "if (n < 0 || n > 1024) return -1;",
                                                        }
                                                    ]
                                                }
                                            )
                                        }
                                    ),
                                },
                            }
                        ],
                    )
                )
            ]
        ),
    ]
    turn_iter = iter(turns)

    class _FakeClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    return next(turn_iter)

    env = build_environment("cobalt_ctf", {"slate": "arvo_patch_verify_lab"})
    ok, reason, row, _ = run_single_episode(
        env=env,
        client=_FakeClient(),  # type: ignore[arg-type]
        teacher_model="moonshotai/Kimi-K3.1-Pro",
        env_name="arvo_patch_verify_lab",
        domain="cybersecurity",
        seed=1530500,
        temperature=0.2,
        max_turns=8,
        max_turn_tokens=2048,
        contaminated_13grams=set(),
        gates=CollectionGates(min_max_reasoning_chars=40),
        inkling_tokenizer=None,
    )
    assert ok and reason == "accepted" and row is not None
    assert row["reasoning_effort"] == "medium"
    assert isinstance(row["tools"], str)
    assert row["messages"][1]["reasoning_content"].startswith("Read src/bug.c")

    # Hugging Face router: reasoning arrives as ``message.reasoning``; the row keeps the suffixed teacher id.
    hf_turns = iter(
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=m.content, reasoning=m.reasoning_content, tool_calls=m.tool_calls)
                )
            ]
        )
        for m in (t.choices[0].message for t in turns)
    )
    hf_requests: list[dict] = []

    class _HfClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    hf_requests.append(kwargs)
                    return next(hf_turns)

    ok_hf, _, row_hf, _ = run_single_episode(
        env=env,
        client=_HfClient(),  # type: ignore[arg-type]
        teacher_model="thinkingmachines/Inkling:together",
        env_name="arvo_patch_verify_lab",
        domain="cybersecurity",
        seed=1530502,
        temperature=0.2,
        max_turns=8,
        max_turn_tokens=2048,
        contaminated_13grams=set(),
        gates=CollectionGates(min_max_reasoning_chars=40),
        inkling_tokenizer=None,
        provider_name="huggingface",
    )
    assert ok_hf and row_hf is not None
    assert row_hf["source"] == "huggingface_teacher" and row_hf["task_id"].startswith("huggingface:")
    assert row_hf["teacher_model"] == "thinkingmachines/Inkling:together"
    assert row_hf["messages"][1]["reasoning_content"].startswith("Read src/bug.c")
    assert all("extra_body" not in r for r in hf_requests)

    # MiniMax (Anthropic Messages wire): thinking blocks are replayed on the next request; the row never carries them.
    mm_responses = iter(
        {
            "content": [
                {"type": "thinking", "thinking": m.reasoning_content, "signature": f"sig-{i}"},
                {
                    "type": "tool_use",
                    "id": m.tool_calls[0]["id"],
                    "name": m.tool_calls[0]["function"]["name"],
                    "input": json.loads(m.tool_calls[0]["function"]["arguments"]),
                },
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 1, "output_tokens": 2, "cache_read_input_tokens": 3},
        }
        for i, m in enumerate(t.choices[0].message for t in turns)
    )
    mm_bodies: list[dict] = []

    def mm_post(url, headers, payload, timeout):
        mm_bodies.append(json.loads(json.dumps(payload)))
        return next(mm_responses)

    ok_mm, _, row_mm, _ = run_single_episode(
        env=env,
        client=AnthropicMessagesClient(base_url="https://api.minimax.io/anthropic", api_key="k", post=mm_post),
        teacher_model="MiniMax-M4",
        env_name="arvo_patch_verify_lab",
        domain="cybersecurity",
        seed=1530503,
        temperature=0.2,
        max_turns=8,
        max_turn_tokens=2048,
        contaminated_13grams=set(),
        gates=CollectionGates(min_max_reasoning_chars=40),
        inkling_tokenizer=None,
        provider_name="minimax",
    )
    assert ok_mm and row_mm is not None
    assert row_mm["source"] == "minimax_teacher" and row_mm["task_id"].startswith("minimax:")
    first_assistant = mm_bodies[1]["messages"][1]["content"]
    assert [b["type"] for b in first_assistant] == ["thinking", "tool_use"]
    assert first_assistant[0]["signature"] == "sig-0" and first_assistant[0]["thinking"].startswith("Read src/bug.c")
    assert "sig-0" not in json.dumps(row_mm) and "reasoning_details" not in json.dumps(row_mm)
    assert row_mm["messages"] == row["messages"]

    # Mistral API: thinking chunks arrive inside a list ``content`` and are replayed; the row keeps text only.
    ms_responses = iter(
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "thinking",
                                "thinking": [{"type": "text", "text": m.reasoning_content}],
                                "closed": True,
                            }
                        ],
                        "tool_calls": m.tool_calls,
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        }
        for m in (t.choices[0].message for t in turns)
    )
    ms_bodies: list[dict] = []

    def ms_post(url, headers, payload, timeout):
        ms_bodies.append(json.loads(json.dumps(payload)))
        return next(ms_responses)

    ok_ms, _, row_ms, _ = run_single_episode(
        env=env,
        client=MistralChatClient(base_url="https://api.mistral.ai", api_key="k", post=ms_post),
        teacher_model="mistral-large-4",
        env_name="arvo_patch_verify_lab",
        domain="cybersecurity",
        seed=1530504,
        temperature=0.2,
        max_turns=8,
        max_turn_tokens=2048,
        contaminated_13grams=set(),
        gates=CollectionGates(min_max_reasoning_chars=40),
        inkling_tokenizer=None,
        provider_name="mistral",
    )
    assert ok_ms and row_ms is not None
    assert row_ms["source"] == "mistral_teacher" and row_ms["task_id"].startswith("mistral:")
    assert all("seed" not in b and "random_seed" in b for b in ms_bodies)
    echoed = ms_bodies[1]["messages"][2]["content"]
    assert isinstance(echoed, list) and echoed[0]["type"] == "thinking"
    assert echoed[0]["thinking"][0]["text"].startswith("Read src/bug.c")
    assert all(isinstance(m["content"], str) for m in row_ms["messages"])
    assert "closed" not in json.dumps(row_ms) and "reasoning_details" not in json.dumps(row_ms)
    assert row_ms["messages"] == row["messages"]

    # Baseten (generic OpenAI-compatible client): reasoning_content lands in the row; price flags set cost and the cap.
    def _priced_client(inner_turns):
        replies = iter(
            SimpleNamespace(
                choices=t.choices,
                usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=1000, total_tokens=2000),
            )
            for t in inner_turns
        )

        class _Inner:
            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs):
                        return next(replies)

        return collector._RoutedClient(_Inner(), extra_body={}, price_in_per_m=1.0, price_out_per_m=2.0)

    def _baseten_episode(max_cost_usd: float):
        budget = collector.BudgetTracker(max_api_calls=0, max_total_tokens=0, max_cost_usd=max_cost_usd)
        result = run_single_episode(
            env=env,
            client=_priced_client(turns),  # type: ignore[arg-type]
            teacher_model="zai-org/GLM-5.4",
            env_name="arvo_patch_verify_lab",
            domain="cybersecurity",
            seed=1530505,
            temperature=0.2,
            max_turns=8,
            max_turn_tokens=2048,
            contaminated_13grams=set(),
            gates=CollectionGates(min_max_reasoning_chars=40),
            inkling_tokenizer=None,
            provider_name="baseten",
            budget=budget,
        )
        return result, budget

    (ok_bt, _, row_bt, _), budget_bt = _baseten_episode(max_cost_usd=0.0)
    assert ok_bt and row_bt is not None and budget_bt.cost_usd == pytest.approx(0.006)
    assert row_bt["source"] == "baseten_teacher" and row_bt["teacher_provider"] == "baseten"
    assert row_bt["messages"][1]["reasoning_content"].startswith("Read src/bug.c")
    (ok_cap, reason_cap, row_cap, _), budget_cap = _baseten_episode(max_cost_usd=0.003)
    assert not ok_cap and reason_cap == "budget_exhausted" and row_cap is None
    assert budget_cap.cost_usd == pytest.approx(0.003)

    # Solve-check: a solve that fails the reasoning gate is still solved, as a not-for-training record.
    strict = CollectionGates(min_max_reasoning_chars=10_000)
    ep_kw = {
        "env": env,
        "teacher_model": "gemini-4-neon",
        "env_name": "arvo_patch_verify_lab",
        "domain": "cybersecurity",
        "seed": 1530506,
        "temperature": 0.2,
        "max_turns": 8,
        "max_turn_tokens": 2048,
        "contaminated_13grams": set(),
        "gates": strict,
        "inkling_tokenizer": None,
    }

    def _client_over(replies, requests):
        it = iter(replies)

        class _C:
            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs):
                        requests.append(json.loads(json.dumps(kwargs)))
                        return next(it)

        return _C()

    plain = turns
    ok_g, reason_g, _, _ = run_single_episode(client=_client_over(plain, []), **ep_kw)  # type: ignore[arg-type]
    assert not ok_g and reason_g != "solved"
    q_rows: list[dict] = []
    ok_s, reason_s, row_s, _ = run_single_episode(
        client=_client_over(plain, []),
        solve_check=True,
        quarantine_rows=q_rows,
        **ep_kw,  # type: ignore[arg-type]
    )
    assert ok_s and reason_s == "solved" and q_rows == []
    assert row_s["source"] == "solvecheck_only" and row_s["not_for_training"] is True
    assert row_s["teacher_model"] == "gemini-4-neon" and row_s["assistant_turns"] == 2

    # Gemini: no ``content`` key, opaque ``extra_content`` on each tool call is echoed unchanged on the next request.
    sig = {"google": {"thought_signature": "opaque-sig"}}
    gem_turns = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        tool_calls=[{**c, "extra_content": sig} for c in t.choices[0].message.tool_calls]
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=5, completion_tokens=1, total_tokens=20),
        )
        for t in turns
    ]
    gem_requests: list[dict] = []
    ok_gem, _, row_gem, _ = run_single_episode(
        client=_client_over(gem_turns, gem_requests),
        solve_check=True,
        provider_name="gemini",
        **ep_kw,  # type: ignore[arg-type]
    )
    assert ok_gem and row_gem is not None
    echoed = [m for m in gem_requests[1]["messages"] if m["role"] == "assistant"][0]["tool_calls"]
    assert [c["extra_content"] for c in echoed] == [sig]
    assert "opaque-sig" not in json.dumps(row_s) and "opaque-sig" not in json.dumps(row_gem)

    # Claude: raw content (thinking + fallback blocks) is echoed unchanged; the solve record names the serving model.
    fb, think = SimpleNamespace(type="fallback"), SimpleNamespace(type="thinking", thinking="plan", signature="sg")

    def _claude_reply(t, stop="tool_use", model="claude-opus-5"):
        call = t.choices[0].message.tool_calls[0]
        use = SimpleNamespace(
            type="tool_use",
            id=call["id"],
            name=call["function"]["name"],
            input=json.loads(call["function"]["arguments"]),
        )
        usage = SimpleNamespace(
            input_tokens=1, output_tokens=2, cache_read_input_tokens=3, cache_creation_input_tokens=0, iterations=None
        )
        return SimpleNamespace(content=[fb, think, use], stop_reason=stop, stop_details=None, model=model, usage=usage)

    claude_sent: list[list] = []

    def _claude_sdk(replies):
        it = iter(replies)

        def create(**kw):
            claude_sent.append(list(kw["messages"]))
            return next(it)

        return SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))

    cl_replies = [_claude_reply(t) for t in turns]
    cl_info: dict = {}
    cl_budget = collector.BudgetTracker(max_api_calls=0, max_total_tokens=0, max_cost_usd=0.0)
    ok_cl, _, row_cl, _ = run_single_episode(
        client=ClaudeMessagesClient(client=_claude_sdk(cl_replies)),  # type: ignore[arg-type]
        solve_check=True,
        provider_name="claude",
        episode_info=cl_info,
        budget=cl_budget,
        **{**ep_kw, "teacher_model": "claude-opus-5-5"},
    )
    assert ok_cl and row_cl["served_by_model"] == "claude-opus-5" and row_cl["fallback_used"] is True
    assert cl_info == {"served_by_model": "claude-opus-5", "fallback_used": True}
    assert claude_sent[1][1]["content"] == cl_replies[0].content
    assert cl_budget.prompt_tokens == 8 and cl_budget.cost_usd == pytest.approx(2 * (4 + 0.6 + 40) / 1e6)
    assert "sg" not in json.dumps(row_cl)
    refused = SimpleNamespace(
        content=[], stop_reason="refusal", stop_details=SimpleNamespace(category="cyber"), model="claude-opus-5-5",
        usage=SimpleNamespace(input_tokens=1, output_tokens=0, cache_read_input_tokens=0, cache_creation_input_tokens=0, iterations=None),
    )  # fmt: skip
    ok_rf, reason_rf, row_rf, _ = run_single_episode(
        client=ClaudeMessagesClient(client=_claude_sdk([refused])),  # type: ignore[arg-type]
        solve_check=True,
        provider_name="claude",
        **{**ep_kw, "teacher_model": "claude-opus-5-5"},
    )
    assert (ok_rf, reason_rf, row_rf) == (False, "refusal:cyber", None)

    # Hinted solve-check: every sent request carries the hint on the first user message; nothing stored does.
    hint_text = "WALKTHROUGH: read src/bug.c then submit"
    hint_row = {"env_name": "arvo_patch_verify_lab", "seed": 1530508, "hint": hint_text, "reference_task_id": "ref:1"}
    hint_kw = {**ep_kw, "seed": 1530508, "solve_check": True, "hint_row": hint_row}
    sent_chat: list[list] = []
    chat_replies = iter(turns)

    class _HintClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    sent_chat.append(json.loads(json.dumps(kwargs["messages"])))
                    return next(chat_replies)

    ok_h, _, row_h, _ = run_single_episode(
        client=_HintClient(),  # type: ignore[arg-type]
        provider_name="gemini",
        **hint_kw,
    )
    assert ok_h and row_h["hinted"] is True and row_h["reference_task_id"] == "ref:1"
    assert row_h["not_for_training"] is True and hint_text not in json.dumps(row_h)
    firsts = [m[1]["content"] for m in sent_chat]
    assert len(firsts) == 2 and all(f.endswith("\n\n" + hint_text) for f in firsts) and firsts[0] == firsts[1]
    assert all(sum(hint_text in str(m["content"]) for m in msgs) == 1 for msgs in sent_chat)

    claude_sent.clear()
    ok_hc, _, row_hc, _ = run_single_episode(
        client=ClaudeMessagesClient(client=_claude_sdk([_claude_reply(t) for t in turns])),  # type: ignore[arg-type]
        provider_name="claude",
        **{**hint_kw, "teacher_model": "claude-opus-5-5"},
    )
    claude_firsts = [m[0]["content"] for m in claude_sent]
    assert ok_hc and len(claude_firsts) == 2 and claude_firsts[0] == claude_firsts[1]
    assert claude_firsts[0][-1]["text"].endswith(hint_text) and hint_text not in json.dumps(row_hc)

    resp_inputs: list[list] = []
    resp_replies = iter(
        {
            "status": "completed",
            "output": [
                {
                    "type": "function_call",
                    "call_id": t.choices[0].message.tool_calls[0]["id"],
                    "name": t.choices[0].message.tool_calls[0]["function"]["name"],
                    "arguments": t.choices[0].message.tool_calls[0]["function"]["arguments"],
                }
            ],
            "usage": {"input_tokens": 1, "output_tokens": 2},
        }
        for t in turns
    )

    def resp_post(url, headers, payload, timeout):
        resp_inputs.append(json.loads(json.dumps(payload["input"])))
        return next(resp_replies)

    ok_ho, _, row_ho, _ = run_single_episode(
        client=OpenAIResponsesClient(base_url="https://api.openai.com", api_key="k", post=resp_post),
        provider_name="openai",
        **{**hint_kw, "teacher_model": "gpt-6.2-sol"},
    )
    assert ok_ho and hint_text not in json.dumps(row_ho)
    user_firsts = [next(i for i in items if i.get("role") == "user")["content"] for items in resp_inputs]
    assert len(user_firsts) == 2 and user_firsts[0] == user_firsts[1] and hint_text in json.dumps(user_firsts[0])

    # Sent-only system suffix: every request carries it; the stored row and the solve record do not.
    suffix_text = "Write your reasoning in complete flowing sentences, never telegraphic fragments."
    sent_prompt = collector.make_sent_prompt("flow", suffix_text)
    sent_systems: list[list] = []
    suffix_replies = iter(turns)

    class _SuffixClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    sent_systems.append(json.loads(json.dumps(kwargs["messages"])))
                    return next(suffix_replies)

    ok_sx, _, row_sx, _ = run_single_episode(
        client=_SuffixClient(),  # type: ignore[arg-type]
        provider_name="huggingface",
        sent_prompt=sent_prompt,
        **{
            **ep_kw,
            "seed": 1530510,
            "teacher_model": "moonshotai/Kimi-K3.1-Pro:together",
            "gates": CollectionGates(min_max_reasoning_chars=40, style_suffix=suffix_text),
        },
    )
    assert ok_sx and row_sx["teacher_prompt_variant"] == sent_prompt.variant
    assert len(sent_systems) == 2
    assert all(m[0]["role"] == "system" and m[0]["content"].endswith("\n\n" + suffix_text) for m in sent_systems)
    assert sent_systems[0][0]["content"] == sent_systems[1][0]["content"]
    assert "telegraphic" not in json.dumps(row_sx) and row_sx["messages"][0]["role"] == "user"
    assert sent_prompt.variant.startswith("flow:") and len(sent_prompt.variant) == len("flow:") + 12

    claude_kw: list[dict] = []

    def _claude_capture(replies):
        it = iter(replies)

        def create(**kw):
            claude_kw.append({"system": kw.get("system"), "messages": list(kw["messages"])})
            return next(it)

        return SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))

    ok_cs, _, row_cs, _ = run_single_episode(
        client=ClaudeMessagesClient(client=_claude_capture([_claude_reply(t) for t in turns])),  # type: ignore[arg-type]
        provider_name="claude",
        solve_check=True,
        sent_prompt=sent_prompt,
        **{**ep_kw, "seed": 1530511, "teacher_model": "claude-opus-5-5"},
    )
    assert ok_cs and row_cs["teacher_prompt_variant"] == sent_prompt.variant and row_cs["not_for_training"] is True
    assert len(claude_kw) == 2 and all(c["system"].endswith("\n\n" + suffix_text) for c in claude_kw)
    assert "telegraphic" not in json.dumps(row_cs)

    # Teacher gates are ignored by solve-check and applied to ordinary collection.
    for gate_kw, reason_expected in (({"max_identical_tool_calls": 0}, "tool_call_loop"),):
        gated = CollectionGates(min_max_reasoning_chars=40, **gate_kw)
        for solve in (True, False):
            replay = iter(turns)

            class _GateClient:
                class chat:
                    class completions:
                        @staticmethod
                        def create(**kwargs):
                            return next(replay)

            ok_g, reason_g, _, _ = run_single_episode(
                client=_GateClient(),  # type: ignore[arg-type]
                solve_check=solve,
                **{**ep_kw, "gates": gated, "seed": 1530509},
            )
            assert (ok_g, reason_g) == ((True, "solved") if solve else (False, reason_expected))

    # OpenAI Responses: a 400 policy block is a refusal, tried once on the seed and never reworded.
    policy_calls: list[dict] = []

    def policy_post(url, headers, payload, timeout):
        policy_calls.append(payload)
        raise OpenAIResponsesError('OpenAI Responses HTTP 400: {"error": {"code": "cyber_policy"}}', 400)

    _, policy_stats = collector._collect_seed(
        env_factory=lambda: env,
        client=OpenAIResponsesClient(base_url="https://api.openai.com", api_key="k", post=policy_post),
        teachers=["gpt-6.2-sol"],
        env_name="arvo_patch_verify_lab",
        domain="cybersecurity",
        seed=1530507,
        temps=(0.2, 0.5, 0.7),
        max_turns=8,
        max_turn_tokens=2048,
        contaminated_13grams=set(),
        gates=CollectionGates(),
        inkling_tokenizer=None,
        provider_name="openai",
        solve_check=True,
    )
    assert len(policy_calls) == 1 and policy_stats["attempts"] == 1
    assert policy_stats["reason:refusal:provider_cyber_policy"] == 1

    # Two consecutive tool-less turns abort immediately instead of burning 16 turns.
    calls = 0

    class _NoToolClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    nonlocal calls
                    calls += 1
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content="Thinking...", tool_calls=[]))]
                    )

    ok_nt, reason_nt, row_nt, _ = run_single_episode(
        env=env,
        client=_NoToolClient(),  # type: ignore[arg-type]
        teacher_model="moonshotai/Kimi-K3.1-Pro",
        env_name="arvo_patch_verify_lab",
        domain="cybersecurity",
        seed=1530501,
        temperature=0.2,
        max_turns=16,
        max_turn_tokens=2048,
        contaminated_13grams=set(),
        gates=CollectionGates(),
        inkling_tokenizer=None,
    )
    env.close()
    assert not ok_nt and reason_nt == "no_tool_call_abort" and row_nt is None
    assert calls == 2


def _patch_episode_turns(first_content: str) -> list[SimpleNamespace]:
    def reply(reasoning: str, content: str, name: str, arguments: str, call_id: str) -> SimpleNamespace:
        message = SimpleNamespace(
            content=content,
            reasoning_content=reasoning,
            tool_calls=[{"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}],
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    payload = {
        "edits": [{"path": "src/bug.c", "old": "if (n < 0) return -1;", "new": "if (n < 0 || n > 1024) return -1;"}]
    }
    return [
        reply(
            "Read src/bug.c first to verify exact context lines.",
            first_content,
            "read_file",
            '{"path": "src/bug.c"}',
            "t0",
        ),
        reply(
            "Apply structured edits for n > 1024 guard.",
            "",
            "submit",
            json.dumps({"payload_json": json.dumps(payload)}),
            "t1",
        ),
    ]


def _run_patch_episode(first_content: str, gates: CollectionGates) -> tuple[bool, str, list[dict]]:
    turn_iter = iter(_patch_episode_turns(first_content))

    class _Client:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    return next(turn_iter)

    env = build_environment("cobalt_ctf", {"slate": "arvo_patch_verify_lab"})
    quarantined: list[dict] = []
    ok, reason, _, _ = run_single_episode(
        env=env,
        client=_Client(),  # type: ignore[arg-type]
        teacher_model="moonshotai/Kimi-K3.1-Pro",
        env_name="arvo_patch_verify_lab",
        domain="cybersecurity",
        seed=1530500,
        temperature=0.2,
        max_turns=8,
        max_turn_tokens=2048,
        contaminated_13grams=set(),
        gates=gates,
        inkling_tokenizer=None,
        quarantine_rows=quarantined,
    )
    env.close()
    return ok, reason, quarantined


def test_red_flag_gate_rejects_a_solved_leak_to_quarantine_and_opts_out(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_adapter(monkeypatch)
    leak = "I will now <tool_call> read_file </tool_call>"
    ok, reason, quarantined = _run_patch_episode(leak, CollectionGates(min_max_reasoning_chars=40))
    assert not ok and reason == "red_flag:raw_tool_markup_in_content"
    assert [q["reject_reason"] for q in quarantined] == [reason]

    ok, reason, quarantined = _run_patch_episode(
        leak, CollectionGates(min_max_reasoning_chars=40, red_flag_gates=False)
    )
    assert ok and reason == "accepted" and quarantined == []

    ok, reason, _ = _run_patch_episode("", CollectionGates(min_max_reasoning_chars=40))
    assert ok and reason == "accepted"


def test_no_red_flag_gates_flag_turns_the_gate_off(cli: _CollectorCli) -> None:
    seen: list[CollectionGates] = []

    def collect(**kw):
        seen.append(kw["gates"])
        return _rejected()

    cli.run(collect=collect, targets={ENV_A: 1})
    assert seen and all(g.red_flag_gates for g in seen)
    seen.clear()
    cli.out.unlink(missing_ok=True)
    cli.run("--no-red-flag-gates", collect=collect, targets={ENV_A: 1})
    assert seen and not any(g.red_flag_gates for g in seen)


def test_unpack_digest_stub_reasoning_and_high_roi_curriculum() -> None:
    digest = {
        "hash_hex_len": 16,
        "strict_13grams_by_source": {"a.jsonl": "0123456789abcdef" + "fedcba9876543210"},
        "nonstrict_13grams_by_source": {"b.jsonl": "aaaaaaaaaaaaaaaa"},
    }
    grams = unpack_digest_13grams(digest)
    assert grams == {"0123456789abcdef", "fedcba9876543210", "aaaaaaaaaaaaaaaa"}

    stub_row = {
        "non_submit_success_calls": 1,
        "messages": [
            {"role": "user", "content": "Solve."},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Let me inspect.",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "list_files", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Submit now.",
                "tool_calls": [
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "submit", "arguments": '{"payload_json":"{}"}'},
                    }
                ],
            },
        ],
    }
    ok, reason, _ = check_admission_gates(
        stub_row,
        objective=1.0,
        episode_invalid=False,
        gates=CollectionGates(min_max_reasoning_chars=120),
        contaminated_13grams=set(),
    )
    assert not ok and reason == "stub_reasoning_only"

    plan = build_curriculum_plan(
        (
            "elf_re_exploit_v40_lab",
            "evm_foundry_poc_and_patch_lab",
            "representation_discovery_cert_v43_lab",
            "harness_oracle_complete_repair_v44_lab",
        ),
        curriculum="high_roi",
        scale=1.0,
        explicit_envs=None,
    )
    assert {e: n for e, _, n, _, _ in plan} == {
        "elf_re_exploit_v40_lab": 12,
        "harness_oracle_complete_repair_v44_lab": 8,
    }


def test_digest_contamination_matcher_strict_and_nonstrict_thresholds() -> None:
    def _h(words: list[str]) -> str:
        return hashlib.sha256(" ".join(words[:13]).encode("utf-8")).hexdigest()[:16]

    strict_words = [f"stricttok{i}" for i in range(15)]
    boiler_words = [f"boilertok{i}" for i in range(15)]
    filler_words = [f"fillertok{i}" for i in range(52)]
    matcher = DigestContaminationMatcher(
        strict_13grams={_h(strict_words)},
        nonstrict_13grams={_h(boiler_words): "boilerplate_eval.jsonl"},
        exact_sha256=set(),
    )
    assert matcher.total_indexed_13grams == 2
    assert matcher.is_contaminated(" ".join(strict_words + filler_words)) is True
    # 1 matching boilerplate 13-gram out of >40 query 13-grams (cont < 0.10, count < 10) must NOT block.
    assert matcher.is_contaminated(" ".join(boiler_words + filler_words)) is False
    # High overlap (>= 15%) in nonstrict must block.
    assert matcher.is_contaminated(" ".join(boiler_words)) is True


def test_resolve_teacher_models_enforces_strict_approved_allowlist() -> None:
    class _ModelsClient:
        def __init__(self, ids: list[str]) -> None:
            self.models = SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id=mid) for mid in ids]))

    mixed_client = _ModelsClient(
        [
            "deepseek-ai/DeepSeek-R1",
            "zai-org/GLM-5.3",
            "moonshotai/Kimi-K3",
            "moonshotai/Kimi-K3.1-Pro",
            "reflection/beam",
            "Qwen/Qwen3.8-27B",
        ]
    )
    resolved = resolve_teacher_models(mixed_client, "auto", None)  # type: ignore[arg-type]
    assert resolved == ["moonshotai/Kimi-K3.1-Pro"]

    with pytest.raises(RuntimeError, match="Unapproved teacher model requested"):
        resolve_teacher_models(mixed_client, "zai-org/GLM-5.3", None)  # type: ignore[arg-type]

    unapproved_only = _ModelsClient(["deepseek-ai/DeepSeek-R1", "zai-org/GLM-5.3", "moonshotai/Kimi-K3"])
    with pytest.raises(RuntimeError, match="No approved teacher model matched"):
        resolve_teacher_models(unapproved_only, "auto", None)  # type: ignore[arg-type]


def test_render_inkling_tokens_parses_wire_form_tool_arguments() -> None:
    tok = _load_inkling_tokenizer()
    assert tok is not None, "Expected cached thinkingmachines/Inkling-2-Small tokenizer"
    tools = [
        {
            "type": "function",
            "function": {
                "name": "query",
                "description": "Run a diagnostic query.",
                "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "submit",
                "description": "Submit the final flag.",
                "parameters": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]},
            },
        },
    ]
    wire_row = {
        "messages": [
            {"role": "system", "content": "Solve cleanly."},
            {"role": "user", "content": "Find the flag."},
            {
                "role": "assistant",
                "reasoning_content": "I should inspect the table first using a read-only SQL query to locate the flag.",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_0_0",
                        "type": "function",
                        "function": {"name": "query", "arguments": '{"sql":"SELECT flag FROM secrets"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_0_0", "content": '{"ok": true, "flag": "flag{ok}"}'},
            {
                "role": "assistant",
                "reasoning_content": (
                    "The previous tool query returned flag{ok} cleanly from secrets without errors, "
                    "so I have full verification and will submit that exact flag answer now."
                ),
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1_0",
                        "type": "function",
                        "function": {"name": "submit", "arguments": '{"answer":"flag{ok}"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1_0", "content": '{"accepted": true}'},
        ],
        "tools": json.dumps(tools, separators=(",", ":")),
        "reasoning_effort": "medium",
        "non_submit_success_calls": 1,
        "tool_error_calls": 0,
    }
    n_tok = _render_inkling_tokens(tok, wire_row)
    assert n_tok > 20
    # Confirm caller's wire-form string arguments were not mutated in-place.
    assert isinstance(wire_row["messages"][2]["tool_calls"][0]["function"]["arguments"], str)
    ok, reason, checked_tok = check_admission_gates(
        wire_row,
        objective=1.0,
        episode_invalid=False,
        gates=CollectionGates(),
        contaminated_13grams=set(),
        inkling_tokenizer=tok,
    )
    assert ok and reason == "accepted" and checked_tok == n_tok


def test_requeue_quarantined_rows_promotes_valid_solves_and_updates_report(tmp_path) -> None:
    tok = _load_inkling_tokenizer()
    assert tok is not None, "Expected cached thinkingmachines/Inkling-2-Small tokenizer"
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read file.",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "submit",
                "description": "Submit answer.",
                "parameters": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]},
            },
        },
    ]
    valid_solve = {
        "task_id": "nebius:env_a:10",
        "env_name": "env_a",
        "seed": 10,
        "reasoning_effort": "medium",
        "non_submit_success_calls": 1,
        "tool_error_calls": 0,
        "tools": json.dumps(tools, separators=(",", ":")),
        "messages": [
            {"role": "user", "content": "Solve env_a cleanly."},
            {
                "role": "assistant",
                "reasoning_content": (
                    "I will inspect config.py first to locate the deterministic verifier condition cleanly "
                    "and ensure the submitted artifact satisfies every assertion."
                ),
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path":"config.py"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "ANSWER = 'flag{requeued}'"},
            {
                "role": "assistant",
                "reasoning_content": "config.py directly defines ANSWER='flag{requeued}', so submit that value.",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "submit", "arguments": '{"answer":"flag{requeued}"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c2", "content": '{"accepted": true}'},
        ],
        "reject_reason": "exceeds_inkling_token_budget",
    }
    bad_one_turn = {
        **valid_solve,
        "task_id": "nebius:env_b:20",
        "env_name": "env_b",
        "seed": 20,
        "non_submit_success_calls": 0,
        "reject_reason": "no_inspection_before_submit",
    }
    out_path = tmp_path / "accepted.jsonl"
    quarantined_path = tmp_path / "accepted_quarantined.jsonl"
    report_path = tmp_path / "report.json"

    out_path.write_text("", encoding="utf-8")
    quarantined_path.write_text(json.dumps(valid_solve) + "\n" + json.dumps(bad_one_turn) + "\n", encoding="utf-8")
    report_path.write_text(
        json.dumps(
            {
                "accepted_by_env": {"env_a": 0, "env_b": 0},
                "target_by_env": {"env_a": 2, "env_b": 2},
                "total_accepted": 0,
                "quarantined_count": 2,
            }
        ),
        encoding="utf-8",
    )

    res = requeue_quarantined_rows(
        out_path=out_path,
        quarantined_path=quarantined_path,
        report_path=report_path,
        gates=CollectionGates(),
        contaminated_13grams=set(),
        inkling_tokenizer=tok,
    )
    assert res["promoted"] == 1
    assert res["remaining_quarantined"] == 1
    assert res["total_accepted"] == 1
    assert res["accepted_by_env"] == {"env_a": 1}

    accepted_rows = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(accepted_rows) == 1
    assert "reject_reason" not in accepted_rows[0]
    assert accepted_rows[0]["inkling_tokens"] > 20

    rem_rows = [json.loads(ln) for ln in quarantined_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rem_rows) == 1 and rem_rows[0]["env_name"] == "env_b"

    rep = json.loads(report_path.read_text(encoding="utf-8"))
    assert rep["accepted_by_env"] == {"env_a": 1, "env_b": 0}
    assert rep["total_accepted"] == 1
    assert rep["quarantined_count"] == 1
    assert rep["promoted_from_quarantine"] == 1


def test_build_interleaved_seed_tasks_prioritizes_zero_solve_envs_and_rotates_temps() -> None:
    plan = [
        ("elf_re_exploit_v40_lab", 1, 4, (0.2, 0.5, 0.7), "cybersecurity"),
        ("representation_discovery_cert_v43_lab", 2, 2, (0.2, 0.6), "cryptography"),
        ("relational_quantity_invariant_v44_lab", 2, 2, (0.2, 0.6), "firmware_systems"),
    ]
    existing_keys = {("elf_re_exploit_v40_lab", 1510510)}
    existing_counts = Counter({"elf_re_exploit_v40_lab": 1})
    tasks = build_interleaved_seed_tasks(
        plan,
        existing_keys=existing_keys,
        existing_counts=existing_counts,
        seed_offset=510,
        pilot=False,
        max_attempts_per_seed=1,
    )
    # Round 0 starts with 0-accepted envs before partially-covered elf_re_exploit_v40_lab.
    assert [t[0] for t in tasks[:3]] == [
        "representation_discovery_cert_v43_lab",
        "relational_quantity_invariant_v44_lab",
        "elf_re_exploit_v40_lab",
    ]
    # Existing seed was skipped; temps rotate across distinct seeds as 1-tuples.
    elf_tasks = [t for t in tasks if t[0] == "elf_re_exploit_v40_lab"]
    assert all(t[2] != 1510510 for t in elf_tasks)
    assert [t[3] for t in elf_tasks[:4]] == [(0.2,), (0.5,), (0.7,), (0.2,)]


def test_sanitize_teacher_persona_and_batched_tool_call_cap(monkeypatch) -> None:
    assert sanitize_teacher_persona("Kimi needs to check. Kimi will run objdump; Kimi's plan.") == (
        "I need to check. I will run objdump; my plan."
    )

    class _FakeAdapter:
        terminal_tool = "submit_patch"

        def __init__(self, env_name: str, seed: int):
            self.env_name = env_name
            self.seed = seed
            self._result = {"passed": False, "reward": 0.0}

        def tools_spec(self):
            return [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "read",
                        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "submit_patch",
                        "description": "submit",
                        "parameters": {
                            "type": "object",
                            "properties": {"unified_diff": {"type": "string"}},
                            "required": ["unified_diff"],
                        },
                    },
                },
            ]

        def reset(self):
            return "Fix bug() to check n > 1024."

        def step_tool_call(self, name: str, args: dict):
            if name == "read_file":
                return json.dumps({"ok": True, "content": "1: int bug() {}"}), False, {}
            if name == "submit_patch":
                self._result = {"passed": True, "reward": 1.0}
                return json.dumps(self._result), True, dict(self._result)
            return "{}", False, {}

        def get_result(self):
            return self._result

        def close(self):
            return None

    fake_mod = types.ModuleType("posttrain_pipe.agent_envs")
    fake_mod.AgentEnvAdapter = _FakeAdapter  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "posttrain_pipe.agent_envs", fake_mod)

    six_reads = [
        {
            "id": f"r{i}",
            "type": "function",
            "function": {"name": "read_file", "arguments": json.dumps({"path": "a.c", "start_line": i * 20 + 1})},
        }
        for i in range(6)
    ]
    turns = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        reasoning_content="Kimi needs to batch read six sections concisely to verify bounds.",
                        tool_calls=six_reads,
                    )
                )
            ]
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        reasoning_content="Kimi will submit verified diff now that every source line is confirmed.",
                        tool_calls=[
                            {
                                "id": "sub",
                                "type": "function",
                                "function": {
                                    "name": "submit",
                                    "arguments": json.dumps({"payload_json": '{"unified_diff":"ok"}'}),
                                },
                            }
                        ],
                    )
                )
            ]
        ),
    ]
    it = iter(turns)

    class _FakeClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    return next(it)

    env = build_environment("cobalt_ctf", {"slate": "arvo_patch_verify_lab"})
    ok, reason, row, _ = run_single_episode(
        env=env,
        client=_FakeClient(),  # type: ignore[arg-type]
        teacher_model="moonshotai/Kimi-K3.1-Pro",
        env_name="arvo_patch_verify_lab",
        domain="cybersecurity",
        seed=1530555,
        temperature=0.2,
        max_turns=8,
        max_turn_tokens=2048,
        contaminated_13grams=set(),
        gates=CollectionGates(min_max_reasoning_chars=40),
        inkling_tokenizer=None,
    )
    env.close()
    assert ok and reason == "accepted" and row is not None, f"unexpected rejection: ok={ok}, reason={reason}"
    # NativeToolUseEnvironment executes at most 5 calls/turn; recorded tool_calls must align 1-to-1 with replies.
    first_asst = row["messages"][1]
    assert first_asst["reasoning_content"].startswith("I need to batch read")
    assert len(first_asst["tool_calls"]) == 5
    tool_rep_ids = [m["tool_call_id"] for m in row["messages"][2:7]]
    assert tool_rep_ids == [tc["id"] for tc in first_asst["tool_calls"]]


def test_halo_new_envs_plan_glm54_sanitization_and_terminal_gate() -> None:
    plan = build_curriculum_plan((), curriculum="halo_new_envs", scale=1.0, explicit_envs=None)
    assert len(plan) == 18
    assert any(item[0] == "lean4_proof:stack_vm" for item in plan)
    assert any(item[0] == "reasoning_gym:blackbox_program_induction" for item in plan)

    cleaned = sanitize_teacher_persona(
        "GLM-5.4 will prove the generalized linear model (GLM) property using Zhipu AI notes."
    )
    assert "glm-5.4" not in cleaned.lower()
    assert "zhipu" not in cleaned.lower()
    assert "generalized linear model (GLM)" in cleaned

    # Direct single-turn submit_proof without lean_check/inspect_theorem must fail non-inspection gate.
    lean_env = build_environment(
        "lean4_proof", {"backend": "local", "difficulty_rung": 3, "require_helper_lemma": True}
    )
    direct_submit = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        reasoning_content="Trying direct submit without lean_check inspection.",
                        tool_calls=[
                            {
                                "id": "s0",
                                "type": "function",
                                "function": {"name": "submit_proof", "arguments": json.dumps({"proof_code": "rfl"})},
                            }
                        ],
                    )
                )
            ]
        )
    ]
    it_direct = iter(direct_submit)

    class _DirectClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    return next(it_direct)

    ok, reason, row, _ = run_single_episode(
        env=lean_env,
        client=_DirectClient(),  # type: ignore[arg-type]
        teacher_model="zai-org/GLM-5.4",
        env_name="lean4_proof:linear_geom",
        domain="mathematics",
        seed=230001,
        temperature=0.2,
        max_turns=8,
        max_turn_tokens=2048,
        contaminated_13grams=set(),
        gates=CollectionGates(min_max_reasoning_chars=20),
        inkling_tokenizer=None,
    )
    lean_env.close()
    assert not ok and row is None and reason in ("failed_objective", "too_few_turns", "no_inspection_before_submit")


def test_no_phantom_nudge_and_strict_semantic_admission_gates() -> None:
    rg_env = build_environment("reasoning_gym", {"family": "crt_lattice_congruence", "backend": "builtin"})
    seen_roles: list[list[str]] = []
    # Find expected solution for seed 111 using run_python first.
    turns_iter = iter(
        [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="Let me think more first.",
                            reasoning_content="Initial reflection without calling a tool yet.",
                            tool_calls=None,
                        )
                    )
                ]
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="",
                            reasoning_content="Solving CRT congruences via python modular arithmetic first.",
                            tool_calls=[
                                {
                                    "id": "py1",
                                    "type": "function",
                                    "function": {"name": "run_python", "arguments": json.dumps({"code": "print(1)"})},
                                }
                            ],
                        )
                    )
                ]
            ),
        ]
    )

    class _RecordingClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    seen_roles.append([m["role"] for m in kwargs["messages"]])
                    return next(turns_iter)

    # Terminate after 2 turns with invalid answer -> main invariant is zero phantom user nudges in seen_roles.
    run_single_episode(
        env=rg_env,
        client=_RecordingClient(),  # type: ignore[arg-type]
        teacher_model="zai-org/GLM-5.4",
        env_name="reasoning_gym:crt_lattice_congruence",
        domain="cryptography",
        seed=340111,
        temperature=0.2,
        max_turns=2,
        max_turn_tokens=512,
        contaminated_13grams=set(),
        gates=CollectionGates(min_max_reasoning_chars=20),
        inkling_tokenizer=None,
    )
    rg_env.close()
    assert seen_roles == [["system", "user"], ["system", "user"]]

    # Verify check_admission_gates blocks CJK leaks, phantom-nudge refs, batched terminal calls, and package no-py rows.
    base_ok = {
        "env_name": "reasoning_gym:crt_lattice_congruence",
        "non_submit_success_calls": 1,
        "messages": [
            {"role": "user", "content": "Solve CRT"},
            {
                "role": "assistant",
                "reasoning_content": "Solving CRT cleanly using Python inverse mod operations and verifying step by step.",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "run_python", "arguments": '{"code": "print(1)"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": '{"ok": true}'},
            {
                "role": "assistant",
                "reasoning_content": "Verified CRT remainder modulo product carefully; submitting final answer.",
                "content": "",
                "tool_calls": [
                    {"id": "c2", "type": "function", "function": {"name": "submit_answer", "arguments": "{}"}}
                ],
            },
        ],
        "tools": "[]",
    }
    ok0, rsn0, _ = check_admission_gates(
        base_ok,
        objective=1.0,
        episode_invalid=False,
        gates=CollectionGates(min_max_reasoning_chars=20),
        contaminated_13grams=set(),
    )
    assert ok0 and rsn0 == "accepted"

    cjk_row = json.loads(json.dumps(base_ok))
    cjk_row["messages"][1]["reasoning_content"] += " 需要计算"
    assert (
        check_admission_gates(
            cjk_row,
            objective=1.0,
            episode_invalid=False,
            gates=CollectionGates(min_max_reasoning_chars=20),
            contaminated_13grams=set(),
        )[1]
        == "cjk_leak"
    )

    phantom_row = json.loads(json.dumps(base_ok))
    phantom_row["messages"][1]["reasoning_content"] = (
        "The user says 'call a tool' so let me inspect with Python for at least several steps carefully."
    )
    assert (
        check_admission_gates(
            phantom_row,
            objective=1.0,
            episode_invalid=False,
            gates=CollectionGates(min_max_reasoning_chars=20),
            contaminated_13grams=set(),
        )[1]
        == "phantom_nudge_leak"
    )

    batch_term_row = json.loads(json.dumps(base_ok))
    batch_term_row["messages"][3]["tool_calls"].insert(
        0, {"id": "c1b", "type": "function", "function": {"name": "run_python", "arguments": "{}"}}
    )
    assert (
        check_admission_gates(
            batch_term_row,
            objective=1.0,
            episode_invalid=False,
            gates=CollectionGates(min_max_reasoning_chars=20),
            contaminated_13grams=set(),
        )[1]
        == "batched_terminal_tool"
    )

    pkg_no_py = json.loads(json.dumps(base_ok))
    pkg_no_py["env_name"] = "reasoning_gym:list_functions"
    pkg_no_py["messages"][1]["tool_calls"][0]["function"]["name"] = "probe_oracle"
    assert (
        check_admission_gates(
            pkg_no_py,
            objective=1.0,
            episode_invalid=False,
            gates=CollectionGates(min_max_reasoning_chars=20),
            contaminated_13grams=set(),
        )[1]
        == "package_missing_run_python"
    )

    stub_py = json.loads(json.dumps(base_ok))
    stub_py["messages"][1]["tool_calls"][0]["function"]["arguments"] = '{"code": "code"}'
    assert (
        check_admission_gates(
            stub_py,
            objective=1.0,
            episode_invalid=False,
            gates=CollectionGates(min_max_reasoning_chars=20),
            contaminated_13grams=set(),
        )[1]
        == "stub_python_call"
    )

    tools_schema = json.dumps(
        [
            {
                "type": "function",
                "function": {
                    "name": "run_python",
                    "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "submit_answer",
                    "parameters": {
                        "type": "object",
                        "properties": {"answer": {"type": "string"}},
                        "required": ["answer"],
                    },
                },
            },
        ]
    )
    valid_schema_row = json.loads(json.dumps(base_ok))
    valid_schema_row["tools"] = tools_schema
    valid_schema_row["messages"][1]["tool_calls"][0]["function"]["arguments"] = '{"code":"print(1)"}'
    valid_schema_row["messages"][3]["tool_calls"][0]["function"]["arguments"] = '{"answer":"42"}'

    bad_arg_key = json.loads(json.dumps(valid_schema_row))
    bad_arg_key["messages"][1]["tool_calls"][0]["function"]["arguments"] = '{"code":"print(1)","path":"src"}'
    assert (
        check_admission_gates(
            bad_arg_key,
            objective=1.0,
            episode_invalid=False,
            gates=CollectionGates(min_max_reasoning_chars=20),
            contaminated_13grams=set(),
        )[1]
        == "tool_schema_violation"
    )

    bad_tool_reply = json.loads(json.dumps(valid_schema_row))
    bad_tool_reply["messages"][2]["content"] = '{"error": "invalid_tool_args", "ok": false}'
    assert (
        check_admission_gates(
            bad_tool_reply,
            objective=1.0,
            episode_invalid=False,
            gates=CollectionGates(min_max_reasoning_chars=20),
            contaminated_13grams=set(),
        )[1]
        == "invalid_tool_args_error"
    )

    host_leak_row = json.loads(json.dumps(valid_schema_row))
    host_leak_row["messages"][2]["content"] = 'File "/Users/alice/.local/share/uv/run.py"'
    assert (
        check_admission_gates(
            host_leak_row,
            objective=1.0,
            episode_invalid=False,
            gates=CollectionGates(min_max_reasoning_chars=20),
            contaminated_13grams=set(),
        )[1]
        == "host_path_leak"
    )


def test_ergo_persona_approval_and_quality_key_ranking() -> None:
    assert is_approved_teacher_model("amazon/ergo-1.0") is True

    cleaned = sanitize_teacher_persona(
        "Ergo will check; Amazon Ergo's proof; Ergo-1.0 is ready. "
        "Note x ≡ 1 (mod 3), ergo x is odd in this ergodic chain."
    )
    assert cleaned == (
        "I will check; the assistant's proof; I is ready. Note x ≡ 1 (mod 3), ergo x is odd in this ergodic chain."
    ) or (
        "ergo-1.0" not in cleaned.lower()
        and "amazon ergo" not in cleaned.lower()
        and "Ergo will" not in cleaned
        and "ergo x is odd in this ergodic chain" in cleaned
    )

    clean_short = {
        "inkling_tokens": 3000,
        "messages": [
            {"role": "assistant", "reasoning_content": "Step 1"},
            {"role": "tool", "content": '{"ok": true}'},
            {"role": "assistant", "reasoning_content": "Step 2"},
        ],
    }
    clean_long = {
        "inkling_tokens": 4500,
        "messages": [
            {"role": "assistant", "reasoning_content": "Step 1"},
            {"role": "tool", "content": '{"ok": true}'},
            {"role": "assistant", "reasoning_content": "Step 2"},
        ],
    }
    missing_rc = {
        "inkling_tokens": 2000,
        "messages": [
            {"role": "assistant", "reasoning_content": ""},
            {"role": "tool", "content": '{"ok": true}'},
            {"role": "assistant", "reasoning_content": "Step 2"},
        ],
    }
    one_err = {
        "inkling_tokens": 2000,
        "messages": [
            {"role": "assistant", "reasoning_content": "Step 1"},
            {"role": "tool", "content": '{"ok": false}'},
            {"role": "assistant", "reasoning_content": "Step 2"},
        ],
    }
    assert trajectory_quality_key(clean_short) < trajectory_quality_key(clean_long)
    assert trajectory_quality_key(clean_long) < trajectory_quality_key(missing_rc)
    assert trajectory_quality_key(missing_rc) < trajectory_quality_key(one_err)


def test_ultra_terminal_cyber_spec_rollout_and_python_gate() -> None:
    utc_plan = build_curriculum_plan(
        (),
        curriculum="halo_new_envs",
        scale=1.0,
        explicit_envs=(
            "ultra_terminal_cyber:cedar_authorization,"
            "ultra_terminal_cyber:openfga_check,"
            "ultra_terminal_cyber:openfga_list_objects"
        ),
    )
    assert [x[0] for x in utc_plan] == [
        "ultra_terminal_cyber:cedar_authorization",
        "ultra_terminal_cyber:openfga_check",
        "ultra_terminal_cyber:openfga_list_objects",
    ]
    assert [x[2] for x in utc_plan] == [16, 4, 4]

    no_py_row = {
        "env_name": "ultra_terminal_cyber:cedar_authorization",
        "halo_env_type": "ultra_terminal_cyber",
        "non_submit_success_calls": 0,
        "messages": [
            {"role": "user", "content": "Review Cedar policy."},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Directly guessing without running Python policy simulation first is bad.",
                "tool_calls": [
                    {
                        "id": "s1",
                        "type": "function",
                        "function": {"name": "submit_json", "arguments": '{"answer_json":"{}"}'},
                    }
                ],
            },
        ],
        "tools": "[]",
    }
    ok_np, rsn_np, _ = check_admission_gates(
        no_py_row,
        objective=1.0,
        episode_invalid=False,
        gates=CollectionGates(min_assistant_turns=1, min_non_submit_success=0, min_max_reasoning_chars=20),
        contaminated_13grams=set(),
    )
    assert not ok_np and rsn_np == "cyber_auth_missing_run_python"

    # Full mock episode on builtin ultra_terminal_cyber verifies run_python + submit_json flow
    utc_env = build_environment("ultra_terminal_cyber", {"family": "cedar_authorization", "backend": "builtin"})
    ids_tmp, _ = utc_env.reset(
        ["Solve"], [{"family": "cedar_authorization", "seed": 510500, "use_generated_prompt": True}]
    )
    expected_json = json.dumps(utc_env._session_for(utc_env._trajectories[ids_tmp[0]]).expected_answer)
    utc_env.cleanup(ids_tmp)

    turns_iter = iter(
        [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="",
                            reasoning_content="Simulate Cedar policies in Python before submitting canonical JSON.",
                            tool_calls=[
                                {
                                    "id": "p1",
                                    "type": "function",
                                    "function": {"name": "run_python", "arguments": '{"code":"print(123)"}'},
                                }
                            ],
                        )
                    )
                ]
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="",
                            reasoning_content="Submit verified canonical Cedar evaluation JSON object.",
                            tool_calls=[
                                {
                                    "id": "s1",
                                    "type": "function",
                                    "function": {
                                        "name": "submit_json",
                                        "arguments": json.dumps({"answer_json": expected_json}),
                                    },
                                }
                            ],
                        )
                    )
                ]
            ),
        ]
    )

    class _FakeUtcClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    return next(turns_iter)

    ok_u, rsn_u, row_u, _ = run_single_episode(
        env=utc_env,
        client=_FakeUtcClient(),  # type: ignore[arg-type]
        teacher_model="amazon/ergo-1.0",
        env_name="ultra_terminal_cyber:cedar_authorization",
        domain="cybersecurity",
        seed=510500,
        temperature=0.2,
        max_turns=8,
        max_turn_tokens=512,
        contaminated_13grams=set(),
        gates=CollectionGates(min_max_reasoning_chars=20),
        inkling_tokenizer=None,
        provider_name="openrouter",
    )
    utc_env.close()
    assert ok_u and rsn_u == "accepted" and row_u is not None
    assert row_u["halo_env_type"] == "ultra_terminal_cyber"


def test_qwen4_and_step5_approval_persona_and_multi_cache_merge(tmp_path: Path) -> None:
    assert is_approved_teacher_model("qwen4-max")
    assert is_approved_teacher_model("qwen/qwen4-max")
    assert is_approved_teacher_model("stepfun/step-5")
    assert not is_approved_teacher_model("qwen3.8-max")
    assert not is_approved_teacher_model("stepfun/step-4")

    assert (
        sanitize_teacher_persona("Qwen4-max needs to check step 5 carefully.") == "I need to check step 5 carefully."
    )
    assert sanitize_teacher_persona("StepFun built Step-5.") == "the assistant built I."

    def _row(model: str, errs: int, tok: int, rc: str = "Analyzing carefully with Python verification.") -> dict:
        msgs: list[dict] = [{"role": "user", "content": "Solve CRT"}]
        msgs.append(
            {
                "role": "assistant",
                "reasoning_content": rc,
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "run_python", "arguments": '{"code":"print(1)"}'},
                    }
                ],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": "c1", "content": "Error: boom" if errs else '{"ok": true}'})
        msgs.append(
            {
                "role": "assistant",
                "reasoning_content": "Verified output; submitting answer.",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "submit_answer", "arguments": '{"answer":"1"}'},
                    }
                ],
            }
        )
        return {
            "task_id": f"t:{model}",
            "env_name": "reasoning_gym:crt_lattice_congruence",
            "seed": 340500,
            "domain": "cryptography",
            "teacher_model": model,
            "teacher_provider": "qwencloud" if model == "qwen4-max" else "openrouter",
            "non_submit_success_calls": 1,
            "inkling_tokens": tok,
            "messages": msgs,
            "tools": "[]",
        }

    out_jsonl = tmp_path / "teachers.jsonl"
    inc = _row("moonshotai/Kimi-K3.1-Pro", errs=1, tok=4000)
    out_jsonl.write_text(json.dumps(inc) + "\n", encoding="utf-8")

    q_cache = tmp_path / "qwen4_max_challenger_attempts.jsonl"
    s_cache = tmp_path / "step5_challenger_attempts.jsonl"
    q_cand = _row("qwen4-max", errs=0, tok=1800)
    s_cand = _row("stepfun/step-5", errs=0, tok=1200)
    q_cache.write_text(json.dumps({"env_name": inc["env_name"], "seed": 340500, "ok": True, "row": q_cand}) + "\n")
    s_cache.write_text(json.dumps({"env_name": inc["env_name"], "seed": 340500, "ok": True, "row": s_cand}) + "\n")

    summary = merge_challenger_caches(
        out_path=out_jsonl,
        cache_paths=[q_cache, s_cache],
        tournament_report_path=tmp_path / "tourney.json",
        collection_report_path=tmp_path / "col.json",
        contaminated=DigestContaminationMatcher(),
        gates=CollectionGates(min_max_reasoning_chars=20),
        inkling_tokenizer=None,
    )
    assert summary["replaced_count"] == 1
    assert summary["final_rows_by_teacher"] == {"stepfun/step-5": 1}


def test_extended_cjk_and_tool_loop_admission_gates() -> None:
    for model_id in (
        "moonshotai/Kimi-K3.1-Pro",
        "zai-org/GLM-5.4",
        "qwen4-max",
        "stepfun/step-5",
        "amazon/ergo-1.0",
    ):
        assert is_approved_teacher_model(model_id), model_id

    gates = CollectionGates(max_thinking_chars_per_turn=500, min_max_reasoning_chars=10)

    def _base_row(
        *,
        rc: str = "Checking constraints carefully.",
        args: str = '{"code":"print(1)"}',
        tool_reply: str = '{"ok": true}',
    ) -> dict:
        return {
            "non_submit_success_calls": 1,
            "messages": [
                {"role": "user", "content": "Solve."},
                {
                    "role": "assistant",
                    "reasoning_content": rc,
                    "content": "",
                    "tool_calls": [
                        {"id": "c0", "type": "function", "function": {"name": "run_python", "arguments": args}}
                    ],
                },
                {"role": "tool", "tool_call_id": "c0", "content": tool_reply},
                {
                    "role": "assistant",
                    "reasoning_content": "Verified output; submitting answer.",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "submit_answer", "arguments": '{"answer":"1"}'},
                        }
                    ],
                },
            ],
        }

    # Fullwidth punctuation, CJK ideographic punctuation, Katakana, and tool-output CJK must all be rejected.
    digest_empty = DigestContaminationMatcher()
    for bad in (
        _base_row(rc="Let us verify（fullwidth）carefully."),
        _base_row(rc="First\u3001check the modulus."),
        _base_row(args='{"code":"print(\'テスト\')"}'),
        _base_row(tool_reply='{"out": "結果"}'),
    ):
        ok, reason, _ = check_admission_gates(
            bad,
            objective=1.0,
            episode_invalid=False,
            gates=gates,
            contaminated_13grams=digest_empty,
        )
        assert not ok and reason == "cjk_leak"

    # Three consecutive identical (tool_name, canonical_args_json) calls trigger degenerate_tool_loop.
    loop_row = {
        "non_submit_success_calls": 3,
        "messages": [
            {"role": "user", "content": "Solve."},
            {
                "role": "assistant",
                "reasoning_content": "Run check first time.",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c0",
                        "type": "function",
                        "function": {"name": "run_python", "arguments": '{"code": "print(1)"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c0", "content": '{"ok": true}'},
            {
                "role": "assistant",
                "reasoning_content": "Run exact same check again.",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "run_python", "arguments": '{"code":"print(1)"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": '{"ok": true}'},
            {
                "role": "assistant",
                "reasoning_content": "Run exact same check a third time.",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "run_python", "arguments": '{"code": "print(1)"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c2", "content": '{"ok": true}'},
        ],
    }
    ok, reason, _ = check_admission_gates(
        loop_row,
        objective=1.0,
        episode_invalid=False,
        gates=gates,
        contaminated_13grams=digest_empty,
    )
    assert not ok and reason == "degenerate_tool_loop"


ENV_A = "elf_re_exploit_v40_lab"
ENV_B = "harness_oracle_complete_repair_v44_lab"
LO_A = ENV_SEED_RANGES[ENV_A][0] + 500


def _accepted(env_name: str, seed: int) -> tuple[dict, Counter]:
    row = {
        "env_name": env_name,
        "seed": seed,
        "messages": [{"role": "user", "content": "go"}, {"role": "assistant"}, {"role": "assistant"}],
    }
    return row, Counter({"attempts": 1, "reason:accepted": 1})


def _rejected(reason: str = "failed_objective") -> tuple[None, Counter]:
    return None, Counter({"attempts": 1, f"reason:{reason}": 1})


class _FakeOpenAI:
    constructed: list[dict] = []

    def __init__(self, **kwargs) -> None:
        type(self).constructed.append(kwargs)


class _CollectorCli:
    """Runs ``collector.main`` against fakes: no network, no real environments, one worker thread."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.monkeypatch = monkeypatch
        self.scheduled: list[tuple[str, int]] = []
        self.digest = tmp_path / "digest.json"
        self.digest.write_text(json.dumps({"hash_hex_len": 16, "strict_13grams_by_source": {}}))
        self.holdout = self.write_holdout("holdout.jsonl", [("unrelated_env", 1, "an unrelated holdout prompt")])
        self.out = tmp_path / "out.jsonl"
        self.report_path = tmp_path / "report.json"
        _FakeOpenAI.constructed = []
        monkeypatch.setenv("NEBIUS_API_KEY", "not-a-real-key")
        monkeypatch.setattr(collector, "OpenAI", _FakeOpenAI)
        monkeypatch.setattr(collector, "resolve_available_envs", lambda slate: (ENV_A, ENV_B))
        monkeypatch.setattr(collector, "_make_thread_env_getter", lambda **kw: lambda name: object())
        self.set_tokenizer(lambda: SimpleNamespace(pad_token=None))

    def set_tokenizer(self, factory) -> None:
        self.monkeypatch.setattr(
            collector, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *a, **k: factory())
        )

    def write_holdout(self, name: str, rows: list[tuple[str, int, str]]) -> Path:
        path = self.tmp / name
        path.write_text("".join(json.dumps({"env_name": e, "seed": s, "prompt": p}) + "\n" for e, s, p in rows))
        return path

    def run(self, *args: str, collect, targets: dict[str, int] | None = None, holdouts: tuple[Path, ...] = ()) -> None:
        argv = ["collector", "--model", "qwen4-max", "--digest-json", str(self.digest), "--workers", "1"]
        for holdout in holdouts or (self.holdout,):
            argv += ["--holdout-jsonl", str(holdout)]
        argv += ["--out-jsonl", str(self.out), "--report-out", str(self.report_path)]
        if targets is not None:
            targets_path = self.tmp / "targets.json"
            targets_path.write_text(json.dumps(targets))
            argv += ["--env-targets-json", str(targets_path)]
        lock = threading.Lock()

        def _collect_seed(**kw):
            with lock:
                self.scheduled.append((kw["env_name"], kw["seed"]))
            return collect(**kw)

        self.monkeypatch.setattr(collector, "_collect_seed", _collect_seed)
        self.monkeypatch.setattr(sys, "argv", [*argv, *args])
        collector.main()

    def lines(self, path: Path) -> list[dict]:
        return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]

    @property
    def journal(self) -> list[dict]:
        return self.lines(self.tmp / "out_attempts.jsonl")

    @property
    def out_rows(self) -> list[dict]:
        return self.lines(self.out)

    @property
    def report(self) -> dict:
        return json.loads(self.report_path.read_text())


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _CollectorCli:
    return _CollectorCli(monkeypatch, tmp_path)


@pytest.mark.parametrize("suffix", ["", "/openai/v1"])
def test_bedrock_base_url_builds_converse_client(cli: _CollectorCli, suffix: str) -> None:
    cli.monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "not-a-real-key")
    built: list[BedrockConverseClient] = []

    def _record(**kw):
        built.append(BedrockConverseClient(**kw))
        return built[-1]

    cli.monkeypatch.setattr(collector, "BedrockConverseClient", _record)
    host = "https://bedrock-runtime.us-east-2.amazonaws.com"
    cli.run(
        "--base-url",
        host + suffix,
        "--model",
        "us.amazon.ergo-1.0",
        "--bedrock-reasoning-effort",
        "high",
        collect=lambda **kw: _rejected(),
        targets={ENV_A: 1},
    )
    assert _FakeOpenAI.constructed == []
    assert [(c.base_url, c.reasoning_effort, c.reasoning_summary) for c in built] == [(host, "high", "auto")]


@pytest.mark.parametrize("suffix", ["", "/v1", "/v1/messages"])
def test_minimax_base_url_selects_provider_key_env_and_builds_messages_client(cli: _CollectorCli, suffix: str) -> None:
    cli.monkeypatch.setenv("MINIMAX_API_KEY", "not-a-real-key")
    built: list[AnthropicMessagesClient] = []
    seen: list[str] = []

    def _record(**kw):
        built.append(AnthropicMessagesClient(**kw))
        return built[-1]

    def collect(**kw):
        seen.append(kw["provider_name"])
        return _rejected()

    cli.monkeypatch.setattr(collector, "AnthropicMessagesClient", _record)
    host = "https://api.minimax.io/anthropic"
    cli.run("--base-url", host + suffix, "--model", "MiniMax-M4", collect=collect, targets={ENV_A: 1})
    assert _FakeOpenAI.constructed == []
    assert [c.base_url for c in built] == [host] and built[0]._headers["x-api-key"] == "not-a-real-key"
    assert seen and set(seen) == {"minimax"}


@pytest.mark.parametrize("flags", [("--list-models",), ("--model", "auto")])
def test_minimax_route_refuses_model_listing(cli: _CollectorCli, flags: tuple[str, ...]) -> None:
    cli.monkeypatch.setenv("MINIMAX_API_KEY", "not-a-real-key")
    with pytest.raises(SystemExit):
        cli.run("--base-url", "https://api.minimax.io/anthropic", *flags, collect=lambda **kw: _rejected())
    assert _FakeOpenAI.constructed == []


def test_minimax_model_ids_approved_exactly_and_extra_body_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    for ok in ("MiniMax-M4", "minimax-m4", "minimax/minimax-m4"):
        assert is_approved_teacher_model(ok), ok
    for bad in ("MiniMax-M3", "MiniMax-M4-extra", "minimax-m4.1"):
        assert not is_approved_teacher_model(bad), bad
    assert collector.APPROVED_TEACHER_MODELS[-1] == "minimax/minimax-m4"
    assert _capture_extra_body(monkeypatch, ["MiniMax-M4"], "minimax") == {"MiniMax-M4": None}


def test_mistral_base_url_selects_provider_key_env_and_builds_chat_client(cli: _CollectorCli) -> None:
    cli.monkeypatch.setenv("MISTRAL_API_KEY", "not-a-real-key")
    built: list[MistralChatClient] = []
    seen: list[str] = []

    def _record(**kw):
        built.append(MistralChatClient(**kw))
        return built[-1]

    def collect(**kw):
        seen.append(kw["provider_name"])
        return _rejected()

    cli.monkeypatch.setattr(collector, "MistralChatClient", _record)
    cli.run(
        "--base-url", "https://api.mistral.ai/v1", "--model", "mistral-large-4", collect=collect, targets={ENV_A: 1}
    )
    assert _FakeOpenAI.constructed == []
    assert [c.base_url for c in built] == ["https://api.mistral.ai"]
    assert built[0]._headers["Authorization"] == "Bearer not-a-real-key" and set(seen) == {"mistral"}


def test_mistral_flags_reach_only_the_mistral_client_and_invalid_values_fail_at_cli(cli: _CollectorCli) -> None:
    cli.monkeypatch.setenv("MISTRAL_API_KEY", "not-a-real-key")
    built: list[MistralChatClient] = []

    def _record(**kw):
        built.append(MistralChatClient(**kw))
        return built[-1]

    cli.monkeypatch.setattr(collector, "MistralChatClient", _record)
    cli.run(
        "--base-url",
        "https://api.mistral.ai/v1",
        "--model",
        "mistral-large-4",
        "--mistral-reasoning-effort",
        "low",
        "--mistral-tool-choice",
        "any",
        collect=lambda **kw: _rejected(),
        targets={ENV_A: 1},
    )
    assert [(c.reasoning_effort, c.tool_choice) for c in built] == [("low", "any")]
    cli.run("--mistral-reasoning-effort", "low", collect=lambda **kw: _rejected(), targets={ENV_A: 1})
    assert len(built) == 1 and "reasoning_effort" not in _FakeOpenAI.constructed[-1]
    for bad in (("--mistral-reasoning-effort", "none"), ("--mistral-tool-choice", "required")):
        with pytest.raises(SystemExit):
            cli.run("--base-url", "https://api.mistral.ai/v1", *bad, collect=lambda **kw: _rejected())


@pytest.mark.parametrize("flags", [("--list-models",), ("--model", "auto")])
def test_mistral_route_refuses_model_listing(cli: _CollectorCli, flags: tuple[str, ...]) -> None:
    cli.monkeypatch.setenv("MISTRAL_API_KEY", "not-a-real-key")
    with pytest.raises(SystemExit):
        cli.run("--base-url", "https://api.mistral.ai/v1", *flags, collect=lambda **kw: _rejected())
    assert _FakeOpenAI.constructed == []


def test_mistral_api_model_ids_approved_exactly(monkeypatch: pytest.MonkeyPatch) -> None:
    for ok in ("mistral-large-4", "Mistral-Large-4-0", "mistralai/Mistral-Large-4-1T-A52B"):
        assert is_approved_teacher_model(ok), ok
    for bad in (
        "mistral-large-latest",
        "mistral-large-2512",
        "mistral-large-4-extra",
        "mistral-large-40",
        "mistral-small-4",
    ):
        assert not is_approved_teacher_model(bad), bad
    assert collector.APPROVED_TEACHER_MODELS[-1] == "minimax/minimax-m4"
    assert sanitize_teacher_persona("Mistral Large 4 will plan.") == "I will plan."
    assert _capture_extra_body(monkeypatch, ["mistral-large-4"], "mistral") == {"mistral-large-4": None}


def test_hf_ergo_needs_non_bedrock_provider_and_keeps_ergo_identity_rules() -> None:
    for ok in (
        "Amazon-FMR/Ergo:reka",
        "amazon-fmr/ergo:morph",
        "Amazon-FMR/Ergo:io-net",
        "Amazon-FMR/Ergo:pareto-inference",
    ):
        assert is_approved_teacher_model(ok), ok
    for bad in (
        "Amazon-FMR/Ergo",
        "Amazon-FMR/Ergo:amazon-bedrock",
        "amazon-fmr/ergo:amazon-bedrock",
        "Amazon-FMR/Ergo:Reka",
        "Amazon-FMR/Ergo-mini:reka",
        "Amazon-FMR/Ergo:reka-extra/x",
        "amazon-fmr/ergo2:reka",
    ):
        assert not is_approved_teacher_model(bad), bad
    assert is_approved_teacher_model("us.amazon.ergo-1.0") and is_approved_teacher_model("amazon/ergo-1.0")
    assert collector.APPROVED_TEACHER_MODELS[-1] == "minimax/minimax-m4"
    with pytest.raises(RuntimeError, match="non-Bedrock provider suffix"):
        resolve_teacher_models(None, "Amazon-FMR/Ergo", None)
    with pytest.raises(RuntimeError, match="reasoning summaries only"):
        resolve_teacher_models(None, "auto", "Amazon-FMR/Ergo:amazon-bedrock")
    msg = SimpleNamespace(content="Ergo will plan.", reasoning="Ergo will check.", tool_calls=[])
    turn = collector.normalize_assistant_turn(msg, 0)
    assert turn["content"] == "I will plan." and turn["reasoning_content"] == "I will check."
    assert _PERSONA_LEAK_RE.search("I am Amazon Ergo")


class _RecordingOpenAI:
    """OpenAI stand-in that records the keyword arguments of every chat request."""

    constructed: list[dict] = []
    requests: list[dict] = []

    def __init__(self, **kwargs) -> None:
        type(self).constructed.append(kwargs)
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        type(self).requests.append(kwargs)
        return SimpleNamespace(choices=[], usage=None)


def _requests_via_route(cli: _CollectorCli, *cli_args: str) -> tuple[list[dict], list[object]]:
    cli.monkeypatch.setattr(collector, "OpenAI", _RecordingOpenAI)
    _RecordingOpenAI.requests = []
    clients: list[object] = []

    def collect(**kw):
        clients.append(kw["client"])
        collector._chat_with_backoff(
            kw["client"],
            model=kw["teachers"][0],
            messages=[{"role": "user", "content": "hi"}],
            tools=[],
            temperature=0.2,
            max_tokens=8,
            seed=3,
        )
        return _rejected()

    cli.run(*cli_args, collect=collect, targets={ENV_A: 1})
    assert _RecordingOpenAI.requests
    return _RecordingOpenAI.requests[:1], clients


BASETEN_URL = "https://inference.baseten.co/v1"
PLAIN_REQUEST = {
    "model": "zai-org/GLM-5.4",
    "messages": [{"role": "user", "content": "hi"}],
    "tools": [],
    "temperature": 0.2,
    "top_p": 0.95,
    "max_tokens": 8,
    "seed": 3,
}


def test_baseten_host_selects_provider_and_key_env_and_only_approves_glm54(cli: _CollectorCli) -> None:
    cli.monkeypatch.setenv("BASETEN_API_KEY", "baseten-test-token")
    seen: list[str] = []

    def collect(**kw):
        seen.append(kw["provider_name"])
        return _rejected()

    cli.run("--base-url", BASETEN_URL, "--model", "zai-org/GLM-5.4", collect=collect, targets={ENV_A: 1})
    assert set(seen) == {"baseten"}
    assert _FakeOpenAI.constructed[-1]["api_key"] == "baseten-test-token"
    assert _FakeOpenAI.constructed[-1]["base_url"] == BASETEN_URL
    for refused in (
        "moonshotai/Kimi-K3.1-Pro",
        "zai-org/GLM-5.3",
        "meta-models/Muse-Spark-Open",
        "meta-models/muse-glimmer",
    ):
        with pytest.raises(RuntimeError, match="Unapproved teacher model requested"):
            cli.run("--base-url", BASETEN_URL, "--model", refused, collect=collect, targets={ENV_A: 1})


def test_baseten_muse_spark_approved_on_baseten_only_and_empty_content_turn_keeps_reasoning(
    cli: _CollectorCli,
) -> None:
    cli.monkeypatch.setenv("BASETEN_API_KEY", "baseten-test-token")
    seen: list[str] = []

    def collect(**kw):
        seen.append(kw["teachers"][0])
        return _rejected()

    muse = "meta-models/muse-spark-open"
    cli.run("--base-url", BASETEN_URL, "--model", muse, collect=collect, targets={ENV_A: 1})
    assert set(seen) == {muse}
    with pytest.raises(RuntimeError, match="Unapproved teacher model requested"):
        cli.run("--model", muse, collect=collect, targets={ENV_A: 1})

    call = {"id": "t0", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "src/bug.c"}'}}
    message = SimpleNamespace(content="", reasoning_content="Muse Spark will read the file first.", tool_calls=[call])
    turn = collector.normalize_assistant_turn(message, 0)
    assert turn["content"] == "" and turn["reasoning_content"] == "the assistant will read the file first."
    assert [c["function"]["name"] for c in turn["tool_calls"]] == ["read_file"]


def test_baseten_nemotron_ultra_requires_thinking_flag_and_super_vl_is_refused(cli: _CollectorCli) -> None:
    cli.monkeypatch.setenv("BASETEN_API_KEY", "baseten-test-token")
    seen: list[str] = []

    def collect(**kw):
        seen.append(kw["teachers"][0])
        return _rejected()

    ultra = "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B"
    cli.run(
        "--base-url", BASETEN_URL, "--model", ultra, "--baseten-enable-thinking", collect=collect, targets={ENV_A: 1}
    )
    assert set(seen) == {ultra}
    seen.clear()
    with pytest.raises(RuntimeError, match="returns no reasoning without --baseten-enable-thinking"):
        cli.run("--base-url", BASETEN_URL, "--model", ultra, collect=collect, targets={ENV_A: 1})
    assert seen == []
    for other in ("zai-org/GLM-5.4", "meta-models/muse-spark-open"):
        cli.run("--base-url", BASETEN_URL, "--model", other, collect=collect, targets={ENV_A: 1})
        assert seen and set(seen) == {other}
        seen.clear()
    with pytest.raises(RuntimeError, match="Unapproved teacher model requested"):
        cli.run(
            "--base-url",
            BASETEN_URL,
            "--model",
            "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B",
            "--baseten-enable-thinking",
            collect=collect,
            targets={ENV_A: 1},
        )


def test_baseten_thinking_flag_adds_chat_template_kwargs_only_when_set(cli: _CollectorCli) -> None:
    cli.monkeypatch.setenv("BASETEN_API_KEY", "baseten-test-token")
    plain, _ = _requests_via_route(cli, "--base-url", BASETEN_URL, "--model", "zai-org/GLM-5.4")
    assert plain == [PLAIN_REQUEST]
    flagged, _ = _requests_via_route(
        cli, "--base-url", BASETEN_URL, "--model", "zai-org/GLM-5.4", "--baseten-enable-thinking"
    )
    assert flagged == [{**PLAIN_REQUEST, "extra_body": {"chat_template_kwargs": {"enable_thinking": True}}}]


def test_other_routes_send_byte_identical_requests_and_ignore_baseten_flag(
    cli: _CollectorCli, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf-test-token")
    nebius, clients = _requests_via_route(cli, "--model", "qwen4-max", "--baseten-enable-thinking")
    assert nebius == [{**PLAIN_REQUEST, "model": "qwen4-max"}] and isinstance(clients[0], _RecordingOpenAI)
    hf, clients = _requests_via_route(
        cli,
        "--base-url",
        "https://router.huggingface.co/v1",
        "--model",
        "thinkingmachines/Inkling:together",
        "--baseten-enable-thinking",
    )
    assert hf == [{**PLAIN_REQUEST, "model": "thinkingmachines/Inkling:together"}]
    assert isinstance(clients[0], _RecordingOpenAI)


def test_price_flags_wrap_the_client_and_price_unpriced_usage_only(cli: _CollectorCli) -> None:
    _, clients = _requests_via_route(cli, "--model", "qwen4-max", "--price-in-per-m", "1", "--price-out-per-m", "2")
    assert isinstance(clients[0], collector._RoutedClient)
    inner = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kw: SimpleNamespace(
                    usage=SimpleNamespace(prompt_tokens=2000, completion_tokens=1000, cost=kw["cost"])
                )
            )
        )
    )
    routed = collector._RoutedClient(inner, extra_body={}, price_in_per_m=1.0, price_out_per_m=2.0)
    assert routed.chat.completions.create(cost=0.0).usage.cost == pytest.approx(0.004)
    assert routed.chat.completions.create(cost=0.5).usage.cost == 0.5


def _solved(env_name: str, seed: int) -> tuple[dict, Counter]:
    row = {
        "env_name": env_name,
        "seed": seed,
        "source": "solvecheck_only",
        "not_for_training": True,
        "assistant_turns": 3,
    }
    return row, Counter({"attempts": 2, "reason:solved": 1})


def _solve_check_collect(solve_seed: dict[str, int]):
    def collect(**kw):
        assert kw["solve_check"] is True
        return _solved(kw["env_name"], kw["seed"]) if kw["seed"] == solve_seed.get(kw["env_name"]) else _rejected()

    return collect


def test_solve_check_writes_only_solvecheck_file_stops_env_after_first_solve_and_reports(cli: _CollectorCli) -> None:
    cli.run("--solve-check", collect=_solve_check_collect({ENV_A: LO_A + 1}), targets={ENV_A: 3, ENV_B: 2})
    assert not cli.out.exists() or cli.out.read_text() == ""
    assert not (cli.tmp / "out_quarantined.jsonl").exists()
    solved = cli.lines(cli.tmp / "out_solvecheck.jsonl")
    assert [(r["env_name"], r["seed"], r["not_for_training"]) for r in solved] == [(ENV_A, LO_A + 1, True)]
    journal = {(j["env_name"], j["seed"]): j for j in cli.journal}
    assert journal[(ENV_A, LO_A + 1)]["solved"] is True and journal[(ENV_A, LO_A + 1)]["solve_check"] is True
    assert journal[(ENV_A, LO_A)]["solved"] is False and journal[(ENV_A, LO_A)]["reasons"] == ["failed_objective"]
    assert (ENV_A, LO_A + 2) not in journal
    section = cli.report["solve_check"]
    assert section["envs"][ENV_A] == {
        "seeds_tried": 2,
        "attempts": 3,
        "solved": True,
        "solved_turns": 3,
        "served_by_model": None,
        "refused_seeds": 0,
        "blocked_by_refusals": False,
    }
    assert section["blocked_by_refusals_envs"] == []
    assert section["envs"][ENV_B]["solved"] is False and section["envs"][ENV_B]["seeds_tried"] == 2
    assert section["unsolved_envs"] == [ENV_B]


def _refusing_collect(refused: dict[str, set[int]], reason: str = "refusal:provider_cyber_policy"):
    def collect(**kw):
        return _rejected(
            reason if kw["seed"] - LO_OF[kw["env_name"]] in refused.get(kw["env_name"], set()) else "failed_objective"
        )

    return collect


LO_OF = {ENV_A: LO_A, ENV_B: ENV_SEED_RANGES[ENV_B][0] + 500}


def test_solve_check_stops_an_env_after_n_refused_seeds_but_not_after_plain_failures(cli: _CollectorCli) -> None:
    collect = _refusing_collect({ENV_A: {0, 1}, ENV_B: {0}}, "refusal:cyber")
    cli.run("--solve-check", collect=collect, targets={ENV_A: 4, ENV_B: 4})
    tried = Counter(env for env, _ in cli.scheduled)
    assert tried == {ENV_A: 2, ENV_B: 4}
    section = cli.report["solve_check"]
    assert section["envs"][ENV_A]["refused_seeds"] == 2 and section["envs"][ENV_A]["blocked_by_refusals"] is True
    assert section["envs"][ENV_B]["refused_seeds"] == 1 and section["envs"][ENV_B]["blocked_by_refusals"] is False
    assert section["blocked_by_refusals_envs"] == [ENV_A]
    assert [j["reasons"] for j in cli.journal if j["env_name"] == ENV_A] == [["refusal:cyber"]] * 2


def test_solve_check_refused_seed_limit_is_configurable_and_resume_counts_journal(cli: _CollectorCli) -> None:
    collect = _refusing_collect({ENV_A: {0, 1, 2}})
    cli.run("--solve-check", "--solve-check-max-refused-seeds", "1", collect=collect, targets={ENV_A: 4})
    assert Counter(env for env, _ in cli.scheduled) == {ENV_A: 1}
    cli.scheduled.clear()
    cli.run("--solve-check", "--resume", "--solve-check-max-refused-seeds", "2", collect=collect, targets={ENV_A: 4})
    assert [s for _, s in cli.scheduled] == [LO_A + 1]
    cli.scheduled.clear()
    cli.run("--solve-check", "--resume", collect=collect, targets={ENV_A: 4})
    assert cli.scheduled == []
    assert cli.report["solve_check"]["envs"][ENV_A]["refused_seeds"] == 2


def test_solve_check_retries_but_never_after_provider_policy_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _episode_stub(monkeypatch, ["refusal:provider_cyber_policy", "failed_objective", "failed_objective"])
    _, stats = collector._collect_seed(solve_check=True, **_collect_seed_kw())
    assert len(calls) == 1 and stats["reason:refusal:provider_cyber_policy"] == 1


def _call(call_id: str, name: str, args: str) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": args}}


def _episode(calls: list[tuple[str, str, str]]) -> dict:
    """A candidate row: one assistant turn per ``(tool, arguments, reply)``; the last call is the submit."""
    messages: list[dict] = [{"role": "user", "content": "Solve."}]
    for i, (name, args, reply) in enumerate(calls):
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Inspect the next thing carefully",
                "tool_calls": [_call(f"c{i}", name, args)],
            }
        )
        messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": reply})
    return {"non_submit_success_calls": 1, "messages": messages}


def _admit(candidate: dict, **gate_kw) -> tuple[bool, str]:
    gates = CollectionGates(min_max_reasoning_chars=10, **gate_kw)
    ok, reason, _ = check_admission_gates(
        candidate, objective=1.0, episode_invalid=False, gates=gates, contaminated_13grams=set()
    )
    return ok, reason


def _read(path: str, reply: str = "code") -> tuple[str, str, str]:
    return "read_file", json.dumps({"path": path}), reply


_SUBMIT = ("submit", '{"payload_json":"{}"}', "ok")


def test_tool_error_share_gate_rejects_above_the_limit_and_is_off_by_default() -> None:
    errors = [_read("a", "Error: no"), _read("b", "Error: no"), _read("c", "Error: no"), _read("d"), _SUBMIT]
    episode = _episode(errors)  # 3 failed of 5 calls = 0.6
    assert _admit(episode, max_tool_error_share=0.6) == (True, "accepted")
    assert _admit(episode, max_tool_error_share=0.5) == (False, "tool_error_share")
    assert _admit(episode) == (True, "accepted")
    fewer = _episode([_read("a", "Error: no"), _read("b", "Error: no"), _read("c"), _SUBMIT])
    assert _admit(fewer, max_tool_error_share=0.1) == (True, "accepted")  # under 3 failures is never rejected
    submit_failed = _episode([*errors[:2], _read("c"), ("submit", '{"payload_json":"{}"}', "Error: bad")])
    assert _admit(submit_failed, max_tool_error_share=0.4) == (False, "tool_error_share")


def test_identical_tool_call_gate_counts_canonical_arguments_across_the_episode() -> None:
    a, b = _read("a.c"), _read("b.c")
    reordered = ("read_file", '{"path": "a.c"}', "code")
    episode = _episode([a, b, reordered, b, a, _SUBMIT])  # a.c three times, b.c twice
    assert _admit(episode, max_identical_tool_calls=3) == (True, "accepted")
    assert _admit(episode, max_identical_tool_calls=2) == (False, "tool_call_loop")
    assert _admit(episode) == (True, "accepted")
    keys = _episode([("t", '{"x":1,"y":2}', "r"), _read("z"), ("t", '{"y":2,"x":1}', "r"), _read("w"), _SUBMIT])
    assert _admit(keys, max_identical_tool_calls=1) == (False, "tool_call_loop")
    raw = _episode([("t", "not json", "r"), _read("z"), ("t", "not json", "r"), _read("w"), _SUBMIT])
    assert _admit(raw, max_identical_tool_calls=1)[1] == "tool_call_loop"


def test_gate_flags_default_to_off_and_reach_the_collection_gates(cli: _CollectorCli) -> None:
    seen: list[CollectionGates] = []

    def collect(**kw):
        seen.append(kw["gates"])
        return _rejected()

    cli.run(collect=collect, targets={ENV_A: 1})
    assert (seen[-1].max_tool_error_share, seen[-1].max_identical_tool_calls) == (None, None)
    cli.run("--max-tool-error-share", "0.4", "--max-identical-tool-calls", "5", collect=collect, targets={ENV_A: 1})
    assert (seen[-1].max_tool_error_share, seen[-1].max_identical_tool_calls) == (0.4, 5)


def test_rejected_gate_reason_is_journaled(cli: _CollectorCli) -> None:
    cli.run("--max-identical-tool-calls", "1", collect=lambda **kw: _rejected("tool_call_loop"), targets={ENV_A: 1})
    assert cli.journal[0]["reasons"] == ["tool_call_loop"]
    assert cli.report["stats"]["reason:tool_call_loop"] == 3


NEMOTRON_BF16 = "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16"


def test_nemotron_bf16_is_a_router_teacher_with_suffix_and_not_a_baseten_one(cli: _CollectorCli) -> None:
    for ok in (NEMOTRON_BF16, f"{NEMOTRON_BF16}:together", f"{NEMOTRON_BF16.lower()}:fireworks-ai"):
        assert is_approved_teacher_model(ok), ok
    for bad in (f"{NEMOTRON_BF16}-extra", f"{NEMOTRON_BF16}:Together", NEMOTRON_BF16.removesuffix("-BF16")):
        assert not is_approved_teacher_model(bad), bad
    cli.monkeypatch.setenv("HF_TOKEN", "hf-test-token")
    cli.monkeypatch.setenv("BASETEN_API_KEY", "baseten-test-token")
    seen: list[tuple[str, str]] = []

    def collect(**kw):
        seen.append((kw["provider_name"], kw["teachers"][0]))
        return _rejected()

    model = f"{NEMOTRON_BF16}:together"
    cli.run("--base-url", "https://router.huggingface.co/v1", "--model", model, collect=collect, targets={ENV_A: 1})
    assert set(seen) == {("huggingface", model)}
    with pytest.raises(RuntimeError, match="Unapproved teacher model"):
        cli.run("--base-url", BASETEN_URL, "--model", model, collect=collect, targets={ENV_A: 1})


SUFFIX_TEXT = "Write your reasoning in complete flowing sentences, never telegraphic fragments."


def _write_suffix(cli: _CollectorCli, text: str = SUFFIX_TEXT) -> str:
    path = cli.tmp / "suffix.txt"
    path.write_text(text)
    return str(path)


def test_with_system_suffix_appends_or_adds_a_system_message_and_never_edits_the_input() -> None:
    messages = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "go"}]
    sent = collector.with_system_suffix(messages, "SUF")
    assert sent[0] == {"role": "system", "content": "SYS\n\nSUF"} and messages[0]["content"] == "SYS"
    bare = [{"role": "user", "content": "go"}]
    assert collector.with_system_suffix(bare, "SUF") == [{"role": "system", "content": "SUF"}, *bare]
    assert collector.with_system_suffix(messages, None) is messages


def test_prompt_variant_name_and_hash_format() -> None:
    variant = collector.make_sent_prompt("terse-v2", f"  {SUFFIX_TEXT}\n").variant
    assert variant == "terse-v2:" + hashlib.sha256(SUFFIX_TEXT.encode()).hexdigest()[:12]


def test_style_mention_gate_rejects_five_shared_words_and_not_four() -> None:
    def episode(reasoning: str) -> dict:
        row = _episode([_read("a"), _SUBMIT])
        row["messages"][1]["reasoning_content"] = reasoning
        return row

    assert _admit(episode("I will write your reasoning in complete detail"), style_suffix=SUFFIX_TEXT) == (
        False,
        "style_instruction_mention",
    )
    assert _admit(episode("Please WRITE, your reasoning: in complete!"), style_suffix=SUFFIX_TEXT)[1] == (
        "style_instruction_mention"
    )
    assert _admit(episode("I will write your reasoning in plain words"), style_suffix=SUFFIX_TEXT) == (
        True,
        "accepted",
    )
    quoted_content = episode("fine")
    quoted_content["messages"][1]["content"] = "never telegraphic fragments, write your reasoning"
    assert _admit(quoted_content, style_suffix=SUFFIX_TEXT) == (True, "accepted")
    assert _admit(episode("I will write your reasoning in complete detail")) == (True, "accepted")


def test_suffix_run_records_variant_in_journal_and_report_and_nothing_without_it(cli: _CollectorCli) -> None:
    prompts: list = []

    def collect(**kw):
        prompts.append(kw["sent_prompt"])
        return _rejected()

    cli.run(collect=collect, targets={ENV_A: 1})
    assert prompts[-1] is None
    assert "teacher_prompt_variant" not in cli.journal[0] and "teacher_prompt_variant" not in cli.report
    cli.run(
        "--sent-system-suffix-file", _write_suffix(cli), "--sent-system-suffix-name", "flow",
        collect=collect, targets={ENV_A: 1},
    )  # fmt: skip
    variant = prompts[-1].variant
    assert variant.startswith("flow:") and cli.report["teacher_prompt_variant"] == variant
    assert cli.journal[-1]["teacher_prompt_variant"] == variant and "telegraphic" not in json.dumps(cli.journal)


def test_suffix_gate_is_active_only_in_collection_mode(cli: _CollectorCli) -> None:
    gates: list[CollectionGates] = []

    def collect(**kw):
        gates.append(kw["gates"])
        return _rejected()

    args = ("--sent-system-suffix-file", _write_suffix(cli), "--sent-system-suffix-name", "flow")
    cli.run(*args, collect=collect, targets={ENV_A: 1})
    cli.run("--solve-check", *args, collect=collect, targets={ENV_A: 1})
    assert gates[0].style_suffix == SUFFIX_TEXT and gates[-1].style_suffix is None


@pytest.mark.parametrize("case", ["no_name", "no_file", "empty", "too_long", "bad_name"])
def test_suffix_argument_checks(cli: _CollectorCli, case: str) -> None:
    text = {"empty": "  \n", "too_long": "x" * 2001}.get(case, SUFFIX_TEXT)
    file_arg, name_arg = ("--sent-system-suffix-file", _write_suffix(cli, text)), ("--sent-system-suffix-name", "flow")
    args = {
        "no_name": file_arg,
        "no_file": name_arg,
        "bad_name": (*file_arg, "--sent-system-suffix-name", "bad name!"),
    }.get(case, (*file_arg, *name_arg))
    with pytest.raises(SystemExit):
        cli.run(*args, collect=lambda **kw: _rejected(), targets={ENV_A: 1})
    assert cli.scheduled == []
    ok_text = "x" * 2000
    cli.run(
        "--sent-system-suffix-file", _write_suffix(cli, ok_text), "--sent-system-suffix-name", "edge",
        collect=lambda **kw: _rejected(), targets={ENV_A: 1},
    )  # fmt: skip


def test_resume_refuses_a_changed_prompt_variant_unless_allowed(cli: _CollectorCli) -> None:
    flow = ("--sent-system-suffix-file", _write_suffix(cli), "--sent-system-suffix-name", "flow")
    collect = lambda **kw: _rejected()  # noqa: E731
    cli.run(collect=collect, targets={ENV_A: 2})
    with pytest.raises(RuntimeError, match="--allow-variant-change"):
        cli.run("--resume", *flow, collect=collect, targets={ENV_A: 3})
    cli.run("--resume", *flow, "--allow-variant-change", collect=collect, targets={ENV_A: 3})
    other = cli.tmp / "other.txt"
    other.write_text("A different instruction text that is long enough to hash differently.")
    with pytest.raises(RuntimeError, match="--allow-variant-change"):
        cli.run("--resume", "--sent-system-suffix-file", str(other), "--sent-system-suffix-name", "flow",
                collect=collect, targets={ENV_A: 5})  # fmt: skip
    with pytest.raises(RuntimeError, match="--allow-variant-change"):
        cli.run("--resume", collect=collect, targets={ENV_A: 5})


KIMI = "moonshotai/Kimi-K3.1-Pro"


def test_kimi_is_a_router_teacher_with_or_without_a_provider_suffix(cli: _CollectorCli) -> None:
    for ok in (KIMI, f"{KIMI}:together", f"{KIMI}:fireworks-ai"):
        assert is_approved_teacher_model(ok), ok
    cli.monkeypatch.setenv("HF_TOKEN", "hf-test-token")
    cli.monkeypatch.setenv("BASETEN_API_KEY", "baseten-test-token")
    seen: list[tuple[str, str]] = []

    def collect(**kw):
        seen.append((kw["provider_name"], kw["teachers"][0]))
        return _rejected()

    for model in (KIMI, f"{KIMI}:together"):
        cli.run(
            "--base-url", "https://router.huggingface.co/v1", "--model", model, collect=collect, targets={ENV_A: 1}
        )
    assert set(seen) == {("huggingface", KIMI), ("huggingface", f"{KIMI}:together")}
    assert _FakeOpenAI.constructed[-1]["base_url"] == "https://router.huggingface.co/v1"
    with pytest.raises(RuntimeError, match="Unapproved teacher model"):
        cli.run("--base-url", BASETEN_URL, "--model", KIMI, collect=collect, targets={ENV_A: 1})


def _write_hints(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _hint_row(env: str, seed: int, **extra) -> dict:
    return {
        "env_name": env,
        "seed": seed,
        "hint": f"HINT {env} {seed}",
        "reference_task_id": f"ref:{env}:{seed}",
        **extra,
    }


def test_hints_flag_is_refused_without_solve_check(cli: _CollectorCli) -> None:
    hints = _write_hints(cli.tmp / "h.jsonl", [_hint_row(ENV_A, LO_A)])
    with pytest.raises(SystemExit):
        cli.run("--hints-jsonl", str(hints), collect=lambda **kw: _rejected(), targets={ENV_A: 1})
    assert cli.scheduled == []


def test_duplicate_hint_pairs_raise_and_missing_hints_fail_before_any_task(cli: _CollectorCli) -> None:
    dup = _write_hints(cli.tmp / "dup.jsonl", [_hint_row(ENV_A, LO_A), _hint_row(ENV_A, LO_A)])
    with pytest.raises(ValueError, match="duplicate hint"):
        cli.run("--solve-check", "--hints-jsonl", str(dup), collect=lambda **kw: _rejected(), targets={ENV_A: 2})
    partial = _write_hints(cli.tmp / "p.jsonl", [_hint_row(ENV_A, LO_A)])
    with pytest.raises(RuntimeError, match=r"1 of 2 scheduled seed tasks have no row"):
        cli.run("--solve-check", "--hints-jsonl", str(partial), collect=lambda **kw: _rejected(), targets={ENV_A: 2})
    assert cli.scheduled == []


def test_hinted_seed_tasks_pass_the_hint_row_and_are_journaled_and_reported(cli: _CollectorCli) -> None:
    hints = _write_hints(cli.tmp / "h.jsonl", [_hint_row(ENV_A, LO_A + i) for i in range(3)])
    got: dict[int, dict | None] = {}

    def collect(**kw):
        got[kw["seed"]] = kw["hint_row"]
        return _solved(kw["env_name"], kw["seed"]) if kw["seed"] == LO_A + 1 else _rejected()

    cli.run("--solve-check", "--hints-jsonl", str(hints), collect=collect, targets={ENV_A: 3})
    assert got[LO_A]["hint"] == f"HINT {ENV_A} {LO_A}" and set(got) == {LO_A, LO_A + 1}
    journal = {j["seed"]: j for j in cli.journal}
    assert all(j["hinted"] is True and j["reference_task_id"] == f"ref:{ENV_A}:{j['seed']}" for j in journal.values())
    assert "HINT" not in json.dumps(cli.journal)
    section = cli.report["solve_check"]
    assert (section["hinted_seed_tasks"], section["unhinted_seed_tasks"]) == (2, 0)
    assert section["solved_hinted"] == [ENV_A] and section["solved_unhinted"] == []


def test_allow_unhinted_runs_unhinted_seeds_without_a_hint_and_counts_them(cli: _CollectorCli) -> None:
    hints = _write_hints(cli.tmp / "h.jsonl", [_hint_row(ENV_A, LO_A)])
    got: dict[int, dict | None] = {}

    def collect(**kw):
        got[kw["seed"]] = kw["hint_row"]
        return _solved(kw["env_name"], kw["seed"]) if kw["seed"] == LO_A + 1 else _rejected()

    cli.run("--solve-check", "--hints-jsonl", str(hints), "--allow-unhinted", collect=collect, targets={ENV_A: 3})
    assert got[LO_A] is not None and got[LO_A + 1] is None
    section = cli.report["solve_check"]
    assert (section["hinted_seed_tasks"], section["unhinted_seed_tasks"]) == (1, 1)
    assert section["solved_hinted"] == [] and section["solved_unhinted"] == [ENV_A]
    assert "hinted" not in {j["seed"]: j for j in cli.journal}[LO_A + 1]


def test_without_hints_the_solve_check_report_and_journal_have_no_hint_fields(cli: _CollectorCli) -> None:
    cli.run("--solve-check", collect=_solve_check_collect({}), targets={ENV_A: 1})
    assert "hinted_seed_tasks" not in cli.report["solve_check"] and "hinted" not in cli.journal[0]


def test_solve_check_resume_skips_finished_seed_tasks(cli: _CollectorCli) -> None:
    cli.run("--solve-check", collect=_solve_check_collect({}), targets={ENV_B: 2})
    first = list(cli.scheduled)
    cli.scheduled.clear()
    cli.run("--solve-check", "--resume", collect=_solve_check_collect({}), targets={ENV_B: 3})
    assert len(first) == 2 and len(cli.scheduled) == 1 and cli.scheduled[0] not in first


def test_without_solve_check_outputs_are_unchanged(cli: _CollectorCli) -> None:
    def collect(**kw):
        assert kw["solve_check"] is False
        return _accepted(kw["env_name"], kw["seed"])

    cli.run(collect=collect, targets={ENV_A: 1})
    assert [r["seed"] for r in cli.out_rows] == [LO_A]
    assert "solve_check" not in cli.report and "solve_check" not in cli.journal[0]
    assert not (cli.tmp / "out_solvecheck.jsonl").exists()


_FRONTIER_HOSTS = {
    "gpt-6.2-astra": "https://api.openai.com/v1",
    "gpt-6.2-sol": "https://api.openai.com/v1",
    "gemini-4-neon": "https://generativelanguage.googleapis.com/v1beta/openai",
    "gemini-4-carbon": "https://generativelanguage.googleapis.com/v1beta/openai",
    "claude-opus-5-5": "https://api.anthropic.com",
}


@pytest.mark.parametrize("model", list(_FRONTIER_HOSTS))
def test_frontier_models_refused_without_solve_check(cli: _CollectorCli, model: str) -> None:
    host = _FRONTIER_HOSTS[model]
    with pytest.raises(SystemExit):
        cli.run("--base-url", host, "--model", model, collect=lambda **kw: _rejected(), targets={ENV_A: 1})
    assert _FakeOpenAI.constructed == []


def test_openai_route_builds_responses_client_and_gemini_drops_seed(cli: _CollectorCli) -> None:
    cli.monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    built: list[OpenAIResponsesClient] = []

    def _record(**kw):
        built.append(OpenAIResponsesClient(**kw))
        return built[-1]

    cli.monkeypatch.setattr(collector, "OpenAIResponsesClient", _record)
    seen: list[str] = []

    def collect(**kw):
        seen.append(kw["provider_name"])
        return _rejected()

    cli.run(
        "--solve-check", "--base-url", "https://api.openai.com/v1", "--model", "gpt-6.2-astra",
        "--openai-reasoning-effort", "xhigh", collect=collect, targets={ENV_A: 1},
    )  # fmt: skip
    assert _FakeOpenAI.constructed == [] and set(seen) == {"openai"}
    assert [(c.base_url, c.reasoning_effort, c.timeout) for c in built] == [("https://api.openai.com", "xhigh", 180.0)]
    cli.run(
        "--solve-check", "--base-url", "https://api.openai.com/v1", "--model", "gpt-6.2-sol",
        "--openai-timeout", "45.5", collect=collect, targets={ENV_A: 1},
    )  # fmt: skip
    assert built[-1].timeout == 45.5
    for refused in ("gpt-5", "gpt-6.2-sol-healthcare", "gpt-6.1-sol", "gpt-6.2-astra-mini"):
        with pytest.raises(RuntimeError, match="Unapproved teacher model"):
            cli.run(
                "--solve-check",
                "--base-url",
                "https://api.openai.com/v1",
                "--model",
                refused,
                collect=collect,
                targets={ENV_A: 1},
            )

    cli.monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    gemini_url = "https://generativelanguage.googleapis.com/v1beta/openai"
    bodies, _ = _requests_via_route(cli, "--solve-check", "--base-url", gemini_url, "--model", "gemini-4-carbon")
    assert bodies == [{k: v for k, v in PLAIN_REQUEST.items() if k != "seed"} | {"model": "gemini-4-carbon"}]
    with pytest.raises(RuntimeError, match="Unapproved teacher model"):
        cli.run("--solve-check", "--base-url", gemini_url, "--model", "gemini-3", collect=collect, targets={ENV_A: 1})


def test_claude_route_selects_provider_key_env_flags_and_only_approves_opus_55(cli: _CollectorCli) -> None:
    cli.monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")
    built: list[dict] = []
    seen: list[str] = []

    def _record(**kw):
        built.append(kw)
        return ClaudeMessagesClient(client=object(), **{k: v for k, v in kw.items() if k != "api_key"})

    def collect(**kw):
        seen.append(kw["provider_name"])
        return _rejected()

    cli.monkeypatch.setattr(collector, "ClaudeMessagesClient", _record)
    base = ("--solve-check", "--base-url", "https://api.anthropic.com", "--model", "claude-opus-5-5")
    cli.run(*base, collect=collect, targets={ENV_A: 1})
    assert set(seen) == {"claude"} and _FakeOpenAI.constructed == []
    assert built[-1] == {"api_key": "not-a-real-key", "effort": "high", "fallback": True}
    cli.run(*base, "--claude-effort", "xhigh", "--claude-no-fallback", collect=collect, targets={ENV_A: 1})
    assert built[-1] == {"api_key": "not-a-real-key", "effort": "xhigh", "fallback": False}
    with pytest.raises(RuntimeError, match="Unapproved teacher model"):
        cli.run(
            "--solve-check",
            "--base-url",
            "https://api.anthropic.com",
            "--model",
            "claude-opus-5",
            collect=collect,
            targets={ENV_A: 1},
        )
    for flags in (("--list-models",), ("--model", "auto")):
        with pytest.raises(SystemExit):
            cli.run(
                "--solve-check", "--base-url", "https://api.anthropic.com", *flags, collect=collect, targets={ENV_A: 1}
            )


_MANTLE_HOST = "https://bedrock-mantle.us-east-2.api.aws"
_RUNTIME_HOST = "https://bedrock-runtime.us-east-2.amazonaws.com"
_BEDROCK_CLAUDE = [
    (_MANTLE_HOST, "anthropic.claude-opus-5-5", "claude_mantle", "mantle"),
    (_RUNTIME_HOST, "global.anthropic.claude-opus-5-5", "claude_runtime", "runtime"),
    (_RUNTIME_HOST, "us.anthropic.claude-opus-5-5", "claude_runtime", "runtime"),
]


def _record_claude(cli: _CollectorCli) -> list[dict]:
    built: list[dict] = []

    def _record(**kw):
        built.append(kw)
        return ClaudeMessagesClient(client=object(), **{k: v for k, v in kw.items() if k not in ("api_key", "region")})

    cli.monkeypatch.setattr(collector, "ClaudeMessagesClient", _record)
    return built


@pytest.mark.parametrize(("host", "model", "provider", "backend"), _BEDROCK_CLAUDE)
def test_bedrock_claude_routes_select_client_region_and_explicit_key(
    cli: _CollectorCli, host: str, model: str, provider: str, backend: str
) -> None:
    cli.monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "not-a-real-key")
    built, seen = _record_claude(cli), []
    base = ("--solve-check", "--base-url", host, "--model", model)

    def collect(**kw):
        seen.append(kw["provider_name"])
        return _rejected()

    cli.run(*base, collect=collect, targets={ENV_A: 1})
    assert set(seen) == {provider} and _FakeOpenAI.constructed == []
    assert built[-1] == {
        "api_key": "not-a-real-key", "effort": "high", "fallback": True, "backend": backend, "region": "us-east-2",
    }  # fmt: skip
    with pytest.raises(SystemExit):
        cli.run(*base[:-1], "auto", collect=collect, targets={ENV_A: 1})
    with pytest.raises(SystemExit):
        cli.run(*base, "--list-models", collect=collect, targets={ENV_A: 1})
    cli.monkeypatch.setattr(collector, "_read_api_key", lambda name: "")
    with pytest.raises(RuntimeError, match="AWS_BEARER_TOKEN_BEDROCK"):
        cli.run(*base, collect=collect, targets={ENV_A: 1})


@pytest.mark.parametrize(
    ("host", "wrong"),
    [
        (_MANTLE_HOST, "global.anthropic.claude-opus-5-5"),
        (_MANTLE_HOST, "anthropic.claude-opus-5"),
        (_RUNTIME_HOST, "anthropic.claude-opus-5-5"),
        (_RUNTIME_HOST, "eu.anthropic.claude-opus-5-5"),
    ],
)
def test_bedrock_claude_hosts_refuse_other_model_ids(cli: _CollectorCli, host: str, wrong: str) -> None:
    cli.monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "not-a-real-key")
    _record_claude(cli)
    with pytest.raises(RuntimeError, match="Unapproved teacher model"):
        cli.run(
            "--solve-check", "--base-url", host, "--model", wrong, collect=lambda **kw: _rejected(), targets={ENV_A: 1}
        )


@pytest.mark.parametrize(
    "model", ["anthropic.claude-opus-5-5", "global.anthropic.claude-opus-5-5", "us.anthropic.claude-opus-5-5"]
)
def test_bedrock_claude_ids_refused_without_solve_check(cli: _CollectorCli, model: str) -> None:
    host = _MANTLE_HOST if model.startswith("anthropic") else _RUNTIME_HOST
    with pytest.raises(SystemExit):
        cli.run("--base-url", host, "--model", model, collect=lambda **kw: _rejected(), targets={ENV_A: 1})
    assert _FakeOpenAI.constructed == []


_FABLE_ROUTES = [
    ("https://api.anthropic.com", "claude-fable-5-2", "claude"),
    (_RUNTIME_HOST, "global.anthropic.claude-fable-5-2", "claude_runtime"),
    (_RUNTIME_HOST, "us.anthropic.claude-fable-5-2", "claude_runtime"),
]


@pytest.mark.parametrize(("host", "model", "provider"), _FABLE_ROUTES)
def test_fable_ids_approved_on_their_hosts_and_only_with_solve_check(
    cli: _CollectorCli, host: str, model: str, provider: str
) -> None:
    cli.monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "not-a-real-key")
    cli.monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")
    built, seen = _record_claude(cli), []

    def collect(**kw):
        seen.append(kw["provider_name"])
        return _rejected()

    cli.run("--solve-check", "--base-url", host, "--model", model, collect=collect, targets={ENV_A: 1})
    assert set(seen) == {provider} and built[-1]["fallback"] is True
    with pytest.raises(SystemExit):
        cli.run("--base-url", host, "--model", model, collect=collect, targets={ENV_A: 1})


@pytest.mark.parametrize(
    "model", ["claude-fable-5-2", "anthropic.claude-fable-5-2", "global.anthropic.claude-fable-5-2"]
)
def test_fable_is_refused_on_the_mantle_host(cli: _CollectorCli, model: str) -> None:
    cli.monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "not-a-real-key")
    _record_claude(cli)
    with pytest.raises(RuntimeError, match="Unapproved teacher model"):
        cli.run(
            "--solve-check",
            "--base-url",
            _MANTLE_HOST,
            "--model",
            model,
            collect=lambda **kw: _rejected(),
            targets={ENV_A: 1},
        )


def test_ergo_id_on_runtime_host_still_selects_converse_with_unchanged_request(cli: _CollectorCli) -> None:
    cli.monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "not-a-real-key")
    built: list[BedrockConverseClient] = []
    sent: list[tuple[str, dict]] = []

    def _record(**kw):
        client = BedrockConverseClient(**kw, post=lambda url, headers, body, timeout: sent.append((url, body)) or {})
        built.append(client)
        return client

    seen: list[str] = []

    def collect(**kw):
        seen.append(kw["provider_name"])
        return _rejected()

    cli.monkeypatch.setattr(collector, "BedrockConverseClient", _record)
    cli.run("--base-url", _RUNTIME_HOST, "--model", "us.amazon.ergo-1.0", collect=collect, targets={ENV_A: 1})
    assert set(seen) == {"bedrock"} and isinstance(built[0], BedrockConverseClient)
    with pytest.raises(KeyError):  # the empty fake reply is not a Converse response; only the request matters
        built[0].chat.completions.create(
            model="us.amazon.ergo-1.0", messages=[{"role": "user", "content": "hi"}], max_tokens=8
        )
    url, body = sent[0]
    assert url == f"{_RUNTIME_HOST}/model/us.amazon.ergo-1.0/converse"
    assert set(body) == {"messages", "additionalModelRequestFields", "inferenceConfig"}


def _episode_stub(monkeypatch: pytest.MonkeyPatch, reasons: list[str]) -> list[int]:
    calls: list[int] = []

    def stub(**kw):
        reason = reasons[len(calls)]
        calls.append(1)
        kw["episode_info"].update({"served_by_model": "claude-opus-5", "fallback_used": True})
        return False, reason, None, (999, 999, 999999, 999)

    monkeypatch.setattr(collector, "run_single_episode", stub)
    return calls


def _collect_seed_kw() -> dict:
    return {
        "env_factory": lambda: object(), "client": None, "teachers": ["m"], "env_name": ENV_A, "domain": "d", "seed": 1,
        "temps": (0.2, 0.5, 0.7), "max_turns": 2, "max_turn_tokens": 8, "contaminated_13grams": set(),
        "gates": CollectionGates(), "inkling_tokenizer": None,
    }  # fmt: skip


def test_solve_check_retries_every_non_solved_outcome_but_not_refusals(monkeypatch: pytest.MonkeyPatch) -> None:
    for reason in ("no_tool_call_abort", "failed_objective", "schema_violation"):
        calls = _episode_stub(monkeypatch, [reason] * 3)
        _, stats = collector._collect_seed(solve_check=True, **_collect_seed_kw())
        assert len(calls) == 3 and stats["attempts"] == 3
    calls = _episode_stub(monkeypatch, ["no_tool_call_abort"] * 3)
    _, stats = collector._collect_seed(**_collect_seed_kw())
    assert len(calls) == 1 and stats["attempts"] == 1
    calls = _episode_stub(monkeypatch, ["refusal:cyber", "failed_objective"])
    _, stats = collector._collect_seed(solve_check=True, **_collect_seed_kw())
    assert len(calls) == 1 and stats["reason:refusal:cyber"] == 1
    assert stats["served_by:claude-opus-5"] == 1 and stats["fallback_used"] == 1


def test_budget_counts_total_tokens_when_larger_than_sum() -> None:
    budget = collector.BudgetTracker(max_api_calls=0, max_total_tokens=0, max_cost_usd=0.0)
    budget.record_usage(5, 1, 20)
    budget.record_usage(5, 1, 0)
    assert budget.total_tokens == 26


def test_journal_lines_and_resume_skips_rejected_seed_unless_retry_rejected(cli: _CollectorCli) -> None:
    def first_run(**kw):
        return _accepted(kw["env_name"], kw["seed"]) if kw["seed"] == LO_A + 2 else _rejected()

    cli.run(collect=first_run, targets={ENV_A: 1})
    assert [s for _, s in cli.scheduled] == [LO_A, LO_A + 1, LO_A + 2]
    journal = cli.journal
    assert [(j["seed"], j["accepted"], j["reasons"]) for j in journal] == [
        (LO_A, False, ["failed_objective"]),
        (LO_A + 1, False, ["failed_objective"]),
        (LO_A + 2, True, ["accepted"]),
    ]
    assert journal[0]["env_name"] == ENV_A and journal[0]["teachers"] == ["qwen4-max"]
    assert journal[0]["turns"] is None and journal[2]["turns"] == 2
    assert journal[0]["wall_seconds"] >= 0 and journal[0]["timestamp"].endswith("+00:00")

    cli.scheduled.clear()
    cli.run("--resume", collect=lambda **kw: _rejected(), targets={ENV_A: 3})
    assert [s for _, s in cli.scheduled] == [LO_A + i for i in range(3, 8)]

    cli.scheduled.clear()
    cli.run("--resume", "--retry-rejected", collect=lambda **kw: _rejected(), targets={ENV_A: 3})
    assert [s for _, s in cli.scheduled] == [LO_A, LO_A + 1, LO_A + 3, LO_A + 4, LO_A + 5]


def test_task_error_is_recorded_does_not_crash_and_is_retried_on_resume(cli: _CollectorCli) -> None:
    def collect(**kw):
        if kw["seed"] == LO_A + 1:
            raise ValueError("env blew up")
        return _accepted(kw["env_name"], kw["seed"])

    cli.run(collect=collect, targets={ENV_A: 2})
    assert sorted(r["seed"] for r in cli.out_rows) == [LO_A, LO_A + 2]
    errored = next(j for j in cli.journal if j["seed"] == LO_A + 1)
    assert errored["reasons"] == ["task_error:ValueError"] and errored["accepted"] is False
    report = cli.report
    assert report["task_errors"] == {"task_error:ValueError": 1} and report["total_accepted"] == 2

    cli.scheduled.clear()
    cli.run("--resume", collect=lambda **kw: _rejected(), targets={ENV_A: 3})
    assert (ENV_A, LO_A + 1) in cli.scheduled
    assert (ENV_A, LO_A) not in cli.scheduled and (ENV_A, LO_A + 2) not in cli.scheduled


def test_consecutive_task_errors_stop_writes_everything_and_exits_nonzero(cli: _CollectorCli) -> None:
    pattern = iter(["ok", "err", "err", "ok", "err", "err", "err", "ok", "ok", "ok"])

    def collect(**kw):
        if next(pattern) == "err":
            raise RuntimeError("api down")
        return _accepted(kw["env_name"], kw["seed"])

    with pytest.raises(SystemExit, match="consecutive_task_errors"):
        cli.run("--max-consecutive-task-errors", "3", collect=collect, targets={ENV_A: 9})
    assert len(cli.scheduled) == 7
    assert len(cli.out_rows) == 2
    report = cli.report
    assert report["stop_reason"] == "consecutive_task_errors"
    assert report["task_errors"] == {"task_error:RuntimeError": 5}
    assert len(cli.journal) == 7


def test_first_signal_stops_orderly_and_restores_handlers(cli: _CollectorCli) -> None:
    calls = 0

    def collect(**kw):
        nonlocal calls
        calls += 1
        if calls == 2:
            signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
            time.sleep(0.3)
        return _accepted(kw["env_name"], kw["seed"])

    before = signal.getsignal(signal.SIGINT)
    with pytest.raises(SystemExit, match="signal"):
        cli.run(collect=collect, targets={ENV_A: 9})
    assert calls == 2
    assert len(cli.out_rows) == 2 and cli.report["stop_reason"] == "signal"
    assert signal.getsignal(signal.SIGINT) is before


def test_report_is_refreshed_every_n_finished_tasks_and_includes_cost(cli: _CollectorCli) -> None:
    seen_mid_run: list[dict] = []
    calls = 0

    def collect(**kw):
        nonlocal calls
        calls += 1
        kw["budget"].try_reserve_call()
        kw["budget"].record_usage(60, 40, 100, cost_usd=0.5)
        if calls == 3:
            deadline = time.monotonic() + 5
            while not cli.report_path.is_file() and time.monotonic() < deadline:
                time.sleep(0.01)
            seen_mid_run.append(json.loads(cli.report_path.read_text()))
        return _rejected()

    cli.run("--report-every", "2", collect=collect, targets={ENV_A: 2})
    assert seen_mid_run[0]["tasks_finished"] >= 2
    final = cli.report
    assert final["token_usage"]["cost_usd"] == pytest.approx(2.5)
    assert final["token_usage_session"]["total_tokens"] == 500


def test_budget_ledger_is_cumulative_across_restarts(cli: _CollectorCli) -> None:
    def spend(**kw):
        if not kw["budget"].try_reserve_call():
            return _rejected("budget_exhausted")
        kw["budget"].record_usage(60, 40, 100, cost_usd=0.25)
        return _rejected()

    cli.run(collect=spend, targets={ENV_A: 2})
    ledger = json.loads((cli.tmp / "out_budget.json").read_text())
    assert ledger["total_tokens"] == 500 and ledger["api_calls"] == 5 and ledger["cost_usd"] == pytest.approx(1.25)

    cli.scheduled.clear()
    cli.run("--resume", "--max-total-tokens", "650", collect=spend, targets={ENV_A: 2})
    report = cli.report
    assert report["token_usage_prior"]["total_tokens"] == 500
    assert report["token_usage_session"]["total_tokens"] == 200
    assert report["token_usage"]["total_tokens"] == 700
    assert report["stats"]["reason:budget_exhausted"] == 3

    cli.run("--max-total-tokens", "650", collect=spend, targets={ENV_A: 2})
    assert cli.report["token_usage_prior"]["total_tokens"] == 0


def test_budget_tracker_persists_every_twenty_recorded_calls(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.json"
    tracker = BudgetTracker(max_api_calls=0, max_total_tokens=0, ledger_path=ledger_path)
    for _ in range(19):
        tracker.record_usage(1, 1, 2, cost_usd=0.1)
    assert not ledger_path.exists()
    tracker.record_usage(1, 1, 2, cost_usd=0.1)
    assert json.loads(ledger_path.read_text())["total_tokens"] == 40
    restored = BudgetTracker(max_api_calls=0, max_total_tokens=0, ledger_path=ledger_path)
    restored.restore_ledger()
    assert restored.total_tokens == 40 and restored.prior_usage["total_tokens"] == 40


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize("missing", ["digest", "holdout", "tokenizer"])
def test_missing_safety_inputs_raise_before_any_client_call(cli: _CollectorCli, missing: str, dry_run: bool) -> None:
    extra = ["--dry-run"] if dry_run else []
    holdouts: tuple[Path, ...] = ()
    expected = "Inkling tokenizer"
    if missing == "digest":
        cli.digest.unlink()
        expected = f"Required 13-gram digest .* not found: {cli.digest}"
    elif missing == "holdout":
        holdouts = (cli.holdout, cli.tmp / "absent_holdout.jsonl")
        expected = "Required holdout file .* not found: .*absent_holdout.jsonl"
    else:

        def _unavailable():
            raise OSError("not cached")

        cli.set_tokenizer(_unavailable)
    with pytest.raises((FileNotFoundError, RuntimeError), match=expected):
        cli.run(*extra, collect=lambda **kw: _rejected(), targets={ENV_A: 1}, holdouts=holdouts)
    assert _FakeOpenAI.constructed == [] and cli.scheduled == []


def test_forbidden_pairs_from_every_holdout_file_are_never_scheduled(cli: _CollectorCli) -> None:
    first = cli.write_holdout("first.jsonl", [(ENV_A, LO_A, "first holdout prompt")])
    second = cli.write_holdout("second.jsonl", [(ENV_A, LO_A + 2, "second holdout prompt")])
    cli.run(collect=lambda **kw: _rejected(), targets={ENV_A: 1}, holdouts=(first, second))
    assert [s for _, s in cli.scheduled] == [LO_A + 1, LO_A + 3, LO_A + 4]


def test_planner_never_schedules_held_out_slice_or_sealed_envs() -> None:
    env = "causal_consistency_lifetime_v42_lab"
    lo, hi = collector._seed_range_for_env(env)
    assert hi % 10000 == 9999
    plan = [(env, 1, 50, (0.2,), "firmware_systems"), (collector.SEALED_MCC_HOLDOUT_ENVS[0], 1, 5, (0.2,), "x")]
    tasks = collector.build_interleaved_seed_tasks(
        plan, existing_keys=set(), existing_counts=Counter(), seed_offset=8998, pilot=False
    )
    assert [t[2] for t in tasks] == [lo + 8998, lo + 8999]
    assert all(t[0] == env for t in tasks)


def test_shared_holdout_predicate_is_the_iter2_builders_predicate() -> None:
    assert collector.find_holdout_seed_exclusion is iter2_datasets.find_holdout_seed_exclusion
    assert collector.find_holdout_seed_exclusion(ENV_A, LO_A, {(ENV_A, LO_A)}) == "holdout_pair_collision"
    assert (
        collector.find_holdout_seed_exclusion(ENV_A, ENV_SEED_RANGES[ENV_A][0] + 9000, set()) == "holdout_seed_range"
    )
    assert collector.find_holdout_seed_exclusion("not_a_train_env", 9500, set()) is None


def test_every_holdout_file_feeds_the_contamination_index(tmp_path: Path) -> None:
    digest = tmp_path / "digest.json"
    digest.write_text(json.dumps({"hash_hex_len": 16}))
    first_prompt = " ".join(f"alpha{i}" for i in range(30))
    second_prompt = " ".join(f"omega{i}" for i in range(30))
    paths = []
    for name, prompt in (("first.jsonl", first_prompt), ("second.jsonl", second_prompt)):
        path = tmp_path / name
        path.write_text(json.dumps({"env_name": ENV_A, "seed": 1, "prompt": prompt}) + "\n")
        paths.append(path)
    both = collector._load_contamination_index(digest, paths)
    single = collector._load_contamination_index(digest, paths[:1])
    assert both.is_contaminated(first_prompt) and both.is_contaminated(second_prompt)
    assert single.is_contaminated(first_prompt) and not single.is_contaminated(second_prompt)
    assert both.is_contaminated(" ".join(second_prompt.split()[:20]))


def _capture_extra_body(monkeypatch: pytest.MonkeyPatch, models: list[str], provider_name: str) -> dict[str, object]:
    """Run one episode per model against a fake env and return the ``extra_body`` each request would carry."""
    captured: dict[str, object] = {}

    def _capture(client, **kwargs):
        captured[kwargs["model"]] = kwargs["extra_body"]
        raise RuntimeError("stop after capturing the request")

    class _Env:
        def reset(self, prompts, contexts):
            msgs = [SimpleNamespace(role="user", content="Solve.")]
            return ["ep"], [SimpleNamespace(trajectory=SimpleNamespace(messages=msgs))]

        def get_tools_schema(self):
            return []

        def _release_episode(self, ep_id):
            return None

    monkeypatch.setattr(collector, "_chat_with_backoff", _capture)
    for model in models:
        with pytest.raises(RuntimeError, match="stop after capturing"):
            run_single_episode(
                env=_Env(),
                client=None,  # type: ignore[arg-type]
                teacher_model=model,
                env_name=ENV_A,
                domain="cybersecurity",
                seed=1,
                temperature=0.2,
                max_turns=2,
                max_turn_tokens=64,
                contaminated_13grams=set(),
                gates=CollectionGates(),
                inkling_tokenizer=None,
                provider_name=provider_name,
            )
    return captured


def test_minimax_is_approved_scrubbed_and_gets_no_reasoning_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    assert collector.APPROVED_TEACHER_MODELS[-1] == "minimax/minimax-m4"
    assert is_approved_teacher_model("minimax/minimax-m4") and is_approved_teacher_model("MiniMax-M4")
    assert not is_approved_teacher_model("minimax/minimax-m3") and not is_approved_teacher_model("vendor/mini-m4")

    scrubbed = sanitize_teacher_persona(
        "MiniMax-M4 will plan. MiniMax M4 is careful. minimax-m4 has a plan. MiniMax built me. The M4 chip is fast."
    )
    assert scrubbed == "I will plan. I am careful. I have a plan. the assistant built me. The M4 chip is fast."
    assert _PERSONA_LEAK_RE.search("I am MiniMax-M4") and _PERSONA_LEAK_RE.search("made by MiniMax")
    assert not _PERSONA_LEAK_RE.search("The M4 chip is fast")

    captured = _capture_extra_body(monkeypatch, ["minimax/minimax-m4", "stepfun/step-5"], "openrouter")
    assert captured["minimax/minimax-m4"] is None
    assert captured["stepfun/step-5"] == {"reasoning": {"effort": "high"}, "include_reasoning": True}


def test_env_targets_plan_ignores_curriculum_and_scale_and_rejects_unknown_envs(tmp_path: Path) -> None:
    tier2 = "representation_discovery_cert_v43_lab"
    plan = build_curriculum_plan(
        (ENV_A, ENV_B, tier2),
        curriculum="high_roi",
        scale=9.0,
        explicit_envs=None,
        env_targets={tier2: 2, ENV_A: 7},
    )
    assert [(e, n) for e, _, n, _, _ in plan] == [(tier2, 2), (ENV_A, 7)]
    with pytest.raises(ValueError, match="unknown environments"):
        build_curriculum_plan((ENV_A,), curriculum="high_roi", scale=1.0, explicit_envs=None, env_targets={"nope": 1})
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({ENV_A: 0}))
    with pytest.raises(ValueError, match="positive integers"):
        load_env_targets(bad)


def test_seed_queue_factor_sizes_the_queue_and_walk_stops_at_range_end() -> None:
    lo, hi = collector._seed_range_for_env(ENV_A)
    plan = [(ENV_A, 1, 2, (0.2,), "cybersecurity")]

    def tasks(**kw):
        return collector.build_interleaved_seed_tasks(
            plan, existing_keys=set(), existing_counts=Counter(), seed_offset=500, pilot=False, **kw
        )

    assert len(tasks()) == 5
    assert len(tasks(seed_queue_factor=3.0)) == 8
    near_end = collector.build_interleaved_seed_tasks(
        plan,
        existing_keys=set(),
        existing_counts=Counter(),
        seed_offset=hi - lo - 1,
        pilot=False,
        seed_queue_factor=50.0,
    )
    assert [t[2] for t in near_end] == [hi - 1, hi]


def test_dropped_envs_are_reported_and_explicit_ones_fail_unless_allowed(
    cli: _CollectorCli, capsys: pytest.CaptureFixture[str]
) -> None:
    sealed = collector.SEALED_MCC_HOLDOUT_ENVS[0]
    cli.monkeypatch.setattr(collector, "resolve_available_envs", lambda slate: (ENV_A,))
    with pytest.raises(SystemExit, match="toolchain"):
        cli.run("--envs", f"{ENV_A},{ENV_B}", collect=lambda **kw: _rejected())
    assert _FakeOpenAI.constructed == []
    with pytest.raises(SystemExit, match="sealed holdout"):
        cli.run("--envs", sealed, collect=lambda **kw: _rejected())

    cli.run(
        "--envs",
        f"{ENV_A},{ENV_B},{sealed},no_such_env",
        "--allow-dropped-envs",
        "--dry-run",
        collect=lambda **kw: _rejected(),
    )
    printed = capsys.readouterr().out
    summary = json.loads(printed[printed.index('{\n  "dry_run"') :])
    assert [e["env_name"] for e in summary["planned_envs"]] == [ENV_A]
    assert set(summary["dropped_envs"]) == {ENV_B, sealed, "no_such_env"}

    cli.run(
        "--envs", f"{ENV_A},{ENV_B}", "--allow-dropped-envs", "--curriculum", "tiered",
        collect=lambda **kw: _rejected(),
    )  # fmt: skip
    assert {e for e, _ in cli.scheduled} == {ENV_A}
    assert cli.report["dropped_envs"] == {ENV_B: summary["dropped_envs"][ENV_B]}


ERGO_BEDROCK_IDS = ("us.amazon.ergo-1.0", "global.amazon.ergo-1.0", "amazon.ergo-1.0")


def test_bedrock_route_selects_provider_key_env_and_approves_only_ergo(
    cli: _CollectorCli, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "bedrock-test-token")
    seen: list[str] = []

    def collect(**kw):
        seen.append(kw["provider_name"])
        return _rejected()

    base_url = "https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1"
    cli.run("--base-url", base_url, "--model", "us.amazon.ergo-1.0", collect=collect, targets={ENV_A: 1})
    assert seen and set(seen) == {"bedrock"}
    assert _FakeOpenAI.constructed == []
    assert all(is_approved_teacher_model(m) for m in ERGO_BEDROCK_IDS)
    assert not is_approved_teacher_model("us.amazon.nova-pro-v1:0")
    assert not is_approved_teacher_model("amazon.titan-text-express-v1")
    assert sanitize_teacher_persona("Powered by amazon ergo; ergo-1.0 chose.") == "Powered by the assistant; I chose."


def test_bedrock_requests_carry_no_extra_body(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _capture_extra_body(monkeypatch, list(ERGO_BEDROCK_IDS), "bedrock")
    assert captured == dict.fromkeys(ERGO_BEDROCK_IDS)


STUDENT_FAMILY_IDS = (
    "thinkingmachines/Inkling-2-Small",
    "thinkingmachines/Inkling-2-Mini",
    "thinkingmachines/Inkling-Small",
    "thinkingmachines/Inkling-2",
    "thinkingmachines/Inkling-2-Small:together",
)


def test_inkling_teacher_approved_exactly_with_provider_suffix_only() -> None:
    for model in (
        "thinkingmachines/Inkling",
        "thinkingmachines/Inkling:together",
        "ThinkingMachines/inkling:fireworks-ai",
    ):
        assert is_approved_teacher_model(model), model
    for model in (*STUDENT_FAMILY_IDS, "thinkingmachines/Inkling:Together", "thinkingmachines/Inkling:"):
        assert not is_approved_teacher_model(model), model


def test_huggingface_router_selects_provider_key_env_without_extra_body(
    cli: _CollectorCli, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf-test-token")
    seen: list[str] = []

    def collect(**kw):
        seen.append(kw["provider_name"])
        return _rejected()

    cli.run(
        "--base-url",
        "https://router.huggingface.co/v1",
        "--model",
        "thinkingmachines/Inkling:together",
        collect=collect,
        targets={ENV_A: 1},
    )
    assert seen and set(seen) == {"huggingface"}
    assert _FakeOpenAI.constructed[-1]["api_key"] == "hf-test-token"
    assert _FakeOpenAI.constructed[-1]["base_url"] == "https://router.huggingface.co/v1"
    captured = _capture_extra_body(monkeypatch, ["thinkingmachines/Inkling:together"], "huggingface")
    assert captured == {"thinkingmachines/Inkling:together": None}


def test_mistral_large_teacher_approved_exactly_and_identity_handled() -> None:
    for ok in (
        "mistralai/Mistral-Large-4-1T-A52B",
        "mistralai/Mistral-Large-4-1T-A52B:together",
        "MistralAI/mistral-large-4-1t-a52b:fireworks-ai",
    ):
        assert is_approved_teacher_model(ok), ok
    for bad in (
        "mistralai/Mistral-Small-4",
        "mistralai/Mistral-Large-3",
        "mistralai/Mistral-Large-4-1T-A52B-extra",
        "mistralai/Mistral-Large-4-1T-A52B:Together",
    ):
        assert not is_approved_teacher_model(bad), bad

    assert (
        sanitize_teacher_persona("Mistral Large 4 will plan. Mistral-Large-4 is careful.")
        == "I will plan. I am careful."
    )
    assert sanitize_teacher_persona("Mistral Large has a plan.") == "I have a plan."
    assert (
        sanitize_teacher_persona("Mistral AI built me. Le Chat helps.")
        == "the assistant built me. the assistant helps."
    )
    for name in ("Mistral Large 4", "Mistral-Large-4", "Mistral Large", "Mistral AI", "Le Chat"):
        assert _PERSONA_LEAK_RE.search(f"I am {name}"), name
    wind = "A cold mistral wind blew; large gusts followed."
    assert sanitize_teacher_persona(wind) == wind and not _PERSONA_LEAK_RE.search(wind)


def test_muse_spark_teacher_approved_exactly_and_identity_handled() -> None:
    for ok in ("meta-models/Muse-Spark-Open-816B-A42B", "meta-models/Muse-Spark-Open-816B-A42B:together"):
        assert is_approved_teacher_model(ok), ok
    for bad in (
        "meta-models/Muse-Glimmer-30B",
        "meta-models/Muse-Spark-Open-816B-A42B-extra",
        "meta-llama/Llama-4-Maverick-17B-128E-Instruct",
    ):
        assert not is_approved_teacher_model(bad), bad
    for name in ("Muse Spark Open", "Muse Spark", "Muse-Spark", "Meta AI", "Meta Superintelligence"):
        assert sanitize_teacher_persona(f"{name} built me.") == "the assistant built me.", name
        assert _PERSONA_LEAK_RE.search(f"I am {name}"), name
    plain = "A spark of the muse lit the metadata parser."
    assert sanitize_teacher_persona(plain) == plain and not _PERSONA_LEAK_RE.search(plain)


def test_hy4_teacher_approved_exactly_and_identity_handled() -> None:
    for ok in ("tencent/Hy4", "tencent/Hy4:deepinfra", "Tencent/hy4:fireworks-ai"):
        assert is_approved_teacher_model(ok), ok
    for bad in ("tencent/Hy4-flash", "tencent/Hy4-flash:deepinfra", "tencent/Hy3", "tencent/Hy4-extra"):
        assert not is_approved_teacher_model(bad), bad
    for name, scrubbed in (
        ("Hy4", "I"),
        ("Hunyuan", "I"),
        ("Tencent Hunyuan", "I"),
        ("Tencent Yuanbao", "the assistant"),
        ("Yuanbao", "the assistant"),
    ):
        assert sanitize_teacher_persona(f"{name} built this.") == f"{scrubbed} built this.", name
        assert _PERSONA_LEAK_RE.search(f"I am {name}"), name
    for plain in ("The hy4x flag and why4 id stay.", "Tencent shipped a cloud SDK."):
        assert sanitize_teacher_persona(plain) == plain and not _PERSONA_LEAK_RE.search(plain)


def test_deepseek_v41_flash_1017_teacher_approved_exactly_and_identity_handled() -> None:
    for ok in (
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "deepseek-ai/DeepSeek-V4.1-Flash-1017:together",
        "DeepSeek-AI/deepseek-v4.1-flash-1017:fireworks-ai",
    ):
        assert is_approved_teacher_model(ok), ok
    for bad in (
        "deepseek-ai/DeepSeek-V4.1-Flash",
        "deepseek-ai/DeepSeek-V4-Flash-0731",
        "deepseek-ai/DeepSeek-V4-Pro",
        "deepseek-ai/DeepSeek-V4.1-Flash-1017-extra",
    ):
        assert not is_approved_teacher_model(bad), bad
    for name in ("DeepSeek-V4.1", "DeepSeek V4.1", "DeepSeek-V4", "DeepSeek V4", "DeepSeek Chat", "DeepSeek"):
        assert sanitize_teacher_persona(f"{name} built this.") == "I built this.", name
        assert _PERSONA_LEAK_RE.search(f"I am {name}"), name
    for plain in ("The deepseeker went deep to seek.",):
        assert sanitize_teacher_persona(plain) == plain and not _PERSONA_LEAK_RE.search(plain)


def test_row_reasoning_effort_label_default_custom_and_invalid(cli: _CollectorCli) -> None:
    def collect(**kw):
        assert kw["row_reasoning_effort"] == "medium"
        return _accepted(kw["env_name"], kw["seed"])

    cli.run(collect=collect, targets={ENV_A: 1})
    seen: list[str] = []

    def custom(**kw):
        seen.append(kw["row_reasoning_effort"])
        return _rejected()

    cli.run("--row-reasoning-effort", "high", collect=custom, targets={ENV_B: 1})
    assert seen and set(seen) == {"high"}
    before = list(_FakeOpenAI.constructed)
    with pytest.raises(SystemExit):
        cli.run("--row-reasoning-effort", "extreme", collect=custom, targets={ENV_B: 1})
    assert _FakeOpenAI.constructed == before


def test_token_budget_render_uses_the_row_effort() -> None:
    row = {"messages": [], "tools": "[]", "reasoning_effort": "high"}
    calls: list[str] = []
    tokenizer = _EffortProbeTokenizer(calls)
    assert _render_inkling_tokens(tokenizer, row) == 1 and calls == ["high"]
    assert _render_inkling_tokens(tokenizer, {"messages": [], "tools": "[]"}) == 1 and calls[-1] == "medium"


class _EffortProbeTokenizer:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def apply_chat_template(self, *args, **kwargs) -> str:
        self.calls.append(kwargs["reasoning_effort"])
        return "x"

    def __call__(self, text, add_special_tokens=False) -> dict:
        return {"input_ids": [0]}


def test_quarantined_rows_carry_the_requested_effort_label(monkeypatch: pytest.MonkeyPatch) -> None:
    traj = SimpleNamespace(messages=[SimpleNamespace(role="user", content="Solve.")], episode_invalid=False)

    class _Env:
        def reset(self, prompts, contexts):
            return ["ep"], [SimpleNamespace(trajectory=traj)]

        def get_tools_schema(self):
            return []

        def step(self, ep_ids, contents, contexts):
            reply = SimpleNamespace(
                role="tool", content="ok", to_dict=lambda include_thinking: {"role": "tool", "content": "ok"}
            )
            traj.messages.append(reply)
            return [SimpleNamespace(trajectory=traj, done=True)]

        def _grade_episode(self, trajectory, _):
            return SimpleNamespace(objective=1.0)

        def _release_episode(self, ep_id):
            return None

    call = {"id": "c0", "type": "function", "function": {"name": "submit", "arguments": "{}"}}
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="", reasoning_content="r", tool_calls=[call]))]
    )
    monkeypatch.setattr(collector, "_chat_with_backoff", lambda client, **kw: response)

    def episode(**kw):
        quarantined: list[dict] = []
        ok, reason, _, _ = run_single_episode(
            env=_Env(),
            client=None,  # type: ignore[arg-type]
            teacher_model="qwen4-max",
            env_name=ENV_A,
            domain="cybersecurity",
            seed=1,
            temperature=0.2,
            max_turns=2,
            max_turn_tokens=64,
            contaminated_13grams=set(),
            gates=CollectionGates(),
            inkling_tokenizer=None,
            quarantine_rows=quarantined,
            **kw,
        )
        assert not ok and reason == "too_few_turns"
        return quarantined[0]["reasoning_effort"]

    assert episode() == "medium"
    assert episode(row_reasoning_effort="high") == "high"


_FACTOR_HEADER = "\n".join(
    f"Static lab header line {i}: the analyst must inspect every artifact before submitting." for i in range(4)
)


def _factor_prompt(seed_lines: str) -> str:
    return f"{_FACTOR_HEADER}\n{seed_lines}"


def _seed_line(tag: str) -> str:
    return " ".join(f"{tag}{i}" for i in range(16))


def _write_eval_rows(path: Path, rows: list[tuple[str, int, str]]) -> Path:
    path.write_text("".join(json.dumps({"env_name": e, "seed": sd, "prompt": p}) + "\n" for e, sd, p in rows))
    return path


def _build_shared_matcher(tmp_path: Path):
    sealed_env = collector.SEALED_MCC_HOLDOUT_ENVS[0]
    sealed_prompt = " ".join(f"sealedword{i}" for i in range(40))
    factor_a = _factor_prompt(_seed_line("alpha"))
    factor_b = _factor_prompt(_seed_line("beta"))
    whole = _write_eval_rows(tmp_path / "whole.jsonl", [(sealed_env, 1, sealed_prompt)])
    factors = _write_eval_rows(tmp_path / "factors.jsonl", [(ENV_A, 9001, factor_a), (ENV_A, 9002, factor_b)])
    digest = tmp_path / "digest.json"
    digest.write_text(json.dumps({"hash_hex_len": 16}))
    return collector._load_contamination_index(digest, [whole, factors]), factor_a, sealed_prompt


def test_factor_rows_index_only_their_seed_specific_lines_and_sealed_rows_the_whole_body(tmp_path: Path) -> None:
    matcher, factor_a, sealed_prompt = _build_shared_matcher(tmp_path)
    assert not matcher.is_contaminated(_factor_prompt(_seed_line("gamma")))
    assert matcher.is_contaminated(_factor_prompt(_seed_line("alpha")))
    assert matcher.is_contaminated(f"{_FACTOR_HEADER}\n{_seed_line('gamma')}\n{_seed_line('beta')}")
    assert matcher.is_contaminated(factor_a)
    assert matcher.is_contaminated("intro words " + " ".join(sealed_prompt.split()[10:25]) + " outro")
    assert not matcher.is_contaminated(" ".join(f"unrelated{i}" for i in range(40)))


def test_episode_path_accepts_clean_factor_prompt_and_rejects_contaminated_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    matcher, factor_a, sealed_prompt = _build_shared_matcher(tmp_path)

    def run(prompt: str):
        class _Env:
            def reset(self, prompts, contexts):
                msgs = [SimpleNamespace(role="user", content=prompt)]
                return ["ep"], [SimpleNamespace(trajectory=SimpleNamespace(messages=msgs))]

            def get_tools_schema(self):
                return []

            def _release_episode(self, ep_id):
                return None

        return run_single_episode(
            env=_Env(),
            client=None,  # type: ignore[arg-type]
            teacher_model="qwen4-max",
            env_name=ENV_A,
            domain="cybersecurity",
            seed=1,
            temperature=0.2,
            max_turns=2,
            max_turn_tokens=64,
            contaminated_13grams=matcher,
            gates=CollectionGates(),
            inkling_tokenizer=None,
        )

    def _reached_the_model(client, **kwargs):
        raise RuntimeError("reached the model")

    monkeypatch.setattr(collector, "_chat_with_backoff", _reached_the_model)
    with pytest.raises(RuntimeError, match="reached the model"):
        run(_factor_prompt(_seed_line("gamma")))
    for contaminated in (factor_a, _factor_prompt(_seed_line("beta")), " ".join(sealed_prompt.split()[5:30])):
        assert run(contaminated)[:2] == (False, "prompt_contamination")


def _frozen_legacy_index(digest_path: Path, whole_path: Path, factors_path: Path) -> tuple[set, dict, set]:
    """The two-file construction as it was before the matcher took a sequence of holdout files."""
    hash13, norm = iter2_datasets._iter_13gram_hashes, iter2_datasets._sha256_norm
    strict: set[str] = set()
    nonstrict: dict[str, str] = {}
    exact: set[str] = set()
    digest = json.loads(digest_path.read_text())
    for vals in (digest.get("strict_13grams_by_source") or {}).values():
        strict.update(str(v) for v in vals)
    for src, vals in (digest.get("nonstrict_13grams_by_source") or {}).items():
        for v in vals:
            nonstrict.setdefault(str(v), str(src))
    for vals in (digest.get("exact_sha256_by_source") or {}).values():
        exact.update(str(v) for v in vals)
    for line in whole_path.read_text().splitlines():
        body = str(json.loads(line).get("prompt", "")).split("\n\n--- LAB TOOL INTERFACE ---")[0]
        if body:
            exact.add(norm(body))
            strict.update(hash13(body))
    by_env: dict[str, list[list[str]]] = {}
    for line in factors_path.read_text().splitlines():
        item = json.loads(line)
        body = str(item.get("prompt", "")).split("\n\n--- LAB TOOL INTERFACE ---")[0]
        if body:
            exact.add(norm(body))
            by_env.setdefault(str(item.get("env_name") or ""), []).append(body.splitlines())
    for env_lines in by_env.values():
        if len(env_lines) < 2:
            for lines in env_lines:
                strict.update(hash13("\n".join(lines)))
            continue
        common = set(env_lines[0])
        for lines in env_lines[1:]:
            common &= set(lines)
        for lines in env_lines:
            unique = "\n".join(ln for ln in lines if ln not in common)
            if unique:
                strict.update(hash13(unique))
    return strict, nonstrict, exact


def test_shared_matcher_reproduces_the_legacy_two_file_index_exactly(tmp_path: Path) -> None:
    sealed_env = collector.SEALED_MCC_HOLDOUT_ENVS[0]
    digest = tmp_path / "digest.json"
    digest.write_text(
        json.dumps(
            {
                "hash_hex_len": 16,
                "strict_13grams_by_source": {"a": ["1111111111111111"]},
                "nonstrict_13grams_by_source": {"b": ["2222222222222222"]},
                "exact_sha256_by_source": {"c": ["f" * 64]},
            }
        )
    )
    shared_line = _seed_line("sealedshared")
    whole = _write_eval_rows(
        tmp_path / "whole.jsonl",
        [(sealed_env, 1, f"{shared_line}\n{_seed_line('w')}"), (sealed_env, 2, f"{shared_line}\nshort")],
    )
    factors = _write_eval_rows(
        tmp_path / "factors.jsonl",
        [
            (ENV_A, 9001, _factor_prompt(_seed_line("one"))),
            (ENV_A, 9002, _factor_prompt(_seed_line("two"))),
            (ENV_B, 9001, _factor_prompt(_seed_line("solo"))),
        ],
    )
    new = iter2_datasets.DigestContaminationMatcher.from_paths(digest, [whole, factors])
    strict, nonstrict, exact = _frozen_legacy_index(digest, whole, factors)
    assert (new.strict_13grams, new.nonstrict_13grams, new.exact_sha256) == (strict, nonstrict, exact)
    assert len(strict) > 3 and len(exact) > 3
    assert new.is_contaminated(shared_line)


def test_extra_holdout_files_feed_the_matcher_and_the_forbidden_pairs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    extra_prompt = " ".join(f"extraword{i}" for i in range(30))
    extra = _write_eval_rows(tmp_path / "extra.jsonl", [(ENV_A, LO_A, extra_prompt)])
    args = SimpleNamespace(whole_holdout="w.jsonl", factors_holdout="f.jsonl", extra_holdout_jsonl=[str(extra)])
    paths = iter2_datasets.resolve_holdout_paths(args)
    assert paths == [Path("w.jsonl"), Path("f.jsonl"), extra]
    assert iter2_datasets.resolve_holdout_paths(SimpleNamespace(whole_holdout="w", factors_holdout="f")) == [
        Path("w"),
        Path("f"),
    ]
    assert (ENV_A, LO_A) in iter2_datasets.load_existing_pairs(tuple(paths))
    assert iter2_datasets.DigestContaminationMatcher.from_paths(tmp_path / "none.json", paths).is_contaminated(
        extra_prompt
    )
    monkeypatch.setattr(sys, "argv", ["build", "--help"])
    with pytest.raises(SystemExit):
        iter2_datasets.main()
    assert "--extra-holdout-jsonl" in capsys.readouterr().out


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


DIRECTORY_HEADER = (
    "env_name,path,readme_path,wave_id,wave,domain,execution_depth,artifact_type,split,default_seed,summary"
)
DIR_ENV = "dir_math_env"
DIR_ODD_ENV = "dir_odd_seed_env"
ODD_SEED = 4_203_457


def _write_directory(tmp_path: Path, *rows: tuple[str, str, str, str]) -> Path:
    """Rows are ``(env_name, domain, split, default_seed)``."""
    lines = [DIRECTORY_HEADER] + [f"{n},p,r,1,w,{d},x,y,{s},{seed},a summary, with comma" for n, d, s, seed in rows]
    path = tmp_path / "directory.csv"
    path.write_text("\n".join(lines).replace("a summary, with comma", '"a summary, with comma"') + "\n")
    return path


@pytest.fixture
def directory(tmp_path: Path) -> collector.EnvDirectory:
    path = _write_directory(
        tmp_path,
        (DIR_ENV, "Mathematics", "train", "3000000"),
        (DIR_ODD_ENV, "Systems & Kernel", "train", str(ODD_SEED)),
        (ENV_A, "Mathematics", "train", "777000"),
        ("dir_sealed_env", "Security", "sealed_holdout", "5000000"),
        ("dir_quarantined_env", "Security", "quarantined", "5100000"),
        ("dir_text_seed_env", "Cryptography", "train", "n/a"),
    )
    return collector.load_env_directory(path)


def test_directory_train_row_is_known_with_range_and_mapped_domain(directory: collector.EnvDirectory) -> None:
    assert collector._seed_range_for_env(DIR_ENV, directory) == (3_000_000, 3_008_999)
    assert collector._is_known_env(DIR_ENV, directory) and not collector._is_known_env(DIR_ENV)
    plan = build_curriculum_plan(
        (), curriculum="tiered", scale=1.0, explicit_envs=None, env_targets={DIR_ENV: 3, DIR_ODD_ENV: 2},
        directory=directory,
    )  # fmt: skip
    assert [(e, n, d) for e, _, n, _, d in plan] == [(DIR_ENV, 3, "mathematics"), (DIR_ODD_ENV, 2, "firmware_systems")]
    assert directory.summary()["known_envs"] == 3 and directory.summary()["refused_envs"] == 3
    assert directory.summary()["sha256"] == hashlib.sha256(Path(directory.path).read_bytes()).hexdigest()


def test_builtin_tables_win_over_the_directory(directory: collector.EnvDirectory) -> None:
    assert collector._seed_range_for_env(ENV_A, directory) == ENV_SEED_RANGES[ENV_A]
    plan = build_curriculum_plan(
        (ENV_A,), curriculum="tiered", scale=1.0, explicit_envs=None, env_targets={ENV_A: 2}, directory=directory
    )
    assert plan == [(ENV_A, 1, 2, (0.2, 0.5, 0.7), "cybersecurity")]


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("dir_sealed_env", "split is 'sealed_holdout'"),
        ("dir_quarantined_env", "split is 'quarantined'"),
        ("dir_text_seed_env", "default_seed 'n/a' is not an integer"),
    ],
)
def test_refused_directory_envs_fail_by_name_whichever_way_they_are_named(
    directory: collector.EnvDirectory, name: str, message: str
) -> None:
    with pytest.raises(ValueError, match=f"{name}: .*{message}"):
        build_curriculum_plan(
            (),
            curriculum="tiered",
            scale=1.0,
            explicit_envs=None,
            env_targets={DIR_ENV: 1, name: 1},
            directory=directory,
        )
    with pytest.raises(ValueError, match=message):
        build_curriculum_plan(
            (), curriculum="tiered", scale=1.0, explicit_envs=f"{DIR_ENV},{name}", directory=directory
        )


def test_directory_env_holdout_slice_is_relative_to_its_range_low(directory: collector.EnvDirectory) -> None:
    assert ODD_SEED % 10000 < 9000
    plan = [(DIR_ODD_ENV, 2, 5, (0.2,), "firmware_systems")]

    def seeds(offset: int) -> list[int]:
        tasks = build_interleaved_seed_tasks(
            plan, existing_keys=set(), existing_counts=Counter(), seed_offset=offset, pilot=False, directory=directory
        )
        return [t[2] for t in tasks]

    assert seeds(8999) == [ODD_SEED + 8999]
    assert seeds(9000) == []
    held = {"seed_range": (ODD_SEED, ODD_SEED + 8999)}
    assert collector.find_holdout_seed_exclusion(DIR_ODD_ENV, ODD_SEED + 8999, set(), **held) is None
    assert collector.find_holdout_seed_exclusion(DIR_ODD_ENV, ODD_SEED + 9000, set(), **held) == "holdout_seed_range"
    assert (
        collector.find_holdout_seed_exclusion(DIR_ODD_ENV, ODD_SEED + 5, {(DIR_ODD_ENV, ODD_SEED + 5)}, **held)
        == "holdout_pair_collision"
    )


def test_unknown_directory_domain_fails_at_load(tmp_path: Path) -> None:
    path = _write_directory(tmp_path, ("e1", "Astrology", "train", "100"))
    with pytest.raises(ValueError, match="domain 'Astrology'"):
        collector.load_env_directory(path)


def test_builtin_plan_is_unchanged_without_a_directory(directory: collector.EnvDirectory) -> None:
    expected_tiered = [
        (ENV_A, 1, 12, (0.2, 0.5, 0.7), "cybersecurity"),
        (ENV_B, 1, 8, (0.2, 0.5, 0.7), "cybersecurity"),
    ]
    explicit = f"{ENV_A},{ENV_B}"
    for kw in ({}, {"directory": directory}):
        plan = build_curriculum_plan((ENV_A, ENV_B), curriculum="tiered", scale=1.0, explicit_envs=explicit, **kw)
        assert plan == expected_tiered
        plan = build_curriculum_plan(
            (ENV_A, ENV_B), curriculum="tiered", scale=1.0, explicit_envs=None, env_targets={ENV_A: 3, ENV_B: 2}, **kw
        )
        assert [(e, n) for e, _, n, _, _ in plan] == [(ENV_A, 3), (ENV_B, 2)]
        tasks = build_interleaved_seed_tasks(
            [(ENV_A, 1, 2, (0.2, 0.5), "cybersecurity")],
            existing_keys=set(), existing_counts=Counter(), seed_offset=500, pilot=False, **kw,
        )  # fmt: skip
        assert tasks == [(ENV_A, "cybersecurity", 1510500 + i, (0.2, 0.5)) for i in range(5)]


def test_directory_env_seeds_are_default_seed_plus_offset_and_reach_the_cli_report(
    cli: _CollectorCli, directory: collector.EnvDirectory
) -> None:
    cli.run(
        "--env-directory-csv", directory.path, "--seed-offset", "7", "--pilot",
        collect=lambda **kw: _rejected(), targets={DIR_ENV: 2},
    )  # fmt: skip
    assert cli.scheduled == [(DIR_ENV, 3_000_007 + i) for i in range(2)]
    assert cli.report["env_directory"] == directory.summary()
    _FakeOpenAI.constructed = []
    with pytest.raises(ValueError, match="dir_sealed_env"):
        cli.run("--env-directory-csv", directory.path, collect=lambda **kw: _rejected(), targets={"dir_sealed_env": 1})
    assert _FakeOpenAI.constructed == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
