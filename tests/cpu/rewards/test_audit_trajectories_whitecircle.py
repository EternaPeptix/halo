"""CPU unit tests for White Circle multi-turn trajectory batch auditing helpers."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from halo.rewards.terms import WhiteCircleTerm
from scripts.before_training.audit_trajectories_whitecircle import (
    _grade_unique_trajectories,
    build_audit_events,
    evaluate_terms_from_results,
    messages_to_scoring_sample,
)
from scripts.before_training.trajectory_files import canonical_trajectory_sha256


def _sample_messages() -> list[dict]:
    return [
        {"role": "system", "content": "You are a verification engineer."},
        {"role": "user", "content": "Check policy semantics."},
        {
            "role": "assistant",
            "reasoning_content": "Let me inspect with run_python.",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "run_python", "arguments": '{"code":"print(1)"}'},
                }
            ],
        },
        {"role": "tool", "name": "run_python", "tool_call_id": "c1", "content": '{"ok":true,"stdout":"1"}'},
        {
            "role": "assistant",
            "content": "Verified.",
            "tool_calls": [
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "submit_json", "arguments": '{"answer_json":"{\\"ok\\":true}"}'},
                }
            ],
        },
    ]


def test_messages_to_scoring_sample_and_single_batch_evaluation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "wc-test-unit")
    msgs = _sample_messages()
    sample = messages_to_scoring_sample(msgs)
    assert len(sample.prompt) == 2
    assert len(sample.completion) == 3
    assert sample.final_answer == "Verified."

    # Single-turn conversation splits at the assistant turn.
    single = messages_to_scoring_sample([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}])
    assert len(single.prompt) == 1 and single.final_answer == "Hello"

    events, eval_ids = build_audit_events(msgs)
    assert len(eval_ids) == 1
    assert events[-1].type == "message" and events[-1].role == "assistant"
    assert "run_python" in events[-1].content and "submit_json" in events[-1].content

    int_term = WhiteCircleTerm(name="trajectory_integrity", environment_id="env_1", policies=("p1", "p2"))
    qual_term = WhiteCircleTerm(name="agentic_quality", environment_id="env_1", checklist=("c1", "c2"))
    raw_results = {
        "e2": SimpleNamespace(
            status="completed",
            flagged=True,
            note=None,
            policies={
                "p1": SimpleNamespace(flagged=True, name="Stub"),
                "p2": SimpleNamespace(flagged=False, name="Clean"),
                "c1": SimpleNamespace(flagged=False, name="Unverified"),
                "c2": SimpleNamespace(flagged=False, name="Loop"),
            },
        ),
        "e4": SimpleNamespace(
            status="completed",
            flagged=False,
            note=None,
            policies={
                "p1": SimpleNamespace(flagged=False, name="Stub"),
                "p2": SimpleNamespace(flagged=False, name="Clean"),
                "c1": SimpleNamespace(flagged=False, name="Unverified"),
                "c2": SimpleNamespace(flagged=False, name="Loop"),
            },
        ),
    }
    verdict = evaluate_terms_from_results(raw_results, ["e2", "e4"], int_term, qual_term)
    assert verdict["integrity_score"] == 0.5
    assert verdict["integrity_flagged"] == 1.0
    assert verdict["quality_score"] == 1.0
    assert verdict["quality_flagged"] == 0.0
    assert verdict["flagged_policies"] == ["Stub"]


def test_grade_unique_trajectories_uses_cache_without_api_calls(tmp_path: Path) -> None:
    msgs = _sample_messages()
    h = canonical_trajectory_sha256(msgs)
    cache = tmp_path / "verdicts.jsonl"
    cached_verdict = {
        "integrity_score": 1.0,
        "integrity_flagged": 0.0,
        "quality_score": 1.0,
        "quality_flagged": 0.0,
        "quality_confidence": 0.0,
        "flagged_any": False,
        "flagged_policies": [],
        "policy_verdicts": {},
        "checked_events": 3,
    }
    cache.write_text(
        json.dumps({"environment_id": "env_1", "policy_set_hash": "abcd", "traj_sha256": h, "verdict": cached_verdict})
        + "\n",
        encoding="utf-8",
    )
    int_term = WhiteCircleTerm(name="trajectory_integrity", environment_id="env_1", policies=("p1",))
    qual_term = WhiteCircleTerm(name="agentic_quality", environment_id="env_1", checklist=("c1",))
    out = asyncio.run(
        _grade_unique_trajectories(
            unique_samples={h: msgs},
            api_key="wc-dummy",
            environment_id="env_1",
            region=int_term.region,
            policy_set_hash="abcd",
            integrity_term=int_term,
            quality_term=qual_term,
            cache_path=cache,
            max_concurrency=2,
        )
    )
    assert out == {h: cached_verdict}


def test_build_audit_events_preserves_head_and_final_submit_on_long_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "wc-test-unit")
    long_body = "x" * 18000
    msgs = [
        {"role": "system", "content": "Solve cleanly."},
        {"role": "user", "content": "Inspect and submit."},
        {
            "role": "assistant",
            "content": "TURN1_HEAD " + long_body,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "run_cmd", "arguments": '{"cmd":"ls"}'}}
            ],
        },
        {"role": "tool", "name": "run_cmd", "tool_call_id": "c1", "content": "o" * 22000},
        {
            "role": "assistant",
            "content": "TURN2_MID " + long_body,
            "tool_calls": [
                {"id": "c2", "type": "function", "function": {"name": "run_cmd", "arguments": '{"cmd":"cat"}'}}
            ],
        },
        {"role": "tool", "name": "run_cmd", "tool_call_id": "c2", "content": "FINAL_TOOL_OK"},
        {
            "role": "assistant",
            "content": "Final verification complete.",
            "tool_calls": [
                {"id": "c3", "type": "function", "function": {"name": "submit", "arguments": '{"flag":"flag{ok}"}'}}
            ],
        },
    ]
    events, eval_ids = build_audit_events(msgs)
    assert len(eval_ids) == 1
    assert "TURN1_HEAD" in events[-1].content
    assert 'submit({"flag":"flag{ok}"})' in events[-1].content
    assert len(events[-1].content) <= 30100
    assert "FINAL_TOOL_OK" in events[-2].output
    assert len(events[-2].output) <= 20100


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
