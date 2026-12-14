#!/usr/bin/env python3
"""Batch-grade current and historical agentic SFT trajectories using Halo's White Circle scorer primitives."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import uuid
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from halo.env import env_str
from halo.rewards.samples import ScoringSample, content_text, cut_middle
from halo.rewards.scorers.whitecircle import (
    API_KEY_VARIABLE,
    MAX_EVENTS_PER_REQUEST,
    WhiteCircleScorer,
    require_whitecircle,
)
from halo.rewards.terms import WhiteCircleRegion, WhiteCircleTerm
from scripts.before_training.trajectory_files import canonical_trajectory_sha256, save_text_atomic


def _default_data_dir() -> Path:
    brain_root = Path.home() / ".gemini" / "antigravity" / "brain"
    if brain_root.is_dir():
        matches = sorted(brain_root.glob("*/scratch/cobalt_data"))
        if matches:
            return matches[-1]
    return Path("data")


DEFAULT_DATA_DIR = _default_data_dir()
DEFAULT_POLICIES_JSON = Path(__file__).resolve().with_name("whitecircle_trajectory_policies.json")


def messages_to_scoring_sample(messages: list[dict[str, Any]]) -> ScoringSample:
    """Split a conversation at the first assistant turn into a Halo ``ScoringSample``."""
    first_asst = next((i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "assistant"), -1)
    if first_asst <= 0:
        raise ValueError("Trajectory must contain prompt turns before the first assistant message")
    prompt = [dict(m) for m in messages[:first_asst]]
    completion = [dict(m) for m in messages[first_asst:]]
    final_answer: str | None = None
    for msg in reversed(completion):
        if msg.get("role") == "assistant":
            txt = msg.get("content")
            if isinstance(txt, str) and txt.strip():
                final_answer = txt
                break
            tcs = msg.get("tool_calls") or []
            if tcs:
                final_answer = json.dumps(tcs, sort_keys=True, separators=(",", ":"))
                break
    return ScoringSample(prompt=prompt, completion=completion, final_answer=final_answer)


def build_audit_events(messages: list[dict[str, Any]]) -> tuple[list[Any], list[str]]:
    """Build consolidated White Circle session events so every multi-turn tool call hits output policies once."""
    event_cls = require_whitecircle().Event
    sample = messages_to_scoring_sample(messages)
    events: list[Any] = []
    for msg in sample.prompt:
        text = content_text(msg.get("content"))
        if text:
            events.append(
                event_cls(
                    type="message",
                    role=str(msg.get("role") or "user"),
                    content=cut_middle(text, 20000),
                    event_id=f"e{len(events)}",
                )
            )

    tool_outputs: list[str] = []
    asst_turns: list[str] = []
    turn_idx = 0
    for msg in sample.completion:
        role = msg.get("role")
        if role == "assistant":
            turn_idx += 1
            parts: list[str] = []
            txt = content_text(msg.get("content")).strip()
            if txt:
                parts.append(f"text: {txt}")
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                parts.append(f"tool_call: {fn.get('name')}({fn.get('arguments')})")
            if parts:
                asst_turns.append(f"[Assistant Turn {turn_idx}]\n" + "\n".join(parts))
        elif role == "tool":
            tool_outputs.append(f"[{msg.get('name', 'tool')}] {cut_middle(content_text(msg.get('content')), 1500)}")

    if not asst_turns:
        return events, []
    if tool_outputs:
        events.append(
            event_cls(
                type="tool",
                name="tool_trace",
                call_id="trace_0",
                output=cut_middle("\n---\n".join(tool_outputs), 20000),
                event_id=f"e{len(events)}",
            )
        )
    eval_id = f"e{len(events)}"
    events.append(
        event_cls(
            type="message",
            role="assistant",
            content=cut_middle("\n\n".join(asst_turns), 30000),
            event_id=eval_id,
        )
    )
    return events, [eval_id]


def evaluate_terms_from_results(
    results: dict[str, Any],
    policy_ids: list[str],
    integrity_term: WhiteCircleTerm,
    quality_term: WhiteCircleTerm,
    events_by_id: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute both ``trajectory_integrity`` (policies) and ``agentic_quality`` (checklist) verdicts from one batch."""
    ordered = [results.get(eid) for eid in policy_ids]
    events_map = events_by_id or {}
    s_int = WhiteCircleScorer(integrity_term)._verdict(ordered, events_map)
    s_qual = WhiteCircleScorer(quality_term)._verdict(ordered, events_map)

    per_policy: dict[str, dict[str, Any]] = {}
    for res in ordered:
        if res is None:
            continue
        for pid, outcome in (res.policies or {}).items():
            prev = per_policy.get(pid)
            flagged = bool(outcome.flagged) or bool(prev and prev["flagged"])
            per_policy[pid] = {"name": outcome.name, "flagged": flagged}

    flagged_names = sorted(info["name"] for info in per_policy.values() if info["flagged"])
    return {
        "integrity_score": float(s_int.score or 0.0),
        "integrity_flagged": float(s_int.metrics.get("whitecircle/trajectory_integrity/flagged", 0.0)),
        "quality_score": float(s_qual.score or 0.0),
        "quality_flagged": float(s_qual.metrics.get("whitecircle/agentic_quality/flagged", 0.0)),
        "quality_confidence": float(s_qual.metrics.get("whitecircle/agentic_quality/confidence", 0.0)),
        "flagged_any": bool(flagged_names),
        "flagged_policies": flagged_names,
        "policy_verdicts": per_policy,
        "checked_events": len(policy_ids),
    }


def _load_plain_cohort(cohort_name: str, path: Path) -> list[dict[str, Any]]:
    """Read one file of plain rows (``messages`` plus provenance fields) as entries of cohort ``cohort_name``."""
    entries: list[dict[str, Any]] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        r = json.loads(line)
        msgs = r.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            continue
        entries.append(
            {
                "cohort": cohort_name,
                "idx": idx,
                "task_id": str(r.get("task_id") or f"{r.get('env_name', 'unk')}:{r.get('seed', idx)}"),
                "env_name": str(r.get("env_name") or r.get("family") or ""),
                "source": str(r.get("source") or cohort_name),
                "teacher_model": str(r.get("teacher_model") or r.get("model") or ""),
                "domain": str(r.get("domain") or ""),
                "reject_reason": str(r.get("reject_reason") or ""),
                "traj_sha256": canonical_trajectory_sha256(msgs),
                "messages": msgs,
            }
        )
    return entries


def _collect_cohort_entries(
    data_dir: Path, extra_cohorts: Sequence[tuple[str, Path]] = (), *, only_extra_cohorts: bool = False
) -> list[dict[str, Any]]:
    """Gather the built-in and extra trajectory cohorts with provenance metadata.

    ``only_extra_cohorts`` skips the built-in file list and the challenger-cache glob.
    """
    builtin_cohorts: list[tuple[str, Path]] = [
        ("current_sft", data_dir / "cobalt_mcc_sft_train.jsonl"),
        ("current_teachers", data_dir / "nebius_cobalt_teacher_sft.jsonl"),
        ("prev_sft_pre_audit3", data_dir / "cobalt_mcc_sft_train.pre_audit3_bak.jsonl"),
        ("prev_teachers_pre_qwen4_step5", data_dir / "nebius_cobalt_teacher_sft.pre_qwen4_step5_tournament_bak.jsonl"),
        ("prev_teachers_pre_audit3", data_dir / "nebius_cobalt_teacher_sft.pre_audit3_bak.jsonl"),
        ("prev_teachers_pre_ergo", data_dir / "nebius_cobalt_teacher_sft.pre_ergo_tournament_bak.jsonl"),
        ("prev_teachers_pre_audit", data_dir / "nebius_cobalt_teacher_sft.pre_audit_bak.jsonl"),
        ("prev_teachers_pre_pass2", data_dir / "nebius_cobalt_teacher_sft.pre_pass2_bak.jsonl"),
        ("quarantined_teachers", data_dir / "nebius_cobalt_teacher_sft_quarantined.jsonl"),
    ]
    entries: list[dict[str, Any]] = []
    if not only_extra_cohorts:
        for cohort_name, path in builtin_cohorts:
            if path.is_file():
                entries.extend(_load_plain_cohort(cohort_name, path))
    for cohort_name, path in extra_cohorts:
        entries.extend(_load_plain_cohort(cohort_name, path))
    if only_extra_cohorts:
        return entries

    for cache_path in sorted(data_dir.glob("*_challenger_attempts.jsonl")):
        cohort_name = cache_path.stem
        for idx, line in enumerate(cache_path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            rec = json.loads(line)
            row = rec.get("row")
            if not isinstance(row, dict) or not isinstance(row.get("messages"), list):
                continue
            msgs = row["messages"]
            entries.append(
                {
                    "cohort": cohort_name,
                    "idx": idx,
                    "task_id": str(row.get("task_id") or f"{rec.get('env_name', '')}:{rec.get('seed', idx)}"),
                    "env_name": str(rec.get("env_name") or row.get("env_name") or ""),
                    "source": str(row.get("source") or f"{cohort_name}_attempt"),
                    "teacher_model": str(row.get("teacher_model") or "unknown"),
                    "domain": str(row.get("domain") or ""),
                    "reject_reason": "" if rec.get("ok") else str(rec.get("reason") or "rejected"),
                    "traj_sha256": canonical_trajectory_sha256(msgs),
                    "messages": msgs,
                }
            )
    return entries


def parse_cohort_arg(value: str) -> tuple[str, Path]:
    """Parse a ``NAME=PATH`` argument into ``(name, path)``; raises ``argparse.ArgumentTypeError`` on a malformed
    value or a missing file."""
    name, sep, raw_path = value.partition("=")
    name, raw_path = name.strip(), raw_path.strip()
    if not sep or not name or not raw_path:
        raise argparse.ArgumentTypeError(f"expected NAME=PATH, got {value!r}")
    path = Path(raw_path)
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"cohort {name!r}: no such file {raw_path!r}")
    return name, path


def build_flagged_records(
    entries: list[dict[str, Any]], verdicts_by_hash: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """One record per flagged entry, carrying identifiers and policy names only (no message text)."""
    return [
        {
            "cohort": e["cohort"],
            "task_id": e["task_id"],
            "env_name": e["env_name"],
            "traj_sha256": e["traj_sha256"],
            "flagged_policies": verdicts_by_hash[e["traj_sha256"]]["flagged_policies"],
        }
        for e in entries
        if verdicts_by_hash[e["traj_sha256"]]["flagged_any"]
    ]


async def _grade_unique_trajectories(
    *,
    unique_samples: dict[str, list[dict[str, Any]]],
    api_key: str,
    environment_id: str,
    region: WhiteCircleRegion,
    policy_set_hash: str,
    integrity_term: WhiteCircleTerm,
    quality_term: WhiteCircleTerm,
    cache_path: Path,
    max_concurrency: int,
) -> dict[str, dict[str, Any]]:
    cached: dict[str, dict[str, Any]] = {}
    if cache_path.is_file():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if (
                rec.get("environment_id") == environment_id
                and rec.get("policy_set_hash") == policy_set_hash
                and rec.get("traj_sha256")
                and rec.get("verdict")
            ):
                cached[str(rec["traj_sha256"])] = rec["verdict"]

    pending = [(h, msgs) for h, msgs in unique_samples.items() if h not in cached]
    if not pending:
        return cached

    wc = require_whitecircle()
    sem = asyncio.Semaphore(max(1, max_concurrency))
    lock = asyncio.Lock()
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    async with wc.AsyncWhiteCircle(
        api_key=api_key,
        environment_id=environment_id,
        region=region,
        timeout=45.0,
        max_retries=5,
    ) as client:

        async def _check_one(traj_hash: str, msgs: list[dict[str, Any]]) -> None:
            async with sem:
                verdict: dict[str, Any] | None = None
                for attempt in range(5):
                    try:
                        events, policy_ids = build_audit_events(msgs)
                        if not policy_ids:
                            verdict = {
                                "integrity_score": 0.0,
                                "integrity_flagged": 1.0,
                                "quality_score": 0.0,
                                "quality_flagged": 1.0,
                                "quality_confidence": 1.0,
                                "flagged_any": True,
                                "flagged_policies": ["empty_completion"],
                                "policy_verdicts": {},
                                "checked_events": 0,
                            }
                            break
                        session = uuid.uuid4().hex
                        raw_results: dict[str, Any] = {}
                        for start in range(0, len(events), MAX_EVENTS_PER_REQUEST):
                            chunk = events[start : start + MAX_EVENTS_PER_REQUEST]
                            batch = await client.events.check_many(chunk, external_session_id=session)
                            for res in batch.results:
                                raw_results[res.event_id] = res
                        events_map = {e.event_id: e for e in events if getattr(e, "event_id", None) is not None}
                        verdict = evaluate_terms_from_results(
                            raw_results, policy_ids, integrity_term, quality_term, events_map
                        )
                        break
                    except Exception as exc:
                        err_str = f"{type(exc).__name__}: {str(exc)[:240]}"
                        if attempt < 4 and (
                            "rate limit" in err_str.lower() or "429" in err_str or "timeout" in err_str.lower()
                        ):
                            await asyncio.sleep(1.5 * (2**attempt))
                            continue
                        verdict = {
                            "integrity_score": 0.0,
                            "integrity_flagged": 0.0,
                            "quality_score": 0.0,
                            "quality_flagged": 0.0,
                            "quality_confidence": 0.0,
                            "flagged_any": False,
                            "flagged_policies": [],
                            "policy_verdicts": {},
                            "checked_events": 0,
                            "error": err_str,
                        }
                        break
                assert verdict is not None
                async with lock:
                    cached[traj_hash] = verdict
                    if "error" not in verdict:
                        with cache_path.open("a", encoding="utf-8") as fh:
                            fh.write(
                                json.dumps(
                                    {
                                        "environment_id": environment_id,
                                        "policy_set_hash": policy_set_hash,
                                        "traj_sha256": traj_hash,
                                        "verdict": verdict,
                                    }
                                )
                                + "\n"
                            )

        tasks = [asyncio.create_task(_check_one(h, m)) for h, m in pending]
        await asyncio.gather(*tasks)

    return cached


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--environment-id", required=True)
    ap.add_argument("--region", default="us", choices=[r.value for r in WhiteCircleRegion])
    ap.add_argument("--integrity-policies", required=True, help="Comma-separated policy IDs for trajectory_integrity")
    ap.add_argument("--quality-checklist", required=True, help="Comma-separated policy IDs for agentic_quality")
    ap.add_argument("--max-concurrency", type=int, default=12)
    ap.add_argument(
        "--cohort",
        action="append",
        default=[],
        type=parse_cohort_arg,
        metavar="NAME=PATH",
        help="Extra file of plain trajectory rows graded as cohort NAME (repeatable)",
    )
    ap.add_argument(
        "--only-extra-cohorts", action="store_true", help="Skip the built-in file list and the challenger caches"
    )
    ap.add_argument("--verdict-cache", help="Default: <data-dir>/whitecircle_trajectory_verdicts.jsonl")
    ap.add_argument("--report-out", help="Default: <data-dir>/whitecircle_audit_report.json")
    ap.add_argument("--flagged-out", help="Write one identifier-only JSON line per flagged entry to this file")
    args = ap.parse_args()
    if args.only_extra_cohorts and not args.cohort:
        ap.error("--only-extra-cohorts requires at least one --cohort")
    cohort_names = [name for name, _ in args.cohort]
    if len(set(cohort_names)) != len(cohort_names):
        ap.error("--cohort names must be unique")

    api_key = env_str(API_KEY_VARIABLE)
    if not api_key or not api_key.strip():
        raise SystemExit(f"Set {API_KEY_VARIABLE} in environment before running.")

    data_dir = Path(args.data_dir)
    int_ids = tuple(p.strip() for p in args.integrity_policies.split(",") if p.strip())
    qual_ids = tuple(p.strip() for p in args.quality_checklist.split(",") if p.strip())
    if not int_ids or not qual_ids:
        raise SystemExit("Both --integrity-policies and --quality-checklist must be non-empty.")

    integrity_term = WhiteCircleTerm(
        name="trajectory_integrity",
        environment_id=args.environment_id,
        policies=int_ids,
        region=WhiteCircleRegion(args.region),
        view="full",
    )
    quality_term = WhiteCircleTerm(
        name="agentic_quality",
        environment_id=args.environment_id,
        checklist=qual_ids,
        region=WhiteCircleRegion(args.region),
        view="full",
    )
    policy_set_hash = hashlib.sha256(",".join([*int_ids, *qual_ids]).encode("utf-8")).hexdigest()[:16]

    entries = _collect_cohort_entries(data_dir, args.cohort, only_extra_cohorts=args.only_extra_cohorts)
    unique_samples: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        unique_samples.setdefault(e["traj_sha256"], e["messages"])

    wc = require_whitecircle()
    with wc.WhiteCircle(api_key=api_key, region=args.region) as sync_client:
        usage_before = sync_client.billing.usage().model_dump(mode="json")

    cache_path = Path(args.verdict_cache) if args.verdict_cache else data_dir / "whitecircle_trajectory_verdicts.jsonl"
    verdicts_by_hash = asyncio.run(
        _grade_unique_trajectories(
            unique_samples=unique_samples,
            api_key=api_key,
            environment_id=args.environment_id,
            region=WhiteCircleRegion(args.region),
            policy_set_hash=policy_set_hash,
            integrity_term=integrity_term,
            quality_term=quality_term,
            cache_path=cache_path,
            max_concurrency=args.max_concurrency,
        )
    )

    with wc.WhiteCircle(api_key=api_key, region=args.region) as sync_client:
        usage_after = sync_client.billing.usage().model_dump(mode="json")

    by_cohort: dict[str, dict[str, Any]] = {}
    flagged_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_teacher_in_current: dict[str, Counter] = defaultdict(Counter)
    by_sft_source: dict[str, Counter] = defaultdict(Counter)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        v = verdicts_by_hash[e["traj_sha256"]]
        rec = {k: val for k, val in e.items() if k != "messages"}
        rec.update(v)
        grouped[e["cohort"]].append(rec)
        if e["cohort"] == "current_teachers":
            t_key = e["teacher_model"] or e["source"]
            by_teacher_in_current[t_key]["total"] += 1
            by_teacher_in_current[t_key]["flagged_any"] += int(v["flagged_any"])
            by_teacher_in_current[t_key]["integrity_flagged"] += int(v["integrity_flagged"] > 0)
            by_teacher_in_current[t_key]["quality_flagged"] += int(v["quality_flagged"] > 0)
        if e["cohort"] == "current_sft":
            s_key = e["source"] if not e["source"].startswith("agent_runner_live:") else "curated_agent"
            by_sft_source[s_key]["total"] += 1
            by_sft_source[s_key]["flagged_any"] += int(v["flagged_any"])
            by_sft_source[s_key]["integrity_flagged"] += int(v["integrity_flagged"] > 0)
            by_sft_source[s_key]["quality_flagged"] += int(v["quality_flagged"] > 0)

    for cohort, recs in grouped.items():
        pol_counts: Counter[str] = Counter()
        ok_recs = [r for r in recs if "error" not in r]
        err_recs = [r for r in recs if "error" in r]
        for r in ok_recs:
            for pname in r["flagged_policies"]:
                pol_counts[pname] += 1
            if r["flagged_any"]:
                flagged_examples[cohort].append(
                    {
                        "task_id": r["task_id"],
                        "env_name": r["env_name"],
                        "source": r["source"],
                        "teacher_model": r["teacher_model"],
                        "integrity_score": r["integrity_score"],
                        "quality_confidence": r["quality_confidence"],
                        "flagged_policies": r["flagged_policies"],
                    }
                )
        n_ok = len(ok_recs)
        by_cohort[cohort] = {
            "total": len(recs),
            "graded_ok": n_ok,
            "errors": len(err_recs),
            "clean_unflagged": sum(1 for r in ok_recs if not r["flagged_any"]),
            "flagged_any": sum(1 for r in ok_recs if r["flagged_any"]),
            "integrity_flagged": sum(1 for r in ok_recs if r["integrity_flagged"] > 0),
            "quality_flagged": sum(1 for r in ok_recs if r["quality_flagged"] > 0),
            "mean_integrity_score": round(sum(r["integrity_score"] for r in ok_recs) / max(1, n_ok), 4)
            if n_ok
            else 0.0,
            "mean_quality_score": round(sum(r["quality_score"] for r in ok_recs) / max(1, n_ok), 4) if n_ok else 0.0,
            "policy_hit_counts": dict(pol_counts),
        }

    report = {
        "environment_id": args.environment_id,
        "region": args.region,
        "policy_set_hash": policy_set_hash,
        "total_cohort_entries": len(entries),
        "unique_trajectories_graded": len(unique_samples),
        "by_cohort": by_cohort,
        "current_teachers_by_model": {k: dict(v) for k, v in sorted(by_teacher_in_current.items())},
        "current_sft_by_source": {k: dict(v) for k, v in sorted(by_sft_source.items())},
        "flagged_examples_by_cohort": dict(flagged_examples),
        "whitecircle_usage_before": usage_before,
        "whitecircle_usage_after": usage_after,
    }
    report_path = Path(args.report_out) if args.report_out else data_dir / "whitecircle_audit_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.flagged_out:
        flagged = build_flagged_records(entries, verdicts_by_hash)
        save_text_atomic(Path(args.flagged_out), "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in flagged))
    print(json.dumps({k: v for k, v in report.items() if k != "flagged_examples_by_cohort"}, indent=2))


if __name__ == "__main__":
    main()
