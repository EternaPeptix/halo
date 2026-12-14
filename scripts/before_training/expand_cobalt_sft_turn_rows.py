"""Expand whole-trajectory SFT rows into one row per assistant turn, earlier turns' reasoning removed as the
inference clients send history, for ``train_on_last_assistant_only`` training."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer, PreTrainedTokenizer

from halo.data.chat_render import render_conversation, tokenize_rendered
from halo.environments.episodes.messages import REASONING_KEYS, Message, engine_view
from scripts.before_training.harvest_raft_trajectories import validate_reasoning_effort
from scripts.before_training.trajectory_files import save_text_atomic

STRIPPED_REASONING_KEYS = (*REASONING_KEYS, "reasoning")
DEFAULT_SEED = 20261203
EXPANSION_FIELDS = ("source_task_id", "turn_index", "num_target_turns")


def load_jsonl_rows(paths: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    return rows


def get_reasoning(message: dict[str, Any]) -> str:
    return next((message[key] for key in STRIPPED_REASONING_KEYS if message.get(key)), "")


def is_target_turn(message: dict[str, Any]) -> bool:
    return message["role"] == "assistant" and bool(message.get("content") or message.get("tool_calls"))


def validate_unexpanded(row: dict[str, Any]) -> None:
    carried = [field for field in ("turn_index", "source_task_id") if field in row]
    if carried:
        raise ValueError(f"row {row.get('task_id')!r} already carries {carried}; it was expanded before")


def build_history_without_reasoning(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Every message as an inference client sends it back (``Message.to_dict(include_thinking=False)`` of the
    ``engine_view`` without carried reasoning). Raises if that drops anything beyond the reasoning keys."""
    messages = row["messages"]
    history = [m.to_dict(include_thinking=False) for m in engine_view([Message.from_dict(d) for d in messages], False)]
    for original, sent in zip(messages, history, strict=True):
        expected = {k: v for k, v in original.items() if k not in STRIPPED_REASONING_KEYS}
        if sent != expected:
            raise ValueError(
                f"row {row.get('task_id')!r}: the client message path changes more than reasoning on a "
                f"{original['role']!r} message (keys {sorted(original)})"
            )
    return history


def validate_tool_call_ids(row: dict[str, Any], history: list[dict[str, Any]]) -> None:
    """Raises when a tool message answers a call no earlier assistant message made."""
    issued: set[str] = set()
    for index, message in enumerate(history):
        if message["role"] == "assistant":
            issued.update(call["id"] for call in message.get("tool_calls") or [])
        elif message["role"] == "tool" and message.get("tool_call_id") not in issued:
            raise ValueError(
                f"row {row.get('task_id')!r}: tool message {index} answers call id "
                f"{message.get('tool_call_id')!r}, which no earlier assistant message issued"
            )


def select_turns(turns: list[int], max_turns: int, seed: int, task_id: str) -> list[int]:
    """All ``turns``, or with more than ``max_turns``: the first, the last and a seeded sample of the rest."""
    if not max_turns or len(turns) <= max_turns:
        return turns
    middle = random.Random(f"{seed}:{task_id}").sample(turns[1:-1], max_turns - 2)
    return [turns[0], *sorted(middle), turns[-1]]


def is_relabelled(row: dict[str, Any], effort: str | None, keep_sources: tuple[str, ...]) -> bool:
    """Whether ``row`` takes the ``effort`` label: one is set and no kept-source substring is in ``source``."""
    source = str(row.get("source", ""))
    return effort is not None and not any(keep in source for keep in keep_sources)


def render_text(
    tokenizer: PreTrainedTokenizer,
    row: dict[str, Any],
    messages: list[dict[str, Any]],
    *,
    generation_prompt: bool = False,
) -> str:
    return render_conversation(
        tokenizer,
        messages,
        row,
        conversation_field="messages",
        tools_field="tools",
        reasoning_effort_field="reasoning_effort",
        add_generation_prompt=generation_prompt,
    )


def token_count(tokenizer: PreTrainedTokenizer, text: str) -> int:
    return len(tokenize_rendered(tokenizer, text)["input_ids"])


def render_token_count(tokenizer: PreTrainedTokenizer, row: dict[str, Any]) -> int:
    return token_count(tokenizer, render_text(tokenizer, row, row["messages"]))


def target_turn_tokens(tokenizer: PreTrainedTokenizer, row: dict[str, Any]) -> int:
    """Tokens the model must generate for ``row``: its full render minus the render of everything before the last
    message with the generation prompt, which must be a text prefix of the full render."""
    full = render_text(tokenizer, row, row["messages"])
    prefix = render_text(tokenizer, row, row["messages"][:-1], generation_prompt=True)
    if not full.startswith(prefix):
        raise ValueError(
            f"row {row.get('task_id')!r}: the generation-prompt render is not a prefix of the full render"
        )
    return token_count(tokenizer, full) - token_count(tokenizer, prefix)


SPLIT_MEASURES = ("turn", "reasoning")
DEFAULT_SPLIT_BOUNDS = {"turn": (512, 1024), "reasoning": (150, 400)}


def reasoning_tokens(tokenizer: PreTrainedTokenizer, message: dict[str, Any]) -> int:
    """Tokens of the reasoning text ``message`` carries (the tokenizer on the raw string, no special tokens); 0 when
    it carries none."""
    text = get_reasoning(message)
    return len(tokenizer(text, add_special_tokens=False)["input_ids"]) if text else 0


def summarize_counts(values: list[int]) -> dict[str, float] | None:
    if not values:
        return None
    return {"min": min(values), "median": statistics.median(values), "max": max(values)}


def quantile_of(ordered: list[int], q: float) -> int:
    """The ``q`` quantile of an ascending list by the index rule the report's ``p90`` uses: ``ordered[int(q * (n - 1))]``."""
    return ordered[int(q * (len(ordered) - 1))]


def length_stats(values: list[int]) -> dict[str, Any]:
    """Count, mean, median, p75/p90/p95/p99, max and the shares above 1,024 and 1,536 of target-turn token counts."""
    ordered = sorted(values)
    if not ordered:
        return {"count": 0}
    return {
        "count": len(ordered),
        "mean": round(statistics.fmean(ordered), 2),
        "median": statistics.median(ordered),
        "p75": quantile_of(ordered, 0.75),
        "p90": quantile_of(ordered, 0.9),
        "p95": quantile_of(ordered, 0.95),
        "p99": quantile_of(ordered, 0.99),
        "max": ordered[-1],
        "share_above_1024": round(sum(v > 1024 for v in ordered) / len(ordered), 4),
        "share_above_1536": round(sum(v > 1536 for v in ordered) / len(ordered), 4),
    }


class EffortSplitError(ValueError):
    """The length-based labelling options contradict each other or the input."""


def split_bounds(measure: str, split_min: int | None, split_max: int | None) -> tuple[int, int]:
    """The clamp of a derived N: the given bounds, else the measure's defaults (turn 512 / 1024, reasoning 150 / 400)."""
    default_low, default_high = DEFAULT_SPLIT_BOUNDS[measure]
    return (default_low if split_min is None else split_min), (default_high if split_max is None else split_max)


def check_split_options(
    *,
    split_measure: str | None = None,
    exempt_sources: tuple[str, ...] = (),
    match_reference: bool = False,
    set_reasoning_effort: str | None,
    tokenizer: PreTrainedTokenizer | None,
    effort_split_tokens: int | None,
    effort_above: str | None,
    reference_sources: tuple[str, ...],
    reference_quantile: float | None,
    split_min: int | None,
    split_max: int | None,
) -> bool:
    """Raises ``EffortSplitError`` for contradictory options; returns whether length-based labelling is on."""
    validate_reasoning_effort(effort_above)
    if split_measure is not None and split_measure not in SPLIT_MEASURES:
        raise EffortSplitError(f"--effort_split_measure must be one of {list(SPLIT_MEASURES)}, got {split_measure!r}")
    active = effort_split_tokens is not None or bool(reference_sources)
    if not active:
        stray = {
            "effort_split_measure": split_measure,
            "effort_split_exempt_source": exempt_sources or None,
            "effort_split_match_reference": match_reference or None,
            "effort_above": effort_above,
            "effort_reference_quantile": reference_quantile,
            "effort_split_min": split_min,
            "effort_split_max": split_max,
        }
        given = sorted(name for name, value in stray.items() if value is not None)
        if given:
            raise EffortSplitError(f"{given} need --effort_split_tokens or --effort_reference_source")
        return False
    measure = split_measure or "turn"
    if effort_split_tokens is not None and reference_sources:
        raise EffortSplitError("--effort_split_tokens (a fixed N) and --effort_reference_source contradict each other")
    if match_reference and not reference_sources:
        raise EffortSplitError(
            "--effort_split_match_reference needs --effort_reference_source (a fixed N has no reference)"
        )
    if set_reasoning_effort is None:
        raise EffortSplitError("length-based labelling needs --set_reasoning_effort (the label of rows at or below N)")
    if tokenizer is None:
        raise EffortSplitError("length-based labelling needs a tokenizer")
    if effort_split_tokens is not None:
        if effort_split_tokens < 1:
            raise EffortSplitError(f"--effort_split_tokens must be at least 1, got {effort_split_tokens}")
        if reference_quantile is not None or split_min is not None or split_max is not None:
            raise EffortSplitError("the quantile and its bounds belong to --effort_reference_source, not a fixed N")
    quantile = 0.9 if reference_quantile is None else reference_quantile
    if not 0 < quantile < 1:
        raise EffortSplitError(f"--effort_reference_quantile must be inside (0, 1), got {quantile}")
    low, high = split_bounds(measure, split_min, split_max)
    if reference_sources and not 1 <= low <= high:
        raise EffortSplitError(f"--effort_split_min {low} and --effort_split_max {high} must satisfy 1 <= min <= max")
    return True


MATCH_QUANTILES = (0.5, 0.75, 0.9, 0.95, 0.99)


def match_bin_quantiles(quantile: float) -> tuple[float, ...]:
    """Reference quantiles above the split quantile ``q`` that edge the bins: ``(1 + q) / 2``, ``1 - (1 - q) / 10``
    and the maximum (for q = 0.9: 0.95, 0.99, 1.0)."""
    return ((1 + quantile) / 2, 1 - (1 - quantile) / 10, 1.0)


def match_reference_labels(
    candidates: list[dict[str, Any]],
    *,
    reference: list[int],
    split_tokens: int,
    quantile: float,
    seed: int,
    base_label: str,
    above_label: str,
) -> dict[str, Any]:
    """Relabel, in place, the rows above the split so that the rows keeping ``base_label`` follow the reference.

    ``candidates`` are the rows about to be written (after turn sampling and the caps); each holds ``expanded``, the
    ``measured`` value, ``relabel`` and ``exempt``. The eligible rows are the non-exempt relabelled ones. Edges: the
    split, then the reference's (1 + q) / 2 quantile, its 1 - (1 - q) / 10 quantile and its maximum (never below the
    split); a row above the reference maximum is always ``above_label``. With n0 eligible rows at or below the split
    and the reference's shares s0 (at or below the split) and s_b (in bin b), bin b keeps round(n0 * s_b / s0) rows
    at ``base_label`` (at most its row count), chosen by the lowest sha256 of ``seed:task_id``; the others take
    ``above_label``. Returns the report block."""
    ordered = sorted(reference)
    total = len(ordered)
    edges = [split_tokens]
    for q in match_bin_quantiles(quantile):
        edges.append(max(edges[-1], quantile_of(ordered, q)))
    shares = [sum(1 for v in ordered if lo < v <= hi) / total for lo, hi in zip(edges, edges[1:], strict=False)]
    share_low = sum(1 for v in ordered if v <= split_tokens) / total
    if share_low == 0:
        raise EffortSplitError("the reference has no turn at or below the split; its share cannot be matched")
    eligible = [c for c in candidates if c["relabel"] and not c["exempt"]]
    n_low = sum(1 for c in eligible if c["measured"] <= split_tokens)
    bins = []
    for number, (lo, hi) in enumerate(zip(edges, edges[1:], strict=False)):
        rows = [c for c in eligible if lo < c["measured"] <= hi]
        target = min(round(n_low * shares[number] / share_low), len(rows))
        rows.sort(key=lambda c: hashlib.sha256(f"{seed}:{c['expanded']['task_id']}".encode()).hexdigest())
        for c in rows[:target]:
            c["expanded"] = {**c["expanded"], "reasoning_effort": base_label}
            c["relabelled_to_base"] = True
        bins.append(
            {
                "above": lo,
                "up_to": hi,
                "reference_share": round(shares[number], 4),
                "rows_available": len(rows),
                "target": round(n_low * shares[number] / share_low),
                "kept_at_base_label": target,
            }
        )
    top = edges[-1]
    final = sorted(c["measured"] for c in eligible if c["expanded"]["reasoning_effort"] == base_label)
    return {
        "bin_quantiles": [quantile, *match_bin_quantiles(quantile)],
        "edges": edges,
        "reference_share_at_or_below_split": round(share_low, 4),
        "rows_at_or_below_split": n_low,
        "bins": bins,
        "rows_above_reference_max": sum(1 for c in eligible if c["measured"] > top),
        "base_label_rows": len(final),
        "quantiles": {
            "quantile": list(MATCH_QUANTILES),
            "matched_rows": [quantile_of(final, q) if final else None for q in MATCH_QUANTILES],
            "reference": [quantile_of(ordered, q) for q in MATCH_QUANTILES],
        },
    }


def prepare_row(
    row: dict[str, Any],
    *,
    set_reasoning_effort: str | None,
    keep_effort_sources: tuple[str, ...],
    require_reasoning_on_target: bool,
    tokenizer: PreTrainedTokenizer | None,
    max_target_turn_tokens: int,
    measure: bool,
) -> dict[str, Any]:
    """Validate ``row`` and find its target turns. Target-turn tokens (``turn_tokens``, counted once on the row
    rendered with its base label: ``set_reasoning_effort``, or its own label for a kept source) are measured when
    ``measure`` is set; ``fits`` are the eligible turns within ``max_target_turn_tokens``."""
    validate_unexpanded(row)
    history = build_history_without_reasoning(row)
    validate_tool_call_ids(row, history)
    relabel = is_relabelled(row, set_reasoning_effort, keep_effort_sources)
    base = {**row, "reasoning_effort": set_reasoning_effort} if relabel else row
    messages = row["messages"]
    targets = [i for i, m in enumerate(messages) if is_target_turn(m)]
    eligible = [i for i in targets if get_reasoning(messages[i]) or not require_reasoning_on_target]
    turn_tokens: dict[int, int] = {}
    reasoning: dict[int, int] = {}
    fits = eligible
    if measure:
        for i in eligible:
            turn_tokens[i] = target_turn_tokens(tokenizer, {**base, "messages": [*history[:i], messages[i]]})
            reasoning[i] = reasoning_tokens(tokenizer, messages[i])
        if max_target_turn_tokens:
            fits = [i for i in eligible if turn_tokens[i] <= max_target_turn_tokens]
    return {
        "row": row,
        "history": history,
        "relabel": relabel,
        "base": base,
        "targets": targets,
        "eligible": eligible,
        "fits": fits,
        "turn_tokens": turn_tokens,
        "reasoning_tokens": reasoning,
    }


def expand_rows(
    rows: list[dict[str, Any]],
    *,
    max_turn_rows_per_trajectory: int,
    seed: int,
    require_reasoning_on_target: bool,
    tokenizer: PreTrainedTokenizer | None,
    max_row_tokens: int,
    set_reasoning_effort: str | None = None,
    keep_effort_sources: tuple[str, ...] = (),
    max_target_turn_tokens: int = 0,
    effort_split_tokens: int | None = None,
    effort_above: str | None = None,
    effort_reference_sources: tuple[str, ...] = (),
    effort_reference_quantile: float | None = None,
    effort_split_min: int | None = None,
    effort_split_max: int | None = None,
    effort_split_measure: str | None = None,
    effort_split_exempt_sources: tuple[str, ...] = (),
    effort_split_match_reference: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Expand ``rows``; with ``set_reasoning_effort`` every output row takes that label except rows whose
    ``source`` contains one of ``keep_effort_sources``. With ``max_target_turn_tokens`` a turn whose generated
    tokens exceed it is no row (it stays as context in later rows) and is excluded before the turn cap picks.

    Length-based labelling (``effort_split_tokens`` N, or ``effort_reference_sources``): a row that takes the
    ``set_reasoning_effort`` label takes ``effort_above`` (default ``high``) instead when its target turn generates
    more than N tokens. With reference sources N is the ``effort_reference_quantile`` (default 0.9, index rule
    ``ordered[int(q * (n - 1))]``) of the target-turn tokens of the eligible turns (within the
    ``max_target_turn_tokens`` cap, before the turn cap picks) of the trajectories whose ``source`` contains one
    of them, clamped to ``effort_split_min`` (default 512) and ``effort_split_max`` (default 1024). A kept source's
    rows keep their own label. A turn's tokens are counted once, by ``target_turn_tokens`` on the row rendered with
    the base label (``set_reasoning_effort``, or the kept source's own label); the label that follows may change the
    render of the written row by a few tokens, and the decision uses the base-label count.

    ``effort_split_measure`` picks what N is compared with: ``turn`` (the target turn's generated tokens, default) or
    ``reasoning`` (the tokenizer, without special tokens, on the reasoning text the target turn carries; defaults to
    bounds 150 / 400 instead of 512 / 1024). It governs the split, the reference quantile and the report's
    ``target_turn_token_stats``; ``max_target_turn_tokens`` still caps the whole turn, and ``token_composition``
    reports both measures. Rows whose ``source`` contains one of ``effort_split_exempt_sources`` always take the base
    label, whatever their length (they may also be reference sources).

    ``effort_split_match_reference`` (needs reference sources) keeps "medium" matched to the reference's whole length
    distribution instead of cutting it off at N: see ``match_reference_labels``. The per-bin counts are computed on
    the rows that are actually written (after turn sampling and the caps), in a pass before they are collected. The
    row-token cap is applied before it, on the render under the label of the plain split; the rows that return to
    the base label are re-rendered for the token total."""
    validate_reasoning_effort(set_reasoning_effort)
    if max_target_turn_tokens and tokenizer is None:
        raise ValueError("max_target_turn_tokens needs a tokenizer")
    split_on = check_split_options(
        split_measure=effort_split_measure,
        exempt_sources=effort_split_exempt_sources,
        match_reference=effort_split_match_reference,
        set_reasoning_effort=set_reasoning_effort,
        tokenizer=tokenizer,
        effort_split_tokens=effort_split_tokens,
        effort_above=effort_above,
        reference_sources=effort_reference_sources,
        reference_quantile=effort_reference_quantile,
        split_min=effort_split_min,
        split_max=effort_split_max,
    )
    above_label = effort_above or "high"
    split_measure = effort_split_measure or "turn"
    measured_key = "turn_tokens" if split_measure == "turn" else "reasoning_tokens"
    measure = bool(max_target_turn_tokens) or split_on
    dropped = Counter(no_reasoning=0, turn_cap=0, token_cap=0)
    written: list[dict[str, Any]] = []
    rows_per_trajectory: list[int] = []
    target_turns_found = 0
    original_tokens = expanded_tokens = 0
    expanded_lengths: list[int] = []
    relabelled = 0
    target_lengths: list[int] = []
    length_records: list[tuple[str, str, int, int]] = []
    candidates: list[dict[str, Any]] = []
    lost_final_turn = 0

    prepared = [
        prepare_row(
            row,
            set_reasoning_effort=set_reasoning_effort,
            keep_effort_sources=keep_effort_sources,
            require_reasoning_on_target=require_reasoning_on_target,
            tokenizer=tokenizer,
            max_target_turn_tokens=max_target_turn_tokens,
            measure=measure,
        )
        for row in rows
    ]
    split_info: dict[str, Any] | None = None
    reference: list[int] = []
    quantile = 0.9
    split_tokens = effort_split_tokens
    if effort_reference_sources:
        matched = [
            p for p in prepared if any(ref in str(p["row"].get("source", "")) for ref in effort_reference_sources)
        ]
        if not matched:
            raise EffortSplitError(f"--effort_reference_source {list(effort_reference_sources)} matches no trajectory")
        reference = sorted(p[measured_key][i] for p in matched for i in p["fits"])
        if not reference:
            raise EffortSplitError(
                f"--effort_reference_source {list(effort_reference_sources)} matches {len(matched)} trajectories "
                "but none has an eligible target turn"
            )
        quantile = 0.9 if effort_reference_quantile is None else effort_reference_quantile
        low, high = split_bounds(split_measure, effort_split_min, effort_split_max)
        raw = quantile_of(reference, quantile)
        split_tokens = min(max(raw, low), high)
        split_info = {
            "split_tokens": split_tokens,
            "derived_from": "reference_sources",
            "measure": split_measure,
            "reference_sources": list(effort_reference_sources),
            "reference_trajectories": len(matched),
            "reference_turns": len(reference),
            "reference_quantile": quantile,
            "raw_quantile_tokens": raw,
            "bounds": [low, high],
            "clamped": split_tokens != raw,
        }
    elif split_tokens is not None:
        split_info = {"split_tokens": split_tokens, "derived_from": "fixed", "measure": split_measure}
    if split_info is not None:
        split_info |= {
            "label_at_or_below": set_reasoning_effort,
            "label_above": above_label,
            "exempt_sources": list(effort_split_exempt_sources),
        }

    for prep in prepared:
        row, history, relabel, base = prep["row"], prep["history"], prep["relabel"], prep["base"]
        messages, targets, turn_tokens = row["messages"], prep["targets"], prep["turn_tokens"]
        measured = prep[measured_key]
        exempt = any(ex in str(row.get("source", "")) for ex in effort_split_exempt_sources)
        target_turns_found += len(targets)
        if tokenizer is not None:
            original_tokens += render_token_count(tokenizer, base)

        eligible = prep["eligible"]
        dropped["no_reasoning"] += len(targets) - len(eligible)
        if max_target_turn_tokens:
            fits = prep["fits"]
            dropped["target_turn_tokens"] += len(eligible) - len(fits)
            lost_final_turn += bool(eligible) and eligible[-1] == targets[-1] and (not fits or fits[-1] != targets[-1])
            eligible = fits
        chosen = select_turns(eligible, max_turn_rows_per_trajectory, seed, str(row.get("task_id")))
        dropped["turn_cap"] += len(eligible) - len(chosen)

        kept = 0
        for index in chosen:
            turn_number = targets.index(index) + 1
            labelled = base
            if relabel and not exempt and split_tokens is not None and measured[index] > split_tokens:
                labelled = {**base, "reasoning_effort": above_label}
            expanded = {
                **labelled,
                "messages": [*history[:index], messages[index]],
                "task_id": f"{row.get('task_id')}#t{turn_number}",
                "source_task_id": row.get("task_id"),
                "turn_index": turn_number,
                "num_target_turns": len(targets),
            }
            length = 0
            if tokenizer is not None:
                length = render_token_count(tokenizer, expanded)
                if max_row_tokens and length > max_row_tokens:
                    dropped["token_cap"] += 1
                    continue
            candidates.append(
                {
                    "expanded": expanded,
                    "length": length,
                    "source": str(row.get("source")),
                    "relabel": relabel,
                    "exempt": exempt,
                    "measured": measured.get(index, 0),
                    "turn_tokens": turn_tokens.get(index),
                    "reasoning_tokens": prep["reasoning_tokens"].get(index),
                }
            )
            relabelled += relabel
            kept += 1
        rows_per_trajectory.append(kept)

    match_info = None
    if effort_split_match_reference:
        match_info = match_reference_labels(
            candidates,
            reference=reference,
            split_tokens=split_tokens,
            quantile=quantile,
            seed=seed,
            base_label=set_reasoning_effort,
            above_label=above_label,
        )
        split_info["match_reference"] = match_info
    for c in candidates:
        expanded = c["expanded"]
        if tokenizer is not None:
            if c.get("relabelled_to_base"):
                c["length"] = render_token_count(tokenizer, expanded)
            expanded_tokens += c["length"]
            expanded_lengths.append(c["length"])
        written.append(expanded)
        if c["turn_tokens"] is not None:
            target_lengths.append(c["turn_tokens"])
            length_records.append(
                (str(expanded.get("reasoning_effort")), c["source"], c["turn_tokens"], c["reasoning_tokens"])
            )

    report: dict[str, Any] = {
        "input_rows": len(rows),
        "trajectories_expanded": sum(1 for kept in rows_per_trajectory if kept),
        "target_turns_found": target_turns_found,
        "rows_written": len(written),
        "rows_dropped": dict(dropped),
        "rows_per_trajectory": summarize_counts(rows_per_trajectory),
        "trajectories_by_source": dict(sorted(Counter(str(r.get("source")) for r in rows).items())),
        "rows_by_reasoning_effort": dict(sorted(Counter(str(r.get("reasoning_effort")) for r in written).items())),
        "rows_by_source": dict(sorted(Counter(str(r.get("source")) for r in written).items())),
        "rows_relabelled": relabelled,
    }
    if max_target_turn_tokens:
        ordered_targets = sorted(target_lengths)
        report["target_turn_tokens"] = {
            "median": statistics.median(ordered_targets) if ordered_targets else None,
            "p90": ordered_targets[int(0.9 * (len(ordered_targets) - 1))] if ordered_targets else None,
            "max": ordered_targets[-1] if ordered_targets else None,
        }
        report["trajectories_lost_final_turn"] = lost_final_turn
    if measure:

        def tables(position: int) -> dict[str, Any]:
            by_label: dict[str, list[int]] = {}
            by_source: dict[str, list[int]] = {}
            for record in length_records:
                by_label.setdefault(record[0], []).append(record[position])
                by_source.setdefault(record[1], []).append(record[position])
            return {
                "by_label": {k: length_stats(v) for k, v in sorted(by_label.items())},
                "by_source": {k: length_stats(v) for k, v in sorted(by_source.items())},
            }

        both = {"turn": tables(2), "reasoning": tables(3)}
        report["target_turn_token_stats"] = {"measure": split_measure, **both[split_measure]}
        report["token_composition"] = both
    if split_info is not None:
        report["effort_split"] = split_info
    if tokenizer is not None:
        ordered = sorted(expanded_lengths)
        report["tokens"] = {
            "original_one_pass_total": original_tokens,
            "expanded_total": expanded_tokens,
            "cost_multiplier": expanded_tokens / original_tokens if original_tokens else None,
            "expanded_row_max": ordered[-1] if ordered else None,
            "expanded_row_p90": ordered[int(0.9 * (len(ordered) - 1))] if ordered else None,
        }
    return written, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_jsonl", type=Path, action="append", required=True)
    parser.add_argument("--output_jsonl", type=Path, required=True)
    parser.add_argument("--report_json", type=Path, required=True)
    parser.add_argument("--max_turn_rows_per_trajectory", type=int, default=0)
    parser.add_argument("--tokenizer_path", type=Path)
    parser.add_argument("--max_row_tokens", type=int, default=0)
    parser.add_argument(
        "--max_target_turn_tokens",
        type=int,
        default=0,
        help="Drop rows whose target turn needs more generated tokens than this (0 = off; needs --tokenizer_path).",
    )
    parser.add_argument("--require_reasoning_on_target", action="store_true")
    parser.add_argument(
        "--set_reasoning_effort",
        help="Label every output row with this effort, except rows from a --keep_effort_source.",
    )
    parser.add_argument(
        "--keep_effort_source",
        action="append",
        default=[],
        help="Substring of a row's source whose rows keep their own effort label (repeatable).",
    )
    parser.add_argument(
        "--effort_split_tokens",
        type=int,
        help="Label by the target turn's length: a row whose target turn generates more than N tokens takes "
        "--effort_above instead of --set_reasoning_effort (needs --tokenizer_path).",
    )
    parser.add_argument("--effort_above", help="Label of rows above the split (default high).")
    parser.add_argument(
        "--effort_reference_source",
        action="append",
        default=[],
        help="Instead of a fixed N: N is a quantile of the target-turn tokens of the trajectories whose source "
        "contains this substring (repeatable), clamped to --effort_split_min/max.",
    )
    parser.add_argument("--effort_reference_quantile", type=float, help="Quantile in (0, 1) (default 0.9).")
    parser.add_argument(
        "--effort_split_min", type=int, help="Lower bound of a derived N (default 512; 150 for the reasoning measure)."
    )
    parser.add_argument(
        "--effort_split_max",
        type=int,
        help="Upper bound of a derived N (default 1024; 400 for the reasoning measure).",
    )
    parser.add_argument(
        "--effort_split_measure",
        choices=SPLIT_MEASURES,
        help="What the split compares: the whole target turn (default) or its reasoning text alone (default bounds "
        "150 / 400); --max_target_turn_tokens still caps the whole turn.",
    )
    parser.add_argument(
        "--effort_split_exempt_source",
        action="append",
        default=[],
        help="Substring of a row's source whose rows always take --set_reasoning_effort, whatever their length "
        "(repeatable).",
    )
    parser.add_argument(
        "--effort_split_match_reference",
        action="store_true",
        help="With --effort_reference_source: rows above the split keep the base label in the share the reference "
        "has in each of its upper quantile bins, so the base-label rows follow the reference's whole distribution.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    if args.max_row_tokens and args.tokenizer_path is None:
        parser.error("--max_row_tokens needs --tokenizer_path")
    if args.max_target_turn_tokens and args.tokenizer_path is None:
        parser.error("--max_target_turn_tokens needs --tokenizer_path")
    if args.max_turn_rows_per_trajectory == 1 or args.max_turn_rows_per_trajectory < 0:
        parser.error("--max_turn_rows_per_trajectory must be 0 or at least 2 (the first and last turn are kept)")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path) if args.tokenizer_path else None
    try:
        written, report = expand_rows(
            load_jsonl_rows(args.input_jsonl),
            max_turn_rows_per_trajectory=args.max_turn_rows_per_trajectory,
            seed=args.seed,
            require_reasoning_on_target=args.require_reasoning_on_target,
            tokenizer=tokenizer,
            max_row_tokens=args.max_row_tokens,
            set_reasoning_effort=args.set_reasoning_effort,
            keep_effort_sources=tuple(args.keep_effort_source),
            max_target_turn_tokens=args.max_target_turn_tokens,
            effort_split_tokens=args.effort_split_tokens,
            effort_above=args.effort_above,
            effort_reference_sources=tuple(args.effort_reference_source),
            effort_reference_quantile=args.effort_reference_quantile,
            effort_split_min=args.effort_split_min,
            effort_split_max=args.effort_split_max,
            effort_split_measure=args.effort_split_measure,
            effort_split_exempt_sources=tuple(args.effort_split_exempt_source),
            effort_split_match_reference=args.effort_split_match_reference,
        )
    except EffortSplitError as exc:
        parser.error(str(exc))
    save_text_atomic(args.output_jsonl, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in written))
    save_text_atomic(args.report_json, json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
