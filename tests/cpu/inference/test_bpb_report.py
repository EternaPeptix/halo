#!/usr/bin/env python
"""The bits-per-byte report on synthetic scores with a known shift: each verdict word, the second-control band, the eps
rule of a non-repeatable B0, the ordering check over passes, the probe's stop rules, the paired stratified bootstrap
and the refusals of score files that cannot be compared."""

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from halo.inference import bpb_report
from halo.inference.bpb_report import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    Arms,
    PairedBootstrap,
    build_report,
    load_points,
    resolve_points,
)

REPO = Path(__file__).resolve().parents[3]
LOOP, CONTROL, CONTROL2 = "runs/loop/checkpoint-381", "runs/control/checkpoint-381", "runs/control2/checkpoint-381"
BUCKETS = ("web", "code", "math")
DOCS_PER_BUCKET = 40


def _base_documents() -> list[dict]:
    rng = np.random.default_rng(7)
    documents = []
    for bucket_index, bucket in enumerate(BUCKETS):
        for number in range(DOCS_PER_BUCKET):
            n_bytes = int(rng.integers(500, 3000))
            bpb = (0.5 + 0.2 * bucket_index) * float(rng.lognormal(0.0, 0.2))
            documents.append(
                {
                    "id": f"{bucket}{number:03d}",
                    "bucket": bucket,
                    "n_bytes": n_bytes,
                    "nats": n_bytes * math.log(2) * bpb,
                }
            )
    return documents


BASE = _base_documents()


def _point(checkpoint, passes, factor=1.0, sigma=0.002, key=None, seed=0, drop=0) -> dict:
    """A scored point whose per-document nats are the base's times ``factor`` and a per-document jitter; the digest
    follows ``key``, so two points with one key are bitwise equal documents."""
    rng = np.random.default_rng(
        int(hashlib.sha256(f"{key or (checkpoint, passes)}{seed}".encode()).hexdigest()[:8], 16)
    )
    documents = []
    for document in BASE[drop:]:
        nats = document["nats"] * factor * (1 + sigma * float(rng.standard_normal()))
        digest = hashlib.sha256(f"{key or (checkpoint, passes)}:{document['id']}".encode()).hexdigest()
        documents.append(
            {
                "id": document["id"],
                "bucket": document["bucket"],
                "n_bytes": document["n_bytes"],
                "n_scored": document["n_bytes"] // 4,
                "nats": nats,
                "logprob_sha256": digest,
            }
        )
    return {"checkpoint": checkpoint, "passes": passes, "seconds": 90.0, "documents": documents}


def _scores(loop=(1.0, 0.995, 0.99), control=1.0, repeat=1.0, sigma=0.002, extra=()) -> list[dict]:
    points = [
        _point("base", 1, key="B0"),
        _point("base", 1, factor=repeat, key="B0" if repeat == 1.0 else "B0again"),
        *(_point(LOOP, passes, factor, sigma) for passes, factor in zip((1, 2, 3), loop, strict=True)),
        _point(CONTROL, 1, factor=control, sigma=sigma, key="ctl"),
        _point(CONTROL, 3, factor=control, sigma=sigma, key="ctl"),
        *extra,
    ]
    return points


def _verdict(tmp_path, points, arms=None, **kwargs) -> tuple[str, str]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "scores.json"
    path.write_text(json.dumps({"points": points}))
    arms = arms or Arms(LOOP, CONTROL)
    report = build_report(resolve_points(load_points([path]), arms, **kwargs), arms, **kwargs)
    line = next(line for line in report.splitlines() if line.startswith("**VERDICT") or line.startswith("**PROBE"))
    return line.split("**")[1].split(": ", 1)[1], report


def test_go_when_loop_t3_beats_control_and_more_passes_do_not_hurt(tmp_path):
    word, report = _verdict(tmp_path, _scores(loop=(1.0, 0.995, 0.99)))
    assert word == "GO"
    for text in (
        "| B0 |",
        "| B0_repeat |",
        "| loop T3 |",
        "| control T1 |",
        "| control T3 |",
        "## Differences",
        "## Per-bucket deltas",
        "| web |",
        "| code |",
        "| math |",
        "loop T3 - control T1",
        "digest",
    ):
        assert text in report


def test_small_when_the_interval_is_below_zero_but_the_gain_is_under_the_bar(tmp_path):
    assert _verdict(tmp_path, _scores(loop=(1.0, 0.9995, 0.999)))[0] == "SMALL"


def test_no_effect_when_the_interval_includes_zero(tmp_path):
    word, report = _verdict(tmp_path, _scores(loop=(1.0, 1.0, 1.0), sigma=0.02))
    assert word == "NO EFFECT"
    assert "interval includes 0" in report


def test_worse_when_the_interval_is_above_zero(tmp_path):
    assert _verdict(tmp_path, _scores(loop=(1.0, 1.005, 1.01)))[0] == "WORSE"


def test_more_passes_that_hurt_keep_a_gain_from_going(tmp_path):
    word, report = _verdict(tmp_path, _scores(loop=(1.0, 0.97, 0.99)))
    assert word == "MIXED"
    assert "loop T3 - loop T2 lies entirely above 0" in report


def test_eps_rule_asks_the_gain_to_clear_the_repeat_noise(tmp_path):
    quiet = _verdict(tmp_path / "a", _scores(loop=(1.0, 0.99, 0.985), repeat=1.0008))
    noisy = _verdict(tmp_path / "b", _scores(loop=(1.0, 0.99, 0.985), repeat=1.006))
    assert quiet[0] == "GO" and "differ between B0 and B0_repeat" in quiet[1]
    assert noisy[0] == "MIXED" and "-eps" in noisy[1]
    # SMALL keeps its meaning: interval below 0 and an effect smaller than the bar, whatever the noise.
    assert _verdict(tmp_path / "c", _scores(loop=(1.0, 0.9995, 0.999), repeat=1.006))[0] == "SMALL"


def test_band_needs_a_second_control_and_a_gain_against_both(tmp_path):
    band = (1.0, 0.998, 0.9965)
    word, report = _verdict(tmp_path / "none", _scores(loop=band, sigma=0.0005))
    assert word == "UNRESOLVED" and "second control" in report
    second = [_point(CONTROL2, 1, factor=1.0, sigma=0.0005, key="ctl2")]
    arms = Arms(LOOP, CONTROL, CONTROL2)
    assert _verdict(tmp_path / "agree", _scores(loop=band, sigma=0.0005, extra=second), arms)[0] == "GO"
    drift = [_point(CONTROL2, 1, factor=0.9965, sigma=0.0005, key="ctl2")]
    assert _verdict(tmp_path / "differ", _scores(loop=band, sigma=0.0005, extra=drift), arms)[0] == "UNRESOLVED"


def _probe_scores(loop=(1.0, 0.995, 0.99), control=1.0) -> list[dict]:
    """What a probe scores: B0, the loop at 1 to 3 passes and control T1, with no B0_repeat."""
    points = _scores(loop=loop, control=control)
    return [points[0], *points[2:6]]


def test_probe_stop_rules(tmp_path):
    assert _verdict(tmp_path / "ok", _probe_scores(), probe=True)[0] == "CONTINUE"
    assert _verdict(tmp_path / "loop", _probe_scores(loop=(1.0, 1.005, 1.01)), probe=True)[0] == "STOP LOOP"
    assert _verdict(tmp_path / "both", _probe_scores(control=1.02), probe=True)[0] == "STOP BOTH"


def test_probe_loop_stop_needs_the_quarter_percent_worse_not_better(tmp_path):
    # +0.2% with the interval above 0 is under the bar; +0.3% is over it; -0.3% (a gain) never stops the loop arm.
    assert _verdict(tmp_path / "a", _probe_scores(loop=(1.0, 1.002, 1.002)), probe=True)[0] == "CONTINUE"
    assert _verdict(tmp_path / "b", _probe_scores(loop=(1.0, 1.003, 1.003)), probe=True)[0] == "STOP LOOP"
    assert _verdict(tmp_path / "c", _probe_scores(loop=(1.0, 0.997, 0.997)), probe=True)[0] == "CONTINUE"


def test_the_go_bar_against_a_second_control_uses_the_upper_bound(tmp_path):
    band = (1.0, 0.998, 0.9965)
    arms = Arms(LOOP, CONTROL, CONTROL2)
    # A noisy second control: the point estimate is under the bar, but the interval reaches 0.
    noisy = [_point(CONTROL2, 1, factor=1.0, sigma=0.05, key="ctl2", seed=0)]
    points = _scores(loop=band, sigma=0.0005, extra=noisy)
    resolved = resolve_points(load_points(_dump(tmp_path, points)), arms)
    second = PairedBootstrap(resolved).difference("loop T3", "control2 T1")
    assert second.relative <= bpb_report.GO_RELATIVE < 0 <= second.high
    word, report = _verdict(tmp_path / "v", points, arms)
    assert word == "UNRESOLVED" and "control2 T1 is not below 0" in report


def _dump(tmp_path, points) -> list[Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "dump.json"
    path.write_text(json.dumps({"points": points}))
    return [path]


def test_non_finite_scores_and_mislabelled_arms_are_refused(tmp_path):
    points = _scores()
    points[4]["documents"][5]["nats"] = float("nan")
    with pytest.raises(ValueError, match=r"non-finite nats for document 'web005'"):
        load_points(_dump(tmp_path / "nan", points))
    points = _scores()
    points[4]["documents"][7]["n_bytes"] = float("inf")
    with pytest.raises(ValueError, match=r"non-finite n_bytes for document 'web007'"):
        load_points(_dump(tmp_path / "inf", points))
    with pytest.raises(ValueError, match="same as the loop checkpoint"):
        Arms(LOOP, LOOP)
    with pytest.raises(ValueError, match="base checkpoint 'base' is the same as the control checkpoint"):
        Arms(LOOP, "base")
    with pytest.raises(ValueError, match="base checkpoint 'base' is the same as the loop checkpoint"):
        Arms("base", CONTROL)
    with pytest.raises(ValueError, match="same as the control checkpoint"):
        Arms(LOOP, CONTROL, CONTROL + "/")


def test_missing_point_names_what_the_verdict_needs(tmp_path):
    points = [p for p in _scores() if not (p["checkpoint"] == LOOP and p["passes"] == 2)]
    with pytest.raises(ValueError, match=r"loop T2.*score files hold"):
        _verdict(tmp_path / "a", points)
    no_repeat = [p for i, p in enumerate(_scores()) if i != 1]
    with pytest.raises(ValueError, match="B0_repeat"):
        _verdict(tmp_path / "b", no_repeat)
    with pytest.raises(ValueError, match="control T1"):
        _verdict(tmp_path / "c", [p for p in _scores() if p["checkpoint"] != CONTROL])


def test_points_may_come_from_several_files_in_command_line_order(tmp_path):
    points = _scores()
    first, second = tmp_path / "s1.json", tmp_path / "s2.json"
    first.write_text(json.dumps({"points": points[:2]}))
    second.write_text(json.dumps(points[2:]))
    resolved = resolve_points(load_points([first, second]), Arms(LOOP + "/", CONTROL))
    assert resolved["B0"].source == str(first) and resolved["loop T3"].source == str(second)
    assert len(resolved) == 7


def test_unpaired_or_repeated_points_are_refused(tmp_path):
    points = _scores()
    points[3] = _point(LOOP, 2, factor=0.995, drop=1)
    with pytest.raises(ValueError, match="other documents"):
        _verdict(tmp_path / "a", points)
    with pytest.raises(ValueError, match="scored 2 times"):
        _verdict(tmp_path / "b", [*_scores(), _point(LOOP, 3, factor=0.5)])
    bad = tmp_path / "bad.json"
    bad.write_text('{"nope": 1}')
    with pytest.raises(ValueError, match="not a scoring session"):
        load_points([bad])


def _points_of(documents_by_point: dict[str, list[tuple[str, str, int, float]]]):
    return {
        name: bpb_report.ScoredPoint(
            "ckpt",
            1,
            0.0,
            "s",
            tuple(d[0] for d in docs),
            tuple(d[1] for d in docs),
            np.array([d[2] for d in docs], dtype=float),
            np.array([d[3] for d in docs], dtype=float),
            np.array([5] * len(docs)),
            tuple("x" for _ in docs),
        )
        for name, docs in documents_by_point.items()
    }


def test_bpb_is_a_ratio_of_sums_not_a_mean_of_ratios():
    docs = [("a", "b", 100, 100 * math.log(2) * 2.0), ("b", "b", 900, 900 * math.log(2) * 1.0)]
    point = _points_of({"p": docs})["p"]
    assert point.bpb == pytest.approx((2.0 * 100 + 1.0 * 900) / 1000)
    assert point.bpb != pytest.approx((2.0 + 1.0) / 2)


def test_bootstrap_is_seeded_with_the_registered_constants():
    assert (BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED) == (10_000, 20261206)
    docs = [(f"d{i}", "b", 100 + i, (100 + i) * math.log(2) * (1 + 0.01 * i)) for i in range(10)]
    other = [(i, b, n, nats * 0.99) for i, b, n, nats in docs]
    first = PairedBootstrap(_points_of({"x": docs, "y": other})).difference("x", "y")
    again = PairedBootstrap(_points_of({"x": docs, "y": other})).difference("x", "y")
    assert (first.low, first.high) == (again.low, again.high)
    assert first.low < first.delta < first.high or first.low == pytest.approx(first.high)


def test_resampling_stays_inside_each_bucket():
    # One document per bucket: a within-bucket resample always redraws that document, so the interval has no width.
    one = {"x": [("a", "p", 100, 90.0), ("b", "q", 100, 50.0)], "y": [("a", "p", 100, 80.0), ("b", "q", 100, 60.0)]}
    interval = PairedBootstrap(_points_of(one)).difference("x", "y")
    assert interval.delta == pytest.approx(0.0)
    assert interval.low == pytest.approx(0.0) and interval.high == pytest.approx(0.0)


def test_resampling_is_paired_over_documents():
    docs = [(f"d{i}", "b", 1000, 1000 * math.log(2) * (0.2 + 0.05 * i)) for i in range(20)]
    scaled = [(i, b, n, nats * 0.99) for i, b, n, nats in docs]
    interval = PairedBootstrap(_points_of({"x": scaled, "y": docs})).difference("x", "y")
    # The per-document spread is about 25% of the mean, so independent resamples would give an interval of several
    # percent; paired, the difference stays 1% of whatever the replicate's reference is.
    assert interval.high - interval.low < 0.01 * interval.reference
    assert interval.relative == pytest.approx(-0.01)


def test_command_line_writes_the_report_and_fails_clearly(tmp_path):
    path = tmp_path / "scores.json"
    path.write_text(json.dumps({"points": _scores()}))
    out = tmp_path / "report.md"
    base = [sys.executable, str(REPO / "scripts/after_training/compare_loop_bpb.py"), "--scores", str(path)]
    arms = ["--loop-checkpoint", LOOP, "--control-checkpoint", CONTROL, "--out", str(out)]
    done = subprocess.run([*base, *arms], capture_output=True, text=True, cwd=REPO, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "**VERDICT: GO**" in out.read_text()
    arms[1] = "nowhere"
    bad = subprocess.run([*base, *arms], capture_output=True, text=True, cwd=REPO, check=False)
    assert bad.returncode != 0 and "loop T1" in bad.stderr
    arms[1], arms[3] = LOOP, LOOP
    same = subprocess.run([*base, *arms], capture_output=True, text=True, cwd=REPO, check=False)
    assert same.returncode != 0 and "same as the loop checkpoint" in same.stderr


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
