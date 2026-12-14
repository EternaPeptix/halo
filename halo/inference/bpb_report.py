"""Bits per byte of the per-document scores of the loop experiment, the paired stratified bootstrap over documents and
the pre-registered verdict (GO, SMALL, MIXED, NO EFFECT, WORSE, UNRESOLVED). Reads the JSON the document scorer writes."""

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20261206
_REPLICATE_CHUNK = 1_000
# Pre-registered bars, as fractions of the reference bpb.
GO_RELATIVE = -0.0025
GO_BAND_LOW = -0.005
PROBE_STOP_CONTROL_WORSE = 0.01
EPS_FACTOR = 3.0
BASE_CHECKPOINT = "base"
MAIN_COMPARISON = "loop T3 - control T1"


@dataclass(frozen=True)
class ScoredPoint:
    """One scored (checkpoint, passes) point: per document, in id order, the bytes, nats and logprob digest."""

    checkpoint: str
    passes: int
    seconds: float
    source: str
    ids: tuple[str, ...]
    buckets: tuple[str, ...]
    n_bytes: np.ndarray
    nats: np.ndarray
    n_scored: np.ndarray
    digests: tuple[str, ...]

    @property
    def bpb(self) -> float:
        return float(self.nats.sum() / math.log(2) / self.n_bytes.sum())


@dataclass(frozen=True)
class Interval:
    """A difference of two points' bpb (first minus second): the estimate, its 95% bounds and the same relative to the
    second point's bpb."""

    name: str
    delta: float
    low: float
    high: float
    reference: float

    @property
    def relative(self) -> float:
        return self.delta / self.reference

    @property
    def relative_bounds(self) -> tuple[float, float]:
        return self.low / self.reference, self.high / self.reference


@dataclass(frozen=True)
class Verdict:
    word: str
    reasons: tuple[str, ...]


def _canonical(checkpoint: str) -> str:
    return checkpoint.rstrip("/") or checkpoint


def load_points(files: Sequence[Path]) -> list[ScoredPoint]:
    """Every point of every score file, files and points in the order given. Raises ``ValueError`` on a file that is
    not a scoring session, or a point with a repeated document id, a nonpositive or non-finite byte count or a
    non-finite ``nats`` (the error names the document)."""
    points = []
    for file in files:
        payload = json.loads(Path(file).read_text(encoding="utf-8"))
        raw_points = (
            payload if isinstance(payload, list) else payload.get("points") if isinstance(payload, dict) else None
        )
        if not isinstance(raw_points, list):
            raise ValueError(f"{file} is not a scoring session: expected a list of points or an object with 'points'.")
        for raw in raw_points:
            documents = sorted(raw["documents"], key=lambda document: document["id"])
            ids = tuple(document["id"] for document in documents)
            if len(set(ids)) != len(ids):
                raise ValueError(
                    f"{file}: point {raw['checkpoint']!r} at {raw['passes']} passes repeats a document id."
                )
            n_bytes = np.array([document["n_bytes"] for document in documents], dtype=np.float64)
            nats = np.array([document["nats"] for document in documents], dtype=np.float64)
            if not len(ids) or (n_bytes <= 0).any():
                raise ValueError(f"{file}: point {raw['checkpoint']!r} has no document or a document with no bytes.")
            for name, values in (("nats", nats), ("n_bytes", n_bytes)):
                if not np.isfinite(values).all():
                    bad = ids[int(np.flatnonzero(~np.isfinite(values))[0])]
                    raise ValueError(
                        f"{file}: point {raw['checkpoint']!r} at {raw['passes']} passes has a non-finite {name} for "
                        f"document {bad!r}. Fix or drop that document from every point, and score again."
                    )
            points.append(
                ScoredPoint(
                    checkpoint=_canonical(raw["checkpoint"]),
                    passes=int(raw["passes"]),
                    seconds=float(raw["seconds"]),
                    source=str(file),
                    ids=ids,
                    buckets=tuple(document["bucket"] for document in documents),
                    n_bytes=n_bytes,
                    nats=nats,
                    n_scored=np.array([document["n_scored"] for document in documents], dtype=np.int64),
                    digests=tuple(document["logprob_sha256"] for document in documents),
                )
            )
    return points


@dataclass(frozen=True)
class Arms:
    """Which checkpoint strings of the score files are the loop arm, the control arm and a second control."""

    loop: str
    control: str
    control2: str | None = None
    base: str = BASE_CHECKPOINT

    def __post_init__(self) -> None:
        names = {"loop": self.loop, "control": self.control, "base": self.base}
        if self.control2 is not None:
            names["control2"] = self.control2
        seen: dict[str, str] = {}
        for label, checkpoint in names.items():
            key = _canonical(checkpoint)
            if key in seen:
                raise ValueError(
                    f"The {label} checkpoint {checkpoint!r} is the same as the {seen[key]} checkpoint: every arm "
                    f"needs its own checkpoint, and 'base' names only the base points."
                )
            seen[key] = label


def resolve_points(points: Sequence[ScoredPoint], arms: Arms, *, probe: bool = False) -> dict[str, ScoredPoint]:
    """The points the report names (``B0``, ``B0_repeat``, ``loop T1..T4``, ``control T1``, ``control T3``,
    ``control2 T1``), each found by checkpoint and pass count. ``B0`` and ``B0_repeat`` are the first two base points
    at one pass in command-line order. Raises ``ValueError`` listing every missing point; the optional ones are the
    loop's T4, the control's T3 and the second control, and a probe needs no ``B0_repeat``."""
    found: dict[str, ScoredPoint] = {}
    missing: list[str] = []
    base = [p for p in points if p.checkpoint == _canonical(arms.base) and p.passes == 1]
    for index, name in enumerate(("B0", "B0_repeat")):
        if index < len(base):
            found[name] = base[index]
        elif not (probe and name == "B0_repeat"):
            missing.append(f"{name} (checkpoint {arms.base!r}, 1 pass, occurrence {index + 1})")
    wanted = [("loop", arms.loop, (1, 2, 3), (4,)), ("control", arms.control, (1,), (3,))]
    if arms.control2 is not None:
        wanted.append(("control2", arms.control2, (1,), ()))
    for label, checkpoint, required, optional in wanted:
        for passes in (*required, *optional):
            matches = [p for p in points if p.checkpoint == _canonical(checkpoint) and p.passes == passes]
            if len(matches) > 1:
                raise ValueError(
                    f"{label} T{passes} (checkpoint {checkpoint!r}) is scored {len(matches)} times in "
                    f"{[p.source for p in matches]}; pass each score file once, or drop the repeated session."
                )
            if matches:
                found[f"{label} T{passes}"] = matches[0]
            elif passes in required:
                missing.append(f"{label} T{passes} (checkpoint {checkpoint!r}, {passes} passes)")
    if missing:
        have = sorted({f"{p.checkpoint} T{p.passes}" for p in points})
        raise ValueError(f"Missing points the verdict needs: {', '.join(missing)}. The score files hold: {have}.")
    return found


def verify_paired(points: dict[str, ScoredPoint]) -> None:
    """Raise ``ValueError`` unless every point scores the same documents with the same bytes, buckets and counts."""
    names = list(points)
    first = points[names[0]]
    for name in names[1:]:
        other = points[name]
        if other.ids != first.ids:
            only_first = sorted(set(first.ids) - set(other.ids))[:3]
            only_other = sorted(set(other.ids) - set(first.ids))[:3]
            raise ValueError(
                f"{name} scores other documents than {names[0]} ({len(other.ids)} against {len(first.ids)}; first "
                f"missing {only_first}, first extra {only_other}). A paired bootstrap needs one document set: score "
                f"every point on the same held-out file."
            )
        if other.buckets != first.buckets or not np.array_equal(other.n_bytes, first.n_bytes):
            raise ValueError(
                f"{name} and {names[0]} disagree on a document's bucket or n_bytes: not one held-out set."
            )
        if not np.array_equal(other.n_scored, first.n_scored):
            raise ValueError(f"{name} and {names[0]} scored different token counts for a document: not one setup.")


class PairedBootstrap:
    """Replicates that resample documents with replacement within each bucket, the same documents for every point:
    ``bpb`` is a ratio of sums, and an interval is the 2.5 and 97.5 percentiles of the difference of ratios."""

    def __init__(
        self, points: dict[str, ScoredPoint], replicates: int = BOOTSTRAP_REPLICATES, seed: int = BOOTSTRAP_SEED
    ):
        verify_paired(points)
        self.points = points
        first = next(iter(points.values()))
        self.buckets = sorted(set(first.buckets))
        members = {b: np.array([i for i, bucket in enumerate(first.buckets) if bucket == b]) for b in self.buckets}
        rng = np.random.default_rng(seed)
        self._nats = {n: {b: np.empty(replicates) for b in self.buckets} for n in points}
        self._bytes = {n: {b: np.empty(replicates) for b in self.buckets} for n in points}
        for begin in range(0, replicates, _REPLICATE_CHUNK):
            stop = min(begin + _REPLICATE_CHUNK, replicates)
            for bucket in self.buckets:
                draw = members[bucket][
                    rng.integers(0, len(members[bucket]), size=(stop - begin, len(members[bucket])))
                ]
                for name, point in points.items():
                    self._nats[name][bucket][begin:stop] = point.nats[draw].sum(axis=1)
                    self._bytes[name][bucket][begin:stop] = point.n_bytes[draw].sum(axis=1)

    def _draws(self, name: str, buckets: Sequence[str]) -> np.ndarray:
        nats = sum(self._nats[name][b] for b in buckets)
        n_bytes = sum(self._bytes[name][b] for b in buckets)
        return nats / math.log(2) / n_bytes

    def _estimate(self, name: str, buckets: Sequence[str]) -> float:
        point = self.points[name]
        keep = np.isin(np.array(point.buckets), list(buckets))
        return float(point.nats[keep].sum() / math.log(2) / point.n_bytes[keep].sum())

    def difference(self, first: str, second: str, bucket: str | None = None) -> Interval:
        """``first`` minus ``second`` over all documents, or over one bucket's."""
        buckets = self.buckets if bucket is None else [bucket]
        draws = self._draws(first, buckets) - self._draws(second, buckets)
        low, high = np.percentile(draws, [2.5, 97.5])
        reference = self._estimate(second, buckets)
        delta = self._estimate(first, buckets) - reference
        label = f"{first} - {second}" if bucket is None else f"{first} - {second} [{bucket}]"
        return Interval(label, delta, float(low), float(high), reference)


def count_differing_documents(first: ScoredPoint, second: ScoredPoint) -> int:
    """The documents whose logprob digests differ between two points."""
    return sum(a != b for a, b in zip(first.digests, second.digests, strict=True))


def _passes_bar(interval: Interval, eps: float) -> list[str]:
    """What keeps ``interval`` (loop minus a control) from the GO bar; empty when it clears it."""
    unmet = []
    if interval.high >= 0:
        unmet.append(f"interval of {interval.name} is not below 0")
    if interval.relative > GO_RELATIVE:
        unmet.append(f"{interval.name} is {interval.relative:+.3%}, above {GO_RELATIVE:+.2%}")
    if eps and interval.high >= -eps:
        unmet.append(f"upper bound {interval.high:+.6f} of {interval.name} is not below -eps = {-eps:.6f}")
    return unmet


def decide(
    points: dict[str, ScoredPoint], bootstrap: PairedBootstrap, arms: Arms, intervals: dict[str, Interval]
) -> Verdict:
    """The section 6 verdict from the loop-minus-control interval, the passes ordering, the repeat noise and, in the
    -0.50% to -0.25% band, the second control."""
    main = intervals[MAIN_COMPARISON]
    if main.low > 0:
        return Verdict("WORSE", (f"{main.name} {main.delta:+.6f} bpb, interval above 0",))
    if main.high >= 0:
        return Verdict("NO EFFECT", (f"{main.name} {main.delta:+.6f} bpb, interval includes 0",))
    if main.relative > GO_RELATIVE:
        return Verdict("SMALL", (f"{main.name} is {main.relative:+.3%}, above the {GO_RELATIVE:+.2%} bar",))
    eps = 0.0
    differing = count_differing_documents(points["B0"], points["B0_repeat"])
    if differing:
        eps = EPS_FACTOR * abs(points["B0_repeat"].bpb - points["B0"].bpb)
    unmet = _passes_bar(main, eps)
    for later, earlier in (("loop T3", "loop T2"), ("loop T2", "loop T1")):
        step = intervals[f"{later} - {earlier}"]
        if step.low > 0:
            unmet.append(f"{step.name} lies entirely above 0 ({step.low:+.6f} to {step.high:+.6f})")
    if unmet:
        return Verdict("MIXED", ("effect at or beyond the bar, but a condition fails: " + "; ".join(unmet),))
    note = f"{differing} documents differ between B0 and B0_repeat, eps = {eps:.6f}" if differing else ""
    if main.relative <= GO_BAND_LOW:
        return Verdict(
            "GO",
            (
                f"{main.name} {main.relative:+.3%} [{main.relative_bounds[0]:+.3%}, {main.relative_bounds[1]:+.3%}]",
                *([note] if note else []),
            ),
        )
    if arms.control2 is None:
        return Verdict(
            "UNRESOLVED",
            (
                f"{main.name} is {main.relative:+.3%}, in the band {GO_BAND_LOW:+.2%} to {GO_RELATIVE:+.2%}: train a "
                f"second control with another seed and score it (--control2-checkpoint)",
            ),
        )
    second = intervals["loop T3 - control2 T1"]
    unmet = _passes_bar(second, eps)
    if unmet:
        return Verdict("UNRESOLVED", (f"in the band, and against the second control: {'; '.join(unmet)}",))
    return Verdict("GO", (f"{main.relative:+.3%} against control, {second.relative:+.3%} against control2",))


def decide_probe(intervals: dict[str, Interval]) -> Verdict:
    """The probe's stop rules (one-sided, no claim of a gain): stop the loop arm when loop T3 is at least +0.25% worse
    than control T1 with the interval above 0, stop both when control T1 is at least 1.0% worse than B0."""
    main, damage = intervals[MAIN_COMPARISON], intervals["control T1 - B0"]
    if damage.relative >= PROBE_STOP_CONTROL_WORSE:
        return Verdict(
            "STOP BOTH", (f"control T1 is {damage.relative:+.3%} against B0: the recipe damages the model",)
        )
    if main.relative >= -GO_RELATIVE and main.low > 0:
        return Verdict("STOP LOOP", (f"{main.name} is {main.relative:+.3%}, interval above 0",))
    return Verdict("CONTINUE", (f"{main.name} {main.relative:+.3%}; control T1 against B0 {damage.relative:+.3%}",))


def _comparisons(points: dict[str, ScoredPoint]) -> list[tuple[str, str]]:
    pairs = [
        ("loop T3", "control T1"),
        ("loop T3", "loop T2"),
        ("loop T2", "loop T1"),
        ("loop T1", "control T1"),
        ("loop T4", "loop T3"),
        ("control T3", "control T1"),
        ("control T1", "B0"),
        ("loop T3", "B0"),
        ("B0_repeat", "B0"),
        ("loop T3", "control2 T1"),
    ]
    return [(a, b) for a, b in pairs if a in points and b in points]


def build_report(points: dict[str, ScoredPoint], arms: Arms, *, probe: bool = False) -> str:
    """The Markdown report: the table of points, the differences with intervals, per-bucket deltas, the checks and
    the verdict line."""
    bootstrap = PairedBootstrap(points)
    intervals = {}
    for first, second in _comparisons(points):
        interval = bootstrap.difference(first, second)
        intervals[f"{first} - {second}"] = interval
    first_point = next(iter(points.values()))
    lines = [
        "# Loop experiment: bits per byte",
        "",
        f"Documents: {len(first_point.ids)} in {len(bootstrap.buckets)} buckets; bpb is a ratio of sums "
        f"(nats / ln 2 / bytes). Intervals: paired bootstrap over documents, resampled within bucket, "
        f"B = {BOOTSTRAP_REPLICATES:,}, seed {BOOTSTRAP_SEED}, 95% percentile.",
        "",
        "## Points",
        "",
        "| Point | Checkpoint | Passes | bpb | Seconds | Source |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {name} | {point.checkpoint} | {point.passes} | {point.bpb:.6f} | {point.seconds:.0f} | {point.source} |"
        for name, point in points.items()
    ]
    lines += [
        "",
        "## Differences (first minus second; negative is better)",
        "",
        "| Difference | bpb | 95% interval | Relative | Relative interval |",
        "|---|---|---|---|---|",
    ]
    for interval in intervals.values():
        low, high = interval.relative_bounds
        lines.append(
            f"| {interval.name} | {interval.delta:+.6f} | [{interval.low:+.6f}, {interval.high:+.6f}] | "
            f"{interval.relative:+.3%} | [{low:+.3%}, {high:+.3%}] |"
        )
    lines += [
        "",
        f"## Per-bucket deltas ({MAIN_COMPARISON})",
        "",
        "| Bucket | Documents | bpb delta | 95% interval | Relative |",
        "|---|---|---|---|---|",
    ]
    for bucket in bootstrap.buckets:
        interval = bootstrap.difference("loop T3", "control T1", bucket)
        count = sum(b == bucket for b in first_point.buckets)
        lines.append(
            f"| {bucket} | {count} | {interval.delta:+.6f} | [{interval.low:+.6f}, {interval.high:+.6f}] | "
            f"{interval.relative:+.3%} |"
        )
    lines += ["", "## Checks", ""]
    if "B0_repeat" in points:
        differing = count_differing_documents(points["B0"], points["B0_repeat"])
        lines.append(
            f"- B0_repeat against B0: {differing} of {len(first_point.ids)} documents differ in logprob digest."
        )
    if "control T3" in points:
        differing = count_differing_documents(points["control T3"], points["control T1"])
        lines.append(f"- control T3 against control T1: {differing} documents differ in logprob digest (expected 0).")
    verdict = decide_probe(intervals) if probe else decide(points, bootstrap, arms, intervals)
    lines += ["", f"**{'PROBE' if probe else 'VERDICT'}: {verdict.word}** - {'; '.join(verdict.reasons)}", ""]
    return "\n".join(lines)
