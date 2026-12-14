#!/usr/bin/env python
"""Bits-per-byte report of the loop experiment from the document scorer's JSON files: the points, the paired stratified
bootstrap differences, per-bucket deltas and the pre-registered verdict, written as Markdown."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from halo.inference.bpb_report import BASE_CHECKPOINT, Arms, build_report, load_points, resolve_points


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, nargs="+", required=True, help="score JSON files, in scoring order")
    parser.add_argument("--loop-checkpoint", required=True, help="checkpoint string of the loop arm, as scored")
    parser.add_argument("--control-checkpoint", required=True, help="checkpoint string of the control arm")
    parser.add_argument("--control2-checkpoint", default=None, help="a second control (another seed), if trained")
    parser.add_argument("--base-checkpoint", default=BASE_CHECKPOINT, help="the checkpoint string of the base points")
    parser.add_argument("--probe", action="store_true", help="the probe's stop rules instead of the verdict")
    parser.add_argument("--out", type=Path, required=True, help="Markdown report to write")
    args = parser.parse_args(argv)

    try:
        arms = Arms(args.loop_checkpoint, args.control_checkpoint, args.control2_checkpoint, args.base_checkpoint)
        points = resolve_points(load_points(args.scores), arms, probe=args.probe)
        report = build_report(points, arms, probe=args.probe)
    except ValueError as error:
        raise SystemExit(f"error: {error}") from error
    args.out.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
