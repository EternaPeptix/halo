#!/usr/bin/env python3
"""Convert an Inkling 2 release into the looped layout for continued training: hard-linked source shards, the looped
config, and one shard of identity-initialized message gates and queries.

Usage:
    python scripts/before_training/convert_inkling2_to_loop.py --source /data/hf_inkling2_iter6math \
        --output /data/hf_inkling2_iter6math_loop12_36 --start 12 --end 36 --passes 3 --gate-rank 64 --seed 20261206
"""

from __future__ import annotations

import argparse
import logging

from halo.checkpoint.tools.loop_conversion import LoopSpan, convert_inkling2_to_loop


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="Inkling 2 release directory with a safetensors index.")
    parser.add_argument("--output", required=True, help="New directory; must not exist.")
    parser.add_argument("--start", type=int, required=True, help="First looped layer (a multiple of the block size).")
    parser.add_argument("--end", type=int, required=True, help="Layer after the last looped one (a block multiple).")
    parser.add_argument("--passes", type=int, default=3, help="Most passes the looped layers run (loop_num_passes).")
    parser.add_argument("--gate-rank", type=int, default=64, help="Rank of the message gate projections.")
    parser.add_argument("--seed", type=int, required=True, help="Seed of the message down-projection draws.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    span = LoopSpan(start=args.start, end=args.end, passes=args.passes, gate_rank=args.gate_rank)
    convert_inkling2_to_loop(args.source, args.output, span, seed=args.seed)


if __name__ == "__main__":
    main()
