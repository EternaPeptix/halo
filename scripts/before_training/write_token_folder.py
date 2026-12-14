#!/usr/bin/env python
"""Tokenize the intake's train shards into a datatrove token folder that ``token_sources`` reads (every document stored
``[199999, t1..tn]``, seeded shuffle), refusing any document that is in the held-out file."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from halo.data.sources.token_folder_writer import (
    SEPARATOR_ID,
    find_train_shards,
    load_heldout_guard,
    load_tokenizer,
    read_documents,
    write_document_folder,
)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, help="folder of train-*.jsonl.zst shards")
    parser.add_argument("--heldout", type=Path, required=True, help="heldout.jsonl.zst of the same intake")
    parser.add_argument("--model", type=Path, required=True, help="checkpoint directory holding tokenizer.json")
    parser.add_argument("--output", type=Path, required=True, help="new folder for the .ds files")
    parser.add_argument(
        "--tokens-per-file", type=int, default=4_000_000, help="a file is closed once it holds this many tokens"
    )
    parser.add_argument("--seed", type=int, default=20261206, help="seed of the document shuffle")
    parser.add_argument("--max-length", type=int, default=16384, help="window the run cuts, for the step count")
    parser.add_argument("--rows-per-step", type=int, default=8, help="rows one optimizer step consumes")
    parser.add_argument("--tokenizer-name", default=None, help="metadata tokenizer field (default: model name + hash)")
    args = parser.parse_args(argv)

    tokenizer, tokenizer_sha = load_tokenizer(args.model)
    name = args.tokenizer_name or f"{args.model.resolve().name}@{tokenizer_sha[:12]}"
    report = write_document_folder(
        read_documents(find_train_shards(args.train)),
        load_heldout_guard(args.heldout),
        tokenizer,
        args.output,
        tokenizer_name=name,
        tokens_per_file=args.tokens_per_file,
        seed=args.seed,
        max_length=args.max_length,
        rows_per_step=args.rows_per_step,
        separator_id=SEPARATOR_ID,
    )
    print(
        f"wrote {report.documents} documents, {report.tokens} tokens in {len(report.files)} files to {args.output}; "
        f"{report.trained_targets} trained targets (document layout {report.layout}); "
        f"{report.windows} windows of {report.max_length} = {report.max_steps} steps of {args.rows_per_step} rows; "
        f"{report.token_count_mismatches} documents differ from n_tokens, {report.byte_count_mismatches} from n_bytes"
    )


if __name__ == "__main__":
    main()
