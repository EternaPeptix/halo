"""Score MMLU-Pro Computer Science (410 test items) in the White Halo Blackwell image."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import snapshot_download
from layout import read, require, sha
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
BASE = "thinkingmachines/Inkling-2-Small"
NEXT = "jeweled/inkling-2-next"
DATA = "TIGER-Lab/MMLU-Pro"
BASE_REV = "885d78bfca61a7e9a498e33cfa7ad35850533b8c"
DATA_REV = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
WEIGHTS_REV = "455ddf5b4fcdba5276b35ad28b0dbdacf971ca06"
PARQUET_REL = "data/test-00000-of-00001.parquet"
PARQUET_HASH = "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"
SYNTAX_HASH = "5fef1a790a08f6b843d4831437e3d6406f594c468107ab49f3bb77f8c5104e17"
LETTERS = "ABCDEFGHIJ"
CATEGORY = "computer science"
METRIC = "mmlu_pro_computer_science_accuracy"
COUNT = 410


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n"


def direct_body(item) -> str:
    options = "\n".join(f"{LETTERS[i]}. {opt.strip()}" for i, opt in enumerate(item["options"]))
    return f"{item['question'].strip()}\n{options}\nAnswer with just the letter."


def verify_panel(directory: Path):
    parquet_path = directory if directory.is_file() else directory / PARQUET_REL
    require(sha(parquet_path) == PARQUET_HASH, "Unexpected MMLU-Pro test parquet revision")
    cols = ["question_id", "category", "question", "options", "answer", "answer_index", "src"]
    records = pq.read_table(parquet_path, columns=cols).to_pylist()
    require(len(records) == 12032, "Unexpected MMLU-Pro test row count")
    cases = []
    seen = set()
    for row in records:
        if row["category"] != CATEGORY:
            continue
        uid = hashlib.sha256(f"cs/en/{row['question_id']}".encode()).hexdigest()[:20]
        opts = row["options"]
        ans_idx = row["answer_index"]
        require(
            uid not in seen
            and 2 <= len(opts) <= len(LETTERS)
            and all(s.strip() for s in opts)
            and bool(row["question"].strip()),
            "Malformed MMLU-Pro Computer Science item",
        )
        require(
            0 <= ans_idx < len(opts) and row["answer"] == LETTERS[ans_idx],
            "MMLU-Pro answer index mismatch",
        )
        seen.add(uid)
        cases.append(
            {
                "id": uid,
                "question_id": row["question_id"],
                "source": row["src"],
                "question": row["question"],
                "options": opts,
                "answer_index": ans_idx,
            }
        )
    require(len(cases) == COUNT, "Unexpected MMLU-Pro Computer Science count")
    return sorted(cases, key=lambda c: c["id"])


def build_examples(cases, seeds, tokenizer):
    require(
        seeds and len(set(seeds)) == len(seeds) and all(0 <= i < 2**63 for i in seeds),
        "Use distinct nonnegative seeds",
    )
    syntax_path = HERE / "prompt.json"
    require(sha(syntax_path) == SYNTAX_HASH, "Unexpected prompt template digest")
    syntax = read(syntax_path)
    require(
        [tokenizer.encode(ch, add_special_tokens=False).ids for ch in LETTERS] == [[i] for i in range(32, 42)],
        "Unexpected answer letter token IDs",
    )
    data, targets = {}, {}
    for item in cases:
        uid = item["id"]
        n_opts = len(item["options"])
        ans_idx = item["answer_index"]
        require(2 <= n_opts <= len(LETTERS) and 0 <= ans_idx < n_opts, "Invalid choice count or answer index")
        body_ids = tokenizer.encode(direct_body(item), add_special_tokens=False).ids
        require(
            0 < len(body_ids) <= 4071 and all(0 <= v < 199999 for v in body_ids), "Control token or oversized item"
        )
        full_ids = syntax["prefix"] + body_ids + syntax["suffix"]
        for seed in seeds:
            key = (seed, uid)
            require(key not in data, "Duplicate item and seed")
            data[key] = (n_opts, full_ids)
            targets[key] = (item["source"], ans_idx, n_opts)
    return data, targets


def batches(data):
    group = []
    for key in sorted(data, key=lambda k: (len(data[k][1]), k)):
        width = len(data[key][1])
        require(0 < width <= 4096, "Item does not fit 4,096-token window")
        if group and width * (len(group) + 1) > 4096:
            yield group
            group = []
        group.append(key)
    if group:
        yield group


def aggregate(arm, targets, answers):
    require(arm in ("base", "next") and set(answers) == set(targets) and targets, "Incomplete evaluation")
    seeds = sorted({key[0] for key in targets})
    rows = []
    for key, (source, expected, n_opts) in sorted(targets.items()):
        seed, uid = key
        idx = answers[key]
        require(type(idx) is int and 0 <= idx < n_opts, "Prediction out of offered choice range")
        rows.append(
            {
                "seed": seed,
                "id": uid,
                "source": source,
                "n_options": n_opts,
                "predicted": LETTERS[idx],
                "expected": LETTERS[expected],
                "correct": idx == expected,
            }
        )
    per_seed = []
    for seed in seeds:
        seed_rows = [r for r in rows if r["seed"] == seed]
        hits = sum(r["correct"] for r in seed_rows)
        n_total = len(seed_rows)
        by_src = defaultdict(lambda: [0, 0])
        for r in seed_rows:
            by_src[r["source"]][0] += int(r["correct"])
            by_src[r["source"]][1] += 1
        sources = {
            src: {"hits": c, "n": tot, "accuracy_pct": 100.0 * c / tot} for src, (c, tot) in sorted(by_src.items())
        }
        per_seed.append(
            {
                "seed": seed,
                "hits": hits,
                "n": n_total,
                "accuracy": hits / n_total,
                "accuracy_pct": 100.0 * hits / n_total,
                "sources": sources,
            }
        )
    mean_pct = sum(r["accuracy_pct"] for r in per_seed) / len(per_seed)
    return {
        "model": arm,
        "metric": METRIC,
        "value": mean_pct,
        "accuracy": sum(r["accuracy"] for r in per_seed) / len(per_seed),
        "hits": per_seed[0]["hits"],
        "n": per_seed[0]["n"],
        "repeats": len(seeds),
        "unique_items": len({r["id"] for r in rows}),
        "by_seed": per_seed,
        "rows": rows,
        "parquet_sha256": PARQUET_HASH,
    }


@torch.inference_mode()
def predict(model, data, agree, device="cuda"):
    predictions = {}
    for keys in batches(data):
        seqs = [data[k][1] for k in keys]
        option_counts = [data[k][0] for k in keys]
        width = max(len(s) for s in seqs)
        # Right padding only. Each pooled position is the real final prompt token.
        x = torch.tensor([s + [199999] * (width - len(s)) for s in seqs], device=device, dtype=torch.long)
        last = torch.tensor([len(s) - 1 for s in seqs], device=device, dtype=torch.long)
        hidden = model.model(input_ids=x, use_cache=False, return_dict=True).last_hidden_state
        states = hidden[torch.arange(len(keys), device=device), last].unsqueeze(1)
        logits = model.logit_softcap(model.lm_head(states).float())[:, 0]
        require(logits.shape == (len(keys), 200058) and torch.isfinite(logits).all(), "Invalid logits")
        letter_logits = logits[:, 32:42].clone()
        for row_idx, n_opts in enumerate(option_counts):
            if n_opts < 10:
                letter_logits[row_idx, n_opts:] = float("-inf")
        answers = letter_logits.argmax(dim=-1)
        require(agree(answers), "Ranks disagree on choices")
        predictions.update(zip(keys, answers.tolist(), strict=True))
    return predictions


def resolve_dir(path, repo, revision, allow, download):
    if path:
        return path.resolve(strict=True)
    return Path(
        snapshot_download(
            repo,
            repo_type="dataset" if repo == DATA else "model",
            revision=revision,
            allow_patterns=allow,
            token=False,
            local_files_only=not download,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["base", "next", "both", BASE, NEXT], default="both")
    parser.add_argument("--base", type=Path, help="Stock shard directory. Defaults to the pinned Hugging Face cache.")
    parser.add_argument("--adapter", type=Path, help="Path to combined-v1. Base alone needs no adapter.")
    parser.add_argument(
        "--eval-data", type=Path, help="Root of the TIGER-Lab/MMLU-Pro snapshot (or test parquet path)"
    )
    parser.add_argument("--seed", nargs="+", type=int, default=[41, 42, 43])
    parser.add_argument("--report_to", choices=["none"], default="none")
    parser.add_argument("--download", action="store_true", help="Allow anonymous staging before the offline run")
    parser.add_argument(
        "--prepare-only", action="store_true", help="Check the pinned MMLU-Pro CS split and prompts without GPUs"
    )
    parser.add_argument("--output", type=Path, help="Write a new JSON results file outside the checkout")
    args = parser.parse_args()
    arm = {BASE: "base", NEXT: "next"}.get(args.model, args.model)
    os.environ.update(
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        WANDB_DISABLED="true",
        TOKENIZERS_PARALLELISM="false",
        PYTHONDONTWRITEBYTECODE="1",
    )
    dataset = resolve_dir(args.eval_data, DATA, DATA_REV, [PARQUET_REL], args.download)
    base = resolve_dir(
        args.base,
        BASE,
        BASE_REV,
        ["model-*.safetensors", "model.safetensors.index.json", "tokenizer.json"],
        args.download,
    )
    require(sha(base / "tokenizer.json") == read(HERE / "expected.json")["tokenizer"], "Tokenizer mismatch")
    cases = verify_panel(dataset)
    data, _ = build_examples(cases, args.seed, Tokenizer.from_file(str(base / "tokenizer.json")))
    print(
        json.dumps(
            {
                "metric": METRIC,
                "models": arm,
                "items": len(cases),
                "seeds": args.seed,
                "rows_per_arm": len(data),
                "tokens": sum(len(v[1]) for v in data.values()),
                "batches_per_arm": len(list(batches(data))),
            }
        ),
        flush=True,
    )
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--local-addr=127.0.0.1",
        "--nproc-per-node=8",
        str(HERE / "white_entry.py"),
        "--base",
        str(base),
        "--model",
        arm,
        "--seed",
        *map(str, args.seed),
        "--report_to=none",
        "--eval-data",
        str(dataset),
    ]
    if arm != "base":
        adapter = (
            args.adapter or resolve_dir(None, NEXT, WEIGHTS_REV, ["combined-v1/*"], args.download) / "combined-v1"
        )
        require(read(adapter / "manifest.json") == read(HERE / "expected.json"), "Wrong adapter")
        cmd.extend(["--adapter", str(adapter)])
    if args.output:
        require(not args.output.exists(), "Score file already exists")
        cmd.extend(["--scores", str(args.output)])
    if not args.prepare_only:
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        # On a single isolated node torchrun cannot depend on external hostname resolution.
        os.environ.update(NCCL_SOCKET_IFNAME="lo", GLOO_SOCKET_IFNAME="lo", NCCL_IB_DISABLE="1")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
