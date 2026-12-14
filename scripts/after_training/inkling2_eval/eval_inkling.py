"""Score held-out Lean proof and synthetic C program selection in the White Halo Blackwell image."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import snapshot_download
from layout import read, require, sha
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
BASE = "thinkingmachines/Inkling-2-Small"
NEXT = "jeweled/inkling-2-next"
DATA = "jeweled/white-halo-eval-env"
BASE_REV = "885d78bfca61a7e9a498e33cfa7ad35850533b8c"
DATA_REV = "d24545f33f7b2e6ab981178601ad01d5eeacf532"
WEIGHTS_REV = "455ddf5b4fcdba5276b35ad28b0dbdacf971ca06"
SPLIT_HASH = "8fc12a0b485eeaca663b9e75820a6631c67947a57223183ee49f08e639b8bc08"
PANEL_HASH = "14b59141a5b6cdd3b984a40f22a24ae3d587e0b1c581b4757878d06d1e1ceac2"
PILOT_HASH = "420ec8f9ea71ad4666d73dc9a5b12598872ce38be158bd98abeb4885c6975f10"
LETTERS = "ABCD"
DOMAINS = ("lean", "decompile")
METRIC = "proof_program_selection_accuracy"
COUNT = 8


def verify_panel(directory):
    split = directory / "eval/heldout.parquet"
    bank = directory / "verification/choices.json"
    require(sha(split) == SPLIT_HASH and sha(bank) == PANEL_HASH, "Unexpected eval data or verifier revision")
    fields = ["source_id", "domain", "record_sha256", "split", "eval_only", "training_allowed"]
    rows = pq.read_table(split, columns=fields).to_pylist()
    index = {r["source_id"]: r for r in rows}
    require(len(index) == len(rows) == 1224, "Wrong held-out inventory")
    cases = read(bank)
    require(len({c["id"] for c in cases}) == len(cases) == 2 * COUNT, "Duplicate or missing case")
    require(Counter(c["domain"] for c in cases) == dict.fromkeys(DOMAINS, COUNT), "Unbalanced case selection")
    for case in cases:
        row = index[case["id"]]
        require(
            row["split"] == "eval" and row["eval_only"] is True and row["training_allowed"] is False,
            "Case is not held out",
        )
        require(
            row["record_sha256"] == case["record_sha256"] and row["domain"] == case["domain"],
            "Case provenance mismatch",
        )
        options = case["choices"]
        checks = case["checked"]
        require(len(set(options)) == len(options) == len(checks) == len(LETTERS), "Invalid choices")
        require(all(type(b) is bool for b in checks) and sum(checks) == 1, "Ambiguous verifier outcome")
    return cases


def permutation(uid, seed):
    return sorted(
        range(len(LETTERS)),
        key=lambda i: hashlib.sha256(f"inkling-select-v1/{uid}/{seed}/{i}".encode()).digest(),
    )


def build_examples(cases, seeds, tokenizer):
    require(
        seeds and len(set(seeds)) == len(seeds) and all(0 <= i < 2**63 for i in seeds),
        "Use distinct nonnegative seeds",
    )
    syntax = read(HERE / "prompt.json")
    data, targets = {}, {}
    for item in cases:
        uid = item["id"]
        domain = item["domain"]
        instruction = (
            "Which Lean 4 proof completes the final declaration in the given context?"
            if domain == "lean"
            else "Which C function has the same behavior as this compiled unsigned arithmetic function?"
        )
        for seed in seeds:
            order = permutation(uid, seed)
            candidates = "\n\n".join(
                f"{letter}.\n{item['choices'][j]}" for letter, j in zip(LETTERS, order, strict=True)
            )
            prompt = f"{instruction} Reply with just A, B, C or D.\n\n{item['context']}\n\n{candidates}\n\nAnswer with one letter."
            ids = tokenizer.encode(prompt, add_special_tokens=False).ids
            require(
                0 < len(ids) <= 4071 and all(0 <= v < 199999 for v in ids),
                "Control token or oversized case",
            )
            key = (seed, uid)
            require(key not in data, "Duplicate item and seed")
            data[key] = syntax["prefix"] + ids + syntax["suffix"]
            targets[key] = (domain, order.index(item["checked"].index(True)))
    require(
        [tokenizer.encode(ch, add_special_tokens=False).ids for ch in LETTERS] == [[32], [33], [34], [35]],
        "Unexpected answer tokens",
    )
    return data, targets


def batches(data):
    group = []
    for key in sorted(data, key=lambda k: (len(data[k]), k)):
        width = len(data[key])
        require(0 < width <= 4096, "Case does not fit")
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
    for key, (domain, expected) in sorted(targets.items()):
        seed, uid = key
        idx = answers[key]
        require(type(idx) is int and 0 <= idx < len(LETTERS), "Invalid prediction")
        rows.append(
            {
                "seed": seed,
                "id": uid,
                "domain": domain,
                "predicted": LETTERS[idx],
                "expected": LETTERS[expected],
                "correct": idx == expected,
            }
        )
    per_seed = []
    for seed in seeds:
        result = {}
        for domain in DOMAINS:
            records = [r for r in rows if r["seed"] == seed and r["domain"] == domain]
            require(len(records) == COUNT, "Missing task")
            total = sum(r["correct"] for r in records)
            result[domain] = {"hits": total, "n": COUNT, "accuracy": total / COUNT}
        value = sum(result[d]["accuracy"] for d in DOMAINS) / len(DOMAINS)
        per_seed.append({"seed": seed, "value": value, "domains": result})
    return {
        "model": arm,
        "metric": METRIC,
        "value": sum(r["value"] for r in per_seed) / len(per_seed),
        "repeats": len(seeds),
        "unique_items": len({r["id"] for r in rows}),
        "by_seed": per_seed,
        "rows": rows,
        "panel_sha256": PANEL_HASH,
        "heldout_sha256": SPLIT_HASH,
    }


@torch.inference_mode()
def predict(model, data, agree, device="cuda"):
    predictions = {}
    for keys in batches(data):
        width = max(len(data[k]) for k in keys)
        # Right padding only. Each pooled position is the real final prompt token.
        x = torch.tensor([data[k] + [199999] * (width - len(data[k])) for k in keys], device=device, dtype=torch.long)
        last = torch.tensor([len(data[k]) - 1 for k in keys], device=device, dtype=torch.long)
        hidden = model.model(input_ids=x, use_cache=False, return_dict=True).last_hidden_state
        states = hidden[torch.arange(len(keys), device=device), last].unsqueeze(1)
        logits = model.logit_softcap(model.lm_head(states).float())[:, 0]
        require(logits.shape == (len(keys), 200058) and torch.isfinite(logits).all(), "Invalid logits")
        answers = logits[:, 32:36].argmax(dim=-1)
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
    parser.add_argument("--eval-data", type=Path, help="Root of the public dataset snapshot")
    parser.add_argument("--seed", nargs="+", type=int, default=[41, 42, 43])
    parser.add_argument("--report_to", choices=["none"], default="none")
    parser.add_argument("--download", action="store_true", help="Allow anonymous staging before the offline run")
    parser.add_argument(
        "--prepare-only", action="store_true", help="Check the pinned evaluation and prompts without GPUs"
    )
    parser.add_argument("--output", type=Path, help="Write a new JSON results file outside the checkout")
    parser.add_argument("--pilot-output", type=Path, help="Also generate ungraded open-ended answers separately")
    parser.add_argument(
        "--pilot-seconds",
        type=int,
        help="Stop optional generation when this many seconds elapse since worker startup",
    )
    args = parser.parse_args()
    arm = {BASE: "base", NEXT: "next"}.get(args.model, args.model)
    os.environ.update(
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        WANDB_DISABLED="true",
        TOKENIZERS_PARALLELISM="false",
        PYTHONDONTWRITEBYTECODE="1",
    )
    dataset = resolve_dir(
        args.eval_data, DATA, DATA_REV, ["eval/heldout.parquet", "verification/*.json"], args.download
    )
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
                "tokens": sum(map(len, data.values())),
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
    if args.pilot_output:
        pilot = dataset / "verification/open.json"
        require(
            sha(pilot) == PILOT_HASH and not args.pilot_output.exists() and args.pilot_output != args.output,
            "Bad pilot inputs",
        )
        require(not {x["id"] for x in read(pilot)} & {x["id"] for x in cases}, "Pilot overlap")
        cmd.extend(["--queries", str(pilot), "--max-new-tokens", "256", "--output", str(args.pilot_output)])
        if args.pilot_seconds:
            require(args.pilot_seconds > 0, "Invalid optional time limit")
            cmd.extend(["--pilot-seconds", str(args.pilot_seconds)])
    if not args.prepare_only:
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        # On a single isolated node torchrun cannot depend on external hostname resolution.
        os.environ.update(NCCL_SOCKET_IFNAME="lo", GLOO_SOCKET_IFNAME="lo", NCCL_IB_DISABLE="1")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
