"""Offline one-node, eight-GPU inference for the four-pass Inkling 2 Small Next bundle."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from eval_inkling import aggregate, build_examples, predict, verify_panel
from layout import read, require, sha
from safetensors import safe_open
from tokenizers import Tokenizer
from white_decode import LIMIT, decode, group
from white_pair import check_cache, check_installation, guard_base, restore_base

KIT = Path(__file__).resolve().parent
CONFIG = read(KIT / "expected.json")


def check(base, adapter, headers_only=False):
    require(sha(base / "model.safetensors.index.json") == CONFIG["stock_index"], "Base file index mismatch")
    require(sha(base / "tokenizer.json") == CONFIG["tokenizer"], "Unexpected tokenizer")
    layout = read(KIT / "layout.json")
    ref = read(KIT / "mt2-digests.json")
    require(sha(KIT / "config.json") == layout["config"] == ref["config"], "Loop configuration mismatch")
    actual = set(read(base / "model.safetensors.index.json")["weight_map"])
    require(set(ref["tensors"]) <= actual, "Stock text keys changed")
    learn = set(layout["messages"].values()) | {
        key for d in ("attention", "factors") for pair in layout[d].values() for key in pair
    }
    common = {key for pair in layout["prior"].values() for key in pair}
    replace = set(CONFIG["replacement_names"])
    require((len(learn), len(common), len(replace)) == (961, 576, 8), "Tensor inventory")
    if adapter is None:
        return {
            "base": CONFIG["base_model"],
            "revision": CONFIG["base_revision"],
            "source_keys": len(ref["tensors"]),
            "adapter": False,
        }
    require(read(adapter / "manifest.json") == CONFIG, "Wrong adapter manifest")
    for piece, keys in zip(CONFIG["weights"], (learn, common, replace), strict=True):
        file = adapter / piece["file"]
        require(file.stat().st_size == piece["bytes"], "Invalid weight size")
        if not headers_only:
            require(sha(file) == piece["sha256"], "Invalid adapter hash")
        with safe_open(str(file), framework="pt", device="cpu") as sf:
            require(set(sf.keys()) == keys, "Tensor names differ")
            for k in keys:
                if ".mlp.experts." in k:
                    require(sf.get_slice(k).get_shape()[0] == 384, "Expert axis changed")
    for part in ("common", "native"):
        require(
            sha(adapter / part / "adapter_config.json") == CONFIG[part]["config_sha256"],
            "Adapter config differs",
        )
    for name, v in read(KIT / "layers.json")["fold"].items():
        require(
            v["stock"] == layout["base"][name] and (v["component"] == "replacement") == (name in replace),
            "Parent map",
        )
    return {
        "candidate": CONFIG["candidate"],
        "native": len(learn),
        "common": len(common),
        "replacements": len(replace),
        "hashes": not headers_only,
    }


def packet(base, prompts, seeds):
    tok = Tokenizer.from_file(str(base / "tokenizer.json"))
    syntax = read(KIT / "prompt.json")
    data, refs = {}, {}
    for item in prompts:
        ids = syntax["prefix"] + tok.encode(item["prompt"], add_special_tokens=False).ids + syntax["suffix"]
        require(
            25 < len(ids) <= 4096 and all(0 <= i < 199999 for i in ids[22:-3]),
            "Invalid prompt, control token or over 4,071 text tokens",
        )
        for seed in seeds:
            k = hashlib.sha256(f"white-halo-v1/{seed}/{item['id']}".encode()).hexdigest()[:20]
            require(k not in data, "Duplicate id or seed")
            data[k] = ["omn" if len(ids) <= 3980 else "long", ids]
            refs[k] = (item["id"], seed)
    return tok, data, refs


def agreed(proposed):
    low = proposed.clone()
    high = proposed.clone()
    dist.all_reduce(low, op=dist.ReduceOp.MIN)
    dist.all_reduce(high, op=dist.ReduceOp.MAX)
    return torch.equal(low, high)


@torch.inference_mode()
def warm_experts(m):
    """Warm both routing tile sizes for each packed bank format before the first collective forward."""
    seen = set()
    for layer in m.model.layers:
        experts = layer.mlp.experts
        signature = (experts.first.outer is None, experts.second.outer is None)
        if signature in seen:
            continue
        seen.add(signature)
        for n in (16, 704):
            x = torch.zeros((n, 4608), device="cuda", dtype=torch.bfloat16)
            ids = (torch.arange(n * 8, device="cuda").reshape(n, 8) % 384).contiguous()
            y = experts(x, ids, torch.full_like(ids, 1 / 8, dtype=torch.bfloat16))
            require(torch.isfinite(y).all(), "Expert warm-up failed")
    torch.cuda.synchronize()


def allow_batch(deadline):
    if deadline is None:
        return True
    available = torch.tensor([int(time.monotonic() < deadline)], device="cuda", dtype=torch.int)
    dist.all_reduce(available, op=dist.ReduceOp.MIN)
    return bool(available.item())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--adapter", type=Path, default=KIT.parent.parent / "combined-v1")
    cli.add_argument("--model", choices=["base", "next", "both"], default="next")
    cli.add_argument("--seed", type=int, nargs="+", default=[41])
    cli.add_argument("--max-new-tokens", type=int, default=96)
    cli.add_argument("--report_to", choices=["none"], default="none")
    cli.add_argument("--eval-data", type=Path)
    cli.add_argument("--scores", type=Path)
    cli.add_argument("--pilot-seconds", type=int)
    output = cli.add_mutually_exclusive_group()
    output.add_argument("--check", action="store_true")
    output.add_argument("--prompt")
    output.add_argument("--queries", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    start = time.monotonic()
    require(
        args.eval_data or args.queries or args.prompt or args.check,
        "No evaluation, check or prompt requested",
    )
    require(
        args.scores is None or (args.eval_data and not args.scores.exists()),
        "Supply eval data and a fresh scores path",
    )
    require(
        args.pilot_seconds is None or (args.eval_data and args.queries and args.pilot_seconds > 0),
        "Time limit applies only to optional generation",
    )
    require(args.output is None or not args.output.exists(), "Output file already exists")

    if args.check:
        print(json.dumps(check(args.base, None if args.model == "base" else args.adapter), sort_keys=True))
        return
    require(1 <= args.max_new_tokens <= 4096, "Output limit outside range")
    require(
        int(os.environ.get("WORLD_SIZE", "1")) == 8 and int(os.environ["LOCAL_WORLD_SIZE"]) == 8,
        "Launch with torchrun --standalone --nproc-per-node=8",
    )
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(int(os.environ.get("INKLING_CPU_THREADS", "4")))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    try:
        if rank == 0:
            print(json.dumps(check(args.base, None if args.model == "base" else args.adapter)), flush=True)
        dist.barrier()
        from native import forward, load  # noqa: PLC0415 - needs the Blackwell runtime

        for name in LIMIT:
            LIMIT[name] = args.max_new_tokens
        prompts = (
            read(args.queries)
            if args.queries
            else ([{"id": "question", "prompt": args.prompt}] if args.prompt else [])
        )
        require(
            0 <= len(prompts) <= 500 and (prompts or args.eval_data),
            "Expected evaluation or 1 to 500 prompts",
        )
        tok, data, refs = packet(args.base, prompts, args.seed)
        scores = []
        if args.eval_data:
            examples, targets = build_examples(verify_panel(args.eval_data), args.seed, tok)

        def log(event, **fields):
            if rank == 0:
                print(
                    json.dumps(dict(event=event, elapsed=round(time.monotonic() - start, 3), **fields)),
                    flush=True,
                )

        arms = ["next", "base"] if args.model == "both" else [args.model]
        log("loading", arms=arms, rows=len(data), seeds=args.seed, max_new_tokens=args.max_new_tokens)
        model, stats = load(rank, 8, args.base, args.adapter, KIT, arms[0] == "next")
        dist.barrier()
        log("loaded", **stats)

        def step(x, cache):
            return forward(model, x, cache=cache, cache_on=True)

        warm_experts(model)
        log("warmed")
        answers = []
        pilot_ok = True
        for arm in arms:
            depth = 4 if arm == "next" else 1
            if arm == "base" and args.model == "both":
                recovered = restore_base(model, args.base, rank)
                log("restored", **recovered)
            require(model.config.loop_num_passes == model.model.config.loop_num_passes == depth, "Wrong depth")
            hooks = guard_base(model) if arm == "base" else []
            receipt = check_installation(model, rank, is_next=arm == "next")
            dist.barrier()
            log("readback", model=arm, ranks=dist.get_world_size(), **receipt)
            with torch.inference_mode():
                evidence = check_cache(model, depth, step, agreed, forward)
                log("cache", model=arm, depth=depth, checks=evidence)
                if args.eval_data:
                    t = time.monotonic()
                    result = aggregate(arm, targets, predict(model, examples, agreed))
                    scores.append(result)
                    log(
                        "selection",
                        model=arm,
                        value=result["value"],
                        by_seed=result["by_seed"],
                        seconds=round(time.monotonic() - t, 3),
                    )
                deadline = start + args.pilot_seconds if args.pilot_seconds else None
                for index, batch in enumerate(group(data) if pilot_ok else []):
                    t = time.monotonic()
                    z = decode(data, batch, depth, step, agreed, lambda end=deadline: allow_batch(end))
                    if z is None:
                        log("optional_generation_timeout", model=arm)
                        answers.clear()
                        pilot_ok = False
                        break
                    for k, row in z["values"].items():
                        uid, seed = refs[k]
                        answers.append(
                            {
                                "id": uid,
                                "seed": seed,
                                "model": arm,
                                "passes": depth,
                                "answer": tok.decode(row["ids"], skip_special_tokens=True),
                                "stop": row["stop"],
                                "tokens": len(row["ids"]),
                            }
                        )
                    log(
                        "batch",
                        model=arm,
                        batch=index + 1,
                        count=len(batch),
                        calls=z["calls"],
                        seconds=round(time.monotonic() - t, 3),
                        peak_bytes=torch.cuda.max_memory_allocated(),
                    )
            for handle in hooks:
                handle.remove()
            dist.barrier()
        require(not pilot_ok or len(answers) == len(data) * len(arms), "Missing prediction")
        if args.eval_data:
            require([s["model"] for s in scores] == arms, "Missing score")
            if rank == 0:
                if args.scores:
                    with args.scores.open("x", encoding="utf-8") as f:
                        json.dump(scores, f, ensure_ascii=False, indent=2)
                        f.write("\n")
                print(
                    json.dumps(
                        {
                            "metric": scores[0]["metric"],
                            "results": [{k: v for k, v in s.items() if k != "rows"} for s in scores],
                        }
                    ),
                    flush=True,
                )
        if rank == 0 and data and pilot_ok:
            serial = json.dumps(answers, ensure_ascii=False, indent=2)
            if args.output:
                with args.output.open("x", encoding="utf-8") as f:
                    f.write(serial + "\n")
            else:
                print(serial)
        log("finished", answers=len(answers))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
