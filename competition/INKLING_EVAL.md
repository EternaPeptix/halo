# Reproduce the Inkling 2 Small evaluation

Run [eval_inkling.py](../scripts/after_training/inkling2_eval/eval_inkling.py) from the repo root in `public.ecr.aws/whitecircle/halo:blackwell-1.3.1` on one eight-B300 node. The runner starts eight local processes. It uses the stock Python environment, PyTorch, Transformers and the included Triton kernel. It does not need a server, a trainer branch, a custom image or an API key.

## Run from a clean checkout

Allow about 500 GB of local space for the public model and its adapter. The first command stages the files anonymously in the Hugging Face cache. Skip it if the pinned snapshots are already there. The second command runs offline. Both commands use the same cache.

```bash
python scripts/after_training/inkling2_eval/eval_inkling.py --download --prepare-only --model both --seed 41 42 43 --report_to=none
python scripts/after_training/inkling2_eval/eval_inkling.py --model both --seed 41 42 43 --report_to=none
```

Use `--model base` or `--model next` with a single `--seed` to rerun one side. Base alone opens no adapter weights. To score and collect open responses from staged local directories, mount them read-only and use fresh paths for the results.

```bash
python scripts/after_training/inkling2_eval/eval_inkling.py \
  --base /inkling/base --adapter /inkling/next/combined-v1 --eval-data /inkling/tasks \
  --model both --seed 41 42 43 --report_to=none --output /tmp/paired-scores.json \
  --pilot-output /tmp/paired-answers.json --pilot-seconds 910
```

The optional time limit applies to open generation. It counts from distributed worker startup. If it expires, the runner discards the incomplete pilot and finishes scoring. A missing rank, duplicate seed, changed data hash or incomplete decision table fails the scored run.

| Input | Pinned revision |
| --- | --- |
| [Inkling 2 Small](https://huggingface.co/thinkingmachines/Inkling-2-Small/tree/885d78bfca61a7e9a498e33cfa7ad35850533b8c) | `885d78bfca61a7e9a498e33cfa7ad35850533b8c` |
| [Next adapter](https://huggingface.co/jeweled/inkling-2-next/tree/455ddf5b4fcdba5276b35ad28b0dbdacf971ca06/combined-v1) | `455ddf5b4fcdba5276b35ad28b0dbdacf971ca06` |
| [Held-out data and checked choices](https://huggingface.co/datasets/jeweled/white-halo-eval-env/tree/d24545f33f7b2e6ab981178601ad01d5eeacf532/verification) | `d24545f33f7b2e6ab981178601ad01d5eeacf532` |

## What the score means

The 16 selection questions use eight held-out Lean goals and eight synthetic unsigned arithmetic functions for four instruction sets. We checked all four alternatives per question before inference. The original Lean project accepted one proof and rejected three. For C, the sandbox compared each option with the reference on the stored inputs, 128 extra values and a boundary grid. Those checks do not prove equivalence on all inputs.

Each seed permutes the four choices by a hash of the seed, source ID and position. The model sees only the context and choices. The decision is the largest logit among A through D at the last prompt token. The score is the mean of the two domain accuracies, averaged over seeds. Chance is 25%. Treat the three orderings as repeated measures of the same items. The full dataset contains 1,224 rows. [The exclusion audit](https://huggingface.co/datasets/jeweled/white-halo-eval-env/blob/d24545f33f7b2e6ab981178601ad01d5eeacf532/eval/audit.json) describes the training snapshots checked.

The optional open pilot uses eight different rows. It asks for four Lean proofs and four C functions at up to 256 generated tokens each, temperature 0.2 and top 32. It uses short excerpts for Lean. Keep open-ended performance separate. These answers require the original Lean projects and isolated C checker. The stock image can score the selection panel directly.

## How Next runs

Each rank loads 48 packed experts per layer. The loader folds 280 parent projections in FP32 at scale 0.5, rounds to BF16 and installs eight WSP replacement matrices. It attaches the 961 native adapter tensors. Layers 12 through 35 run four times, with the other layers visited once. This gives 120 cache positions per token. Do not stack a separate WSP adapter on top.

In paired mode, Next runs first. The same worker reads all 288 changed projections from stock, zeros the native tensors and checks their contents. Base visits 48 layers once. A hook fails if any cross-pass gate runs on Base. Both paths check the logits against an uncached forward at three positions. Every rank must agree on decisions and generated tokens.

Run `python -m pytest -m cpu tests/cpu/inference/test_inkling_selection.py` to check answer isolation, batch padding, complete seed coverage and the tensor inventory without weights or GPUs.
