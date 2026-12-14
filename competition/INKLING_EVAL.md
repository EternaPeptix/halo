# Reproduce the Inkling 2 Small MMLU-Pro Computer Science evaluation

Run [eval_inkling.py](../scripts/after_training/inkling2_eval/eval_inkling.py) from the repo root in `public.ecr.aws/whitecircle/halo:blackwell-1.3.1` on one eight-B300 node. The runner starts eight local processes. It uses the stock Python environment, PyTorch, Transformers and the included Triton kernel. It does not need a server, a trainer branch, a custom image or an API key.

## Run from a clean checkout

Allow about 500 GB of local space for the public model and its adapter. The first command stages the pinned snapshots anonymously in the Hugging Face cache (`thinkingmachines/Inkling-2-Small`, `jeweled/inkling-2-next`, and `TIGER-Lab/MMLU-Pro`). Skip it if the pinned snapshots are already cached. The second command runs offline.

```bash
python scripts/after_training/inkling2_eval/eval_inkling.py --download --prepare-only --model both --seed 41 42 43 --report_to=none
python scripts/after_training/inkling2_eval/eval_inkling.py --model both --seed 41 42 43 --report_to=none
```

Or run anonymous download + paired evaluation in one command:

```bash
python scripts/after_training/inkling2_eval/eval_inkling.py --download --model both --seed 41 42 43 --report_to=none
```

Use `--model base` (`thinkingmachines/Inkling-2-Small`) or `--model next` (`jeweled/inkling-2-next`) with `--seed 41 42 43` (or a single `--seed`) to rerun one side. Base alone opens no adapter weights.

| Input | Pinned revision |
| --- | --- |
| [Inkling 2 Small](https://huggingface.co/thinkingmachines/Inkling-2-Small/tree/885d78bfca61a7e9a498e33cfa7ad35850533b8c) | `885d78bfca61a7e9a498e33cfa7ad35850533b8c` |
| [Next adapter](https://huggingface.co/jeweled/inkling-2-next/tree/455ddf5b4fcdba5276b35ad28b0dbdacf971ca06/combined-v1) | `455ddf5b4fcdba5276b35ad28b0dbdacf971ca06` |
| [TIGER-Lab/MMLU-Pro (`computer science`, 410 test items)](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/b189ec765aa7ed75c8acfea42df31fdae71f97be) | `b189ec765aa7ed75c8acfea42df31fdae71f97be` |

## What the score means

The benchmark evaluates all **410 Computer Science** questions from the `test` split of [`TIGER-Lab/MMLU-Pro`](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) (`data/test-00000-of-00001.parquet`, SHA-256 `0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8`) across six upstream source subsets (`ori_mmlu-college_computer_science`, `ori_mmlu-computer_security`, `ori_mmlu-high_school_computer_science`, `ori_mmlu-machine_learning`, `stemez-ComputerScience`, and `theoremQA-EECS`).

Both models receive the identical zero-shot question, offered options (`A` through up to `J`), and `"Answer with just the letter."` under the fixed effort-zero chat template (`prompt.json`). At the final prompt token, the evaluator selects the highest next-token logit among the offered uppercase option letters `A..LETTERS[n-1]` and compares against the official `answer_index` (`279/410 = 68.05%` on Base vs. `320/410 = 78.05%` on Next, `+10.00` percentage points; saved breakdown in [mmlu_pro_cs_results.json](data/mmlu_pro_cs_results.json)).

## How Next runs

Each rank loads 48 packed experts per layer. The loader folds 280 parent projections in FP32 at scale 0.5, rounds to BF16 and installs eight WSP replacement matrices. It attaches the 961 native adapter tensors. Layers 12 through 35 run four times, with the other layers visited once. This gives 120 cache positions per token. Do not stack a separate WSP adapter on top.

In paired mode, Next runs first. The same worker reads all 288 changed projections from stock, zeros the native tensors and checks their contents. Base visits 48 layers once. A hook fails if any cross-pass gate runs on Base. Both paths check the logits against an uncached forward at three positions. Every rank must agree on decisions.

Run `python -m pytest -m cpu tests/cpu/inference/test_inkling_selection.py` to check answer isolation, variable option-count masking (`A..J`), batch padding, complete seed coverage and the tensor inventory without weights or GPUs.
