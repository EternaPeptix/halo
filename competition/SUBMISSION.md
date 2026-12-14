# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Small
- Category (optimization tracks): N/A (post-training track)
- Reference row (optimization tracks): N/A
- Best-use tracks: modal, nebius, baseten, openrouter, firecrawl, white-circle
- Team lead: @EternaPeptix
- Branch of the public fork that holds the final code: ft-inkling

## What changed and why

We adapt `thinkingmachines/Inkling-2-Small` for verifiable reasoning by combining two composable updates over its frozen `NVFP4` and `MXFP8` routed expert banks (`jeweled/inkling-2-next`, `combined-v1`). First, we fold a rank-64 BF16 attention lineage (`MT2`) refined by surgical late-layer weight-space projection on eight coda output matrices (`WSP v2`). Second, we convert `Inkling-2-Small` into Halo's `Inkling2Loop` architecture (`halo/checkpoint/tools/loop_conversion.py`) so its middle layers (`L12–L35`) run four recurrent passes per token with learned cross-pass block-residual message gates (`q, k, v, mlp`), and train its cross-pass gates alongside full-stack attention and expert-parallel LoRA updates in Halo on 8× NVIDIA B300 (`EP=8`, `competition/recipes/inkling2-small-loop12-36-ep8.yaml` and `competition/recipes/inkling2-next-cobalt-sft-iter3-ep8.yaml`). Multi-turn Cobalt SFT trajectories (`competition/data/cobalt_sft_trajectories.tar.xz` and `jeweled/cobalt-sft-trajectories`) are collected across teacher routes via `scripts/before_training/collect_nebius_cobalt_trajectories.py`, audited with Halo's White Circle scorer (`scripts/before_training/audit_trajectories_whitecircle.py`), and filtered/expanded via `scripts/before_training/build_cobalt_iter3_sft.sh`.

## Result

- **Headline (`MMLU-Pro Computer Science accuracy`, `%`):** **`68.0%`** (`279/410`) without our change (`thinkingmachines/Inkling-2-Small`, 1 pass, 48 layer visits) → **`78.0%`** (`320/410`) with our change (`jeweled/inkling-2-next` `combined-v1`, 4 passes over `L12–L35`, 120 layer visits) across all `410` Computer Science test items of [`TIGER-Lab/MMLU-Pro`](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) (`8× B300`, `EP=8`, zero-shot first-token letter-logit argmax over offered options `A..J`, max sequence length `4096`, `repeats: 3`, seeds `41, 42, 43`, training `seed: 42`).
- `ori_mmlu-college_computer_science` (`76` items: `47/76 -> 58/76`): `61.84%` → `76.32%`
- `ori_mmlu-computer_security` (`46` items: `33/46 -> 34/46`): `71.74%` → `73.91%`
- `ori_mmlu-high_school_computer_science` (`62` items: `53/62 -> 55/62`): `85.48%` → `88.71%`
- `ori_mmlu-machine_learning` (`90` items: `69/90 -> 70/90`): `76.67%` → `77.78%`
- `stemez-ComputerScience` (`60` items: `51/60 -> 52/60`): `85.0%` → `86.67%`
- `theoremQA-EECS` (`76` items: `26/76 -> 51/76`): `34.21%` → `67.11%`

## How to reproduce

```bash
python scripts/after_training/inkling2_eval/eval_inkling.py --download --model both --seed 41 42 43 --report_to=none
```

Runs on **8× NVIDIA B300** GPUs on one node inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.1`.

## Datasets

- Evaluation benchmark: [`TIGER-Lab/MMLU-Pro`](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) (`computer science` test split, `410` items)
- SFT trajectories: [`jeweled/cobalt-sft-trajectories`](https://huggingface.co/datasets/jeweled/cobalt-sft-trajectories) (committed snapshot: `competition/data/cobalt_sft_trajectories.tar.xz`), [`jeweled/decompile-sft-trajectories`](https://huggingface.co/datasets/jeweled/decompile-sft-trajectories)
- RL environments: [`jeweled/cobalt-rl-envs`](https://huggingface.co/datasets/jeweled/cobalt-rl-envs) (committed snapshot: `competition/data/cobalt_rl_envs.tar.xz`), [`jeweled/lean-rl-envs`](https://huggingface.co/datasets/jeweled/lean-rl-envs), [`jeweled/cobalt-puzzlebox-rl-envs`](https://huggingface.co/datasets/jeweled/cobalt-puzzlebox-rl-envs), [`jeweled/kernel-rl-envs`](https://huggingface.co/datasets/jeweled/kernel-rl-envs), [`jeweled/quant-rl-envs`](https://huggingface.co/datasets/jeweled/quant-rl-envs), [`jeweled/decompile-rl-envs`](https://huggingface.co/datasets/jeweled/decompile-rl-envs), [`jeweled/web3audit-rl-envs`](https://huggingface.co/datasets/jeweled/web3audit-rl-envs), [`jeweled/cryptography-rl-envs`](https://huggingface.co/datasets/jeweled/cryptography-rl-envs), [`jeweled/hardware-rl-envs`](https://huggingface.co/datasets/jeweled/hardware-rl-envs), [`jeweled/finance-rl-envs`](https://huggingface.co/datasets/jeweled/finance-rl-envs)

## What it builds on

- Base model & evaluation benchmark: [`thinkingmachines/Inkling-2-Small`](https://huggingface.co/thinkingmachines/Inkling-2-Small), [`TIGER-Lab/MMLU-Pro`](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro)
- Pretraining & curation: [`marin-community/marin`](https://github.com/marin-community/marin), [Common Pile (`r-three/common-pile`)](https://github.com/r-three/common-pile), [`openbmb/Ultra-FineWeb`](https://huggingface.co/datasets/openbmb/Ultra-FineWeb), [`HuggingFaceTB/finemath`](https://huggingface.co/datasets/HuggingFaceTB/finemath), [`nvidia/Nemotron-Pretraining-Specialized-v1`](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Specialized-v1), [`nvidia/OpenCodeReasoning`](https://huggingface.co/datasets/nvidia/OpenCodeReasoning), [Pre-training Index](https://eliebak.com/pretraining-index#sources), [RL Trajectory Audit](https://kokolerk.github.io/blog/rl-trajectory-audit/)
- Formal math, kernels & decompilation: [`google-deepmind/formal-papers`](https://github.com/google-deepmind/formal-papers), [`google-deepmind/formal-papers-2023`](https://github.com/google-deepmind/formal-papers-2023), [`google-deepmind/formal-conjectures`](https://github.com/google-deepmind/formal-conjectures), [`google-research/symmetric-q-stability-lean`](https://github.com/google-research/symmetric-q-stability-lean), [`openai/math`](https://github.com/openai/math), [`Cerebellum-Labs-AI/kernel-optimization`](https://github.com/Cerebellum-Labs-AI/kernel-optimization), [`ScalingIntelligence/KernelBench`](https://github.com/ScalingIntelligence/KernelBench), [FastKernels (`arXiv:2605.23215`)](https://arxiv.org/abs/2605.23215), [`LLM4Binary/decompile-bench`](https://huggingface.co/datasets/LLM4Binary/decompile-bench), [`rexion-ai/rosetta-datasets`](https://huggingface.co/datasets/rexion-ai/rosetta-datasets)

## Limits

Four passes through `L12–L35` (`120` layer visits vs. `48`) increase prefill and scoring latency relative to a single pass, and stock vLLM does not yet serve looped `Inkling-2-Small` (evaluation runs inside Halo's stock `blackwell-1.3.1` image via Transformers `Inkling2Loop` and EP8 Triton expert kernels). The `MMLU-Pro` Computer Science score measures immediate zero-shot first-token multiple-choice accuracy across the `410` public test questions rather than multi-turn free-response code or proof generation. Same-checkpoint pass scaling isolates extra recurrent passes at fixed weights rather than an independently trained single-pass model of equal training FLOPs, and multi-version software advisory pairing remains weak without external retrieval.

## Acknowledgment

- Rules read and accepted by: @EternaPeptix, 2026-12-01
