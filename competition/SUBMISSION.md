# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: <!-- its Hub ID, for example openai/gpt-oss-20b: the same value as extra.model in submission.yaml -->
- Category (optimization tracks): N/A (post-training track)
- Reference row (optimization tracks): N/A
- Best-use tracks: modal, nebius, baseten, openrouter, firecrawl, white-circle
- Team lead: @EternaPeptix
- Branch of the public fork that holds the final code: ft-inkling

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## Datasets

- Evaluation environment: [`jeweled/white-halo-eval-env`](https://huggingface.co/datasets/jeweled/white-halo-eval-env)
- SFT trajectories: [`jeweled/cobalt-sft-trajectories`](https://huggingface.co/datasets/jeweled/cobalt-sft-trajectories), [`jeweled/decompile-sft-trajectories`](https://huggingface.co/datasets/jeweled/decompile-sft-trajectories)
- RL environments: [`jeweled/cobalt-rl-envs`](https://huggingface.co/datasets/jeweled/cobalt-rl-envs), [`jeweled/lean-rl-envs`](https://huggingface.co/datasets/jeweled/lean-rl-envs), [`jeweled/cobalt-puzzlebox-rl-envs`](https://huggingface.co/datasets/jeweled/cobalt-puzzlebox-rl-envs), [`jeweled/kernel-rl-envs`](https://huggingface.co/datasets/jeweled/kernel-rl-envs), [`jeweled/quant-rl-envs`](https://huggingface.co/datasets/jeweled/quant-rl-envs), [`jeweled/decompile-rl-envs`](https://huggingface.co/datasets/jeweled/decompile-rl-envs), [`jeweled/web3audit-rl-envs`](https://huggingface.co/datasets/jeweled/web3audit-rl-envs), [`jeweled/cryptography-rl-envs`](https://huggingface.co/datasets/jeweled/cryptography-rl-envs), [`jeweled/hardware-rl-envs`](https://huggingface.co/datasets/jeweled/hardware-rl-envs), [`jeweled/finance-rl-envs`](https://huggingface.co/datasets/jeweled/finance-rl-envs)
- Marin pretraining & loop base: [`marin-community/marin`](https://github.com/marin-community/marin) ([`huggingface.co/marin-community`](https://huggingface.co/marin-community)) — [`marin-community/ar5iv-no-problem-markdown`](https://huggingface.co/datasets/marin-community/ar5iv-no-problem-markdown), [`marin-community/stackexchange-markdown`](https://huggingface.co/datasets/marin-community/stackexchange-markdown), [`marin-community/wikipedia-markdown`](https://huggingface.co/datasets/marin-community/wikipedia-markdown), [`marin-community/swe-rebench-v2-CodeWorldModeling`](https://huggingface.co/datasets/marin-community/swe-rebench-v2-CodeWorldModeling)
- Ethical / openly licensed pretraining corpora: [Common Pile (`r-three/common-pile`)](https://github.com/r-three/common-pile) / [`huggingface.co/common-pile`](https://huggingface.co/common-pile) ([`common-pile/comma_v0.1_training_dataset`](https://huggingface.co/datasets/common-pile/comma_v0.1_training_dataset); [`github_archive`](https://huggingface.co/datasets/common-pile/github_archive), [`libretexts`](https://huggingface.co/datasets/common-pile/libretexts), [`pressbooks`](https://huggingface.co/datasets/common-pile/pressbooks), [`public_domain_review`](https://huggingface.co/datasets/common-pile/public_domain_review), [`project_gutenberg`](https://huggingface.co/datasets/common-pile/project_gutenberg), [`uk_hansard`](https://huggingface.co/datasets/common-pile/uk_hansard), [`news`](https://huggingface.co/datasets/common-pile/news), [`doab`](https://huggingface.co/datasets/common-pile/doab), [`usgpo`](https://huggingface.co/datasets/common-pile/usgpo)); plus continued-pretraining & loop sources [`openbmb/Ultra-FineWeb`](https://huggingface.co/datasets/openbmb/Ultra-FineWeb), [`HuggingFaceTB/finemath`](https://huggingface.co/datasets/HuggingFaceTB/finemath), [`ragarwal/arxiv-markdown`](https://huggingface.co/datasets/ragarwal/arxiv-markdown), [`hasankursun/github-code-2025-language-split`](https://huggingface.co/datasets/hasankursun/github-code-2025-language-split), [`nick007x/github-code-2025`](https://huggingface.co/datasets/nick007x/github-code-2025), [`OpenCoder-LLM/opc-fineweb-code-corpus`](https://huggingface.co/datasets/OpenCoder-LLM/opc-fineweb-code-corpus), [`HuggingFaceFW/finepdfs`](https://huggingface.co/datasets/HuggingFaceFW/finepdfs), [`mlfoundations/dclm-baseline-1.0-parquet`](https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0-parquet), [`nvidia/Nemotron-Pretraining-Specialized-v1`](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Specialized-v1), [`nvidia/OpenCodeReasoning`](https://huggingface.co/datasets/nvidia/OpenCodeReasoning), [`ChrisDing1105/unified-agent-trajectories`](https://huggingface.co/datasets/ChrisDing1105/unified-agent-trajectories), [`Goedel-LM/Lean-workbook-proofs`](https://huggingface.co/datasets/Goedel-LM/Lean-workbook-proofs), [`phanerozoic/Lean4-Mathlib`](https://huggingface.co/datasets/phanerozoic/Lean4-Mathlib), [`avewright/proofwiki-math`](https://huggingface.co/datasets/avewright/proofwiki-math), [`continuum-oss/ccrb`](https://huggingface.co/datasets/continuum-oss/ccrb), [`mjbommar/linux-cve-dossiers`](https://huggingface.co/datasets/mjbommar/linux-cve-dossiers), [`LLM4Binary/decompile-bench`](https://huggingface.co/datasets/LLM4Binary/decompile-bench), [`LLM4Binary/decompile-ghidra-100k`](https://huggingface.co/datasets/LLM4Binary/decompile-ghidra-100k), with weak-bucket triage from [Pre-training Index](https://eliebak.com/pretraining-index#sources) and trajectory filtering from [RL Trajectory Audit](https://kokolerk.github.io/blog/rl-trajectory-audit/)
- Formal math papers & proofs: [`google-deepmind/formal-papers`](https://github.com/google-deepmind/formal-papers) ([`formal-papers-2023`](https://github.com/google-deepmind/formal-papers-2023)), [`google-research/symmetric-q-stability-lean`](https://github.com/google-research/symmetric-q-stability-lean) ([arXiv:2612.11578](https://arxiv.org/abs/2612.11578)), [`google-deepmind/formal-conjectures`](https://github.com/google-deepmind/formal-conjectures) ([`BoltonBailey/formal-conjectures-ai-review`](https://github.com/BoltonBailey/formal-conjectures-ai-review)), [`openai/math`](https://github.com/openai/math)
- Kernels: [`Cerebellum-Labs-AI/kernel-optimization`](https://github.com/Cerebellum-Labs-AI/kernel-optimization) ([post](https://www.cerebellumlabs.ai/blog/post-training-kernel-model/)), [`ScalingIntelligence/KernelBench`](https://github.com/ScalingIntelligence/KernelBench), [FastKernels (`arXiv:2605.23215`)](https://arxiv.org/abs/2605.23215)
- Decompilation / real code: [`rexion-ai/rosetta-datasets`](https://huggingface.co/datasets/rexion-ai/rosetta-datasets) / [`HACKE-RC/rosetta`](https://github.com/HACKE-RC/rosetta) ([arXiv:2612.12500](https://arxiv.org/abs/2612.12500))

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @EternaPeptix, 2026-12-01
