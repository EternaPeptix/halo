# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: <!-- its Hub ID, for example openai/gpt-oss-20b: the same value as extra.model in submission.yaml -->
- Category (optimization tracks): N/A (post-training track)
- Reference row (optimization tracks): N/A
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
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

- SFT trajectories: [`jeweled/cobalt-sft-trajectories`](https://huggingface.co/datasets/jeweled/cobalt-sft-trajectories)
- RL environments: [`jeweled/cobalt-rl-envs`](https://huggingface.co/datasets/jeweled/cobalt-rl-envs), [`jeweled/lean-rl-envs`](https://huggingface.co/datasets/jeweled/lean-rl-envs), [`jeweled/cobalt-puzzlebox-rl-envs`](https://huggingface.co/datasets/jeweled/cobalt-puzzlebox-rl-envs), [`jeweled/kernel-rl-envs`](https://huggingface.co/datasets/jeweled/kernel-rl-envs), [`jeweled/quant-rl-envs`](https://huggingface.co/datasets/jeweled/quant-rl-envs), [`jeweled/decompile-rl-envs`](https://huggingface.co/datasets/jeweled/decompile-rl-envs), [`jeweled/web3audit-rl-envs`](https://huggingface.co/datasets/jeweled/web3audit-rl-envs), [`jeweled/cryptography-rl-envs`](https://huggingface.co/datasets/jeweled/cryptography-rl-envs), [`jeweled/hardware-rl-envs`](https://huggingface.co/datasets/jeweled/hardware-rl-envs), [`jeweled/finance-rl-envs`](https://huggingface.co/datasets/jeweled/finance-rl-envs)

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @EternaPeptix, 2026-12-01
