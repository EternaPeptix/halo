# Cobalt environments and SFT trajectories

Two archives in this folder hold the RL environments and the supervised trajectories of this submission. Each is a
copy of a Hugging Face dataset at a fixed revision, packed with fixed timestamps so that the same input gives the
same bytes.

| Archive | Dataset and revision | Unpacked | Packed | SHA-256 |
|---|---|---|---|---|
| `cobalt_rl_envs.tar.xz` | [`jeweled/cobalt-rl-envs`](https://huggingface.co/datasets/jeweled/cobalt-rl-envs) at `8f60cc5843cbec4b31ba81921b621395964de338` | 2,873 files, 66.8 MB | 3.2 MB | `dc601eb781e1f1c0d83e20d36b1b2efd3bfe262ee7697ecc4d9c034b5b560d45` |
| `cobalt_sft_trajectories.tar.xz` | [`jeweled/cobalt-sft-trajectories`](https://huggingface.co/datasets/jeweled/cobalt-sft-trajectories) at `c37f7e7785e911ecbfb9fc3d30eb85724a02fca9` | 7 files, 24.9 MB | 2.8 MB | `0615bab81267afacded74389b36678f18a4f58ceb7c04e4a4b24a5b3037ac698` |

```bash
tar -xJf competition/data/cobalt_rl_envs.tar.xz -C /tmp            # gives /tmp/cobalt_rl_envs/
tar -xJf competition/data/cobalt_sft_trajectories.tar.xz -C /tmp   # gives /tmp/cobalt_sft_trajectories/
```

## Environments

`cobalt_rl_envs/` holds 313 environments, one folder each under `envs/` with `env.py`, `manifest.json`, `README.md`,
`test_env.py` and the modules it needs under `src/`. `directory.csv` lists every environment with its domain, tools
and split: 255 `train`, 52 `sealed_holdout` and 6 `quarantined`. The hold-out environments are the evaluation set
and take no part in training. 127 environments need a host binary (`lean`, `forge`, `clang` or `z3`), named in the
`system_binaries` column.

## Trajectories

`cobalt_sft_trajectories/` holds 1,027 trajectories in six JSONL files, one row per trajectory with `messages` and,
where the run had them, `tools`.

| File | Rows | Content |
|---|---|---|
| `train.jsonl` | 62 | teacher runs on Cobalt environments, first collection |
| `halo_newenv/train.jsonl` | 328 | teacher runs on the environments added later |
| `halo_student/train.jsonl` | 76 | passing runs of Inkling-2-Small itself, some with a walkthrough |
| `halo_iter3_student/unaided/train.jsonl` | 14 | passing runs of Inkling-2-Small without a walkthrough |
| `h510/train.jsonl` | 295 | teacher runs on environments outside Cobalt |
| `agenttracer/train.jsonl` | 252 | synthetic tool-use and memory tasks |

The archive leaves out four configurations of the dataset, `dsh`, `hermes`, `minimax` and `zcode` (68 rows). They
are sessions of personal coding agents, not runs on environments, and are not part of this submission. The dataset
card inside the archive lists the six files above.
