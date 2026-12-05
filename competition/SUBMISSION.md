# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Small
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-small-sft-lora-ep4
- Best-use tracks: none
- Team lead: @EternaPeptix
- Branch of the public fork that holds the final code: opt/inkling-dequant

## What changed and why

Halo decodes each frozen NVFP4 or MXFP8 expert bank to bf16 before every expert matmul: in the forward pass, when
gradient checkpointing recomputes it, and in the backward pass. The fused kernel in
`halo/kernels/lowp/dequant_triton.py` launched one Triton program per row and 256 columns and wrote at about
980 GB/s on a B300, against about 3,330 GB/s for a plain copy of the same size. Each program now decodes 4 rows and
up to 9 chunks of 256 columns in a loop on 2 warps, and the launcher caches the chunk count per `K`. The output is
bit-identical to the shipped kernel.

## Result

The reference row has not been measured yet, so `result` in the manifest is empty and this section holds
kernel-only timings. They are medians from `competition/bench/dequant_bench.py` on one B300 with Triton 3.6.0 and
torch 2.11.0 in image 1.3.0.

| Bank | Format | Shipped kernel | This kernel |
|---|---|---|---|
| 96 experts `[4608, 4608]` | NVFP4 | 4.115 ms | 1.166 ms |
| 96 experts `[4608, 4608]` | MXFP8 | 4.113 ms | 0.959 ms |
| 16 experts `[4608, 4608]` | NVFP4 | 0.694 ms | 0.211 ms |
| 16 experts `[4608, 4608]` | MXFP8 | 0.696 ms | 0.174 ms |

On one H100 the 96-expert NVFP4 bank takes 1.976 ms against 4.817 ms.

I compared the raw 16-bit outputs of both kernels on a B300 and on an H100, 489,372,160 elements on each, and no
element differed. `tests/gpu/kernels/test_frozen_bank_fused_dequant.py` passes on both.

## How to reproduce

```bash
# Not set yet. It will be the kit's `compare.py measure` command at one point of the row
# inkling2-small-sft-lora-ep4, once the row has been measured.
```

The row needs 4 GPUs. No GPU type or run time is recorded yet. The kernel-only timings above come from
`python competition/bench/dequant_bench.py prod` on one GPU in the Halo image.

## What it builds on

Nothing.

## Limits

- The decode is a fixed cost per layer and step, so short sequences gain most and long sequences least. Its share
  of a training step is not measured yet.
- A bank of about 64 rows or fewer decodes slower than before: 8 experts of 2 rows at `K = 4608` take
  4.73 microseconds of GPU time against 1.40. No shipped model has one.
- Not tested on RTX 6000 PRO or on a Triton version other than 3.6.0.
- A bank whose `K` is not a multiple of 256 still takes the eager path, as before.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @EternaPeptix, 2026-12-01
