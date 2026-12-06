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

Eight changes in the Inkling 2 training step land here. Each is bit-identical to the path it replaces.

- **Frozen-bank dequantization:** Halo decodes each frozen NVFP4 or MXFP8 expert bank to bf16 before every expert
  matmul: in the forward pass, when gradient checkpointing recomputes it, and in the backward pass. The fused kernel
  in `halo/kernels/lowp/dequant_triton.py` launched one Triton program per row and 256 columns. Each program now
  widens loads to 512 columns where `K` divides 512 and decodes NVFP4 nibble pairs on Blackwell (`sm >= 10`) via
  `cvt.rn.f16x2.e2m1x2`.
- **Softcapped SwiGLU:** The expert activation ran as about ten eager fp32 elementwise kernels.
  `halo/kernels/softcapped_swiglu.py` is one Triton forward kernel and one backward kernel that mirror the eager
  module and its autograd one operation at a time.
- **Block residual norm and single-query attend:** The block attention residual's RMS norm ran as separate eager passes
  over the stacked block states, and its backward ran two `K=1` FP32 GEMMs through cuBLAS.
  `halo/kernels/block_residual.py` fuses the norm's elementwise passes into three Triton kernels (including backward
  `mean_grad` fusion and an in-place `no_grad` path, shared with `Inkling2LoopMessageAttentionResidual`) and fuses the
  single-query backward stack reduction into `_attend_k1_bwd_kernel`, leaving every forward matmul and reduction on
  the same torch calls.
- **Batched relative FlexAttention and layout kernels:** `halo/models/attention/inkling2_relative_flex.py` batches
  FlexAttention and its `BlockMask` across rows instead of looping row by row. `halo/kernels/attention_layouts.py`
  fuses packed 64-bit middle-axis transposes (`>= 24 MiB`), sink scaling with output transpose (`>= 12M` elements),
  and backward-only `coalesce_backward_middle_axes` on unpadded multi-row (`B > 1`) training bias tensors so
  `MmBackward0` sees a contiguous `[B, T, H, E]` gradient, with `rel_extent` warmed at load.
- **Fused logit softcap:** `halo/kernels/logit_softcap.py` fuses `tanh(x / softcap) * softcap` and its backward across
  `fp32`, `bf16` and `fp16` (`>= 32M` elements) via a shared `HeadTransform` in `halo/models/head_transform.py`,
  saving only the input tensor instead of holding intermediate `tanh` and scaled tensors across the vocabulary.
- **Attention output sigmoid gate:** `halo/kernels/sigmoid_gate.py` fuses `(x.float() * sigmoid(gate.float())).to(x.dtype)`
  and its backward across `bf16` and `fp32` (`>= 16M` elements) for `Inkling2GatedOutputProjection` and
  `Inkling2LoopGatedOutputProjection`, saving only uncast inputs.
- **Per-head L2 clip:** `halo/kernels/l2_clip.py` fuses casts, scaling and clamping for all six `Inkling2` and
  `Inkling2Loop` L2 clip modules: `D=16` runs in a single Triton pass while `D=128` keeps PyTorch's norm and
  scale-dot reductions for bit-identical rounding.
- **Short-convolution fusion:** `halo/kernels/short_conv_ops.py` fuses 4-tap `DynamicShortConvolution` from 512K
  elements up using ATen's pairwise reduction order, fuses `ShortConvolution` pre/post cast and residual scaling
  around `causal_conv1d_fn`'s CUDA kernels using cached `CompiledKernel` handles (`short_conv_residual`, from 32M
  elements up with gradients enabled and 1M without gradients), and runs `conv_residual_scale` from 16M elements up.

## Result

The judged 12-point reference run has not run yet, so `result` in the manifest is empty. On an unjudged 1-repeat
preview on 4xB300 at prior commit `1db84297` before EXP-08b restored the `8192 * 4608` grad threshold against
`b33183ca`, losses matched to `+0.000%` across all 25 steps and `verify-ep` reported zero deltas:

- `1024x1`: `1.647 s` to `0.959 s`, `621.7` to `1,069.4` tok/s/GPU (`1.720x`; `111.7` vs `111.8` GiB
  allocated, `118.9` vs `118.5` GiB reserved; was `0.928 s` at Checkpoint 1);
- `8192x1`: `5.117 s` to `3.116 s`, `1,602.0` to `2,630.0` tok/s/GPU (`1.642x`; `146.7` vs `147.1` GiB
  allocated, `158.7` vs `159.6` GiB reserved);
- `4096x6`: `13.203 s` to `8.033 s`, `1,861.3` to `3,059.4` tok/s/GPU (`1.644x`; `232.2` vs `232.8` GiB
  allocated, `252.7` vs `258.3` GiB reserved).

This section also holds kernel-only medians on one B300 with Triton 3.6.0 and torch 2.11.0 in image 1.3.0.

| Kernel | Case | Existing path | This branch |
|---|---|---|---|
| Dequantization | 96 experts `[4608, 4608]`, NVFP4 | 4.115 ms | 0.818 ms |
| Dequantization | 96 experts `[4608, 4608]`, MXFP8 | 4.113 ms | 0.949 ms |
| Softcapped SwiGLU, forward plus backward | 8,192 rows, width 2304, bf16 | 0.878 ms | 0.242 ms |
| Softcapped SwiGLU, forward plus backward | 262,144 rows, width 2304, bf16 | 25.4 ms | 3.68 ms |
| Block residual, forward plus backward | 8,192 tokens, 8 blocks, 3 queries | 14.88 ms | 9.82 ms |
| Block residual, forward plus backward | 8,192 tokens, 8 blocks, 1 query | 5.918 ms | 3.839 ms |
| Relative FlexAttention, forward plus backward | 16x1024 sliding window | 50.448 ms | 16.843 ms |
| Relative FlexAttention, forward plus backward | 6x4096 full attention | 82.989 ms | 60.874 ms |
| Relative-bias backward coalesce, forward plus backward | `Inkling2FullAttention`, 16x1024 | 27.906 ms | 26.484 ms |
| Relative-bias backward coalesce, forward plus backward | `Inkling2FullAttention`, 6x4096 | 77.688 ms | 75.457 ms |
| Logit softcap, forward plus backward | 8,192 x 200,058, fp32 | 12.238 ms | 4.850 ms |
| Logit softcap, forward plus backward | 16,384 x 200,058, fp32 | 24.617 ms | 9.715 ms |
| Sigmoid output gate, forward plus backward | 8,192 x 4608, bf16 | 1x (1,344 MiB) | 2.90x faster (576 MiB) |
| Sigmoid output gate, forward plus backward | 16,384 x 4608, bf16 | 1x (2,688 MiB) | 3.29x faster (1,152 MiB) |
| Per-head L2 clip, forward plus backward | 8,192 tokens (`L2Clip` / `Scaled` / `LogScaled`) | 1x (1,063.5 MiB) | 2.85x / 1.87x / 1.28x (483.0 MiB) |
| Dynamic short convolution, forward plus backward | 6x4096, width 1024, bf16 | 3.741 ms | 0.834 ms |
| Post-conv residual scale, forward plus backward | 6x4096, width 4608, bf16 | 1.010 ms | 0.591 ms |
| Short-convolution residual, no-grad | 6x4096, width 4608, bf16 | 0.896 ms | 0.477 ms |
| Short-convolution residual, forward plus backward | 6x4096, width 4608, bf16 | 1.937 ms | 1.192 ms |

The dequantization timings come from `competition/bench/dequant_bench.py`. On one H100 the 96-expert NVFP4 bank
takes 1.976 ms against 4.817 ms. The SwiGLU call's peak memory at 8,192 rows falls from 684 MiB to 108 MiB, the block
residual call's peak above its inputs from 8.02 GiB to 5.49 GiB, the logit softcap call's peak memory from 36.63 GiB
to 24.42 GiB at 8,192 rows (73.27 GiB to 48.84 GiB at 16,384 rows), the sigmoid gate call's peak memory from
1,344 MiB to 576 MiB at 8,192 rows (2,688 MiB to 1,152 MiB at 16,384 rows), the L2 clip call's peak memory from
1,063.5 MiB to 483.0 MiB at 8,192 tokens, and the dynamic short convolution call's peak memory from 1,777.5 MiB to
725.5 MiB at `6x4096`.

I compared raw bit patterns in every case and no element differed:

- dequantization on 703,915,264 elements on a B300, and 489,372,160 on an H100 prior to Blackwell `e2m1` conversion;
- the SwiGLU forward on all 2^32 pairs of bf16 inputs and its backward on 77.3 billion triples of gate, up and
  upstream gradient, on a B300 and on an H100;
- the block residual's output and every gradient on 243,086,250,480 elements on a B300, plus 1,539,682,214 elements
  for single-query attend backward and 353,193,984 elements across fused backward `mean_grad`, `no_grad` in-place
  scaling and `Inkling2LoopMessageAttentionResidual`;
- layout and sink kernels on 662,855,552 elements, batched FlexAttention outputs and gradients on 2,216,006,144
  elements, and `Inkling2FullAttention` with `coalesce_backward_middle_axes` on 1,516,698,624 elements on a B300;
- logit softcap outputs and gradients across `fp32`, `bf16` and `fp16` on 225,751,040 elements on a B300;
- sigmoid output gate outputs and gradients across `bf16` and `fp32` on 88,080,384 elements on a B300;
- per-head L2 clip outputs and gradients across all six `Inkling2` and `Inkling2Loop` classes on 115,451,904 elements
  on a B300;
- short-convolution kernels, unpatched module parity on 1,047,339,008 elements, and `Inkling2ShortConvolution`
  `short_conv_residual` across contiguous and non-contiguous cases on 714,477,392 elements on a B300.

All nine GPU test suites pass on a B300: `tests/gpu/kernels/test_short_conv_ops.py` (`4/4`) passes on EXP-12
(`63b83238`), `tests/gpu/models/test_inkling2_relative_flex.py` (`8/8`) passes on EXP-11 (`429b0707`),
`tests/gpu/kernels/test_block_residual_kernels.py` (`15/15`, wall ratios `0.356x..0.906x`) and
`tests/gpu/models/test_inkling2_block_residual.py` (`2/2`) pass after EXP-08b restored `8192 * 4608`, while
`test_frozen_bank_fused_dequant.py`, `test_softcapped_swiglu.py`, `test_logit_softcap.py`, `test_sigmoid_gate.py`
and `test_l2_clip.py` passed at `1db84297`.

## How to reproduce

```bash
# Not set yet. It will be the kit's `compare.py measure` command at one point of the row
# inkling2-small-sft-lora-ep4, once the row has been measured.
```

The row needs 4 GPUs. No GPU type or run time is recorded yet. The dequantization timings above come from
`python competition/bench/dequant_bench.py prod` on one GPU in the Halo image.

## What it builds on

Nothing.

## Limits

- The judged 12-point x >=3-repeat reference kit run has not run yet; only the unjudged 3-point 1-repeat preview above
  ran at prior commit `1db84297` before EXP-08b restored `8192 * 4608`, now pending Checkpoint 3 re-measure on 4xB300.
- The decode is a fixed cost per layer and step, so short sequences gain most from it and long sequences least.
- A bank of about 64 rows or fewer decodes slower than before: 8 experts of 2 rows at `K = 4608` take
  4.73 microseconds of GPU time against 1.40. No shipped model has one. A bank whose `K` is not a multiple of 256
  still takes the eager path, as before.
- The fused SwiGLU matches torch's CUDA `tanh` and `exp` bit for bit in image 1.3.0, which its GPU test asserts.
  Another torch or Triton version must pass that test again. At expert-parallel size 1 the kernel is not warmed at
  load and compiles on the first step.
- The block residual norm kernels run when the stacked tensor has at least 8192 x 4608 elements with gradients
  enabled (tokens x (blocks + 1) >= 8192 at Inkling-2-Small's width) or 4096 x 4608 elements without gradients.
  Single-query attend backward runs outside `torch.compile` and bf16 autocast when rows x (blocks + 1) >= 4096, so
  1,024 tokens with 3 or more blocks and all >=2,048 tokens fuse. Both hand to the eager function on CPU, for other
  dtypes and norm classes, and under `torch_compile`.
- The layout transpose kernel runs on 4D middle-axis views from 24 MiB up, fused sink scaling runs from 12M
  elements up, and `coalesce_backward_middle_axes` runs only on unpadded multi-row (`B > 1`) CUDA training calls from
  24 MiB up while refusing second derivatives. Single-row (`B == 1`) calls and smaller shapes run PyTorch to avoid
  launch and dispatch overhead.
- Logit softcap fuses for CUDA tensors from 32M elements up across `fp32`, `bf16` and `fp16`. Smaller tensors, CPU
  tensors, other dtypes and `torch_compile` regions run PyTorch.
- Sigmoid output gate fuses for `bf16` and `fp32` CUDA tensors from 16M elements up. Smaller shapes (such as 1,024 rows
  at width 4608), CPU tensors, other dtypes and `torch_compile` regions run PyTorch.
- Per-head L2 clip fuses elementwise casts, scaling and clamping in Triton while keeping `D=128` norm and scale-dot
  reductions in PyTorch so reduction rounding does not change. CPU tensors, other dtypes and `torch_compile` regions run PyTorch.
- Short-convolution fusion runs on CUDA from 512K elements up for 4-tap `DynamicShortConvolution`, from 32M
  elements up in grad mode and 1M in `no_grad` mode for contiguous `ShortConvolution` inputs with `D % 8 == 0`
  (`once_differentiable` backward), and from 16M elements up for `conv_residual_scale`. Transposed non-contiguous
  inputs, smaller shapes, CPU tensors, other dtypes and `torch_compile` regions run PyTorch.
- After the last changes the full bit comparisons ran on a B300 only. On an H100 independent reviews ran the
  earlier dequantization and block-residual norm comparisons before those changes. Nothing is tested on RTX 6000 PRO
  or on a Triton version other than 3.6.0.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @EternaPeptix, 2026-12-01
