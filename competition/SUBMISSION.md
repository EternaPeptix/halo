# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Small
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-small-sft-lora-ep4
- Best-use tracks: modal, nebius
- Team lead: @EternaPeptix
- Branch of the public fork that holds the final code: opt/inkling-sft-step-time
- Writeup: https://huggingface.co/spaces/WorldlyMatters/halo-opt-inkling-sft

## What changed and why

Ten changes in the Inkling 2 training step land here. Each is bit-identical to the path it replaces.

- **Frozen-bank dequantization:** Halo decodes each frozen NVFP4 or MXFP8 expert bank to bf16 before every expert
  matmul, in forward, checkpoint recompute and backward. `halo/kernels/lowp/dequant_triton.py` widens loads to 512
  columns where `K` divides 512 and decodes NVFP4 nibble pairs on Blackwell (`sm >= 10`) via `cvt.rn.f16x2.e2m1x2`.
- **Softcapped SwiGLU:** `halo/kernels/softcapped_swiglu.py` replaces ten eager fp32 elementwise kernels with one
  Triton forward kernel and one backward kernel matching the eager module and autograd op for op.
- **Block residual norm and single-query attend:** `halo/kernels/block_residual.py` fuses the block residual RMS norm
  elementwise passes into three Triton kernels with backward `mean_grad` fusion, an in-place `no_grad` path shared with
  `Inkling2LoopMessageAttentionResidual`, `_attend_k1_bwd_kernel` for single-query stack reductions, and cached
  `CompiledKernel` handles.
- **Batched relative FlexAttention and L2-coalesced layouts:** `halo/models/attention/inkling2_relative_flex.py`
  batches FlexAttention and `BlockMask` across rows. `halo/kernels/attention_layouts.py` fuses packed 64-bit
  middle-axis transposes from 24 MiB up with `8x8x64` `_t12_2d_kernel` tiles for `d_pack % 64 == 0`, orders
  `_sink_fwd_kernel` and `_sink_bwd_kernel` CTAs head-inner from `12M` elements up, coalesces `B > 1` training bias
  backward axes, and caches `CompiledKernel` handles.
- **Fused softcap cross-entropy and logit softcap:** `halo/kernels/logit_softcap.py`, `halo/models/head_transform.py`
  and `halo/model_loading/liger/` wire `Inkling2ForCausalLM`, `Inkling2ForConditionalGeneration`,
  `Inkling2LoopForCausalLM` and `Inkling2LoopForConditionalGeneration` into `LIGER_FAMILY_SPECS` with
  `fp32_logits=True` and `flce_default=True`. Under `skip_logits=True`, `softcap_cross_entropy` scores bf16 logits
  through online-softmax Triton kernels without materializing `[B, T, 200058]` fp32 planes or running SFT's unused
  `entropy_from_logits` pass; non-`skip_logits` forwards fuse softcapping from `32M` elements up.
- **Attention output sigmoid gate:** `halo/kernels/sigmoid_gate.py` fuses `(x.float() * sigmoid(gate.float())).to(x.dtype)`
  and its backward across `bf16` and `fp32` from `12M` elements up, saving uncast inputs and caching `CompiledKernel`
  handles.
- **Per-head L2 clip:** `halo/kernels/l2_clip.py` and `halo/models/families/inkling2.py` fuse casts, scaling, clamping
  and `apply_pos_scale` with per-step `position_ids` log-scale caching across all six `Inkling2` and `Inkling2Loop` L2
  clip classes while keeping `D=128` reductions in PyTorch.
- **Short-convolution fusion:** `halo/kernels/short_conv_ops.py` fuses 4-tap `DynamicShortConvolution` from `512K`
  elements up, `ShortConvolution` pre/post residual scaling around `causal_conv1d_fn` from `32M` elements in grad mode
  and `1M` in `no_grad`, and `conv_residual_scale` from `16M` elements up with cached `CompiledKernel` handles.
- **Decoder residual cast-adds:** `halo/kernels/short_conv_ops.py` and `halo/models/families/inkling2.py` fuse
  `residual_add_fp32` and `residual_add_to_dtype` from `2M` elements up with `0` saved tensors across all six patched
  decoder layer classes.
- **Cached `AdamWBF16` launch plans:** `halo/optimizers/adamw_bf16.py` reuses static fused index-table rows on GPU
  across steps without holding tensor references, updating per-step seeds, hyperparameters and moved gradient pointers
  and caching `CompiledKernel` handles on `_adam_bf16_sr_kernel`.

## Result

An official 3-repeat partial `compare.py run` of `inkling2-small-sft-lora-ep4` (`--points 1024x1,8192x1 --repeats 3`)
ran on 4x `NVIDIA B300 SXM6 AC` at `198775c0` against base `b33183caa566f75af85d7d9d71b53f28ac91bd47`. All 7 checks
passed on every repeat (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`), and
per-step median losses matched bit for bit across all 25 steps (`+0.000%`). The 2-point geometric mean gain is `1.713x`
(`+71.3%`), with `result.json` committed under `competition/artifacts/inkling2-small-sft-lora-ep4/` while `result` in
the manifest stays empty because 10 of 12 points did not run before cutoff:

- `seq 1k, batch 1` (`1024x1`), 3 repeats per side: `1.644 s` to `0.943 s`, `622.3` to `1,086.1` tokens/s/GPU, `1.745x`
  speedup, noise margin `0.013`, `111.8` to `111.7` GiB allocated, `118.5` to `118.9` GiB reserved;
- `seq 8k, batch 1` (`8192x1`), 3 repeats per side: `5.102 s` to `3.034 s`, `1,606.3` to `2,701.2` tokens/s/GPU, `1.682x`
  speedup, noise margin `0.010`, `147.1` to `139.1` GiB allocated (`-8.0 GiB`), `159.6` to `147.1` GiB reserved
  (`-12.5 GiB`);
- Earlier Checkpoint 3 (`c7e74293`) unjudged 1-repeat preview at `4096x6`, before fused softcap cross-entropy and
  `AdamWBF16` launch-plan caching: `13.157 s` to `7.921 s`, `1,867.8` to `3,102.5` tokens/s/GPU, `1.661x`,
  `-5.236 s/step`, `232.8` to `232.2` GiB allocated, `258.3` to `252.7` GiB reserved (`-5.6 GiB`).

Kernel-only medians on one B300 with Triton 3.6.0 and torch 2.11.0 in image 1.3.0:

| Kernel | Case | Existing path | This branch |
|---|---|---|---|
| Dequantization | 96 experts `[4608, 4608]`, NVFP4 / MXFP8 | 4.115 / 4.113 ms | 0.818 / 0.949 ms |
| Softcapped SwiGLU, fw+bw | 8,192 / 262,144 rows, width 2304, bf16 | 0.878 / 25.4 ms | 0.242 / 3.68 ms |
| Block residual, fw+bw | 8,192 tokens, 8 blocks, 3 / 1 queries | 14.88 / 5.918 ms | 9.82 / 3.839 ms |
| Relative FlexAttention, fw+bw | `16x1024` sliding / `6x4096` full | 50.448 / 82.989 ms | 16.843 / 60.874 ms |
| Head-inner sink + 2D `RelPos` transpose | standalone B300 fw+bw | 1x | 2.17x faster |
| Fused softcap cross-entropy / logit softcap | bf16 `skip_logits` CE / `16,384 x 200,058` fp32 | 1x / 24.617 ms | 4.58x faster / 9.715 ms |
| Sigmoid output gate, fw+bw | 8,192 / 16,384 x 4608, bf16 | 1x (1,344 / 2,688 MiB) | 2.90x / 3.29x (576 / 1,152 MiB) |
| Per-head L2 clip, fw+bw | 8,192 tokens (`L2Clip` / `Scaled` / `LogScaled`) | 1x (1,063.5 MiB) | 2.85x / 1.87x / 1.28x (483.0 MiB) |
| Short convolutions & residual cast-adds | `6x4096` dynamic / `short_conv_residual` / cast-adds | 3.741 / 1.937 ms / 1x | 0.834 / 1.192 ms / 1.93x |

Raw bit comparisons showed `0` differing bits across all ten changes. All 12 GPU test suites and `make verify-ep` GPU
tier (`0` deltas) pass on B300: `test_block_residual_kernels.py` (`15/15`), `test_frozen_bank_fused_dequant.py`
(`7/7`), `test_softcapped_swiglu.py` (`9/9`), `test_inkling2_block_residual.py` (`2/2`),
`test_inkling2_relative_flex.py` (`8/8`), `test_logit_softcap.py` (`7/7`), `test_sigmoid_gate.py` (`4/4`),
`test_l2_clip.py` (`6/6`), `test_short_conv_ops.py` (`4/4`), `test_liger_family_kernels.py`, `test_adamw_bf16.py` and
`test_adamw_bf16_fused.py`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-sft-lora-ep4 --point 1024x1
```

On 4x `B300`, `run.command` takes about 4 minutes from cold scratch, or `133.4 s` on base `b33183ca` and `125.3 s` on
this branch with cached shards. Base and head produce `624.72` and `1,105.62` tokens/s/GPU (`1.770x`), matching
`batch_digests_sha256` `c669128520bf4a1763967260b5e41105dfe89dc91c501bb16f523d5eb3f948c7`, `step1_loss`
`1.1157370805740356` and step-25 `last_loss` `0.8723876476287842`. Dequantization kernel timings run via
`python competition/bench/dequant_bench.py prod`.

## What it builds on

Nothing.

## Limits

- Only 2 of the 12 reference sweep points (`1024x1` and `8192x1`, 3 repeats per side) ran through `compare.py` before
  cutoff, and `4096x6` ran only in the earlier 1-repeat preview at `c7e74293`, so `compare.py report` prints no result
  block and `result` stays empty.
- Frozen-bank decode is fixed per layer and step; banks of 64 rows or fewer decode slower (`4.73` vs `1.40`
  microseconds at 8 experts of 2 rows, `K = 4608`), and `K` not divisible by 256 stays eager.
- Fused SwiGLU matches CUDA `tanh` and `exp` in image 1.3.0 (`torch 2.11.0`, `Triton 3.6.0`) and compiles on step 1 at
  `EP=1`.
- Size thresholds gate smaller shapes, CPU tensors, unsupported dtypes and `torch_compile` regions to PyTorch: block
  residual norm at `8192 x 4608` grad and `4096 x 4608` `no_grad`, single-query attend backward at `4096` stacked rows,
  layout transpose and `B > 1` bias coalescing at `24` MiB, sink scaling at `12M` elements, `softcap_cross_entropy`
  under `skip_logits=True` (`logits_to_keep=0`, `use_token_scaling=False`), standalone logit softcap at `32M`, sigmoid
  gate at `12M` so `1024x1` stays eager, `DynamicShortConvolution` at `512K`, `short_conv_residual` at `32M` grad and
  `1M` `no_grad` with `D % 8 == 0`, `conv_residual_scale` at `16M`, and decoder residual cast-adds at `2M`.
- Full bit comparisons after the final changes ran on `B300` only; `H100` covered pre-change dequantization and
  block-residual norm, while `RTX 6000 PRO` and other Triton versions were not tested.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @EternaPeptix, 2026-12-01
