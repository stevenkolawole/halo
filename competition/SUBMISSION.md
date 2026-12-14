# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): muse-glimmer-30b-offline-grpo-fsdp2
- Best-use tracks: none
- Team lead: @stevenkolawole
- Branch of the public fork that holds the final code: opt-meta

## What changed and why

Muse Glimmer's decoder norms, residual adds, gate product, rotary with query scale and attention output gate run on fused Triton kernels that round as eager bf16 does, so the model stays uncompiled. Offline GRPO's rows are packed onto the flash varlen kernel, each FSDP2 unit's forward all-gather is issued two units ahead, layers keep their activations (and checkpointed layers their matrix products) where the memory forecast allows, long-lived Python objects leave the garbage collector after step 1, and AdamWBF16 steps up to 256 bf16 parameters per launch on sm_90. The changes sit in halo/kernels, halo/models (Muse Glimmer), halo/trainers (offline GRPO) and halo/optimizers.

## Result

1.54 without and 6.02 with the change, in samples/s/GPU, on 8 H200, 2 launches a side. reference row muse-glimmer-30b-offline-grpo-fsdp2 (scripts/benchmarks/reference/rows.yaml), 100 steps, one discarded warm-up launch per side per point, 2 interleaved repeats per side, base d18283633f241412d888c2d9a3c3858698be38bd, gain 3.9106 (+291.06%): the geometric mean of the speedups of the 1 points both sides fit, a point within noise counted as 1.0 (none). Not measured: none. Checks passed on every repeat: finite_loss, batch_digests, step1_loss, loss_mean. Peak allocated GiB, base/head: seq 4k, batch 8 94.8/115.2. Median seconds from launch to the end of step 1, base/head: seq 4k, batch 8 110.1/116.6. Median seconds from launch to the start of the measured window, base/head: seq 4k, batch 8 131.7/123.4. Step-1 gradient norm, the base's median and range and the head's median, printed and not judged: seq 4k, batch 8 1.3 (1.3 to 1.3)/1.4. The update record, printed and not judged: the fewest parameters an optimizer step ran over while they held a gradient, base/head, and whether every repeat's optimizer steps matched the first base repeat's: seq 4k, batch 8 627/627, as the first base repeat.

- seq 4k, batch 8: 1.54 without, 6.02 with (samples/s/GPU).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-offline-grpo-fsdp2 --point 4096x8
```

8 H200 GPUs on one node, the GPU type we measured on. Minutes from an empty cache: not measured yet.

## What it builds on

- Microck/halo, branch opt/meta-glimmer-fused-kernels, commit 9fbbff38 (https://github.com/Microck/halo, Apache-2.0): the muse_glimmer_ops fused decoder kernels, adapted so the norm weights take gradients
- Droptops/halo opt-nemotron, first packing commit 99f1ac37 (6 December 2026): default packing and answer-only log-probs in a preference trainer, an earlier public instance of the idea; no code read or copied

## Limits

Measured at the row's one point. Peak memory rises from 94.7 to 113.7 GiB, since kept layers spend free memory on speed. Not timed on B200 or B300 as a whole step.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @stevenkolawole, 2026-12-06
