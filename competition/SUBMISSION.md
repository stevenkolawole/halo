# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): other
- Reference row (optimization tracks): nemotron-3.5-lightning-smpo-ep8
- Best-use tracks: none
- Team lead: @stevenkolawole
- Branch of the public fork that holds the final code: opt-nemotron

## What changed and why

SMPO's preference pairs are forwarded as one row per batch without padding, through FlashAttention 2's varlen kernel, on Nemotron-H, which Halo kept padded. Its Mamba layers keep documents apart through seq_idx: causal_conv1d reads the markers, and on CUDA the chunked SSD scan runs through mamba_ssm's Triton kernels with seq_idx, vendored under halo/kernels/mamba_ssd (Apache-2.0) with only the code the scan runs; on CPU the torch scan runs the whole row at its own shapes with the state masked at each document boundary. Each pair's prompt is forwarded once: the attention layers read it through Halo's tree path, and each answer's Mamba layers continue from the prompt's last convolution inputs and its final scan state, so the prompt's gradient collects both answers. The router's bias update counts trained tokens only. The changes sit in halo/trainers/preference (the row layout and the refusal rules), halo/models/families/nemotron_h.py (the scan), halo/kernels/mamba_ssd and halo/models/segment_markers.py; every change is on by default and the row config is unchanged.

## Result

compare.py run nemotron-3.5-lightning-smpo-ep8 --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3, head 58eaea5f, 8 H200, 14 December (measured, 3 interleaved launches a side): 4.712 times the base.

- seq 4k, batch 4: 1,434.4 to 6,758.5 tokens/s/GPU (4.712 times); peak 75.5 to 37.7 GiB; finite_loss, batch_digests, order, data and signals checks passed on every repeat.

Conditions: reference row nemotron-3.5-lightning-smpo-ep8 (scripts/benchmarks/reference/rows.yaml), 100 steps, head tree 58eaea5f8c4df3dd0ed4231d912a3a73b8c6025c on 8 H200 (uk-p5, 14 December), one discarded warm-up launch per side per point, 3 interleaved repeats per side, base d18283633f241412d888c2d9a3c3858698be38bd, gain 4.7118 (+371.18%): the geometric mean of the speedups of the 1 points both sides fit, a point within noise counted as 1.0 (none). Not measured: none. Checks passed on every repeat: finite_loss, batch_digests, order, data, signals. None of these checks can see the optimizer update, so read the diff for any change to what a training step computes after step 1. Peak allocated GiB, base/head: seq 4k, batch 4 75.5/37.7. Median seconds from launch to the end of step 1, base/head: seq 4k, batch 4 61.5/73.5. Median seconds from launch to the start of the measured window, base/head: seq 4k, batch 4 72.4/75.7. Step-1 gradient norm, the base's median and range and the head's median, printed and not judged: seq 4k, batch 4 29.1 (29.1 to 29.1)/29.4. The update record, printed and not judged: the fewest parameters an optimizer step ran over while they held a gradient, base/head, and whether every repeat's optimizer steps matched the first base repeat's: seq 4k, batch 4 378/378, as the first base repeat.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-smpo-ep8 --point 4096x4
```

8 H200 GPUs on one node, the GPU type we measured on. Minutes from an empty cache: not measured yet.

## What it builds on

- Droptops/halo opt-nemotron, first packing commit 99f1ac37 (6 December 2026): default packing and answer-only log-probs in a preference trainer, an earlier public instance of the idea; no code read or copied
- Mamba-2's SSD chunked scan (Dao and Gu, arXiv 2405.21060) and mamba_ssm's seq_idx argument: documents kept apart inside one packed row, the same idea; the masked scan extends Halo's torch port of the chunked scan, no code copied for the CPU path
- state-spaces/mamba (mamba_ssm), commit e9594ce1c732d97440f0332fdc43170a2294dbfa, Apache-2.0, Tri Dao and Albert Gu: the Triton SSD chunked-scan kernels (ssd_bmm, ssd_chunk_state, ssd_state_passing, ssd_chunk_scan, ssd_combined), vendored in halo/kernels/mamba_ssd with their LICENSE; imports renamed and code the scan never runs removed

## Limits

Measured at the row's one point only (seq 4k, batch 4). Not timed on B200 or B300. The vendored Triton kernels add about 2,050 lines of code.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @stevenkolawole, 2026-12-06
