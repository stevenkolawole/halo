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

PENDING: compare.py run nemotron-3.5-lightning-smpo-ep8 --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3 on 8 H200 (final window, 14 December). Before it, our own launcher around recording.py at 60 steps measured 2.70 times (0.931 against 2.517 s per step, 3 launches a side, logps inside the kit margin) with the masked scan behind a switch that this tree turns on by default.

- seq 4k, batch 4: pending (tokens/s/GPU).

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
