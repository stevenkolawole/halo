# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): other
- Reference row (optimization tracks): gemma4-26b-a4b-smpo-ep8
- Best-use tracks: none
- Team lead: @stevenkolawole
- Branch of the public fork that holds the final code: opt-gemma

## What changed and why

SMPO's pairs are forwarded without padding with each prompt forwarded once (tree attention), and answer log-probs come from quack's fused cross-entropy. Gemma 4's 512-wide global attention calls on tree rows run a folded-GQA tiled kernel on SM90 (FlexAttention on SM100), and the router tail (softmax, top-k, renormalisation, per-expert scale) has a hand-written backward, on by default. Layers keep their activations where the step's memory forecast allows. The two-halves step, the token split and replicated dense weights are in the tree but off by default. The changes sit in halo/models (Gemma 4), halo/attention, halo/kernels and halo/trainers.

## Result

1494.0 without and 6833.4 with the change, in tokens/s/GPU, on 8 H200, 3 launches a side. Reference row gemma4-26b-a4b-smpo-ep8: its config and data, base d18283633f241412d888c2d9a3c3858698be38bd against 506bf5ef, 3 launches a side, medians of the launches. Median step 2.419 s on the base against 0.5289 s, 4.574 times. Measured 11 December 2026 with our own launcher around scripts/benchmarks/reference/recording.py, not compare.py run, so no compare.py result block exists for this tree. Signals logps/chosen and logps/rejected inside the kit's margin; peak 63.7 GiB against 87.6.

- seq 4k, batch 4: 1494.0 without, 6833.4 with (tokens/s/GPU).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-smpo-ep8 --point 4096x4
```

8 H200 GPUs on one node, the GPU type we measured on. Minutes from an empty cache: not measured yet.

## What it builds on

- mevlanayalcin/halo opt-gemma, halo/kernels/gemma4_wide_attention.py at 337de50e: folded-GQA tiled attention for Gemma 4's 512-wide global layers, adapted to tree rows
- Microck/halo, branch opt/meta-glimmer-fused-kernels, commit 9fbbff38 (https://github.com/Microck/halo, Apache-2.0): the muse_glimmer_ops fused decoder kernels, adapted so the norm weights take gradients
- quack-kernels (in both Halo images): fused cross-entropy log-probs and RMSNorm, called, not copied
- arXiv 2410.20305, cited in the SMPO layout docs: forwarding a preference pair's shared prompt once, the rejected answer reading the prompt from the chosen row
- Droptops/halo opt-nemotron, first packing commit 99f1ac37 (6 December 2026): default packing and answer-only log-probs in a preference trainer, an earlier public instance of the idea; no code read or copied
- MagellaX/halo, branch codex/issue-102-memory-bounded-dpo: preference log-probs scored without full-vocabulary logits, the same idea; no code copied

## Limits

Measured at the row's one point only. The tree also carries code that is off by default (halves, token split, replicated dense weights) and Muse Glimmer kernels this row never imports. Not timed on B200 or B300 at this tree.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @stevenkolawole, 2026-12-06
