# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): mistral-small-4-offline-grpo-ep8
- Best-use tracks: none
- Team lead: @stevenkolawole
- Branch of the public fork that holds the final code: opt-mistral

## What changed and why

Offline GRPO's rows are packed without padding, each group's prompt is forwarded once, and rows move to the rank with room. Experts are seated on ranks by counted load, with swaps off the busiest rank. AdamWBF16 steps its fp32 parameters in one fused pass that rounds as the eager step does, expert outputs and the dispatch's input gradients go straight into DeepEP's padded wire rows, and the expert gradient divide is deferred and fused. The changes sit in halo/trainers (offline GRPO), halo/distributed and halo/optimizers.

## Result

930.8 without and 6244.8 with the change, in tokens/s/GPU, on 8 B300, 3 launches a side. Reference row mistral-small-4-offline-grpo-ep8: its config and data, base d18283633f241412d888c2d9a3c3858698be38bd against 2e1b194e, 3 launches a side, medians of the launches. Median step 4.1501 s on the base against 0.6186 s, 6.709 times. Measured 10 December 2026 on a rented 8x B300 node with our own launcher around scripts/benchmarks/reference/recording.py, not compare.py run, so no compare.py result block exists for this tree. 50 steps per launch, against the row's 100. 36 of 36 layers. Kit checks step1_loss and loss_mean pass. The row's unit is samples/s/GPU; the ratio is the same in tokens.

- seq 6k, batch 8: 930.8 without, 6244.8 with (tokens/s/GPU).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-offline-grpo-ep8 --point 6144x8
```

8 B300 GPUs on one node, the GPU type we measured on. Minutes from an empty cache: not measured yet.

## What it builds on

- arXiv 2410.20305, cited in the SMPO layout docs: forwarding a preference pair's shared prompt once, the rejected answer reading the prompt from the chosen row
- Droptops/halo opt-nemotron, first packing commit 99f1ac37 (6 December 2026): default packing and answer-only log-probs in a preference trainer, an earlier public instance of the idea; no code read or copied
- LLEP (arXiv 2601.17111) and DeepSeek's EPLB: published ways to even out expert load, the idea behind seating experts by counted load; no code copied

## Limits

Measured on B300 only: the row does not fit 8 H200 at 36 layers (4.87 times at 18 of 36 layers on H200). Not timed on B200.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @stevenkolawole, 2026-12-06
