# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3.5-0.8B
- Category (optimization tracks): other
- Reference row (optimization tracks): none: measured with a command of our own
- Best-use tracks: none
- Team lead: @stevenkolawole
- Branch of the public fork that holds the final code: opt-hf

## What changed and why

Qwen3.5's SMPO step is on by default with: quack's RMSNorm, the split causal conv as one Triton launch per direction writing contiguous q, k and v, GatedDeltaNet input gradients summed inside the projection products, and SMPO rows of up to 12,288 tokens built in the dataloader workers and replayed from CUDA graphs. Host time is cut by skipping the train() walk when every module already trains and by unwrapping the model once per wrapper. The changes sit in halo/model_loading, halo/kernels and halo/trainers.

## Result

6683.4 without and 47642.9 with the change, in tokens/s/GPU, on 1 H200, 2 launches a side. Reference row none (no kit row for Qwen3.5-0.8B SMPO; a row config of our own): its config and data, base d18283633f241412d888c2d9a3c3858698be38bd against bc62b8e9, 2 launches a side, medians of the launches. Median step 0.5219 s on the base against 0.0732 s, 7.129 times. Measured 12 December 2026 with our own launcher around scripts/benchmarks/reference/recording.py, not compare.py run, so no compare.py result block exists for this tree. Signals logps/chosen and logps/rejected inside the kit's margin. 2 launches a side, under the 3 the rules ask for.

- SMPO, one H200: 6683.4 without, 47642.9 with (tokens/s/GPU).

## How to reproduce

```bash
# command not set yet: this entry has no kit row
```

1 H200 GPUs on one node, the GPU type we measured on. Minutes from an empty cache: not measured yet.

## What it builds on

- quack-kernels (in both Halo images): fused cross-entropy log-probs and RMSNorm, called, not copied
- fla 0.6.0 (fla-org, MIT): gated chunk backward and gated output norm kernels, called at pinned configs
- Liger kernels (in the Halo image): the decoder parts Halo leaves to them, called, not copied
- Droptops/halo opt-nemotron, first packing commit 99f1ac37 (6 December 2026): default packing and answer-only log-probs in a preference trainer, an earlier public instance of the idea; no code read or copied
- MagellaX/halo, branch codex/issue-102-memory-bounded-dpo: preference log-probs scored without full-vocabulary logits, the same idea; no code copied

## Limits

One H200 and one model size only. The row config used for the timing is not in the tree yet. 2 launches a side.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @stevenkolawole, 2026-12-06
