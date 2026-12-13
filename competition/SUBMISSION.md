# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): other
- Reference row (optimization tracks): gpt-oss-20b-smpo-ep8
- Best-use tracks: none
- Team lead: @stevenkolawole
- Branch of the public fork that holds the final code: opt-gpt-oss

## What changed and why

SMPO's preference pairs are forwarded without padding, and each pair's prompt is forwarded once through Halo's tree attention; log-probs are taken only at answer positions, with the answer log-probs, the expert-bias gradients and the expert gradient divide fused into fewer passes. Under expert parallelism the experts are seated on ranks by counted load and pairs move to the rank with room, so no rank waits on the busiest one. Expert outputs and the dispatch's input gradients go straight into DeepEP's padded wire rows, a step moves only the embedding rows it uses, and AdamWBF16 steps up to 256 parameters per launch. The changes sit in halo/trainers (the SMPO layout), halo/distributed (seats, moved pairs, transfers) and halo/kernels; every switch is on by default and the row config is unchanged.

## Result

2874.5 without and 12569.6 with the change, in tokens/s/GPU, on 8 H200, 3 launches a side. Reference row gpt-oss-20b-smpo-ep8: its config and data, base d18283633f241412d888c2d9a3c3858698be38bd against 40245385, 3 launches a side, medians of the launches. Median step 1.1874 s on the base against 0.2715 s, 4.373 times. Measured 10 December 2026 with our own launcher around scripts/benchmarks/reference/recording.py, not compare.py run, so no compare.py result block exists for this tree. Signals logps/chosen and logps/rejected inside the kit's 1.25% margin on every launch.

- seq 4k, batch 4: 2874.5 without, 12569.6 with (tokens/s/GPU).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-smpo-ep8 --point 4096x4
```

8 H200 GPUs on one node, the GPU type we measured on. Minutes from an empty cache: not measured yet.

## What it builds on

- arXiv 2410.20305, cited in the SMPO layout docs: forwarding a preference pair's shared prompt once, the rejected answer reading the prompt from the chosen row
- Droptops/halo opt-nemotron, first packing commit 99f1ac37 (6 December 2026): default packing and answer-only log-probs in a preference trainer, an earlier public instance of the idea; no code read or copied
- MagellaX/halo, branch codex/issue-102-memory-bounded-dpo: preference log-probs scored without full-vocabulary logits, the same idea; no code copied
- LLEP (arXiv 2601.17111) and DeepSeek's EPLB: published ways to even out expert load, the idea behind seating experts by counted load; no code copied

## Limits

Measured at the row's one point only (seq 4k, batch 4). Packing saves fewer tokens at 1 or 2 pairs per GPU, so smaller batches gain less (not measured). Not timed on B200 or B300.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @stevenkolawole, 2026-12-06
