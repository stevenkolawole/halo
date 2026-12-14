# Submission

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Best-use tracks: none
- Team lead: @stevenkolawole
- Branch of the public fork that holds the final code: ft-meta

## What changed and why

A LoRA adapter (rank 64) for Muse Glimmer 30B, trained with Halo's SFT trainer (`scripts/training/sft.py`, config
`competition/ft_form/ft-meta_sft_config.yaml`) to write programs for FORM, the symbolic algebra language. The 4,644 training rows are 2,200 of
Glimmer's own answers to template-built FORM tasks, each run by FORM 5.0.2 and accepted by the checker, plus 2,444 replay rows of its own chat.
The data code is in `runs/form_data/code/` and `runs/form_guide/`; the eval is `competition/ft_form/eval.sh`.

- Adapter: https://huggingface.co/stevenkolawole/halo-form-muse-glimmer-30b-lora
- Dataset: https://huggingface.co/datasets/stevenkolawole/halo-form-sft-muse-glimmer-30b

## Result

One attempt on the 727 public FORM-bench tasks, long FORM guide in the prompt, 3 sampled tries per task (seeds 0 to 2), one H200:
76.0% for the base model, 81.6% with the adapter. Tokens per first answer: 1,788 against 1,716.

## How to reproduce

```bash
bash competition/ft_form/eval.sh muse-glimmer-30b meta-models/Muse-Glimmer-30B stevenkolawole/halo-form-muse-glimmer-30b-lora
```
