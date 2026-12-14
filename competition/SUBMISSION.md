# Submission

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Best-use tracks: none
- Team lead: @stevenkolawole
- Branch of the public fork that holds the final code: ft-gpt-oss

## What changed and why

gpt-oss-20b with a LoRA (rank 64, attention and experts) trained with Halo's SFT trainer (`scripts/training/sft.py`, config
`competition/ft_form/ft-gpt-oss_sft_config.yaml`) and merged into the weights, to write programs for FORM, the symbolic algebra language, with
less reasoning. The 4,987 rows are, for 1,530 template-built tasks, the shortest right first answer gpt-oss-20b wrote with the FORM guide,
run by FORM 5.0.2 and accepted by the checker, plus 3,457 replay rows. The data code is in `runs/form_data/code/` and `runs/form_guide/`; the eval
is `competition/ft_form/eval.sh`.

- Model: https://huggingface.co/stevenkolawole/halo-form-gpt-oss-20b
- Dataset: https://huggingface.co/datasets/stevenkolawole/halo-form-sft-gpt-oss-20b

## Result

One attempt on the 727 public FORM-bench tasks, long FORM guide in the prompt, reasoning effort medium, 3 sampled tries per task (seeds 0 to 2),
one H200: 49.8% for the base model, 66.5% for ours. Tokens per first answer 1,374 against 943; tokens per solved task 945 against 565.

## How to reproduce

```bash
bash competition/ft_form/eval.sh gpt-oss-20b stevenkolawole/halo-form-gpt-oss-20b
```
