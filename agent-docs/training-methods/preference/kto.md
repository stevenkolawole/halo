# KTO

Kahneman-Tversky Optimization trains on **unpaired** binary feedback: each row is one completion labeled desirable or not. Use it for thumbs-up/down labels rather than preference pairs; for chosen/rejected pairs use [DPO](dpo.md) or [SMPO](smpo.md), for several scored completions per prompt [Offline GRPO](../grpo/offline.md).

Trainer `DistributedKTOTrainer`, script `scripts/training/preference/kto.py` (text or VLM). EP, TP, ETP and PP apply. CP does not, because TRL's loss path is not CP-aware. TRL's `use_liger_kernel` is turned off at construction: it selects TRL's chunked log-prob path, which rejects the router aux loss. Liger kernels still apply at the model level.

## Dataset

```jsonl
{"prompt": [{"role": "user", "content": "What is 2+2?"}], "completion": [{"role": "assistant", "content": "4"}], "label": true}
```

`prompt` / `completion` may be plain strings or message lists, and TRL templates them itself. Text `chosen` / `rejected` pairs, with or without a `prompt` column, train too. The trainer unpairs each into a desirable and an undesirable row as TRL would, under column types that hold both replies ([Dataset maps](../../data/dataset-formats.md#dataset-maps)). A pair with no `prompt` column whose replies share no leading message raises. TRL's `extract_prompt` compares whole messages, so replies stored under struct types whose keys differ share none, as Parquet files and `save_to_disk` can store them.

`completion_field` / `label_field` rename the `completion` and `label` columns, and a name the dataset lacks raises before training. `tools_field`, `reasoning_effort_field` and `log_decoded_samples` are refused: TRL templates the raw columns, reading tools and a level only from its own `tools` and `chat_template_kwargs` columns, and the rows reach it untokenized.

## Configuration

```yaml
model_name_or_path: Qwen/Qwen3.5-9B
dataset: trl-lib/kto-mix-14k
beta: 0.1
desirable_weight: 1.0
undesirable_weight: 1.0
loss_type: kto

per_device_train_batch_size: 2     # > 1 is required by the `kto` loss
gradient_accumulation_steps: 4
learning_rate: 5.0e-07
max_length: 4096
gradient_checkpointing: true
output_dir: checkpoints/kto-qwen3.5-9b
```

`beta` bounds the deviation from the reference, `desirable_weight` / `undesirable_weight` re-weight the two classes when the label counts are skewed, `loss_type: apo_zero_unpaired` carries no KL term, and `max_length` truncates prompt + completion keeping the start. Types and defaults: [KTOConfig](../../reference/configuration-reference.md#ktoconfig--distributedktotrainer).

The default `kto` loss builds each row's KL completion from its neighbors in a fixed-order batch, so TRL raises at `per_device_train_batch_size: 1` and at any `train_sampling_strategy` other than the default `sequential`. Only `apo_zero_unpaired` is exempt. KTO has no prompt cap, so a long prompt leaves its completion fewer tokens of `max_length`.

The reference model follows [DPO's rules](dpo.md#reference-model): PEFT, precompute under EP/TP, or a frozen copy, which under EP/TP is a whole dense replica per rank and warns. A [precompute resume](dpo.md#resuming-a-precompute-run) follows DPO's rules too. The policy, reference and KL sequence log-probs the trainer computes are summed in fp32, and reference columns a dataset supplies keep their own precision ([DPO → Log-prob precision](dpo.md#log-prob-precision)).

Under the default `kto` loss the saved digest covers the KL completions, which `per_device_train_batch_size` and `dataset_num_proc` pair, so a resume that changes either raises when the policy was built from the checkpoint and no separate reference exists. Any other resume (an adapter or merge-on-save checkpoint, a frozen reference copy) sweeps instead.

Under pipeline parallelism KTO runs only `loss_type: apo_zero_unpaired` (the default `kto` needs a world-global KL baseline no microbatch can compute), text-only, with `precompute_ref_log_probs: true` and a `ref_logps` column already in the train and every eval split; a live `ref_model` and `compute_metrics` are refused ([Rejected combinations](../../parallelism/pipeline-parallelism.md#rejected-combinations)).

### Flattened batches

TRL pads each batch to its longest row and forwards it four times: the policy and the reference, each on the answers and, under the `kto` loss, on the KL rows (each prompt with another row's answer). Every forward computes vocabulary logits at every position. Where the run is verified, the trainer forwards each set of rows as one row without padding instead, with logits only where an answer token is predicted (`halo/trainers/preference/flat_kto.py`). Rank 0 logs the choice, or why the batch stays padded.

In training the step reads the device once: the layout, the row sets and fla's chunk table for the GatedDeltaNet layers come from one host copy of the masks and labels. The loss is TRL's op for op, and each metric waits on the device until the step is logged. The loss, the metrics and the gradients equal those of TRL's own loss, which `HALO_KTO_HOST_LAYOUT=0` runs instead ([Configuration Reference](../../reference/configuration-reference.md#environment-variables)). By default (`HALO_KTO_REFERENCE_GRAPHS=captured`, on a GPU) the trainer pads the reference passes' rows to fixed buckets and replays the reference decoder from one CUDA graph per bucket; the policy's passes stay eager, as FSDP2 gathers its weights into new storage every step.

In training over plain data parallelism the rows of a step are also dealt to the ranks with room, longest first, because the rank with the longest rows holds up the rest. Every rank keeps its number of rows, so the mean TRL takes over a rank's rows, averaged over ranks, is still the mean over the step's rows. The KL rows enter the loss through one mean over the step, so they are dealt apart from the answers, except under the prompt fork below, which keeps KL row j with answer row j. A step that would save under 5% of the slowest rank's tokens keeps its rows, and so does evaluation.

`HALO_KTO_PROMPT_FORK` (off by default) runs each KL row's prompt once per model. KL row j holds prompt j with answer j-1, and prompt j is answer row j's. The reference forwards both sets as one tree row of two levels, each prompt once with answer row j and KL row j under it, on tree attention's gather form (`halo/trainers/preference/kto_prompt_fork.py`); its rows are then not padded or replayed from graphs. Under `both` the policy's answer forward also records, detached, every full-attention layer's keys and values over each prompt, every gated-delta layer's conv inputs before the prompt's end and its scan's state there (one extra scan over the prompts without a graph), and the policy's KL forward runs each KL row from that record (`halo/models/attention/prompt_states.py`). A KL row whose prompt differs from its answer row's, as after a cut at `max_length`, runs whole. The KL log-probs, the loss and the gradients equal the unforked step's up to summation order.

The reasons to stay padded are [SMPO's](smpo.md#flattened-batches), with one exception, plus an active router aux loss, an image run, a collator other than TRL's text one, a reference of another architecture, and a model without `logits_to_keep`. The exception is the GatedDeltaNet hybrids (Qwen3.5). They flatten where the segment-aware kernels are installed (`causal_conv1d` and `fla`), on `sdpa` too. There the joined row needs a dense mask in the softmax layers alone, so `per_device_train_batch_size` times `max_length` may be at most 32,768. A caller that asks for the outputs, as `compute_metrics` does, gets the padded forward.

## Launch

```bash
torchrun --nproc_per_node=8 scripts/training/preference/kto.py \
    examples/preference/qwen3_5/kto-qwen3.5-9b-kto-mix-14k.yaml
```

`halo launch kto <config> --nproc 8` builds the same line. That recipe is dense, so it runs plain FSDP2 data parallel; add `--expert_parallel_size=8` on an MoE checkpoint. An unset `attn_implementation` takes the padded scripts' default ([Flash Attention → Model-specific handling](../../optimization/flash-attention.md#model-specific-handling)).

## Vision-language

Add an `images`/`image` column, or name one with `images_field`, to train a VLM checkpoint on `{prompt, completion, label, images}` rows, except on a family declaring `refuses_trl_image_rows` (Nemotron-H), which raises before the load. Text-only data on a multimodal checkpoint stays on the text path. A prefix-LM checkpoint (PaliGemma) is refused on image rows before the model load ([Modality support](../../reference/trainer-architecture.md#modality-support)); train it on images with SFT or distillation.

On a text run, one with no image column, a `{"type": "image"}` part in any row of `prompt`, `chosen`, `rejected` or the completion column raises before the model loads. TRL would template it as text, expanding the part into pixel-less placeholder tokens. Move the images into an `images` column, or drop the parts. The check covers the other non-text parts of the text renderers too ([SFT-VLM](../../data/dataset-formats.md#sft-vlm)).

Vision KTO is unpaired-only: a `chosen`/`rejected` column alongside images raises, so unpair the dataset first. `precompute_ref_log_probs` is rejected on vision rows, so under EP the reference is PEFT adapters or a frozen copy, and under TP, where PEFT is rejected, a frozen copy.

## Testing a setup

```bash
torchrun --nproc_per_node=2 scripts/training/preference/kto.py <config> \
    --max_steps=5 --save_strategy=no --report_to=none
```

Covering tests: `pytest tests/cpu/trainers tests/cpu/config -m cpu`, plus `tests/gpu/trainers/preference/test_kto.py`, `test_kto_fsdp_multi_gpu.py` and, for pipeline parallelism on precomputed reference log-probs, `tests/gpu/parallelism/pp/test_pp_preference_precompute.py --trainer kto` and `test_pp_trainer_checkpoints.py --trainer kto` (save, exact resume, export).

## What to watch

| Signal | Reading |
|---|---|
| `rewards/chosen`, `rewards/rejected` | Desirable rows should rise, undesirable fall |
| `rewards/margins` | Their difference, the separation KTO trains for |
| `kl` | World-gathered mean, clamped at ≥ 0; constant `0.0` under `apo_zero_unpaired`. A runaway climb means `beta` is too low for the LR |

Failure signatures:

- "Actual (not effective) batch size must be > 1": raise `per_device_train_batch_size` and halve `gradient_accumulation_steps`.
- If one class dominates the gradient, set `desirable_weight` / `undesirable_weight` to the inverse label ratio.
