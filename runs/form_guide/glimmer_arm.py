"""Bet 99 (ft-meta FORM): Muse Glimmer 30B LoRA on its own right FORM answers with the guide, plus its own replay. Usage: glimmer_arm.py <input folder> <output folder> <arm>
It runs inside Halo's image through in_form.sh and uses first_round.py's training, pause and finish; the rows and the config are Glimmer's.

  glimmer_smoke  the GPU gate on an H200: the 16 longest FORM rows of guide_short (gpt-oss's, used only to time the longest rows), 3 steps, a
                 checkpoint at step 2, so that the merged save and its size are checked. Also checks the chat template and the loss mask on CPU first.
  glimmer_own    the bet: rows_glsolve_*.jsonl (right first answers of Glimmer with the guide, from guide_score.py glsolve) plus glimmer_replay.jsonl
                 (Glimmer's own answers to the replay prompts), 2 epochs. Repairs are left out: on the hub template every assistant turn trains.
  glimmer_ref_teach  glimmer_own_teach plus rows_glref_*.jsonl (hint ladder on reference programs of tasks no model solved)
  glimmer_fix    glimmer_own's rows (whatever rows_glsolve_* exist) plus rows_fix_gldrill_* (Glimmer's drill answers, wrong ones repaired by the four
                 checked rules of the rule stack), with every FORM program ending in a bare Print;. Big bet of 10 Dec.
  glimmer_own_teach  glimmer_own plus rows_glteach_*.jsonl: Glimmer's own right answers, with the hint removed, on tasks it never solved alone,
                 reached through the hint ladder on gpt-oss's programs (guide_score.py glteach). Paired against glimmer_own.

Recipe (notes/research/batch_22_glimmer_posttrain_whitecircle.md, Halo's muse-glimmer-30b-ultrachat-lora.yaml): rank 64, alpha 128, the seven
projections of the language model, learning rate 1e-4, cosine. Batch 16 rows (Halo's 64 is the batch bet 99 says to check against 16; with a few
thousand rows 16 gives 4 times the steps). The chat template is the checkpoint's own, the one vLLM serves, so training and scoring see the same text.
The rows carry the reasoning as `thinking` (gpt-oss's field); Glimmer's template reads `reasoning_content`, so it is renamed here.
"""
import json, os, random, re, sys
from pathlib import Path

GIVEN, OUT, ARM = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(GIVEN))
def _cards():
    """Cards this container sees. in_form.sh passes --gpus device=a,b and no CUDA_VISIBLE_DEVICES, so counting that variable gave 1: form_train_glimmer_fix
    trained on card 1 while card 7 idled (10 Dec 09:15 to 13:15, measured: dp_size 1, card 7 at 0% and 120 W)."""
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return len([c for c in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if c.strip()])
    import subprocess
    try:
        return max(1, sum(l.startswith("GPU ") for l in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60).stdout.splitlines()))
    except (OSError, subprocess.SubprocessError):
        return 1
CARDS = _cards()
os.environ.setdefault("SMOKE_COMMAND", f"torchrun --nproc_per_node={CARDS} scripts/training/sft.py")
import first_round

ARMS = ("glimmer_smoke", "glimmer_own", "glimmer_own_teach", "glimmer_ref_teach", "glimmer_fix", "glimmer_fix2", "glimmer_fix_ctail")
REPO, REVISION = "meta-models/Muse-Glimmer-30B", "1297fd7dfeac4598948a5d15886968435c81c2b7"
SNAPSHOT = Path("/hf/hub/models--meta-models--Muse-Glimmer-30B/snapshots") / REVISION
SYSTEM = "Here is a guide to FORM.\n\n" + (GIVEN / "guide.md").read_text()  # as guide_arm.py and ask_tasks.py --guide long
BATCH, EPOCHS, LONGEST = 16, 2, 24576  # guide (about 5.5k Glimmer tokens) + task + up to 16,384 generated; the smoke rows are 17.0k to 17.5k
TEMPLATE = "<|start|>assistant"


def glimmer_row(row):
    """The row in Glimmer's fields, with the guide as the system message when the row is a FORM task."""
    messages = [dict(m) for m in row["messages"]]
    for m in messages:
        if "thinking" in m:
            m["reasoning_content"] = m.pop("thinking")
    if row.get("kind") != "replay" and messages[0]["role"] != "system":
        messages = [{"role": "system", "content": SYSTEM}, *messages]
    return {"messages": messages}


END_LINE = re.compile(r"^[ \t]*\.end\b", re.M | re.I)
BARE = re.compile(r"^[ \t]*Print[ \t]*;[ \t]*$", re.M | re.I)


def print_all(program):
    """A bare `Print;` before `.end` (rule stack, 10 Dec): the checker reads every expression of the reference, and adding it broke none of
    4,089 right drill answers nor any right public answer of either model (runs/form_guide/results/rule_recheck, scratch fix_gdrill report)."""
    if BARE.search(program):
        return program
    m = END_LINE.search(program)
    body, tail = (program[:m.start()], program[m.start():]) if m else (program.rstrip() + "\n", ".end\n")
    return body.rstrip() + "\nPrint;\n" + tail


def print_all_row(row):
    """The row with its last answer's FORM program (the last ```form block) ending in a bare Print; the reference field too, if present."""
    row = dict(row)
    messages = [dict(m) for m in row["messages"]]
    content = messages[-1].get("content") or ""
    blocks = list(re.finditer(r"```(?:form)?\n(.*?)```", content, re.S))
    if blocks:
        b = blocks[-1]
        messages[-1]["content"] = content[:b.start(1)] + print_all(b.group(1)) + content[b.end(1):]
    row["messages"] = messages
    if row.get("reference"):
        row["reference"] = print_all(row["reference"])
    return row


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def rows():
    shared = first_round.SHARED
    if ARM == "glimmer_smoke":
        form = lines(shared / "glimmer_smoke_rows.jsonl")  # guide_short's FORM rows (out/form_train_guide_short/rows.jsonl with a system message)
        form = sorted(form, key=lambda r: -len(json.dumps(r)))[:16]
        return [glimmer_row(r) for r in form], {"FORM rows": len(form)}
    form = [r for path in sorted(shared.glob("rows_glsolve_*.jsonl")) for r in lines(path)]
    if ARM in ("glimmer_own_teach", "glimmer_ref_teach"):
        form += [r for path in sorted(shared.glob("rows_glteach_*.jsonl")) for r in lines(path)]
    if ARM == "glimmer_ref_teach":  # big bet of 10 Dec: plus Glimmer's answers on tasks no model solved, rescued by the task's reference program as hint
        form += [r for path in sorted(shared.glob("rows_glref_*.jsonl")) for r in lines(path)]
    if ARM == "glimmer_fix2":  # 10 Dec 09:50: glimmer_fix's rows plus declare-first rows on training tasks (rows_fix_glfix_*, guide_score.py glfix)
        form += [r for pattern in ("rows_fix_gldrill_*.jsonl", "rows_fix_glfix_*.jsonl", "rows_habit.jsonl") for path in sorted(shared.glob(pattern)) for r in lines(path)]
        print(f"HABIT ROWS {sum(1 for _ in shared.glob('rows_habit.jsonl'))} file(s)", flush=True)  # row 179, when landed
        form = [print_all_row(r) for r in form]
    if ARM == "glimmer_fix_ctail":  # efficiency lane, 11 Dec (runs/why/form_train_glimmer_fix_ctail.md): glimmer_fix's rows with the reasoning cut after the first whole
        form = [r for path in sorted(shared.glob("ctail/ctail_rows_fix_gldrill_*.jsonl")) for r in lines(path)]  # pinned: no rows_glsolve, as s240 trained without them  # draft of the program (runs/efficiency/concise_rows.py)
        form = [print_all_row(r) for r in form]
    if ARM == "glimmer_fix":  # big bet of 10 Dec (rule stack): Glimmer's drill answers repaired by four checked rules, every program ending in Print;
        form += [r for path in sorted(shared.glob("rows_fix_gldrill_*.jsonl")) for r in lines(path)]
        form = [print_all_row(r) for r in form]
    first = [r for r in form if sum(m["role"] == "assistant" for m in r["messages"]) == 1]  # repairs out: every assistant turn trains
    replay = lines(shared / "glimmer_replay.jsonl")
    chosen = first + replay
    random.Random(0).shuffle(chosen)
    return [glimmer_row(r) for r in chosen], {"FORM rows": len(first), "repairs left out": len(form) - len(first), "replay rows": len(replay)}


def check_mask(chosen):
    """On CPU, before any card works: the hub template puts the guide, the reasoning and the program in the text, and Halo's collator trains the
    reasoning and the program and nothing of the prompt. Fails the job otherwise."""
    import subprocess
    if not (first_round.WORK / "halo" / "halo").exists():
        (first_round.WORK / "halo").mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "-xf", GIVEN / "halo.tar", "-C", first_round.WORK / "halo"], check=True)
    sys.path.insert(0, str(first_round.WORK / "halo"))
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig
    from halo.data.collators.factory import select_data_collator
    tokenizer = AutoTokenizer.from_pretrained(SNAPSHOT)
    config, generation = AutoConfig.from_pretrained(SNAPSHOT), GenerationConfig.from_pretrained(SNAPSHOT)
    collator = select_data_collator(tokenizer, train_on_completions_only=True, assistant_message_template=TEMPLATE, model_config=config, generation_config=generation)
    report = []
    for row in chosen[:4]:
        text = tokenizer.apply_chat_template(row["messages"], tokenize=False)
        last = row["messages"][-1]
        assert last.get("reasoning_content", "")[:200] in text and last["content"][-200:] in text, "RULE the template drops the reasoning or the answer"
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        labels = collator([{"input_ids": ids}])["labels"][0].tolist()
        trained = tokenizer.decode([i for i, l in zip(ids, labels) if l != -100])
        expected = len(tokenizer(last.get("reasoning_content", "") + last["content"], add_special_tokens=False)["input_ids"])
        share = sum(l != -100 for l in labels) / max(1, expected)
        report.append({"tokens": len(ids), "trained": sum(l != -100 for l in labels), "reasoning and answer": expected, "share": round(share, 3),
                       "trained starts": trained[:80], "trained ends": trained[-80:], "guide trained": "Here is a guide to FORM" in trained})
    print("MASK " + json.dumps(report), flush=True)
    (OUT / "mask_check.json").write_text(json.dumps(report, indent=1))
    if any(r["guide trained"] or not 0.9 <= r["share"] <= 1.1 for r in report):
        sys.exit("RULE the loss mask does not cover exactly the reasoning and the answer, see mask_check.json")


def prepare():
    import yaml
    chosen, counts = rows()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "rows.jsonl").open("w") as out:
        out.writelines(json.dumps(r) + "\n" for r in chosen)
    (OUT / "rows_report.json").write_text(json.dumps({"arm": ARM, "rows": len(chosen), **counts}, indent=1))
    check_mask(chosen)
    config = {
        "model_name_or_path": REPO, "model_revision": REVISION, "use_liger_kernel": False,
        "dataset": [str(OUT / "rows.jsonl")], "conversation_field": "messages",
        "train_on_completions_only": True, "assistant_message_template": TEMPLATE,
        "use_peft": True, "lora_r": 64, "lora_alpha": 128, "lora_dropout": 0.0,
        "lora_target_modules": r".*language_model\.layers\.\d+\.(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
        "packing": False, "max_length": LONGEST,
        "per_device_train_batch_size": 1, "per_device_eval_batch_size": 1, "gradient_accumulation_steps": max(1, BATCH // CARDS),
        "gradient_checkpointing": True, "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "learning_rate": 1.0e-4, "lr_scheduler_type": "cosine", "warmup_steps": 10,
        "num_train_epochs": float(EPOCHS), "test_size": 0.02, "dataset_num_proc": 8, "logging_steps": 1, "report_to": "none", "seed": 0,
        "output_dir": str(first_round.RUN), "save_strategy": "steps", "save_steps": 20, "save_total_limit": 2,
    }
    if ARM == "glimmer_smoke":
        config |= {"max_steps": 3, "save_steps": 2, "warmup_steps": 1, "gradient_accumulation_steps": 1}
        config.pop("test_size")
    return config


first_round.prepare = prepare  # first_round.train() writes the config from it, starts Halo, pauses and resumes


def finish():
    """Halo saves adapters for a dense model (merge_expert_lora_on_save is refused: no grouped experts), so the newest checkpoint is folded into
    the base with Halo's own merge script, shard by shard (--streaming), into /shared/models/<arm>, which vLLM serves."""
    import math, re, shutil, subprocess
    losses = [float(x) for x in re.findall(r"\{'loss': '?([\d.e+-]+|nan)", (OUT / "train.log").read_text(errors="replace"))]
    if not losses or not all(map(math.isfinite, losses)):
        sys.exit(f"RULE FAILS: {len(losses)} losses in the log, some may not be numbers")
    newest, target = first_round.RUN / f"checkpoint-{first_round.checkpoints()[-1]}", first_round.SHARED / "models" / ARM
    part = target.with_name(f"{ARM}.part")
    shutil.rmtree(part, ignore_errors=True)
    environment = os.environ | {"PYTHONPATH": str(first_round.WORK / "halo"), "HF_HUB_OFFLINE": "1"}
    subprocess.run([sys.executable, "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", str(newest), "--output_dir", str(part), "--streaming"],
                   cwd=first_round.WORK / "halo", env=environment, check=True, stdout=(OUT / "merge.log").open("a"), stderr=subprocess.STDOUT)
    for name in ("chat_template.jinja", "processor_config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"):
        if not (part / name).exists() and (SNAPSHOT / name).exists():
            shutil.copy(SNAPSHOT / name, part / name)
    shutil.rmtree(target, ignore_errors=True)
    part.rename(target)
    tenth = max(1, len(losses) // 10)
    print(f"DONE {ARM}: {len(losses)} steps logged, mean loss of the first tenth {sum(losses[:tenth]) / tenth:.3f}, of the last {sum(losses[-tenth:]) / tenth:.3f}, model in {target}", flush=True)

if __name__ == "__main__":
    assert ARM in ARMS, ARM
    if not (first_round.SHARED / "models" / ARM / "config.json").exists():
        if not (OUT / "trained").exists():  # train() resumes from the newest checkpoint after a pause
            first_round.train()
            (OUT / "trained").write_text("")
        finish()
    files = sorted(p.name for p in (first_round.SHARED / "models" / ARM).iterdir())
    size = sum(p.stat().st_size for p in (first_round.SHARED / "models" / ARM).iterdir()) / 2**30
    print(f"GLIMMER MODEL {ARM}: {size:.1f} GiB, {len(files)} files, safetensors {sum(f.endswith('.safetensors') for f in files)}", flush=True)
    if size < 50:
        sys.exit(f"RULE the saved model is {size:.1f} GiB, not a full merged model (about 56); vLLM cannot serve it")
