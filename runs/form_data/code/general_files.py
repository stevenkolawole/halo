"""Build, on the laptop, the files that keep the trained model good at other things. Needs the data sets that are already in the Hugging Face cache.
programs/replay_prompts.jsonl   1,500 instruction prompts of the Tulu 3 preference mixture (ODC-BY) and 1,000 first messages of UltraChat 200k (MIT). gpt-oss-20b answers them on the machine, and the answers become training rows.
programs/replay_maths.jsonl     training rows: right answers that gpt-oss-20b gave on our own server, one per problem, drawn at random so that they are not shorter than usual.
No replay prompt shares half of its runs of 5 words with a general question or a question of runs/multi_message.
Usage: HF_HUB_OFFLINE=1 ../../speed_row_counts/scratch/venv/bin/python general_files.py
"""
import collections, json, random, re, sys
from pathlib import Path
from unittest import mock

RUNS = Path(__file__).resolve().parents[2]
OUT = RUNS / "form_data/programs"
sys.modules.setdefault("modal", mock.MagicMock())  # measure_reasoning_settings.py defines a Modal app on import; nothing here calls it
sys.path.insert(0, str(RUNS.parent / "halo-private/experiments/fewer_tokens"))
from build_training_sets import find_overlaps, usable
from datasets import Dataset, concatenate_datasets
from measure_reasoning_settings import PROMPT_SUFFIX, load_problems

CACHE = Path.home() / ".cache/huggingface/datasets"
PROMPTS = [("tulu", "allenai___llama-3.1-tulu-3-8b-preference-mixture", "*train*.arrow", 1500), ("ultrachat", "HuggingFaceH4___ultrachat_200k", "*train_sft*.arrow", 1000)]
MATHS, LONGEST = 1000, 5500


def write(name, rows):
    (OUT / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(name, len(rows), flush=True)


def clean(candidates, held_out):
    overlapping = find_overlaps(candidates, held_out)
    print(len(overlapping), "of", len(candidates), "candidates overlap with a check", flush=True)
    return [c for c in candidates if c["id"] not in overlapping]


def main():
    draw, checks = random.Random(20261208), []
    for split in ("dev", "hard_dev", "knowledge"):
        ids = {json.loads(line)["id"] for line in (RUNS / f"scores/original__{split}.jsonl").read_text().splitlines()}
        rows = [r for r in load_problems(split, 10**6) if r["id"] in ids]
        assert len(rows) == len(ids), f"{split}: {len(rows)} of {len(ids)} questions found"
        checks += [{"id": r["id"], "split": split, "prompt": r["problem"] + PROMPT_SUFFIX, "answer": r["answer"]} for r in rows]
    held_out = [c["prompt"].removesuffix(PROMPT_SUFFIX) for c in checks]
    held_out += [json.loads(line)["full"] for line in (RUNS / "multi_message/in/questions.jsonl").read_text().splitlines()]
    held_out += [r["problem"] for split in ("eval", "hard") for r in load_problems(split, 10**6)]

    seen, kept = set(), []
    for name, folder, pattern, count in PROMPTS:
        files = sorted(p for p in (CACHE / folder).rglob(pattern) if not p.name.startswith("cache-"))
        source, candidates = concatenate_datasets([Dataset.from_file(str(p)) for p in files]), []
        for index in draw.sample(range(len(source)), 4 * count):
            row = source[index]
            turns = [m for m in row.get("chosen") or row["messages"][:2] if m["role"] != "assistant"]
            text = turns[0]["content"].strip()
            if len(turns) == 1 and turns[0]["role"] == "user" and 30 <= len(text) <= 4000 and text not in seen and sum(c.isascii() for c in text) > 0.95 * len(text):
                seen.add(text)
                candidates.append({"id": f"{name}_{index}", "source": folder.replace("___", "/"), "problem": text})
        kept += clean(candidates, held_out)[:count]
    write("replay_prompts.jsonl", [{"id": c["id"], "source": c["source"], "prompt": c["problem"]} for c in kept])
    print(collections.Counter(c["source"] for c in kept), flush=True)

    answers = collections.defaultdict(list)
    for path in sorted((RUNS / "answers_math_v1").glob("medium_[0-9]*.jsonl")):
        for line in path.read_text().splitlines():
            sample = json.loads(line)
            if sample["tokens"] <= LONGEST and (good := usable(sample)):
                answers[sample["id"]].append(good)
    problems = clean([r for r in load_problems("train", 10**6) if r["id"] in answers], held_out)
    rows = []
    for problem in draw.sample(problems, MATHS):
        answer = draw.choice(answers[problem["id"]])
        rows.append({"id": f"maths_{problem['id']}", "kind": "replay", "tokens": answer["tokens"],
                     "messages": [{"role": "user", "content": problem["problem"] + PROMPT_SUFFIX}, {"role": "assistant", "thinking": answer["thinking"], "content": answer["content"]}]})
    write("replay_maths.jsonl", rows)


main()
