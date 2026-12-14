"""Bet 151: a model writes the exercise that a cut reference program solves (plan/lanes/form.md, Bigger idea 07:34, 10 Dec).

Each input row is a training task no model has solved, cut to its first statements (runs/form_guide/cut_references.py): `reference` is the cut
program, `printed` what FORM printed for it, `parent_instruction` the whole task's text. The model sees the whole task's text and the cut
program, and writes the exercise for the cut alone, in the whole task's words where they still apply. The answer is FORM's, never the model's.
A text is kept if it names every printed expression, has no FORM program in it and does not give a result. ask_tasks.py then solves the kept
tasks, so a text whose meaning drifted only costs a task that nobody solves.
"""
import argparse, asyncio, json, re, time
from pathlib import Path

from local_model import LocalModel, add_arguments, finish, leave_if_paused, read_tasks, session

PROMPT = """Here is an exercise for the FORM symbolic algebra language, and a FORM program that does only its first steps.

Write the exercise that this shorter program solves, as a textbook exercise would state it. Use the words of the original exercise for the steps
that the program keeps, and leave out the steps it does not do.

Rules:
- Keep every number, formula, name, range and rule that the shorter program uses. Someone who reads only your text must get exactly the result
  that the shorter program prints.
- Name the expressions to print: {names}. Say that each must be printed at the end.
- Do not give any result, and do not write FORM code or name FORM statements.

Original exercise:
{instruction}

Shorter program:
{program}

Reply with the new exercise only."""


def problem(task, text):
    has = re.sub(r"[\\$`{}]", " ", text)
    if missing := {n for n in task["printed"] if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(n)}(?![A-Za-z0-9_])", has)}:
        return f"names missing: {sorted(missing)[:3]}"
    if "```" in text or re.search(r"(?mi)^\s*(\.sort|\.end|symbols? .*;|local .*;|id .*;)", text):
        return "contains a program"
    flat = re.sub(r"\s+", "", text)
    if any(len(v) > 5 and v in flat and v not in re.sub(r"\s+", "", task["parent_instruction"]) for v in task["printed"].values()):
        return "contains the result"
    return "too long" if len(text) > 2 * len(task["parent_instruction"]) + 600 else None


async def describe(args, model, tasks):
    free, kept, why = asyncio.Semaphore(args.concurrency), {}, {}

    async def one(http, task):
        async with free:
            prompt = PROMPT.format(names=", ".join(sorted(task["printed"])), instruction=task["parent_instruction"], program=task["reference"])
            for attempt in range(2):
                reply = await model.ask(http, (task["id"], "cut", attempt), [{"role": "user", "content": prompt}])
                text = reply["text"].strip()
                why[task["id"]] = "cut off" if reply["finish"] == "length" or not text else problem(task, text)
                if not why[task["id"]]:
                    kept[task["id"]] = text
                    return
    async with session() as http:
        await finish(model, [one(http, t) for t in tasks])
    return kept, why


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    parser.add_argument("--tasks", type=Path, required=True)
    args = parser.parse_args()
    tasks = read_tasks(args.tasks)
    model, started = LocalModel(args.model, args.out, args.path, args.cards, args.server, args.concurrency, pause=args.pause), time.monotonic()
    try:
        model.wait()
        kept, why = asyncio.run(describe(args, model, tasks))
    finally:
        model.close()
    leave_if_paused(model)
    rows = [t | {"instruction": kept[t["id"]]} for t in tasks if t["id"] in kept]
    (args.out / "written.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    reasons = {}
    for w in why.values():
        if w:
            reasons[w.split(":")[0]] = reasons.get(w.split(":")[0], 0) + 1
    (args.out / "report.json").write_text(json.dumps({"cuts": len(tasks), "kept": len(rows), "reasons": reasons, "speed": model.speed(time.monotonic() - started)}))
    print(f"RESULT {len(rows)} of {len(tasks)} cut exercises written. {model.speed(time.monotonic() - started)}")
    print("reasons:", json.dumps(reasons))


if __name__ == "__main__":
    main()
