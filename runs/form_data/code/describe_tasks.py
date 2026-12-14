"""Let a model say the built tasks in other words. The result stays the one that FORM and Python agreed on.

The model sees only the statement, never the program. A new wording is kept if it still has every number and every name, has no FORM
program in it and does not give the result. Whether its meaning is still right shows later: ask_tasks.py solves it with the guide, and
training_rows.py takes a task only if at least 2 of 8 tries find the result.
"""
import argparse, asyncio, json, re, time
from pathlib import Path

from local_model import LocalModel, add_arguments, finish, leave_if_paused, read_tasks, session

STYLES = ["Write it as one short paragraph, as a textbook exercise would.", "Write it as a request from a colleague who needs the result.",
          "Write it in as few words as possible without losing a fact.", "Write it as numbered steps, one sentence each.",
          "Write it as a physicist or mathematician would, with formulas inside the sentences.",
          "Write it as a quick message that a busy physicist types into a chat window: casual, loose sentences, no headings, and no hint about which FORM statements to use. Keep every fact.",
          "Write it as a longer request: first one or two sentences on what the calculation is for, then what is wanted. Do not name FORM statements."]
PROMPT = """Say this exercise for the FORM symbolic algebra language in your own words. {style}

Rules:
- Keep every number, formula, name, range, starting value and rule. Someone who reads only your text must get exactly the same result.
- Keep the order of the steps and say clearly what each step acts on.
- Keep the names of the expressions that must be printed.
- Do not solve it, and do not write FORM code.

Exercise:
{statement}

Reply with the new text only."""


def facts(text):
    """The numbers and the names in a statement: single letters, and words that are written like code."""
    return set(re.findall(r"\d+", text)), set(re.findall(r"\b[b-zB-HJ-Z]\b|\b\w+(?=\()", text))


def problem(task, text):
    numbers, names = facts(task["instruction"])
    has = re.sub(r"[\\$`{}]", " ", text)
    words = {"1", "2"}  # these may be written as words or left out
    if missing := {n for n in numbers - words if not re.search(rf"(?<!\d){n}(?!\d)", has)}:
        return f"numbers missing: {sorted(missing)[:3]}"
    if missing := {n for n in names | set(task["printed"]) if not re.search(rf"(?<![A-Za-z]){re.escape(n)}(?![A-Za-z])", has)}:
        return f"names missing: {sorted(missing)[:3]}"
    if "```" in text or re.search(r"(?mi)^\s*(\.sort|\.end|symbols? .*;|local .*;)", text):
        return "contains a program"
    if any(len(v) > 5 and v in re.sub(r"\s+", "", text) and v not in re.sub(r"\s+", "", task["instruction"]) for v in task["printed"].values()):
        return "contains the result"
    return "too long" if len(text) > 3 * len(task["instruction"]) + 400 else None


async def describe(args, model, tasks):
    free, kept, why = asyncio.Semaphore(args.concurrency), {}, {}

    async def one(http, number, task):
        async with free:
            style = STYLES[number % len(STYLES)]
            for attempt in range(2):
                reply = await model.ask(http, (task["id"], "words", attempt), [{"role": "user", "content": PROMPT.format(style=style, statement=task["instruction"])}])
                text = reply["text"].strip()
                why[task["id"]] = "cut off" if reply["finish"] == "length" or not text else problem(task, text)
                if not why[task["id"]]:
                    kept[task["id"]] = text
                    return
    async with session() as http:
        await finish(model, [one(http, n, t) for n, t in enumerate(tasks)])
    return kept, why


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--first", type=int)
    args = parser.parse_args()
    tasks = read_tasks(args.tasks, first=args.first)
    model, started = LocalModel(args.model, args.out, args.path, args.cards, args.server, args.concurrency, pause=args.pause), time.monotonic()
    try:
        model.wait()
        kept, why = asyncio.run(describe(args, model, tasks))
    finally:
        model.close()
    leave_if_paused(model)
    rows = [t | {"built_instruction": t["instruction"], "instruction": kept.get(t["id"], t["instruction"]), "reworded": t["id"] in kept} for t in tasks]
    (args.out / "described.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    reasons = {r.split(':')[0]: sum((w or '').startswith(r.split(':')[0]) for w in why.values()) for r in set(filter(None, why.values()))}
    (args.out / "report.json").write_text(json.dumps({"tasks": len(tasks), "reworded": len(kept) / len(tasks), "reasons": reasons, "speed": model.speed(time.monotonic() - started)}))
    print(f"RESULT {len(kept)} of {len(tasks)} reworded, the others keep their built wording. {model.speed(time.monotonic() - started)}")
    print("reasons:", json.dumps(reasons))


if __name__ == "__main__":
    main()
