"""Ask a model to solve FORM tasks and check every program with FORM. Used to make training data and to score models.

Making data:  ask_tasks.py --tasks t.jsonl --guide long --tries 8 --out DIR
Scoring:      ask_tasks.py --tasks t.jsonl --guide none --tries 3 --out DIR
Every try gets a second chance when FORM refused its program or it printed nothing: the model then sees FORM's message.
A wrong value gets none, because FORM does not know that it is wrong. report.json always gives two separate scores:
"one attempt" and "with FORM's message and a second attempt". The first is the score for the gate.
The share of programs that run in FORM stands beside the share with the right value, because only the second shows a correct answer.
The same command continues a stopped run.
"""
import argparse, asyncio, collections, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
FORM_TEST = HERE.parents[1] / "form_test"
sys.path.insert(0, str(FORM_TEST / "code"))
from check_program import check
from local_model import LocalModel, add_arguments, finish, leave_if_paused, read_tasks, session
from run_form import FormRunner, MachineTooBusy
from run_test import RETRIED, RETRY, TASK, program_in

FORM = FORM_TEST / "tools/form-5.0.2/form-5.0.2-x86_64-linux/form"


def first_messages(task, guide):
    system = [{"role": "system", "content": f"Here is a guide to FORM.\n\n{guide}"}] if guide else []
    return system + [{"role": "user", "content": TASK + task["instruction"] + task.get("hint", "")}]  # a hint only in the asking of teacher rows (guide_score.py gteach)


def second_messages(first, text, message):
    return first + [{"role": "assistant", "content": text or "(no program)"}, {"role": "user", "content": RETRY.format(message[-3000:] or "(nothing)")}]


class Asking:
    def __init__(self, args, model, tasks):
        self.args, self.model, self.tasks = args, model, tasks
        self.guide = "" if args.guide == "none" else (FORM_TEST / f"guides/{args.guide}_guide.md").read_text()
        self.runner, self.pool = FormRunner(FORM, args.checkers), ThreadPoolExecutor(args.checkers)
        self.rows, self.open = [], []

    async def judged(self, http, key, task, messages, attempt):
        reply = await self.model.ask(http, (*key, attempt), messages, follow_up=attempt > 0)
        program = program_in(reply["text"])
        verdict = await asyncio.get_running_loop().run_in_executor(self.pool, check, self.runner, task, program)
        why = "cut off" if reply["finish"] == "length" and not verdict["right"] else verdict["why"]
        row = {"id": task["id"], "try": key[1], "attempt": attempt, "right": verdict["right"], "why": why, "program": program, "text": reply["text"], "reasoning": reply["reasoning"],
               "message": verdict["message"][-3000:], "tokens": reply["tokens"]}
        self.rows.append(row)
        return row

    async def one(self, http, free, task, number):
        async with free:
            try:
                messages = first_messages(task, self.guide)
                row = await self.judged(http, (task["id"], number), task, messages, 0)
                for attempt in range(1, 1 + self.args.repairs):
                    if row["right"] or row["why"] not in RETRIED:
                        break
                    row = await self.judged(http, (task["id"], number), task, second_messages(messages, row["text"], row["message"]), attempt)
            except (RuntimeError, MachineTooBusy) as error:
                self.open.append((task["id"], number))
                print(f"OPEN {task['id']} try {number}: {str(error)[:200]}", flush=True)

    async def run(self):
        free, started = asyncio.Semaphore(self.args.concurrency), time.monotonic()
        async with session() as http:
            def tell():
                first = [r for r in self.rows if r["attempt"] == 0]
                print(f"PROGRESS {len(first)} of {len(self.tasks) * self.args.tries} tries, {sum(r['right'] for r in first)} right at once, {self.model.speed(time.monotonic() - started)}", flush=True)
            await finish(self.model, [self.one(http, free, t, n) for n in range(self.args.first_try, self.args.first_try + self.args.tries) for t in self.tasks], tell=tell)
        self.runner.close()


NO_RESULT = RETRIED | {"cut off"}  # the program did not run to its end in FORM, or it printed nothing


def report(tasks, rows, tries, first_try=0):
    """Scores per set. A try that got no second attempt keeps its first result in the second score."""
    first = {(r["id"], r["try"]): r for r in rows if r["attempt"] == 0}
    second = {k: r["right"] for k, r in first.items()} | {(r["id"], r["try"]): r["right"] for r in rows if r["attempt"] == 1}  # more repairs than one are not in the scores
    groups = collections.defaultdict(list)
    for task in tasks:
        for name in ("all", f"set {task['set']}", *(f"feature {f}" for f in task.get("features") or [task["feature"]])):
            groups[name].append(task["id"])
    out = {}
    for name, ids in groups.items():
        keys = [(i, n) for i in ids for n in range(first_try, first_try + tries) if (i, n) in first]
        if not keys:
            continue
        solved = collections.Counter(i for i, n in keys if second[i, n])
        out[name] = {"tasks": len(ids), "tries": len(keys), "runs in FORM, one attempt": sum(first[k]["why"] not in NO_RESULT for k in keys) / len(keys),
                     "one attempt": sum(first[k]["right"] for k in keys) / len(keys),
                     "with FORM's message and a second attempt": sum(second[k] for k in keys) / len(keys),
                     "tasks with at least 2 right tries": sum(c >= 2 for c in solved.values()) / len(ids)}
    out["why first attempts failed"] = collections.Counter(r["why"].split(" for ")[0] if r["why"].startswith("wrong") else r["why"] for r in first.values() if not r["right"])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--only-set", help="for example short, for the 664 short public tasks")
    parser.add_argument("--part", type=int, nargs=2, metavar=("I", "N"), help="every N-th task from task I on, so N jobs can share a file")
    parser.add_argument("--first", type=int, help="only this many tasks, for a smoke run")
    parser.add_argument("--guide", choices=("none", "short", "long", "long2", "long3", "long4"), required=True)
    parser.add_argument("--tries", type=int, required=True)
    parser.add_argument("--first-try", type=int, default=0, help="number of the first try; more tries for the same tasks then get other seeds than an earlier run")
    parser.add_argument("--repairs", type=int, default=1, help="answers to a message from FORM, per try")
    parser.add_argument("--checkers", type=int, default=2)
    args = parser.parse_args()
    tasks = [t for t in read_tasks(args.tasks, args.part, args.first) if args.only_set in (None, t["set"])]
    model = LocalModel(args.model, args.out, args.path, args.cards, args.server, args.concurrency, pause=args.pause)
    try:
        model.wait()
        started = time.monotonic()
        asking = Asking(args, model, tasks)
        asyncio.run(asking.run())
    finally:
        model.close()
    leave_if_paused(model)
    rows = sorted(asking.rows, key=lambda r: (r["id"], r["try"], r["attempt"]))
    (args.out / "tries.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = report(tasks, rows, args.tries, args.first_try) | {"model": args.model, "path": str(model.path), "guide": args.guide, "tries without a result": len(asking.open), "speed": model.speed(time.monotonic() - started)}
    (args.out / "report.json").write_text(json.dumps(result, indent=1))
    print("RESULT", json.dumps(result["all"]), "open", len(asking.open), flush=True)
    sys.exit(bool(asking.open))


if __name__ == "__main__":
    main()
