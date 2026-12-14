"""A model on our own cards invents FORM tasks and their programs, as in make_tasks.py, whose prompts and first check are used unchanged.
These tasks do not come from our templates. They are a training source of their own, and a part of the reserved set that decides during a run, so neither
rests on our templates alone. ask_tasks.py solves them afterwards with the guide, which is the second check.
"""
import argparse, asyncio, json, random, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from local_model import LocalModel, add_arguments, finish, leave_if_paused, session
from make_tasks import FORM, REPAIR, ROUNDS, SIZE_TEXT, WRITE, WRITER_TOKENS, check_writer
from overlap import book_match, describe, matches, public_tasks
from run_form import FormRunner
from slots_tutorial import ALL_FEATURES, reference_text, slots, tutorial_slots  # slots.py is frozen (heldout manifest); the tutorial slots live in slots_tutorial.py


HARDER = {"short": 0.3, "combined": 0.4, "multi-step": 0.3}  # for training; `slots` itself gives 60, 25 and 15%


def all_slots(count, seed, harder=False):
    """`slots` gives at most 100 for one seed, so several seeds are used."""
    rows = [s for k in range(-(-count // 100) * (2 if harder else 1)) for s in slots(100, seed + k)]
    if harder:
        rows = [s for size, share in HARDER.items() for s in [r for r in rows if r["size"] == size][:round(share * count)]]
        random.Random(seed).shuffle(rows)
    rows = rows[:count]
    return [s | {"slot": n} for n, s in enumerate(rows)]


def prompt(slot):
    tool = "The statement may name the FORM tools to use." if slot["names_the_tool"] else "The statement describes what to compute, and not which FORM statements to use."
    words = WRITE.format(features="; ".join(ALL_FEATURES[f][0] for f in slot["features"]), setting=slot["setting"], size=SIZE_TEXT[slot["size"]], tool=tool)
    return [{"role": "system", "content": f"You know FORM well. This is the reference text.\n\n{reference_text(slot)}"}, {"role": "user", "content": words}]


async def write_all(args, model, rows):
    runner, pool, free, made = FormRunner(FORM, args.checkers), ThreadPoolExecutor(args.checkers), asyncio.Semaphore(args.concurrency), {}

    async def one(http, slot):
        async with free:
            messages = first = prompt(slot)
            for attempt in range(ROUNDS):
                reply = await model.ask(http, (args.seed, slot["slot"], "write", attempt), messages, max_tokens=WRITER_TOKENS)
                task, problem, _ = await asyncio.get_running_loop().run_in_executor(pool, check_writer, runner, slot, reply["text"], reply["finish"])
                if task:
                    made[slot["slot"]] = task | {"id": f"{'tut' if slot['size'] == 'tutorial' else 'own'}_{args.seed}_{slot['slot']}", "feature": " + ".join(slot["features"])}
                    return
                messages = first + [{"role": "assistant", "content": reply["text"][:8000] or "(nothing)"}, {"role": "user", "content": REPAIR.format(problem)}]
    async with session() as http:
        await finish(model, [one(http, s) for s in rows])
    runner.close()
    return [made[k] for k in sorted(made)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkers", type=int, default=2)
    parser.add_argument("--harder", action="store_true", help="more combined and multi-step tasks, for training")
    parser.add_argument("--tutorial", action="store_true", help="tutorial-style slots (slots.tutorial_slots), ids tut_<seed>_<slot>, for training")
    parser.add_argument("--not-like", type=Path, nargs="*", default=[], help="files of reserved tasks that the new ones must not repeat")
    args = parser.parse_args()
    model, started = LocalModel(args.model, args.out, args.path, args.cards, args.server, args.concurrency, length=65536, pause=args.pause), time.monotonic()
    try:
        model.wait()
        tasks = asyncio.run(write_all(args, model, tutorial_slots(args.count, args.seed) if args.tutorial else all_slots(args.count, args.seed, args.harder)))
    finally:
        model.close()
    leave_if_paused(model)
    public, kept = public_tasks() + [describe(json.loads(line)) for path in args.not_like for line in path.read_text().splitlines()], []
    for task in tasks:
        if not matches(task, public + kept) and not book_match(task["reference"]):
            kept.append(describe(task) | {"task": task})
    (args.out / "written.jsonl").write_text("".join(json.dumps(k["task"]) + "\n" for k in kept))
    (args.out / "report.json").write_text(json.dumps({"asked": args.count, "pass check 1": len(tasks), "kept after the overlap check": len(kept), "speed": model.speed(time.monotonic() - started)}))
    print(f"RESULT {args.count} asked, {len(tasks)} pass check 1, {len(kept)} kept", flush=True)


if __name__ == "__main__":
    main()
