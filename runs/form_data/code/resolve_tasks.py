"""Solve again the tasks of the 8 December run that no solver confirmed, because the length limit cut the solvers off.

Two things change against make_tasks.py: the length limit, and one added paragraph that tells the solver that FORM will check its program, so it
need not check it by hand. Up to 3 repairs follow a message from FORM, against 1. A wrong value still ends the try. GLM-5.3-Flash goes first, GLM-5.4
only where it fails. No solver sees the writer's program or result. The rule is in runs/why/form_resolve.md. The same command continues a stopped run.
"""
import argparse, asyncio, fcntl, hashlib, json, os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import aiohttp

from make_tasks import FORM, RETRIED, RETRY, SOLVERS, TASK, FormRunner, MachineTooBusy, check, program_in
from nebius import SERVER, Nebius, Stopped
from slots import reference_text

HERE = Path(__file__).resolve().parent
LIMITS, REPAIRS, NEEDED = {SOLVERS[0]: 32000, SOLVERS[1]: 24000}, 3, 8
QUICK = ("\n\nFORM will run your program, and you will see its message if it refuses it. You can then correct the program up to 3 times. So do not work out the result "
         "by hand and do not check the syntax again and again: reply as soon as you have one whole program.")


class Resolve:
    def __init__(self, args, client):
        self.args, self.client, self.saved = args, client, {}
        self.runner, self.pool = FormRunner(FORM, 2), ThreadPoolExecutor(2)
        path = args.out / "replies.jsonl"
        for line in path.read_text().splitlines() if path.exists() else []:
            row = json.loads(line)
            self.saved[tuple(row["key"])] = row
        self.file = path.open("a")

    async def ask(self, key, model, messages):
        prompt = hashlib.sha256(json.dumps([model, messages]).encode()).hexdigest()[:16]
        if key in self.saved:
            if self.saved[key]["prompt"] != prompt:
                self.client.stop(f"PROMPT CHANGED for {key}")
            return self.saved[key]

        def save(reply):
            self.saved[key] = {"key": list(key), "prompt": prompt, **reply}
            self.file.write(json.dumps(self.saved[key]) + "\n")
            self.file.flush()
            os.fsync(self.file.fileno())
            return self.saved[key]
        return await self.client.ask(model, messages, LIMITS[model], 0.6, save)

    async def solve(self, old, model):
        """(right, the program, why each reply failed)"""
        task, why, program = old["task"], [], ""
        slot = {"features": old["features"]}
        messages = first = [{"role": "system", "content": f"Here is a guide to FORM.\n\n{reference_text(slot)}{QUICK}"}, {"role": "user", "content": TASK + task["instruction"]}]
        for attempt in range(1 + REPAIRS):
            reply = await self.ask((old["slot"], model, attempt), model, messages)
            program = program_in(reply["text"])
            verdict = await asyncio.get_running_loop().run_in_executor(self.pool, check, self.runner, task, program)
            if verdict["right"]:
                return True, program, why
            why.append("cut off" if reply["finish"] == "length" else verdict["why"])
            if why[-1] not in RETRIED:
                break
            messages = first + [{"role": "assistant", "content": reply["text"] or "(no program)"}, {"role": "user", "content": RETRY.format(verdict["message"][-3000:] or "(nothing)")}]
        return False, program, why

    async def one(self, old):
        result = {"slot": old["slot"], "size": old["size"], "right": False, "solvers": []}
        for model in SOLVERS:
            right, program, why = await self.solve(old, model)
            result["solvers"].append({"model": model, "right": right, "program": program, "problems": why})
            if right:
                return result | {"right": True}
        return result

    async def run(self, tasks):
        try:
            await self.client.check_prices()
        except Stopped as stop:
            return self.finish(tasks, [stop])
        free = asyncio.Semaphore(8)

        async def limited(old):
            async with free:
                return await self.one(old)
        return self.finish(tasks, await asyncio.gather(*map(limited, tasks), return_exceptions=True))

    def finish(self, tasks, results):
        done = [r for r in results if isinstance(r, dict)]
        for error in (r for r in results if not isinstance(r, dict)):
            if not isinstance(error, Stopped | RuntimeError | MachineTooBusy):
                raise error
        right, undecided = sum(r["right"] for r in done), len(tasks) - len(done)
        (self.args.out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in done))
        rule = "GO" if right >= NEEDED else "NOT DECIDED" if right + undecided >= NEEDED else "STOP"
        problems = {}
        for p in (p.split(" for ")[0] for r in done for s in r["solvers"] for p in s["problems"]):
            problems[p] = problems.get(p, 0) + 1
        lines = [f"tasks {len(tasks)}, finished {len(done)}, confirmed {right}, needed {NEEDED}", *(f"{size}: {sum(r['right'] for r in done if r['size'] == size)} of {sum(t['size'] == size for t in tasks)}" for size in ("short", "combined", "multi-step")),
                 f"failed replies: {json.dumps(problems)}", f"dollars {self.client.spent:.3f} {self.client.stopped or ''}", f"RULE {rule}"]
        (self.args.out / "report.txt").write_text("\n".join(lines) + "\n")
        print("\n".join(lines), flush=True)


async def main_async(args, tasks):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as session:
        resolve = Resolve(args, Nebius(session, args.server, args.out / "nebius_ledger.jsonl", args.max_dollars))
        try:
            await resolve.run(tasks)
        finally:
            resolve.runner.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--old", type=Path, default=HERE.parent / "out/results.jsonl")
    parser.add_argument("--out", type=Path, default=HERE.parent.parent / "form_resolve")
    parser.add_argument("--max-dollars", type=float, default=5.0)
    parser.add_argument("--server", default=SERVER)
    args = parser.parse_args()
    if args.max_dollars > 5:
        raise SystemExit("the limit is $5")
    tasks = [r for r in map(json.loads, args.old.read_text().splitlines()) if r["check1"] and not r["check2"] and not r["overlap"]]
    args.out.mkdir(parents=True, exist_ok=True)
    lock = (args.out / "lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(main_async(args, tasks))


if __name__ == "__main__":
    main()
