"""Make 100 FORM task candidates with open models on Nebius Token Factory and check each one twice.

Per candidate: the writer (DeepSeek-V4.1-Flash) reads the guide and gives a task and a program, with up to 2 repairs.
Check 1 runs the program in the sandbox. Check 2 gives only the task to another model, GLM-5.3-Flash and then GLM-5.4 if that one
fails, each with one retry after a FORM error, and compares the results. No solver sees the writer's program or result.
Saved replies are reused: the same command continues a stopped run. The rule is in runs/why/form_data.md.
"""
import argparse, asyncio, collections, fcntl, hashlib, json, os, re, signal, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import aiohttp

HERE = Path(__file__).resolve().parent
FORM_TEST = HERE.parents[1] / "form_test"
sys.path.insert(0, str(FORM_TEST / "code"))
from check_program import contains, formulas, terms
from check_program import check, printed_expressions, without_text_writers, STATISTICS
from nebius import PRICES, SERVER, Nebius, Stopped
from overlap import book_match, closest, describe, matches, public_tasks
from run_form import FormRunner, MachineTooBusy, blocked_instruction
from run_test import RETRIED, RETRY, TASK, program_in
from slots import FEATURES, reference_text, slots

FORM = FORM_TEST / "tools/form-5.0.2/form-5.0.2-x86_64-linux/form"
WRITER, SOLVERS = "deepseek-ai/DeepSeek-V4.1-Flash-1017", ("zai-org/GLM-5.3-Flash", "zai-org/GLM-5.4")
ROUNDS, NEEDED, CANDIDATES = 3, 35, 100
WRITER_TOKENS, SOLVER_TOKENS = 16000, 12000
LONGEST_RESULT, LONGEST_TASK = 3000, 1800
SIZE_TEXT = {"short": "The statement has 1 to 3 sentences and the program needs 1 or 2 modules.",
             "combined": "The statement has 2 to 5 sentences. The tools must work together: the result of one is used by the other.",
             "multi-step": "The statement describes 3 or more steps in order, and each step uses the one before. The program needs 3 or more modules and prints 1 to 3 results.",
             "tutorial": "The statement is a worked computation in 3 to 6 sentences, as in a physics or algebra course. The program needs 8 to 16 lines and prints 1 result."}
WRITE = """Invent one new exercise for the FORM 5 symbolic algebra language, and solve it.

It must really need: {features}.
Setting: {setting}.
Size: {size}
{tool}

Rules for the statement:
- It is complete. A reader who sees only the statement can find the one right result: every name, number, range, starting value, symmetry, dimension and truncation is given.
- It gives the name of every expression that must be printed, and the program prints exactly these expressions at the end.
- It does not contain the result, a program, or FORM code beyond single names and formulas.
- If the output must be grouped with Bracket, it says by which symbols.
- It is not a well-known exercise from a manual or a tutorial, and not only "expand this power".

Rules for the program:
- It computes the result. It never contains the result written by hand.
- It prints with Print, not with #write. It reads no files, starts no programs and uses no random numbers.
- Every result has fewer than 60 terms and is not just 0 or a one-digit number.

Do not work the result out by hand. FORM will run the program. Keep your reasoning short.

Reply in exactly this form:
<task>
the statement
</task>
<program>
the whole FORM program, ending with .end
</program>"""
REPAIR = """There is a problem with that exercise:

{}

Correct the program, and the statement too if it is at fault. Do not describe the problem in the statement. Reply with both again, in the same <task> and <program> form."""


def parts_of(text):
    """(statement, program) from the writer's reply. Either can be empty."""
    found = [re.findall(rf"<{tag}>\s*\n?(.*?)</{tag}>", text, re.S) for tag in ("task", "program")]
    statement, program = (f[-1].strip() if f else "" for f in found)
    return statement, (program_in(program) if "```" in program else program)


def written_in(task):
    """Whether a result stands in the program as a formula: one term as a whole definition, or several terms anywhere."""
    for name, value in task["printed"].items():
        result = terms(value)
        single = len(result) == 1
        if any(f == result if single else contains(f, result) for f in formulas(task["reference"], definitions_only=single)):
            return name
    return None


def check_writer(runner, slot, text, finish):
    """Check 1. Returns (task or None, a message for the repair, a short reason)."""
    statement, program = parts_of(text)
    if finish == "length":
        return None, "The reply was cut off before its end. Use much less reasoning.", "cut off"
    if not statement or not program:
        return None, "The reply does not have one <task> and one <program> part.", "format"
    if len(statement) > LONGEST_TASK or "```" in statement or re.search(r"(?m)^\s*\.(end|sort)\b", statement):
        return None, "The statement is too long or contains a program.", "statement"
    blocked = blocked_instruction(program) or (re.search(r"\b(random|ranperm)_", program) or [None])[0]
    if blocked:
        return None, f"{blocked} is not allowed.", "blocked"
    r = runner.run(without_text_writers(program))
    message = STATISTICS.sub("", r["stdout"]).strip()[-2500:]
    if r["status"] != "ok":
        return None, f"FORM did not accept the program. It printed:\n\n{message}", f"FORM {r['status']}"
    printed = printed_expressions(r["stdout"])
    if not printed:
        return None, f"The program printed no expression. FORM printed:\n\n{message}", "nothing printed"
    unnamed = [n for n in printed if not re.search(rf"(?<!\w){re.escape(n)}(?!\w)", statement)]
    if unnamed:
        return None, f"The program prints {', '.join(unnamed)}, which the statement does not name.", "prints unnamed"
    if sum(map(len, printed.values())) > LONGEST_RESULT:
        return None, "The result is too long. Choose smaller numbers.", "result too long"
    if all(re.fullmatch(r"-?\d", v) for v in printed.values()):
        return None, f"The result is too simple: {printed}. FORM may also have done nothing that you expected.", "result too simple"
    if any(len(v) > 5 and re.sub(r"\s+", "", v) in re.sub(r"[\s`$]+", "", statement) for v in printed.values()):
        return None, "The statement contains the result.", "result in statement"
    task = {"id": f"new_{slot['slot']:03d}", "set": slot["size"], "features": slot["features"], "setting": slot["setting"],
            "instruction": statement, "reference": program, "printed": printed}
    if name := written_in(task):
        return None, f"The result of {name} is written in the program, so nothing is computed.", "result written in"
    if not check(runner, task, program)["right"]:
        return None, "The result cannot be compared with another program's result. Use declared names and plain output.", "not comparable"
    return task, "", ""


class Run:
    def __init__(self, args, client):
        self.args, self.client = args, client
        self.runner, self.pool = FormRunner(FORM, args.checkers), ThreadPoolExecutor(args.checkers)
        self.public, self.replies, self.results = public_tasks(), {}, {}
        path = args.out / "replies.jsonl"
        for line in path.read_text().splitlines() if path.exists() else []:
            row = json.loads(line)
            if row["server"] != args.server:
                raise SystemExit(f"{path} has replies from {row['server']}. Use another --out")
            self.replies[tuple(row["key"])] = row
        self.file = open(path, "a")

    async def ask(self, key, model, messages, max_tokens):
        """A saved reply, or a new one. A saved reply to another prompt means that the code changed, and ends the run."""
        prompt = hashlib.sha256(json.dumps([model, messages]).encode()).hexdigest()[:16]
        if key in self.replies:
            if self.replies[key]["prompt"] != prompt:
                self.client.stop(f"PROMPT CHANGED for {key}: the saved replies belong to other code")
            return self.replies[key]

        def save(reply):
            row = {"key": list(key), "prompt": prompt, "server": self.args.server, "at": round(time.time()), **reply}
            self.file.write(json.dumps(row) + "\n")
            self.file.flush()
            os.fsync(self.file.fileno())
            self.replies[key] = row
            return row
        return await self.client.ask(model, messages, max_tokens, 1.0 if model == WRITER else 0.6, save)

    async def locally(self, function, *args):
        return await asyncio.get_running_loop().run_in_executor(self.pool, function, *args)

    async def write(self, slot):
        """The writer's task after up to 2 repairs, or None, and the reason for each failed round."""
        tool = ("The statement may name the FORM tools to use." if slot["names_the_tool"] else
                "The statement describes what to compute, and not which FORM statements to use.")
        prompt = WRITE.format(features="; ".join(FEATURES[f][0] for f in slot["features"]), setting=slot["setting"], size=SIZE_TEXT[slot["size"]], tool=tool)
        messages = [{"role": "system", "content": f"You know FORM well. This is the reference text.\n\n{reference_text(slot)}"}, {"role": "user", "content": prompt}]
        reasons = []
        for attempt in range(ROUNDS):
            reply = await self.ask((slot["slot"], "write", attempt), WRITER, messages, WRITER_TOKENS)
            task, problem, reason = await self.locally(check_writer, self.runner, slot, reply["text"], reply["finish"])
            if task:
                return task, reasons
            reasons.append(reason)
            messages = messages[:2] + [{"role": "assistant", "content": reply["text"][:8000] or "(nothing)"}, {"role": "user", "content": REPAIR.format(problem)}]
        return None, reasons

    async def solve(self, slot, task, number):
        """Check 2 with one solver. Returns whether it found the same results, its program and the reasons of failed tries."""
        messages = [{"role": "system", "content": f"Here is a guide to FORM.\n\n{reference_text(slot)}"}, {"role": "user", "content": TASK + task["instruction"]}]
        reasons = []
        for attempt in range(2):
            reply = await self.ask((slot["slot"], f"solve{number}", attempt), SOLVERS[number], messages, SOLVER_TOKENS)
            program = program_in(reply["text"])
            verdict = await self.locally(check, self.runner, task, program)
            if verdict["right"]:
                return True, program, reasons
            reasons.append("cut off" if reply["finish"] == "length" else verdict["why"])
            if reply["finish"] == "length" or verdict["why"] not in RETRIED:
                break
            messages = messages[:2] + [{"role": "assistant", "content": reply["text"] or "(no program)"},
                                       {"role": "user", "content": RETRY.format(verdict["message"][-3000:] or "(nothing)")}]
        return False, program, reasons

    async def one(self, slot):
        async with self.slots_free:
            try:
                task, reasons = await self.write(slot)
                result = {"slot": slot["slot"], "size": slot["size"], "features": slot["features"], "write_problems": reasons, "check1": bool(task), "check2": False,
                          "overlap": [], "task": task, "solvers": []}
                if task:
                    book = book_match(task["reference"])
                    result["overlap"], result["closest"] = matches(task, self.public) + ([book] if book else []), closest(task, self.public)
                    for number, model in enumerate(SOLVERS):
                        right, program, reasons = await self.solve(slot, task, number)
                        result["solvers"].append({"model": model, "right": right, "program": program, "problems": reasons})
                        if right:
                            break
                    result["check2"] = right
                result["passes"] = result["check1"] and result["check2"] and not result["overlap"]
                self.results[slot["slot"]] = result
            except Stopped:
                pass
            except (RuntimeError, MachineTooBusy) as error:
                print(f"OPEN slot {slot['slot']}: {self.client.safe(error)[:300]}", flush=True)

    def dollars(self, slot=None, roles=("write", "solve0", "solve1")):
        return sum(r["dollars"] for k, r in self.replies.items() if slot in (None, k[0]) and k[1] in roles)

    def decision(self):
        passed, failed = sum(r["passes"] for r in self.results.values()), sum(not r["passes"] for r in self.results.values())
        if passed >= NEEDED:
            return "GO"
        return "STOP" if failed > CANDIDATES - NEEDED else "NOT DECIDED"

    async def smoke(self, rows):
        await asyncio.gather(*(self.one(s) for s in rows))
        done, cost = [self.results[s["slot"]] for s in rows if s["slot"] in self.results], sum(self.dollars(s["slot"]) for s in rows)
        formats = [r for r in done if r["check1"] or set(r["write_problems"]) - {"format", "cut off"}]
        print(f"SMOKE {len(done)} of {len(rows)} finished, {len(formats)} in the right format, {sum(r['check1'] for r in done)} pass check 1, "
              f"{sum(r['passes'] for r in done)} pass both, ${cost:.3f}", flush=True)
        if len(done) < len(rows) or len(formats) < len(rows) - 1 or cost > 0.15 * len(rows):
            raise Stopped("SMOKE FAILED: replies are missing, in the wrong format or cost over $0.15 per candidate. " + (self.client.stopped or ""))

    async def run(self):
        self.slots_free = asyncio.Semaphore(self.args.concurrency)
        rows = slots(CANDIDATES)
        try:
            await self.client.check_prices()
            await self.smoke(rows[:4])
            jobs = [asyncio.create_task(self.one(s)) for s in rows[4:]]
            while jobs:
                _, pending = await asyncio.wait(jobs, timeout=60)
                print(f"PROGRESS {len(self.results)} of {CANDIDATES} finished, {sum(r['passes'] for r in self.results.values())} pass, ${self.client.spent:.3f} spent", flush=True)
                jobs = list(pending)
        except Stopped as stop:
            print(f"STOPPED {stop}", flush=True)
        if self.client.stopped:
            print(f"STOPPED {self.client.stopped}", flush=True)
        self.write_results()

    def write_results(self):
        ordered = [self.results[k] for k in sorted(self.results)]
        kept = []
        for r in ordered:  # a near copy of an earlier accepted task is not a new task
            r["copy_of"] = matches(r["task"], kept) if r["passes"] else []
            r["passes"] = r["passes"] and not r["copy_of"]
            if r["passes"]:
                kept.append(describe(r["task"]))
        (self.args.out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ordered))
        (self.args.out / "accepted.jsonl").write_text("".join(json.dumps(r["task"] | {"feature": " + ".join(r["features"])}) + "\n" for r in ordered if r["passes"]))
        text = self.report(ordered)
        (self.args.out / "report.txt").write_text(text + "\n")
        print(text, flush=True)

    def report(self, rows):
        passed = [r for r in rows if r["passes"]]
        count = lambda test: sum(map(bool, map(test, rows)))
        first_only = [r for r in passed if r["solvers"][0]["right"]]
        lines = [f"finished {len(rows)} of {CANDIDATES}",
                 f"check 1, FORM runs the program and the result is usable: {count(lambda r: r['check1'])}, of these {count(lambda r: r['check1'] and not r['write_problems'])} without a repair",
                 f"check 2, another model finds the same result: {count(lambda r: r['check2'])}",
                 f"overlap with the 727 public tasks: exact {count(lambda r: any(m[0] == 'exact' for m in r['overlap']))}, near {count(lambda r: any(m[0] == 'near' and m[2] != 'book' for m in r['overlap']))}; "
                 f"highest share of 3-word runs {max((r.get('closest', 0) for r in rows), default=0):.0%}",
                 f"near programs of the book FORM for Pedestrians: {count(lambda r: any(m[2] == 'book' for m in r['overlap']))}",
                 f"PASS {len(passed)}, needed {NEEDED} of {CANDIDATES}. With the cheap solver alone: {len(first_only)}"]
        spent, cheap = self.client.spent, self.dollars(roles=("write", "solve0"))
        lines.append(f"dollars: {spent:.3f} in the ledger (all starts), {self.dollars(roles=('write',)):.3f} writer, {self.dollars(roles=('solve0',)):.3f} cheap solver, {self.dollars(roles=('solve1',)):.3f} strong solver")
        if passed:
            lines.append(f"dollars per accepted task: {self.dollars() / len(passed):.4f} with both solvers" + (f", {cheap / len(first_only):.4f} with the cheap one alone" if first_only else ""))
        for label, of in (("short", [r for r in rows if r["size"] == "short"]), ("composed (combined and multi-step)", [r for r in rows if r["size"] != "short"])):
            lines.append(f"{label} tasks: {sum(r['passes'] for r in of)} of {len(of)} pass")
        for label, groups in (("size", {r["size"] for r in rows}), ("feature", FEATURES)):
            for g in sorted(groups):
                of = [r for r in rows if (r["size"] == g if label == "size" else g in r["features"])]
                if of:
                    lines.append(f"{label} {g}: {sum(r['passes'] for r in of)} of {len(of)}")
        lines.append(f"not counted, because they are near copies of an earlier accepted task: {count(lambda r: r['copy_of'])}")
        lines.append("why writers failed a round: " + json.dumps(collections.Counter(p for r in rows for p in r["write_problems"])))
        lines.append("why solvers failed a try: " + json.dumps(collections.Counter(re.sub(r" for .*", "", p) for r in rows for s in r["solvers"] for p in s["problems"])))
        decision = self.decision()
        lines.append({"GO": "RULE GO: at least 35 of 100 pass both checks", "STOP": "RULE STOP: 35 of 100 cannot be reached", "NOT DECIDED": "RULE NOT DECIDED: candidates are still open"}[decision])
        return "\n".join(lines)


async def main_async(args):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900)) as session:
        client = Nebius(session, args.server, args.ledger, args.max_dollars)
        run = Run(args, client)

        def by_hand():
            client.stopped = client.stopped or "stopped by hand: no new requests, running ones are still saved"
            print("STOPPING, this can take some minutes", flush=True)
        for number in (signal.SIGINT, signal.SIGTERM):
            asyncio.get_running_loop().add_signal_handler(number, by_hand)
        try:
            await run.run()
        finally:
            run.runner.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE.parent / "out")
    parser.add_argument("--ledger", type=Path, default=HERE.parent / "nebius_ledger.jsonl", help="one file for all paid runs; a rehearsal needs its own")
    parser.add_argument("--max-dollars", type=float, default=5.0, help="for everything in the ledger, earlier starts included")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--checkers", type=int, default=2)
    parser.add_argument("--server", default=SERVER)
    args = parser.parse_args()
    if args.server != SERVER and args.ledger == parser.get_default("ledger"):
        raise SystemExit("a rehearsal needs its own --ledger and --out")
    if args.max_dollars > 5:
        raise SystemExit("the approved limit is $5")
    args.out.mkdir(parents=True, exist_ok=True)
    lock = open(args.ledger.with_suffix(".lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("another run uses this ledger")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
