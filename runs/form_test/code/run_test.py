"""Ask gpt-oss-20b for FORM programs with three kinds of prompt, run each program in the sandbox and save everything.

Versions: `long` is the long guide with one retry that shows FORM's message, `short` is the short guide, `none` has no guide.
Order of work: sandbox probes and reference programs while the model loads, a smoke stage, the whole `long` version, then the others.
With --hosted the same prompts go to one pinned provider behind OpenRouter, and only FORM runs here.
Answers go to <out>/part-*.jsonl a few seconds after they arrive. Started again with the same --out, the job skips what is saved.
"""
import argparse, asyncio, hashlib, json, os, random, re, signal, statistics, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import aiohttp

from check_program import check
from hosted import Hosted, StopHosted
from run_form import FormRunner
from score import DRAWS, HARD, final, read_rows, read_spent, report

HERE = Path(__file__).resolve().parent
MODEL = "openai/gpt-oss-20b"
MAX_TOKENS = 12288
# Token 12606 opens the channel name of the built-in tool format, whose calls the server drops from the reply.
REQUEST = {"model": MODEL, "max_tokens": MAX_TOKENS, "temperature": 1.0, "reasoning_effort": "medium", "logit_bias": {"12606": -100}}
TASK = ("Write a FORM 5 program for the task below. FORM is the symbolic algebra language by Jos Vermaseren. "
        "Use the names that the task gives. Print each result as an expression with the Print statement. "
        "Reply with the whole program in one ```form block that ends with .end\n\nTask: ")
RETRY = "FORM did not accept that program or it printed no expression. This is what FORM printed:\n\n{}\n\nReply with the whole corrected program in one ```form block."
RETRIED = {"error", "timeout", "too_much_output", "no expression printed", "blocked instruction", "no program"}
BROKEN = "Symbols x;\nLocal F = (x+1)^2\nPrint;\n.end\n"


def program_in(text):
    blocks = re.findall(r"```[ \t]*\w*[ \t]*\n(.*?)(?:```|\Z)", text or "", re.S)
    if blocks:
        return next((b for b in reversed(blocks) if re.search(r"^\s*\.end", b, re.M)), blocks[-1])
    return text if re.search(r"^\s*\.end", text or "", re.M) else ""


class Test:
    def __init__(self, args, tasks):
        self.args, self.tasks, self.started = args, tasks, time.monotonic()
        self.guides = {"none": "", **{v: (args.guides / f"{v}_guide.md").read_text() for v in ("short", "long")}}
        self.runner = FormRunner(args.form, args.checkers)
        self.pool = ThreadPoolExecutor(args.checkers)
        args.out.mkdir(parents=True, exist_ok=True)
        self.answers, self.verdicts = read_rows(args.out)
        self.unsaved, self.part = [], len(list(args.out.glob("part-*.jsonl")))
        self.hosted = Hosted(args.server, args.max_dollars, read_spent(args.out), self.record_charge) if args.hosted else None
        self.counts = {"answers": 0, "tokens": 0, "cut_off": 0, "failed": 0}
        print(f"RESUME {len(self.answers)} answers and {len(self.verdicts)} verdicts already saved", flush=True)

    def save(self):
        """Write the new rows as a new file. The bucket is a mount where a file is uploaded when it is closed."""
        rows, self.unsaved = self.unsaved, []
        if not rows:
            return
        try:
            path = self.args.out / f"part-{self.part:05d}-{os.getpid()}.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.part += 1
        except OSError as error:
            self.unsaved = rows + self.unsaved
            print(f"SAVE FAILED, will try again: {error!r}", flush=True)

    def record_charge(self, dollars):
        if dollars:
            self.unsaved.append({"kind": "charge", "dollars": dollars})

    def prompt(self, task, version):
        guide = self.guides[version]
        messages = [{"role": "system", "content": f"Here is a guide to FORM.\n\n{guide}"}] if guide else []
        return messages + [{"role": "user", "content": TASK + task["instruction"]}]

    async def ask(self, key, messages):
        if key in self.answers:
            return self.answers[key]
        seed = int(hashlib.sha256(repr(key).encode()).hexdigest()[:8], 16) % 2**31
        if self.hosted:
            body, dollars = await self.hosted.ask(self.session, REQUEST | {"messages": messages, "seed": seed})
            return self.keep(key, body, {"provider": body["provider"], "served_model": body["model"], "request_id": body.get("id"), "usage": body["usage"], "dollars": dollars})
        for attempt in range(3):
            async with self.session.post(f"{self.args.server}/v1/chat/completions", json=REQUEST | {"messages": messages, "seed": seed}) as reply:
                body = await reply.json()
            if reply.status == 200:
                break
            await asyncio.sleep(2 * attempt + 1)
        else:
            raise RuntimeError(f"status {reply.status}: {str(body)[:300]}")
        return self.keep(key, body, {})

    def keep(self, key, body, extra):
        choice = body["choices"][0]
        row = {"kind": "answer", **dict(zip(("id", "version", "draw", "attempt"), key)), "message": choice["message"],
               "finish": choice["finish_reason"], "tokens": body["usage"]["completion_tokens"], "prompt_tokens": body["usage"]["prompt_tokens"],
               "at": round(time.monotonic() - self.started), **extra}
        self.answers[key] = row
        self.unsaved.append(row)
        self.counts["answers"] += 1
        self.counts["tokens"] += row["tokens"]
        self.counts["cut_off"] += row["finish"] == "length"
        return row

    async def judge(self, key, task, answer, may_retry):
        if key in self.verdicts:
            return self.verdicts[key]
        program = program_in(answer["message"].get("content"))
        result = await asyncio.get_running_loop().run_in_executor(self.pool, check, self.runner, task, program)
        follows = may_retry and not result["right"] and answer["finish"] != "length" and result["why"] in RETRIED
        row = {"kind": "verdict", **dict(zip(("id", "version", "draw", "attempt"), key)), "program": program, "right": result["right"],
               "why": result["why"], "form_message": result["message"][-3000:], "retry_follows": follows}
        self.verdicts[key] = row
        self.unsaved.append(row)
        return row

    async def one(self, task, version, draw, first_only=False):
        """One answer, and for the long guide one retry when FORM refused the program. A wrong value gets no retry."""
        key = (task["id"], version, draw)
        async with self.slots:
            try:
                messages = self.prompt(task, version)
                answer = await self.ask((*key, 0), messages)
                verdict = await self.judge((*key, 0), task, answer, version == "long")
                if verdict["retry_follows"] and not first_only:
                    answer = await self.ask((*key, 1), self.retry_messages(messages, answer["message"].get("content"), verdict))
                    await self.judge((*key, 1), task, answer, False)
            except StopHosted:
                return
            except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError, KeyError) as error:
                self.counts["failed"] += 1
                print(f"FAILED {key} {error!r}"[:400], flush=True)

    def retry_messages(self, messages, content, verdict):
        shown = verdict["form_message"] or "(nothing)"
        return messages + [{"role": "assistant", "content": content or "(no program)"}, {"role": "user", "content": RETRY.format(shown)}]

    async def smoke(self):
        """Stop the job when answers have no program, get cut off or are all wrong, or when the retry does not work."""
        each, forced = (4, 2) if self.hosted else (12, 4)  # 10 paid requests on a hosted model: 8 tasks and 2 retries
        chosen = random.Random(0).sample([t for t in self.tasks if t["feature"] in HARD], each)
        chosen += random.Random(0).sample([t for t in self.tasks if t["set"] == "short" and t["feature"] not in HARD], each)
        retries = [(t, asyncio.create_task(self.forced_retry(t))) for t in chosen[-forced:]]
        await asyncio.gather(*(self.one(t, "long", 0, first_only=bool(self.hosted)) for t in chosen))
        retried = [await task for _, task in retries]
        self.save()
        rows = [self.answers.get((t["id"], "long", 0, 0)) for t in chosen]
        done = [r for r in rows if r]
        numbers = {"answers": len(done), "with_program": sum(bool(program_in(r["message"].get("content"))) for r in done),
                   "cut_off": sum(r["finish"] == "length" for r in done), "retry_replies_with_program": sum(retried),
                   "right": sum(bool((v := self.verdicts.get((t["id"], "long", 0, 0))) and v["right"]) or bool((v := final(self.verdicts, t["id"], "long", 0)) and v["right"]) for t in chosen),
                   "mean_tokens": round(statistics.mean(r["tokens"] for r in done)) if done else 0}
        print("SMOKE", json.dumps(numbers), flush=True)
        if self.hosted:
            print(f"SMOKE COST ${self.hosted.spent:.4f}", json.dumps([r["usage"] for r in done][:1]), flush=True)
            if not any(r["message"].get("reasoning") for r in done):
                raise SystemExit("SMOKE FAILED: no reply has reasoning, so the effort setting is not used")
        good = (numbers["answers"] == 2 * each and numbers["with_program"] >= 1.5 * each and numbers["cut_off"] <= each / 3
                and numbers["retry_replies_with_program"] >= forced * 0.75 and numbers["right"] >= 1 and read_rows(self.args.out)[0])
        if not good:
            raise SystemExit(f"SMOKE FAILED, the job stops here. {self.hosted.stopped or '' if self.hosted else ''}")

    async def forced_retry(self, task):
        """Pretend the model gave a program with a missing semicolon, and check that its retry is a program."""
        result = await asyncio.get_running_loop().run_in_executor(self.pool, check, self.runner, task, BROKEN)
        if result["why"] not in RETRIED or not result["message"]:
            return False
        messages = self.retry_messages(self.prompt(task, "long"), f"```form\n{BROKEN}```", {"form_message": result["message"]})
        try:
            answer = await self.ask((task["id"], "smoke_retry", 0, 1), messages)
        except StopHosted:
            return False
        except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError, KeyError) as error:
            print(f"FAILED forced retry {error!r}"[:400], flush=True)
            return False
        return bool(program_in(answer["message"].get("content")))

    async def watch(self):
        """Save every 5 seconds and print the rate, the power and the rule about once a minute."""
        query = "nvidia-smi --query-gpu=power.draw,power.limit,utilization.gpu --format=csv,noheader,nounits"
        readings, last, decided, beat = [], (time.monotonic(), 0), False, 0
        while True:
            await asyncio.sleep(self.args.save_every)
            beat += 1
            self.save()
            if not self.args.fake and not self.hosted:
                try:
                    readings.append([float(x) for x in subprocess.check_output(query.split(), text=True).split("\n")[0].split(",")])
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    print(f"NO POWER READING {error!r}", flush=True)
            if beat % 12 == 0:
                now, tokens = time.monotonic(), self.counts["tokens"]
                line = self.counts | {"programs_run_again_alone": self.runner.ran_again, "seconds": round(now - self.started), "tokens_per_second": round((tokens - last[1]) / (now - last[0]))}
                if readings:
                    line |= dict(zip(("watts", "limit", "use"), (round(statistics.mean(c)) for c in zip(*readings[-12:]))))
                if self.hosted:
                    line["dollars"] = round(self.hosted.spent, 4)
                last = (now, tokens)
                print("PROGRESS", json.dumps(line), flush=True)
            if not decided and "RULE NOT DECIDED" not in (text := report(self.tasks, self.answers, self.verdicts)):
                decided = True
                print("LONG VERSION COMPLETE\n" + text, flush=True)

    def stop_by_hand(self, halt):
        print("STOPPING: no new requests. What has arrived is saved, and the same command continues later", flush=True)
        if self.hosted:
            self.hosted.stopped = self.hosted.stopped or "stopped by hand"
        halt.set()

    async def run(self):
        self.slots = asyncio.Semaphore(self.args.concurrency)
        timeout = aiohttp.ClientTimeout(total=3600)
        async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as self.session:
            watcher = asyncio.create_task(self.watch())
            halt = asyncio.Event()
            halted = asyncio.create_task(halt.wait())
            for number in (signal.SIGINT, signal.SIGTERM):
                asyncio.get_running_loop().add_signal_handler(number, self.stop_by_hand, halt)
            await self.smoke()
            jobs = [(t, "long", 0) for t in self.tasks]
            jobs += [(t, "long", d) for d in range(1, DRAWS) for t in self.tasks if t["feature"] in HARD]
            jobs += [(t, v, 0) for v in ("short", "none") for t in self.tasks]
            late = set()
            for _ in range(3):  # later rounds only ask again for what a lost request left open
                jobs = [(t, v, d) for t, v, d in jobs if final(self.verdicts, t["id"], v, d) is None]
                left = self.args.minutes * 60 - (time.monotonic() - self.args.began)
                if not jobs or left <= 0:
                    break
                running = [asyncio.create_task(self.one(*job)) for job in jobs]
                everything = asyncio.create_task(asyncio.wait(running, timeout=left))
                await asyncio.wait({everything, halted}, return_when=asyncio.FIRST_COMPLETED)
                everything.cancel()
                late = {task for task in running if not task.done()}
                if late or halted.done() or (self.hosted and self.hosted.stopped):
                    break
            for task in late:
                task.cancel()
            await asyncio.gather(*late, return_exceptions=True)
            watcher.cancel()
            halted.cancel()
            if watcher.done() and not watcher.cancelled() and watcher.exception():
                print(f"WATCHER STOPPED EARLY {watcher.exception()!r}", flush=True)
        self.save()
        if self.hosted:
            print(f"SPENT ${self.hosted.spent:.4f} of at most ${self.hosted.limit:.2f}. {self.hosted.stopped or ''}", flush=True)
        text = report(self.tasks, self.answers, self.verdicts)
        (self.args.out / "report.txt").write_text(text + "\n")
        print(text, flush=True)
        open_jobs = sum(final(self.verdicts, t["id"], v, d) is None for t, v, d in jobs)
        print("ALL_DONE" if not open_jobs else f"NOT COMPLETE, {open_jobs} jobs have no final answer", flush=True)


def start_server(args):
    if args.fake or args.hosted:
        return None
    command = ["vllm", "serve", MODEL, "--port", "8000", "--max-model-len", "32768", "--max-num-seqs", str(args.concurrency),
               "--gpu-memory-utilization", "0.92", "--enable-prefix-caching", "--reasoning-parser", "openai_gptoss"]
    return subprocess.Popen(command, stdout=open("/tmp/server.log", "w"), stderr=subprocess.STDOUT)


def wait_for_server(server, url):
    while True:
        if server and server.poll() is not None:
            raise SystemExit("the server stopped:\n" + Path("/tmp/server.log").read_text()[-6000:])
        try:
            urllib.request.urlopen(f"{url}/health", timeout=5)
            return
        except OSError:
            time.sleep(3)


def check_this_machine(args, tasks):
    """The sandbox must block what it should, every reference must pass here and altered references must fail."""
    if subprocess.run([sys.executable, str(HERE / "probe_sandbox.py"), str(args.form)]).returncode:
        raise SystemExit("SANDBOX PROBES FAILED, the job stops here")
    runner = FormRunner(args.form, args.checkers)
    altered = "\n.sort\n#do e = {`activeexprnames_'}\nLocal `e' = `e' + 1;\n#enddo\nPrint;\n.end\n"
    with ThreadPoolExecutor(args.checkers) as pool:
        right = sum(pool.map(lambda t: check(runner, t, t["reference"])["right"], tasks))
        wrong = sum(not check(runner, t, re.split(r"(?mi)^[ \t]*\.end", t["reference"])[0] + altered)["right"] for t in tasks[::15])
    runner.close()
    print(f"CHECKER references right {right} of {len(tasks)}, altered ones wrong {wrong} of {len(tasks[::15])}", flush=True)
    if right != len(tasks) or wrong != len(tasks[::15]):
        raise SystemExit("CHECKER FAILED, the job stops here")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=HERE.parent, help="folder with tasks.jsonl, guides/ and the form binary")
    parser.add_argument("--form", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--minutes", type=float, default=52, help="stop asking this long after the start; the job's own limit is 60")
    parser.add_argument("--concurrency", type=int, default=1024)
    parser.add_argument("--checkers", type=int, default=2)
    parser.add_argument("--save-every", type=float, default=5)
    parser.add_argument("--server", help="default: this machine's server, or OpenRouter with --hosted")
    parser.add_argument("--hosted", action="store_true", help="use the pinned provider of hosted.py; the key comes from OPENROUTER_API_KEY")
    parser.add_argument("--max-dollars", type=float, default=2.75, help="with --hosted: send nothing that could pass this total, restarts included")
    parser.add_argument("--fake", action="store_true", help="use a server that already runs at --server and read no GPU power")
    parser.add_argument("--check-only", action="store_true", help="test the sandbox, the checker and the output folder, without a model or a GPU")
    parser.add_argument("--only", type=int, help="keep this many tasks, for a test on the laptop")
    args = parser.parse_args()
    args.began = time.monotonic()
    args.server = args.server or ("https://openrouter.ai/api" if args.hosted else "http://127.0.0.1:8000")
    args.guides, args.form = args.inputs / "guides", args.form or args.inputs / "form"
    tasks = [json.loads(l) for l in (args.inputs / "tasks.jsonl").read_text().splitlines()]
    tasks = random.Random(1).sample(tasks, args.only) if args.only else tasks
    print("INPUTS", {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in (args.form, args.inputs / "tasks.jsonl",
          args.guides / "short_guide.md", args.guides / "long_guide.md")}, "user id", os.geteuid(), "cpus", os.cpu_count(), flush=True)
    if args.check_only:
        check_this_machine(args, tasks)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "check_only.txt").write_text("written by the check\n")
        print("CHECK_ONLY passed, the output folder reads back:", (args.out / "check_only.txt").read_text().strip(), flush=True)
        return
    server = start_server(args)
    try:
        check_this_machine(args, tasks)
        if not args.hosted:
            wait_for_server(server, args.server)
        print(f"SERVER ready after {time.monotonic() - args.began:.0f} s", flush=True)
        asyncio.run(Test(args, tasks).run())
    finally:
        if server:
            server.terminate()
            (args.out / "server.log").write_text(Path("/tmp/server.log").read_text()) if args.out.exists() else None


if __name__ == "__main__":
    main()
