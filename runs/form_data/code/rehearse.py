"""Run make_tasks.py against made-up replies: a full run with a hard kill in the middle, a low spending limit and useless replies. Sends nothing to Nebius."""
import json, signal, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path
from nebius import spent_in
from overlap import compare, describe, public_tasks

HERE, PORT = Path(__file__).resolve().parent, 18765
folder = Path(tempfile.mkdtemp(prefix="form_data_rehearsal_"))


def serve(mode, port):
    process = subprocess.Popen([sys.executable, str(HERE / "fake_nebius.py"), str(port), mode])
    time.sleep(2)
    return process


def start(name, port, *more):
    log = open(folder / f"{name}.log", "a")
    return subprocess.Popen([sys.executable, str(HERE / "make_tasks.py"), "--server", f"http://127.0.0.1:{port}", "--out", str(folder / name), "--ledger", str(folder / f"{name}_ledger.jsonl"), *more],
                            stdout=log, stderr=subprocess.STDOUT)


def seen(port):
    return json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/seen"))


def expect(what, right):
    print("ok  " if right else "BAD ", what, flush=True)
    failures.append(what) if not right else None


failures = []
server = serve("mixed", PORT)
run = start("full", PORT)
replies = folder / "full/replies.jsonl"
while not replies.exists() or len(replies.read_text().splitlines()) < 60:
    time.sleep(0.2)
run.send_signal(signal.SIGKILL)
run.wait()
before = len(replies.read_text().splitlines())
run = start("full", PORT)
run.wait()
log, info, rows = (folder / "full.log").read_text(), seen(PORT), [json.loads(l) for l in replies.read_text().splitlines()]
results = [json.loads(l) for l in (folder / "full/results.jsonl").read_text().splitlines()]
kinds = info["kinds"]
expect(f"killed after {before} replies, then finished all 100 slots", len(results) == 100)
lost = info["answered"] - len(rows)  # two repairs can have the same prompt, so replies are compared with saved rows
expect(f"only requests that ran at the kill were paid twice: {lost}, at most 8", 0 <= lost <= 8)
expect("no reply is saved twice", len({tuple(r["key"]) for r in rows}) == len(rows))
ledger = spent_in(folder / "full_ledger.jsonl")
expect(f"the ledger (${ledger:.3f}) counts at least every saved reply (${sum(r['dollars'] for r in rows):.3f})", ledger >= sum(r["dollars"] for r in rows) - 1e-9)
public = {t["id"]: t for t in public_tasks()}
hits = [r["overlap"][0] for r in results if r["overlap"]]
expect(f"planted public tasks are found: {sum(h[0] == 'exact' for h in hits)} exact of {kinds.get('exact public copy')}, {sum(h[0] == 'near' for h in hits)} near of {kinds.get('renamed public copy')}",
       sum(h[0] == "exact" for h in hits) == kinds.get("exact public copy") and sum(h[0] == "near" for h in hits) == kinds.get("renamed public copy"))
expect(f"planted copies inside the 100 are not counted: {sum(bool(r['copy_of']) for r in results)} of {kinds.get('twin')}", sum(bool(r["copy_of"]) for r in results) == kinds.get("twin"))
expect("no task with an overlap passes", not any(r["passes"] and r["overlap"] for r in results))
good = sum(v for k, v in kinds.items() if k in ("good", "broken then good", "cheap solver wrong", "busy", "server error", "lost connection", "solver error then good", "unnamed"))
expect(f"exactly the sound candidates pass: {sum(r['passes'] for r in results)} of {good}", sum(r["passes"] for r in results) == good)
server.kill()

server = serve("mixed", PORT + 1)
start("limit", PORT + 1, "--max-dollars", "0.4").wait()
log, spent = (folder / "limit.log").read_text(), spent_in(folder / "limit_ledger.jsonl")
expect(f"a limit of $0.40 stops the run at ${spent:.3f}, and nothing is decided", "SPENDING LIMIT" in log and spent <= 0.4 and "RULE NOT DECIDED" in log)
sent = seen(PORT + 1)["answered"]
start("limit", PORT + 1, "--max-dollars", "0.4").wait()
expect("started again at its limit, it sends only what still fits", spent_in(folder / "limit_ledger.jsonl") <= 0.4 and seen(PORT + 1)["answered"] - sent <= 2)
server.kill()

server = serve("garbage", PORT + 2)
start("garbage", PORT + 2).wait()
expect(f"useless replies stop the run in its smoke stage after ${spent_in(folder / 'garbage_ledger.jsonl'):.3f}", "SMOKE FAILED" in (folder / "garbage.log").read_text())
server.kill()
sample = list(public.values())
expect("every public task is an exact match of itself", all(compare(t, t)[0] == "exact" for t in sample))
key = [l.split("=", 1)[1].strip().strip("'\"") for l in (Path.home() / ".config/halo_contest/keys.env").read_text().splitlines() if "=" in l]
written = b"".join(p.read_bytes() for p in folder.rglob("*") if p.is_file())
expect("no key is in any file that was written", not any(k.encode() in written for k in key if k))
print("REHEARSAL", "FAILED" if failures else "passed", folder)
sys.exit(bool(failures))
