"""One-line paired readout of a FORM score against a baseline, computed from the tries files alone.
Usage: readout.py <model> [baseline]          reserved tasks: out/form_gscore_<name>/gscore/tries.jsonl
       readout.py --public <model> [baseline] public tasks:   out/form_gfinal_<name>/gfinal/tries.jsonl; baseline untrained = out/form_untrained/public_long
Runs on uk-p5 in /opt/dlami/nvme/whitecircle (host python, no card). One attempt = share of right first answers (attempt 0);
paired by task (per-task share, model minus baseline), 95% task-bootstrap interval, 2,000 draws, seed 0.
A second line, PAIRED2, gives the same paired gain for two attempts (right at attempt 0, or at attempt 1 after FORM's message): the eval of each
entry is fixed by 12:00 UTC on 11 December to whichever of the two gives the larger paired gain (coordinator, 10 Dec), the other is reported beside it."""
import collections, json, random, re, sys
from pathlib import Path
ROOT = Path("/opt/dlami/nvme/whitecircle")
args = sys.argv[1:]
public = args[0] == "--public"
if public:
    args = args[1:]
model, base = args[0], (args[1] if len(args) > 1 else "untrained")

def path(name):
    if public:
        return ROOT / ("out/form_untrained/public_long/tries.jsonl" if name == "untrained" else f"out/form_gfinal_{name}/gfinal/tries.jsonl")
    return ROOT / f"out/form_gscore_{name}/gscore/tries.jsonl"

def with_runs(name):
    """One attempt with up to 1 FORM run: a try counts right if attempt 0 or attempt 1 (after FORM's message) is right; calls and tokens per try."""
    tries = collections.defaultdict(dict)
    for line in path(name).read_text().splitlines():
        r = json.loads(line)
        if r["attempt"] <= 1:
            tries[(r["id"], r["try"])][r["attempt"]] = r
    right = sum(any(a["right"] for a in t.values()) for t in tries.values()) / len(tries)
    calls = sum(1 if 0 in t else 0 for t in tries.values()) / len(tries)  # the first answer is run once in FORM; the grader's final check is not a call
    tokens = sum(a.get("tokens", 0) for t in tries.values() for a in t.values()) / len(tries)
    return right, calls, tokens


def vote(name):
    """Execution vote over the 3 first answers of a task: run each in FORM (3 tool calls), drop the ones FORM refuses, answer with the most common
    printed output. Uses only what the model can see at test time (FORM's output, not the reference)."""
    tasks = collections.defaultdict(list)
    for line in path(name).read_text().splitlines():
        r = json.loads(line)
        if r["attempt"] == 0:
            tasks[r["id"]].append(r)
    norm, got, tokens = (lambda m: re.sub(r"\s+", "", m or "")), 0, 0
    for v in tasks.values():
        tokens += sum(r.get("tokens", 0) for r in v)
        ok = [r for r in v if r["why"] not in ("error", "cut off", "no program") and r.get("message")]
        if ok:
            top = collections.Counter(norm(r["message"]) for r in ok).most_common(1)[0][0]
            got += next(r for r in ok if norm(r["message"]) == top)["right"]
    return got / len(tasks), sum(len(v) for v in tasks.values()) / len(tasks), tokens / len(tasks)


def per_task(name):
    got = collections.defaultdict(list)
    for line in path(name).read_text().splitlines():
        r = json.loads(line)
        if r["attempt"] == 0:
            got[r["id"]].append((bool(r["right"]), r.get("tokens", 0)))
    return got

a, b = per_task(model), per_task(base)
ids = sorted(set(a) & set(b))
rate = lambda g, t: sum(x for x, _ in g[t]) / len(g[t])
diff = [rate(a, t) - rate(b, t) for t in ids]
rng = random.Random(0)
boots = sorted(sum(diff[rng.randrange(len(diff))] for _ in diff) / len(diff) for _ in range(2000))
one = lambda g: sum(rate(g, t) for t in ids) / len(ids)
tok = lambda g: sum(n for t in ids for _, n in g[t]) / sum(len(g[t]) for t in ids)
RUNS, VOTE = with_runs(model), vote(model)
sets = collections.defaultdict(list)
for t in ids:
    sets[t.split("_")[0]].append(rate(a, t))
print(f"READOUT {'public' if public else 'reserved'} {model} vs {base}: one attempt {one(a):.1%} vs {one(b):.1%} "
      f"(paired {sum(diff) / len(diff) * 100:+.1f} points, 95% CI {boots[50] * 100:+.1f} to {boots[1949] * 100:+.1f}, {len(ids)} tasks); "
      f"tokens per first answer {tok(a):.0f} vs {tok(b):.0f} ({(tok(a) / tok(b) - 1) * 100:+.0f}%); "
      f"with up to 1 FORM run (tool call): {RUNS[0]:.1%}, {RUNS[1]:.2f} calls and {RUNS[2]:.0f} tokens per try; "
      f"vote over 3 run programs: {VOTE[0]:.1%}, {VOTE[1]:.1f} calls and {VOTE[2]:.0f} tokens per task; "
      f"by set {{{', '.join(f'{k}: {sum(v) / len(v):.1%}' for k, v in sorted(sets.items()))}}}; target 59.8% on the public tasks", flush=True)


def per_task2(name):
    """Per task and try: right at attempt 0 or at attempt 1 (after FORM's message)."""
    got = collections.defaultdict(lambda: collections.defaultdict(bool))
    for line in path(name).read_text().splitlines():
        r = json.loads(line)
        if r["attempt"] <= 1:
            got[r["id"]][r["try"]] |= bool(r["right"])
    return got

a2, b2 = per_task2(model), per_task2(base)
ids2 = sorted(set(a2) & set(b2))
rate2 = lambda g, t: sum(g[t].values()) / len(g[t])
diff2 = [rate2(a2, t) - rate2(b2, t) for t in ids2]
rng = random.Random(0)
boots2 = sorted(sum(diff2[rng.randrange(len(diff2))] for _ in diff2) / len(diff2) for _ in range(2000))
print(f"PAIRED2 {'public' if public else 'reserved'} {model} vs {base}: one attempt {sum(diff) / len(diff) * 100:+.1f} points "
      f"(CI {boots[50] * 100:+.1f} to {boots[1949] * 100:+.1f}); two attempts with FORM's message {sum(rate2(a2, t) for t in ids2) / len(ids2):.1%} vs "
      f"{sum(rate2(b2, t) for t in ids2) / len(ids2):.1%}, paired {sum(diff2) / len(diff2) * 100:+.1f} points (CI {boots2[50] * 100:+.1f} to {boots2[1949] * 100:+.1f}, {len(ids2)} tasks)", flush=True)
