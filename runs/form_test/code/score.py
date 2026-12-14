"""Score saved answers and apply the go and stop rule that was fixed before the run (runs/why/form_test.md).

Usage: score.py <output folder> [--form <binary> --tasks <tasks.jsonl>]   with a binary, every saved program is checked again.
"""
import argparse, collections, json
from pathlib import Path

HARD = ("dollar_variables", "preprocessor_loops", "tables", "nested_patterns")
DRAWS = 4


def read_rows(folder):
    """Saved rows by key; a later row for the same key wins. A part that was cut short loses only its last line."""
    answers, verdicts = {}, {}
    for path in sorted(Path(folder).glob("part-*.jsonl")):
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row["kind"] == "charge":
                continue
            (answers if row["kind"] == "answer" else verdicts)[(row["id"], row["version"], row["draw"], row["attempt"])] = row
    return answers, verdicts


def read_spent(folder):
    """Dollars charged in earlier starts of the same run."""
    rows = [l for p in Path(folder).glob("part-*.jsonl") for l in p.read_text().splitlines() if l.startswith('{"kind": "charge"') and l.endswith("}")]
    return sum(json.loads(l)["dollars"] for l in rows)


def final(verdicts, task, version, draw):
    """The verdict of the last attempt, or None when the answer or its retry is still missing."""
    last = None
    for attempt in (0, 1):
        last = verdicts.get((task, version, draw, attempt), last)
    return None if last is None or last["retry_follows"] else last


def share(values):
    return sum(values) / len(values) if values else float("nan")


def table(tasks, answers, verdicts):
    lines = ["version | set | tasks scored | right at first | right after the retry"]
    for version in ("long", "short", "none"):
        for kind in ("short", "tutorial", "multi_step"):
            ids = [t["id"] for t in tasks if t["set"] == kind]
            done = [(i, v) for i in ids if (v := final(verdicts, i, version, 0))]
            if done:
                first = share([verdicts[(i, version, 0, 0)]["right"] for i, _ in done])
                lines.append(f"{version} | {kind} | {len(done)} of {len(ids)} | {first:.1%} | {share([v['right'] for _, v in done]):.1%}")
        rows = [a for k, a in answers.items() if k[1] == version]
        if rows:
            why = collections.Counter(v["why"].split(" for ")[0] for k, v in verdicts.items() if k[1] == version and not v["right"])
            lines.append(f"{version} | answers {len(rows)} | mean tokens {share([a['tokens'] for a in rows]):.0f}"
                         f" | cut off {share([a['finish'] == 'length' for a in rows]):.1%} | reasons {dict(why.most_common(5))}")
    return lines


def rule(tasks, answers, verdicts):
    """GO only when all five numbers of the long guide with one retry are inside their limits."""
    short = [final(verdicts, t["id"], "long", 0) for t in tasks if t["set"] == "short"]
    other = [final(verdicts, t["id"], "long", 0) for t in tasks if t["set"] != "short"]
    hard = {t["id"]: t["feature"] for t in tasks if t["feature"] in HARD}
    draws = {i: [final(verdicts, i, "long", d) for d in range(DRAWS)] for i in hard}
    missing = sum(v is None for v in short + other) + sum(v is None for i in hard for v in draws[i][1:])
    if missing:
        return "NOT DECIDED", [f"{missing} answers of the long-guide version are missing"]
    found = {i: any(v["right"] for v in draws[i]) for i in hard}
    by_feature = {f: share([found[i] for i in hard if hard[i] == f]) for f in HARD}
    cut = share([a["finish"] == "length" for k, a in answers.items() if k[1] == "long"])
    checks = [("short tasks right, at most 55%", share([v["right"] for v in short]), lambda x: x <= 0.55),
              ("tutorial and multi-step tasks right, at most 40%", share([v["right"] for v in other]), lambda x: x <= 0.40),
              ("hard-feature tasks with a right answer among 4, at least 30%", share(list(found.values())), lambda x: x >= 0.30),
              (f"lowest of the four hard features, at least 15% ({ {f: f'{x:.0%}' for f, x in by_feature.items()} })", min(by_feature.values()), lambda x: x >= 0.15),
              ("answers cut off, at most 5%", cut, lambda x: x <= 0.05)]
    lines = [f"{'holds' if ok(x) else 'FAILS'}: {name}: {x:.1%}" for name, x, ok in checks]
    return ("GO" if all(ok(x) for _, x, ok in checks) else "STOP"), lines


def report(tasks, answers, verdicts):
    verdict, lines = rule(tasks, answers, verdicts)
    return "\n".join([*table(tasks, answers, verdicts), *lines, f"RULE {verdict}"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--tasks", type=Path, default=Path(__file__).resolve().parent.parent / "tasks.jsonl")
    parser.add_argument("--form")
    args = parser.parse_args()
    tasks = [json.loads(l) for l in args.tasks.read_text().splitlines()]
    answers, verdicts = read_rows(args.folder)
    if args.form:
        from concurrent.futures import ThreadPoolExecutor
        from check_program import check
        from run_form import FormRunner
        runner, by_id = FormRunner(args.form, 4), {t["id"]: t for t in tasks}
        with ThreadPoolExecutor(4) as pool:
            again = list(pool.map(lambda kv: (kv[0], check(runner, by_id[kv[0][0]], kv[1]["program"])["right"]), verdicts.items()))
        changed = [k for k, right in again if verdicts[k]["right"] != right]
        print(f"checked {len(again)} programs again, {len(changed)} verdicts changed {changed[:5]}")
        for key, right in again:
            verdicts[key]["right"] = right
        from check_inputs import computes_result
        right = [(by_id[k[0]], v["program"]) for k, v in verdicts.items() if v["right"]]
        with ThreadPoolExecutor(4) as pool:
            dropped = collections.Counter(r["why"].split(" of ")[0].split(" when ")[0] for r in pool.map(lambda tp: computes_result(runner, *tp), right) if not r["keep"])
        print(f"not part of the rule: {sum(dropped.values())} of {len(right)} right programs may not compute their result {dict(dropped.most_common(4))}")
        runner.close()
    print(report(tasks, answers, verdicts))


if __name__ == "__main__":
    main()
