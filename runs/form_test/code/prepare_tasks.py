"""Turn FORM-bench into one task file: run every reference in the sandbox and compare its output with the stored output."""
import collections, json, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from check_program import check, printed_expressions, without_text_writers
from run_form import FormRunner, blocked_instruction

folder = Path(__file__).resolve().parent.parent
bench = folder / "form_bench"
SETS = (("short", "benchmarks__v3__test.jsonl", "reference_code", ()),
        ("tutorial", "benchmarks__tutorial__tutorial_test_v2.jsonl", "code", (16, 17, 29)),
        ("multi_step", "benchmarks__v3c__test_open_v2.jsonl", "code", (0, 1, 3, 5, 6, 7, 9, 11, 12, 30)))
runner = FormRunner(sys.argv[1], 4)


def parts(text):
    """The pieces of an output, in any order: the stored outputs have their terms sorted and their plus signs removed."""
    return sorted(re.findall(r"[A-Za-z_]\w*|\d+|[^\s+]", text))


def prepare(item):
    kind, number, row, key = item
    program = row[key]
    task = {"id": f"{kind}-{number}", "set": kind, "feature": row.get("feature", kind), "instruction": row["instruction"], "reference": program}
    blocked = blocked_instruction(program)
    r = runner.run(without_text_writers(program)) if not blocked else {"status": f"blocked {blocked}", "stdout": ""}
    task["printed"] = printed_expressions(r["stdout"])
    stored = row.get("expected_output") or printed_expressions(row["form_stdout"])
    if r["status"] != "ok":
        return task, f"{r['status']}: {' '.join(r['stdout'].split())[-200:]}"
    if not task["printed"]:
        return task, "prints no expression"
    if {n: parts(v) for n, v in stored.items()} != {n: parts(v) for n, v in task["printed"].items()}:
        return task, f"differs from the stored output: {json.dumps(stored)[:200]} against {json.dumps(task['printed'])[:200]}"
    verdict = check(runner, task, program)
    return task, "" if verdict["right"] else "own check fails: " + verdict["why"]


items = []
for kind, name, key, excluded in SETS:
    rows = [json.loads(line) for line in (bench / name).read_text().splitlines()]
    items += [(kind, i, row, key) for i, row in enumerate(rows) if i not in excluded]
with ThreadPoolExecutor(4) as pool:
    results = list(pool.map(prepare, items))
good = [t for t, problem in results if not problem]
for task, problem in results:
    if problem:
        print(task["id"], task["feature"], "|", problem)
print("references run:", len(results), "| pass:", len(good), dict(collections.Counter(t["set"] for t in good)))
(folder / "tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in good))
runner.close()
