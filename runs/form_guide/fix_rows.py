"""Bet 157 with bet 154's rules (plan/lanes/form.md, rule stack 10 Dec): training rows from a model's own answers to TRAINING tasks, repaired.

Every first answer (attempt 0) of the given tries files is rewritten by four rules and judged again by the frozen checker:
  dollar  `$k = N;` as a statement becomes `#$k = N;`
  table   `Table,sparse,C(0:2)` becomes `C(1)` (the number of indices)
  decl    bet 87's steps from FORM's own first error line: declare an undeclared name, put a .sort before an out-of-order line (6 rounds)
  print   a bare `Print;` before `.end`, so every expression is printed (the checker reads all of the reference's)
On the public first answers these rules took gpt-oss from 66.5 to 76.0 and Glimmer from 76.0 to 90.7 with no right answer broken (measured,
runs/form_guide/results/rule_recheck). A rewritten answer the checker accepts becomes a right try, its program also replaced in the reply text;
then training_rows.py, check_guide_rows.py and twins.py build rows as guide_score.py guide_rows does. Public tasks are never read here.
Usage (on a host with FORM): fix_rows.py GIVEN SHARED OUT name tasks.jsonl[,more.jsonl] tries.jsonl [more tries ...] [--workers 16]
Leaves OUT/fixed_tries.jsonl, OUT/report.json and SHARED/rows_fix_<name>.jsonl.
"""
import argparse, collections, json, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("given", type=Path); ap.add_argument("shared", type=Path); ap.add_argument("out", type=Path); ap.add_argument("name")
ap.add_argument("tasks"); ap.add_argument("tries", nargs="+"); ap.add_argument("--workers", type=int, default=16)
a = ap.parse_args()
CODE = a.given / "runs/form_data/code"
sys.path[:0] = [str(a.given / "runs/form_test/code"), str(Path(__file__).resolve().parent)]
from run_form import FormRunner
from check_program import check
from decl_order_gate import apply as decl_step, first_error, bracket, bare_print, wildcards, rules2

FORM = a.given / "runs/form_test/tools/form-5.0.2/form-5.0.2-x86_64-linux/form"
END = re.compile(r"^[ \t]*\.end\b", re.M | re.I)
BARE_PRINT = re.compile(r"^[ \t]*Print[ \t]*;[ \t]*$", re.M | re.I)
DOLLAR = re.compile(r"^([ \t]*)\$\s*(\w+)\s*=\s*([-+0-9*/^() ]+);", re.M)
ASSIGNED = re.compile(r"^[ \t]*([A-Za-z]\w*)[ \t]*=[ \t]*(\d+)[ \t]*;[ \t]*\n", re.M)  # `D = 5;` before `Dimension D;`


def dimension(program):
    """`D = 5;` then `Dimension D;`: FORM takes no assignment to a symbol there, so the number goes into the Dimension line."""
    for m in list(ASSIGNED.finditer(program)):
        name, value = m.groups()
        if re.search(rf"(?im)^\s*dimension\s+{name}\s*;", program):
            program = program.replace(m.group(0), "", 1)
            program = re.sub(rf"(?im)^(\s*dimension\s+){name}(\s*;)", rf"\g<1>{value}\2", program)
    return program


SPARSE = re.compile(r"(?i)(table\s*,\s*sparse\s*,\s*\w+)\(([^)]*:[^)]*)\)")
runner = FormRunner(FORM, slots=a.workers)


def print_all(program):
    m = END.search(program)
    body, tail = (program[:m.start()], program[m.start():]) if m else (program.rstrip() + "\n", ".end\n")
    return body.rstrip() + "\nPrint;\n" + tail


def rewrite(program):
    used = []
    # Row 179b (research lane, runs/research/habit_stack.json, measured): on Glimmer the dollar and sparse-table rewrites break programs the
    # error rounds could fix (removing them gains 3.26 and 1.01 points), so they apply only to programs FORM does not already run.
    runs_already = runner.run(program)["status"] == "ok"
    new = program if runs_already else DOLLAR.sub(r"\1#$\2 = \3;", program)
    used += ["dollar"] if new != program else []
    program, new = new, (new if runs_already else SPARSE.sub(lambda m: f"{m.group(1)}({len(m.group(2).split(','))})", new))
    used += ["table"] if new != program else []
    program, new = new, dimension(new)
    used += ["dim"] if new != program else []
    program, new = new, bracket(new)
    used += ["bracket"] if new != program else []
    program, new = new, bare_print(new)
    used += ["bare print"] if new != program else []
    program, new = new, wildcards(new)
    used += ["wildcards"] if new != program else []
    program, new = new, (new if runs_already else rules2(new))
    used += ["rules2"] if new != program else []
    program = new
    if not BARE_PRINT.search(program):
        program, used = print_all(program), used + ["print"]
    for _ in range(6):
        result = runner.run(program)
        if result["status"] == "ok":
            break
        line, text = first_error(result["stdout"])
        fixed, rule = decl_step(program, line, text)
        if fixed is None:
            break
        program, used = fixed, used + [rule]
    return program, used


def with_program(text, old, new):
    if old and old in (text or ""):
        return text.replace(old, new)
    return f"```form\n{new.rstrip()}\n```"


tasks = {}
for path in a.tasks.split(","):
    for line in open(path):
        t = json.loads(line)
        tasks[t["id"]] = t
rows = [r for path in a.tries for r in map(json.loads, open(path))]


def one(r):
    t = tasks.get(r["id"])
    if t is None or int(r.get("attempt", 0)) != 0 or not (r.get("program") or "").strip():
        return r, None
    program, used = rewrite(r["program"])
    if not used:
        return r, None
    verdict = check(runner, t, program)
    if not verdict["right"]:
        return r, ("still wrong" if not r["right"] else "broke a right answer")
    fixed = r | {"program": program, "text": with_program(r.get("text"), r["program"], program), "right": True, "why": "", "message": verdict["message"], "repaired": used}
    return fixed, ("repaired" if not r["right"] else "print added")


a.out.mkdir(parents=True, exist_ok=True)
with ThreadPoolExecutor(a.workers) as pool:
    done = list(pool.map(one, rows))
counts = collections.Counter(k for _, k in done if k)
rules = collections.Counter(rule for r, k in done if k == "repaired" for rule in set(r["repaired"]))
(a.out / "fixed_tries.jsonl").write_text("".join(json.dumps(r) + "\n" for r, _ in done))
ids = {r["id"] for r, _ in done}
(a.out / "tasks.jsonl").write_text("".join(json.dumps(tasks[i]) + "\n" for i in sorted(ids) if i in tasks))
report = {"tries": len(rows), "first answers wrong before": sum(int(r.get("attempt", 0)) == 0 and not r["right"] for r in rows), **counts, "rules in repairs": rules}
run = lambda *x: subprocess.run([sys.executable, *map(str, x)], check=True)
run(CODE / "training_rows.py", "--tasks", a.out / "tasks.jsonl", "--tries", a.out / "fixed_tries.jsonl", "--checkers", 8, "--out", a.out / "all.jsonl",
    "--fewest-right", 1, "--keep-guide", "--per-task", 8, "--repairs-per-task", 4)
run(a.given / "check_guide_rows.py", a.given, a.out / "all.jsonl", a.out / "checked.jsonl")
sys.path.insert(0, str(CODE))
from twins import mark
never = json.loads((a.given / "tasks/never.json").read_text())
for i in ids:
    if i in tasks:
        never["tasks"].setdefault(i, mark(tasks[i]["reference"]))
(a.out / "never_plus.json").write_text(json.dumps(never))
run(CODE / "twins.py", a.out / "checked.jsonl", a.out / "never_plus.json", a.out / "rows.jsonl")
kept = (a.out / "rows.jsonl").read_text()
report["rows"] = kept.count("\n")
(a.shared / f"rows_fix_{a.name}.jsonl.part").write_text(kept)
(a.shared / f"rows_fix_{a.name}.jsonl.part").rename(a.shared / f"rows_fix_{a.name}.jsonl")
(a.out / "report.json").write_text(json.dumps(report, indent=1))
print("FIX ROWS " + json.dumps(report))
