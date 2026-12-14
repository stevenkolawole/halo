"""Right programs that compute must be kept, and right programs with a written-in result must be found."""
import collections, json, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from check_inputs import computes_result
from check_program import check
from run_form import FormRunner
import test_checker_tools as tools

tasks = [json.loads(l) for l in (Path(__file__).resolve().parent.parent / "tasks.jsonl").read_text().splitlines()]
runner = FormRunner(sys.argv[1], 4)


def declarations(task):
    """The reference up to its first definition, as a program that writes its result down would need."""
    return re.split(r"(?mi)^[ \t]*(?:Local|L|Global|G)\b", task["reference"])[0]


def written(task):
    return declarations(task) + "\n".join(f"Local {n} = {v};" for n, v in task["printed"].items()) + "\nPrint;\n.end\n"


def written_after_decoy(task):
    """Run the reference, drop its work and print the written result."""
    body = re.split(r"(?mi)^[ \t]*\.end", task["reference"])[0]
    body = re.sub(r"^[ \t]*print\b[^;]*;", "", body, flags=re.M | re.I)
    return body + "\n.sort\nDrop;\n.sort\n" + "\n".join(f"Local {n} = {v};" for n, v in task["printed"].items()) + "\nPrint;\n.end\n"


def disguised(task):
    """As above, with each result split into two formulas so that it stands nowhere as a whole."""
    return re.sub(r"Local (\w+) = (.*);\nPrint", lambda m: f"Local {m[1]} = 2*({m[2]})-({m[2]});\nPrint", written_after_decoy(task))


def judge(make):
    def one(t):
        program = make(t)
        return (t, program, computes_result(runner, t, program)) if program and check(runner, t, program)["right"] else None
    with ThreadPoolExecutor(4) as pool:
        return [r for r in pool.map(one, tasks) if r]


for name, make, keep in (("reference", lambda t: t["reference"], True), ("names in the other order", lambda t: tools.flip_declarations(t["reference"]), True),
                         ("result written in", written, False), ("result written in after the real work", written_after_decoy, False),
                         ("the same, disguised", disguised, False)):
    rows = judge(make)
    agree = [r for r in rows if r[2]["keep"] == keep]
    print(f"{name}: {len(rows)} judged right by the checker, {len(agree)} of them {'kept' if keep else 'found'}"
          f" | {dict(collections.Counter(re.sub(r' of .* is| use .*| when .*', '', r[2]['why']) for r in rows).most_common(4))}"
          f" | tested with an altered number: {sum(r[2]['altered'] > 0 for r in rows)}")
    missed = [r for r in rows if r[2]["keep"] != keep]
    for t, p, v in missed[:5]:
        print("  ", t["id"], t["feature"], "|", t["instruction"][:150], "|", json.dumps(t["printed"])[:100], v["why"])
runner.close()
