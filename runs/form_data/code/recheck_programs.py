"""Run the checker over every program of ours. Usage: recheck_programs.py   It prints, per file, how many do not pass, and how many results the program itself already holds in writing."""
import collections, json
from concurrent.futures import ThreadPoolExecutor

from build_programs import FORM, HERE, FormRunner, check
from check_program import written_result

runner, data = FormRunner(FORM, 2), HERE.parent
files = [data.parent / "form_test/tasks.jsonl", data / "heldout/new_tasks.jsonl", *sorted((data / "programs").glob("*.jsonl"))]
for path in files:
    tasks = [t for t in map(json.loads, path.read_text().splitlines()) if "reference" in t and "printed" in t]
    if not tasks:
        continue
    with ThreadPoolExecutor(2) as pool:
        failed = collections.Counter(v["why"] for v in pool.map(lambda t: check(runner, t, t["reference"]), tasks) if not v["right"])
    alone = sum(bool(written_result(t | {"reference": "", "instruction": ""}, t["reference"])) for t in tasks)
    print(f"{path.name}: {len(tasks)} programs, {sum(failed.values())} fail {dict(failed)}, {alone} would be refused if the reference were not the measure", flush=True)
runner.close()
