"""A slow machine must not turn a right program into a timeout: every first run here gets almost no wall-clock time."""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import run_form
from check_program import check

tasks = [json.loads(l) for l in (Path(__file__).resolve().parent.parent / "tasks.jsonl").read_text().splitlines()][::30]
runner = run_form.FormRunner(sys.argv[1], 2)
LOOP = "#do i = 1,1\n#redefine i \"0\"\n#enddo\n.end\n"
start = time.monotonic()
print("endless loop with normal limits:", runner.run(LOOP)["status"], f"{time.monotonic() - start:.0f} s, run again {runner.ran_again}")
print("endless loop with 1 s of wall clock first:", runner.run(LOOP, wall_s=1)["status"], "run again", runner.ran_again)
normal, before = runner.run, runner.ran_again
runner.run = lambda program, wall_s=0.001: normal(program, wall_s)
with ThreadPoolExecutor(2) as pool:
    right = sum(pool.map(lambda t: check(runner, t, t["reference"])["right"], tasks))
print(f"references with 1 ms of wall clock first: right {right} of {len(tasks)}, run again alone {runner.ran_again - before}")
run_form.ALONE_WALL_S = 0.001
try:
    print("BAD, got a status:", runner.run(tasks[0]["reference"])["status"])
except run_form.MachineTooBusy as error:
    print("no time even alone:", error)
runner.run = normal
print("slots still work:", runner.run(tasks[0]["reference"])["status"], sorted(runner.free))
runner.close()
