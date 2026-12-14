"""Turn right programs into training rows without the guide. Usage: training_rows.py --tasks described.jsonl --tries DIR/tries.jsonl --out rows.jsonl

First answers: the task, then the model's own reasoning and right program. At most 4 different ones per task.
Repairs: the task, a program that FORM refused, FORM's message, then the reasoning and program that repaired it. Halo trains only the
last answer of a row (train_on_last_assistant_only), so the refused program is read and not learned.
A task counts only if at least 2 of its tries are right. A program that does not compute its result is left out (check_inputs.py), and so is
an answer that speaks of the guide, which the trained model will not see.
Afterwards heldout/check_training.py must run; training reads only the file that it writes.
"""
import argparse, collections, json, random, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "form_test/code"), str(HERE.parent / "heldout")]
from ask_tasks import FORM, first_messages, second_messages
from check_inputs import computes_result
from check_training import GUIDE
from build_programs import shape_of
from run_form import FormRunner

# A program that only prints its result as text: P "F = ...;" or a hidden #write. The frozen checker takes both (found by the RL agent).
PRINTS_TEXT = re.compile(r'^\s*p[a-z]*\b[^;]*"|^\s*#\s*(?:write|`)[^\n]*=', re.I | re.M)
PER_TASK, REPAIRS_PER_TASK = 4, 2


FEWEST_RIGHT, KEEP_GUIDE = 2, False  # set by --fewest-right and --keep-guide (rows for the guide arms, runs/why/form_rows_guide.md)


def rows_of(runner, task, tries, dropped):
    """The training rows of one task."""
    by_try = collections.defaultdict(dict)
    for row in tries:
        by_try[row["try"]][row["attempt"]] = row
    if sum(any(r["right"] for r in attempts.values()) for attempts in by_try.values()) < FEWEST_RIGHT:
        dropped[f"task with fewer than {FEWEST_RIGHT} right tries"] += 1
        return []
    rows, shapes, count = [], set(), collections.Counter()
    order = sorted(by_try.items())
    if KEEP_GUIDE:  # the guide rows: the shortest of programs with one shape is kept, so guide_short can take the shortest right answer of all tries
        order.sort(key=lambda item: item[1][max(item[1])]["tokens"])
    for number, attempts in order:
        last = attempts[max(attempts)]
        kind = "repair" if last["attempt"] else "first"
        if not last["right"] or count[kind] >= (REPAIRS_PER_TASK if last["attempt"] else PER_TASK):
            continue
        if not last["reasoning"]:
            dropped["no reasoning saved"] += 1
            continue
        if not KEEP_GUIDE and GUIDE.search(last["reasoning"] + "\n" + last["text"]):
            dropped["speaks of the guide"] += 1  # before the limit per task, so another try can take its place
            continue
        if kind == "first" and shape_of(last["program"]) in shapes:
            dropped["same program as another try"] += 1
            continue
        if PRINTS_TEXT.search(last["program"]):
            dropped["prints its result as text"] += 1
            continue
        if not (verdict := computes_result(runner, task, last["program"]))["keep"]:
            dropped["does not compute the result: " + verdict["why"].split(" of ")[0].split(" when ")[0][:40]] += 1
            continue
        messages = first_messages(task, "")
        if kind == "repair":
            messages = second_messages(messages, attempts[0]["text"], attempts[0]["message"])
        shapes.add(shape_of(last["program"]))
        count[kind] += 1
        rows.append({"id": f"{task['id']}/{number}", "kind": kind, "set": task["set"], "tokens": last["tokens"], "instruction": task["instruction"], "reference": last["program"], "printed": task["printed"],
                     "messages": [*messages, {"role": "assistant", "thinking": last["reasoning"], "content": last["text"]}]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--tries", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkers", type=int, default=2)
    parser.add_argument("--fewest-right", type=int, default=2, help="right tries a task needs (1 for the guide arms, as ReST-EM and Goedel-Prover keep them)")
    parser.add_argument("--keep-guide", action="store_true", help="keep answers that speak of the guide: the guide arms train and score with the guide in the prompt")
    parser.add_argument("--per-task", type=int, default=4, help="first answers per task (8 keeps every distinct right one; the arms choose later)")
    parser.add_argument("--repairs-per-task", type=int, default=2)
    args = parser.parse_args()
    global FEWEST_RIGHT, KEEP_GUIDE, PER_TASK, REPAIRS_PER_TASK
    FEWEST_RIGHT, KEEP_GUIDE, PER_TASK, REPAIRS_PER_TASK = args.fewest_right, args.keep_guide, args.per_task, args.repairs_per_task
    tries, dropped, rows = collections.defaultdict(list), collections.Counter(), []
    for line in args.tries.read_text().splitlines():
        row = json.loads(line)
        tries[row["id"]].append(row)
    runner = FormRunner(FORM, args.checkers)
    tasks = [t for t in map(json.loads, args.tasks.read_text().splitlines()) if t["id"] in tries]
    with ThreadPoolExecutor(args.checkers) as pool:
        for found, why in pool.map(lambda task: (rows_of(runner, task, tries[task["id"]], counts := collections.Counter()), counts), tasks):
            rows += found
            dropped += why
    runner.close()
    random.Random(0).shuffle(rows)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "rows", dict(collections.Counter(r["kind"] for r in rows)), "left out:", dict(dropped))


if __name__ == "__main__":
    main()
