"""A FORM training with the long guide kept in the prompt, as the rows were written. Usage: guide_arm.py <input folder> <output folder> <arm>
It runs inside Halo's image on 1 card, through in_form.sh, and uses the frozen first_round.py for the training, the pause, the checks and the finished
model in /shared/models/<arm>. Only the rows, their length limit and the sizing of the run differ. Reasons and rules: runs/why/form_train_guide_all.md

  guide_all    every right answer of the solve (up to 4 first answers and 2 repairs per task), half built and half composed, plus the replay rows
  guide_short  the shortest right first answer of each task over all tries, low-effort tries pooled in (Munkhbat et al.): fewer reasoning tokens
  guide_r2     round 2: the rows of the solve, of the second solve by the best round-1 arm (rows_gsolve_*) and of the extra tries, from the base model again
  guide_wide   guide_short's rows without the cap of half built and half composed: every task with a right answer, built ones included (one change)
  guide_band   one shortest right answer per task (second solve first), plus up to 2 more distinct right first answers for tasks right 1 to 4 times of 8
  guide_demo   guide_short's rows plus the executor-verified FORM demonstrations of bet 170 (rows_demo.jsonl)
  guide_slipfix   guide_short's rows plus slip-and-fix rows: a mutated draft FORM refuses, the model's check, the right program (rows_slipfix.jsonl)
  guide_selfcheck  guide_short's rows plus repair rows folded into one answer, FORM's message written as the model's own check (rows_selfcheck.jsonl)
  guide_more   the solve's rows plus the extra sources (rows_more_*, rows_teach_*, rows_120b_*, rows_search_*), at most 4 first answers and 2 repairs per task
Epochs 1 and 2 are kept as <arm>_epoch1 and _epoch2 and scored too (teardown change d).

The model is scored with the same guide in its prompt (guide_score.py). The headline score without a guide stays with the arms of first_round.py.
"""
import collections, hashlib, json, math, os, random, re, shutil, sys, threading, time
from pathlib import Path

GIVEN, OUT, ARM = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(GIVEN))
import first_round
from attention_smoke import kill_tree

CONCISE_ARMS = ("guide_ctail", "guide_cstack", "guide_cstack2", "guide_cstack_teach")
ARMS = ("guide_all", "guide_short", "guide_r2", "guide_more", "guide_wide", "guide_r2_stack", "guide_band", "guide_demo", "guide_declfix", "guide_selfcheck", "guide_slipfix", "guide_stack_v1", "guide_ctail", "guide_cstack", "guide_cstack2", "guide_cstack_teach")
HOURS, EPOCHS, LONGEST = 5, 3, 12288  # 3 epochs as in `mix`; 5 hours in place of 3 because each row carries 5,329 tokens of guide
if ARM in ("guide_wide", "guide_r2_stack", "guide_band"):  # at 12,288, 387 of its 3,627 rows (193 composed) pass the limit and Halo drops them; the longest is 17,539 (orchestrator, 9 Dec)
    LONGEST = 20480
SYSTEM = "Here is a guide to FORM.\n\n" + (GIVEN / "guide.md").read_text()
GUIDE_TOKENS = 5329  # measured with the gpt-oss-20b tokenizer on SYSTEM, 9 December
CHARS_PER_TOKEN = 3.5  # for the task and a repair's first answer, which have no token count in the rows (estimate)


def with_guide(row):
    """The row as it was asked: the guide as the system message, then the same turns. ask_tasks.first_messages builds the same prompt."""
    assert row["messages"][0]["role"] == "user", row["id"]
    prompt = sum(len(m.get("content") or "") for m in row["messages"][:-1]) / CHARS_PER_TOKEN
    return row | {"messages": [{"role": "system", "content": SYSTEM}, *row["messages"]], "tokens": row["tokens"] + GUIDE_TOKENS + round(prompt), "answer tokens": row["tokens"]}


def per_task(rows, firsts, repairs, shortest):
    """At most `firsts` first answers and `repairs` repairs per task, the shortest first when `shortest`, never the same program twice."""
    by_task, kept = collections.defaultdict(list), []
    for row in rows:
        by_task[row["id"].rsplit("/", 1)[0]].append(row)
    for task, found in by_task.items():
        found = sorted(found, key=lambda r: r["tokens"]) if shortest else found
        seen, count = set(), collections.Counter()
        for row in found:
            program = hashlib.sha256(row["reference"].encode()).hexdigest()
            if program in seen or count[row["kind"]] >= (firsts if row["kind"] == "first" else repairs):
                continue
            seen.add(program)
            count[row["kind"]] += 1
            kept.append(row)
    return kept


BARE_PRINT = re.compile(r"^\s*Print\s*;", re.M)
NAMED_PRINT = re.compile(r"^\s*Print\s+[^;\s][^;]*;", re.M)
SORT_AFTER_BRACKET = re.compile(r"^\s*(Bracket|B)\b[^;]*;\s*\n\s*\.sort", re.M)


def well_formed(row):
    """Bet 97: the program prints with a bare `Print;` (every expression, as the public references do) and puts Bracket directly before the
    Print, with no .sort between. Rows of a task that has a well-formed right row keep only those (runs/form_guide/print_bracket_gate.py)."""
    program = row["reference"]
    return bool(BARE_PRINT.search(program)) and not NAMED_PRINT.search(program) and not SORT_AFTER_BRACKET.search(program)


def format_filtered(rows):
    by_task = collections.defaultdict(list)
    for row in rows:
        by_task[row["id"].rsplit("/", 1)[0]].append(row)
    kept = [r for found in by_task.values() for r in ([r for r in found if well_formed(r)] or found)]
    print(f"FORMAT bet 97: {sum(map(well_formed, rows))} of {len(rows)} rows well formed; {len(kept)} kept over {len(by_task)} tasks", flush=True)
    return kept


END_LINE = re.compile(r"^[ \t]*\.end\b", re.M | re.I)
BARE = re.compile(r"^[ \t]*Print[ \t]*;[ \t]*$", re.M | re.I)


def print_all(program):
    """A bare `Print;` before `.end` (rule stack, 10 Dec): the checker reads every expression of the reference, and adding it broke none of
    4,089 right drill answers nor any right public answer of either model (runs/form_guide/results/rule_recheck, scratch fix_gdrill report)."""
    if BARE.search(program):
        return program
    m = END_LINE.search(program)
    body, tail = (program[:m.start()], program[m.start():]) if m else (program.rstrip() + "\n", ".end\n")
    return body.rstrip() + "\nPrint;\n" + tail


def print_all_row(row):
    """The row with its last answer's FORM program (the last ```form block) ending in a bare Print; the reference field too, if present."""
    row = dict(row)
    messages = [dict(m) for m in row["messages"]]
    content = messages[-1].get("content") or ""
    blocks = list(re.finditer(r"```(?:form)?\n(.*?)```", content, re.S))
    if blocks:
        b = blocks[-1]
        messages[-1]["content"] = content[:b.start(1)] + print_all(b.group(1)) + content[b.end(1):]
    row["messages"] = messages
    if row.get("reference"):
        row["reference"] = print_all(row["reference"])
    return row


FIX_ARMS = ("guide_r2_stack", "guide_band")  # rule stack of 10 Dec: repaired rows and a bare Print; in every FORM row


def form_rows():
    rows = _form_rows()
    if ARM in FIX_ARMS:
        lines = lambda path: [json.loads(l) for l in path.read_text().splitlines()]
        fix = [r for pattern in ("rows_fix_gdrill*.jsonl", "rows_fix_gsolve*.jsonl") for path in sorted(first_round.SHARED.glob(pattern)) for r in lines(path)]
        have = {hashlib.sha256(r["reference"].encode()).hexdigest() for r in rows}
        fix = [r for r in per_task(fix, 2, 0, True) if hashlib.sha256(r.get("reference", "").encode()).hexdigest() not in have]  # at most 2 per task
        rows = [print_all_row(r) for r in rows + fix]
        print(f"FIX rows: {len(fix)} rule-repaired or new rows added; every FORM program ends in a bare Print;", flush=True)
    return rows


def _form_rows():
    """The FORM rows of the arm. With rows_solve_guide_* (job form_rows_guide: tasks with 1 right try, answers that speak of the guide kept, every
    distinct right answer), the arm chooses from those when they give at least 10% more rows than rows_solve_*; the old rows otherwise."""
    lines = lambda path: [json.loads(l) for l in path.read_text().splitlines()]
    files = lambda *patterns: [r for pattern in patterns for path in sorted(first_round.SHARED.glob(pattern)) for r in lines(path)]
    old, new = files("rows_solve_[0-9]*.jsonl"), files("rows_solve_guide_*.jsonl")
    guide_rows = len(per_task(new, 4, 2, False)) >= 1.1 * len(old)
    print(f"RULE the rebuilt guide rows give at least 10% more rows than rows_solve_*: {'holds' if guide_rows else 'FAILS'}, {len(per_task(new, 4, 2, False))} against {len(old)}", flush=True)
    solve = new if guide_rows else old
    extra = files("rows_more_*.jsonl", "rows_teach_*.jsonl", "rows_120b_*.jsonl", "rows_search_*.jsonl")  # extra tries, teacher hints, gpt-oss-120b, the search agent (bets 21 to 23)
    if ARM == "guide_all":
        return per_task(solve, 4, 2, False)
    if ARM == "guide_declfix":  # 10 Dec (coordinator's push on the 31.6% undeclared-variable class): guide_short's rows plus the untrained model's
        # guided first answers to the training tasks repaired by the four rules (fix_rows.py on gmore try 8: decl alone takes them 9.04% to 16.44%,
        # 885 fixed, 0 broken; runs/form_guide/results/decl_train/decl_only.json, measured), one per task the base rows do not cover. One change.
        base = per_task(solve + files("rows_low.jsonl"), 1, 0, True)
        have = {r["id"].rsplit("/", 1)[0] for r in base} | {r["id"] for r in base}
        # 10 Dec 11:35: plus the research lane's habit rows (row 179, rows_habit.jsonl: training tries rewritten by all six habit rules and checked
        # against the reference) when the file has landed; the count is printed below.
        habit = files("rows_habit.jsonl")
        print(f"HABIT ROWS {len(habit)}", flush=True)
        fix = [r for r in per_task(files("rows_fix_gmore.jsonl") + habit, 1, 0, True) if r["id"] not in have and r["id"].rsplit("/", 1)[0] not in have]
        if not fix:
            sys.exit("NO ROWS of the repaired answers (rows_fix_gmore.jsonl)")
        print(f"DECLFIX {len(fix)} repaired rows on tasks the base rows lack, added to {len(base)} rows", flush=True)
        return base + [r | {"on_top": True} for r in fix]
    if ARM == "guide_selfcheck":  # 11 Dec (FORM agent): guide_short's rows plus repairs folded into one answer with FORM's message as the model's own check (selfcheck_rows.py)
        check = files("rows_selfcheck.jsonl")
        if not check:
            sys.exit("NO ROWS of the self-check (rows_selfcheck.jsonl)")
        print(f"SELFCHECK {len(check)} self-check rows added to guide_short's rows", flush=True)
        return per_task(solve + files("rows_low.jsonl"), 1, 0, True) + check
    if ARM == "guide_slipfix":  # 11 Dec (FORM agent): guide_short's rows plus slip-and-fix rows (slipfix/slipfix_rows.py): a mutated draft FORM refuses, the model's own check, the right program
        slip = files("rows_slipfix.jsonl")
        if not slip:
            sys.exit("NO ROWS of the slip-and-fix drafts (rows_slipfix.jsonl)")
        print(f"SLIPFIX {len(slip)} slip-and-fix rows added to guide_short's rows", flush=True)
        return per_task(solve + files("rows_low.jsonl"), 1, 0, True) + slip
    if ARM == "guide_stack_v1":  # 11 Dec (FORM agent, bigger idea 08:10): guide_short's rows + slip-and-fix rows + teacher-hinted rows on tasks gpt-oss never solved
        # (rows_teach_*: Glimmer's programs as hints, gteach; rows_gdteach*: DeepSeek-V4-Flash's programs, gdteach), one teacher row per task the base lacks
        base = per_task(solve + files("rows_low.jsonl"), 1, 0, True)
        slip = files("rows_slipfix.jsonl")
        have = {r["id"].rsplit("/", 1)[0] for r in base} | {r["id"] for r in base}
        teach = [r for r in per_task(files("rows_teach_*.jsonl", "rows_gdteach*_*.jsonl"), 1, 0, True) if r["id"].rsplit("/", 1)[0] not in have and r["id"] not in have]
        if not slip or not teach:
            sys.exit(f"NO ROWS for the stack: {len(slip)} slip-and-fix, {len(teach)} teacher rows")
        print(f"STACK {len(base)} base, {len(slip)} slip-and-fix, {len(teach)} teacher rows on new tasks", flush=True)
        return base + slip + [r | {"on_top": True} for r in teach]
    if ARM == "guide_demo":  # bet 170 (runs/research/HANDOFF_form_demo_sft.md): guide_short's rows plus executor-verified demonstrations, one change
        demo = files("rows_demo.jsonl")
        if not demo:
            sys.exit("NO ROWS of the demonstrations (rows_demo.jsonl)")
        print(f"DEMO {len(demo)} demonstration rows added to guide_short's rows", flush=True)
        return per_task(solve + files("rows_low.jsonl"), 1, 0, True) + demo
    if ARM in CONCISE_ARMS:  # efficiency lane, 11 Dec (runs/why/form_train_guide_cstack.md): guide_short's 1,530 tasks, reasoning cut after the first whole draft of the program
        keep = set(json.loads((first_round.SHARED / "guide_short_tasks.json").read_text()))  # (runs/efficiency/concise_rows.py); cstack also pools the entry's own right tries (rows_gsolve)
        pool = files("ctail/ctail_rows_solve_guide_*.jsonl", "ctail/ctail_rows_low.jsonl", *(("ctail/ctail_rows_gsolve_*.jsonl",) if ARM in ("guide_cstack", "guide_cstack_teach") else ()))
        if ARM == "guide_cstack_teach":  # FORM lane, 11 Dec (runs/why/form_train_guide_cstack_teach.md): cstack's rows plus gpt-oss's own answers on tasks it never solved alone, written
            # with Glimmer's right program as a hint (gteach, rows_teach_*; the hint is not in the row), cut after the first whole draft as cstack's rows are
            from concise_rows import cut_row
            base = [r for r in per_task(pool, 1, 0, True) if r["id"].rsplit("/", 1)[0] in keep]
            have = {r["id"].rsplit("/", 1)[0] for r in base}
            teach = [cut_row(r)[0] for r in per_task(files("rows_teach_*.jsonl"), 1, 0, True) if r["id"].rsplit("/", 1)[0] not in have]
            if not teach:
                sys.exit("NO ROWS of the Glimmer-taught answers (rows_teach_*.jsonl)")
            print(f"CSTACK_TEACH {len(base)} concise rows, {len(teach)} taught rows on new tasks", flush=True)
            return base + teach
        if ARM == "guide_cstack2":  # round 2: also guide_cstack_epoch2's own tries on the same tasks (guide_score.py csolve), cut the same way
            from concise_rows import cut_row
            pool += [cut_row(r)[0] for r in files("ctail/ctail_rows_gsolve_*.jsonl", "rows_csolve_guide_cstack_epoch2.jsonl")]
        return [r for r in per_task(pool, 1, 0, True) if r["id"].rsplit("/", 1)[0] in keep]
    if ARM in ("guide_short", "guide_wide"):  # Munkhbat et al.: the shortest right answer of all tries, low-effort tries pooled (form_solve_low), one row per task
        return per_task(solve + files("rows_low.jsonl"), 1, 0, True)
    if ARM == "guide_more":
        if not extra:
            sys.exit("NO ROWS of the extra sources (rows_more_*, rows_teach_*, rows_120b_*, rows_search_*)")
        return per_task(solve + extra, 4, 2, False)  # the solve's rows first, then the extra ones fill tasks that had fewer than 4
    best = (first_round.SHARED / "guide_best").read_text().split()[0]
    second = files("rows_gsolve_*.jsonl")
    if ARM == "guide_band":  # replaces bet 136 (plan/lanes/form_training.md, 10 Dec): rejection-sampled SFT that oversamples the tasks the model solves only sometimes
        if not second:
            sys.exit("NO ROWS of the second solve (rows_gsolve_*.jsonl)")
        right = collections.Counter()
        for r in files("tries_gsolve_*.jsonl"):
            if r.get("attempt", 0) == 0 and r["right"]:
                right[r["id"]] += 1
        band = {t for t, c in right.items() if 1 <= c <= 4}
        base = per_task(second + solve + files("rows_low.jsonl"), 1, 0, True)
        firsts = [r for r in second if r["kind"] == "first" and r["id"].rsplit("/", 1)[0] in band]
        more = per_task(firsts, 3, 0, True)
        have = {hashlib.sha256(r["reference"].encode()).hexdigest() for r in base}
        more = [r for r in more if hashlib.sha256(r["reference"].encode()).hexdigest() not in have]
        print(f"BAND {len(band)} tasks right 1 to 4 times in 8 on tries_gsolve; {len(base)} rows, one per task, plus {len(more)} more distinct right first answers of band tasks", flush=True)
        return base + more
    if ARM == "guide_r2_stack":  # the stacked round 2 (plan/lanes/form.md 01:56): second solve with rule fix, drill rows (bet 93), teacher-hint rows, format filter (bet 97)
        drill = files("rows_gdrill_*.jsonl", "rows_gdbase_*.jsonl", "rows_gdbasev*_*.jsonl")  # gdsolve leaves rows_gdrill_<k>, gdbase rows_gdbase_<k>
        if not second or not drill:
            sys.exit(f"NO ROWS for the stack: {len(second)} of the second solve, {len(drill)} of the drill")
        return per_task(format_filtered(second + drill + extra + solve + files("rows_low.jsonl")), 1, 0, True)
    if not second:
        sys.exit("NO ROWS of the second solve (rows_gsolve_*.jsonl)")
    short = best.startswith("guide_short")
    return per_task(second + extra + solve + (files("rows_low.jsonl") if short else []), *((1, 0, True) if short else (4, 2, False)))  # the newer model's answers first


def prepare():
    """first_round.prepare with the guide in every row, a longer limit and the sizing by the whole row."""
    if (OUT / "config.json").exists():
        return json.loads((OUT / "config.json").read_text())
    speed = json.loads((first_round.SHARED / "attention.json").read_text())
    form = form_rows()
    from twins import twins, mark
    never = json.loads((GIVEN / "never.json").read_text())
    # 11 Dec (FORM agent, measured): guide_band (1,958 drill rows) and guide_demo (210 demo rows) both stopped here at 20:12 and 19:59 on 10 Dec with
    # "its task is not one of the packed training tasks": never.json lists only the packed training tasks, not the drill and demo tasks made later.
    # Their tasks get a mark from their own reference program (the drill task files in /shared, else the row's checked program), so twins still
    # refuses any of them whose reference has the shape of a test program.
    known = {t["id"]: t["reference"] for path in sorted(first_round.SHARED.glob("drill_train*.jsonl")) for t in map(json.loads, path.read_text().splitlines()) if t.get("reference")}
    added = collections.Counter()
    for r in form:
        task = r["id"].rsplit("/", 1)[0]
        if task not in never["tasks"]:
            packed = task.split("/", 1)[-1]  # habit rows are named habit/<packed task id>/<k> (guide_declfix stopped on 863 of them, 10 Dec 12:07)
            never["tasks"][task] = never["tasks"][packed] if packed in never["tasks"] else mark(known.get(task) or r["reference"])
            added["packed task" if packed in never["tasks"] else "task file" if task in known else "row program"] += 1
    if added:
        print(f"TWIN MARKS added for tasks made after packing: {dict(added)}", flush=True)
    if found := twins(form, never):
        sys.exit(f"TWIN OF A TEST TASK in the training rows, not started: {len(found)} rows, the first ones {found[:3]}")
    form = [with_guide(r) for r in form]
    if (longer := sum(r["tokens"] > LONGEST - 64 for r in form)):
        print(f"LONG ROWS: {longer} of {len(form)} rows may pass {LONGEST} tokens with the guide; Halo drops those", flush=True)
    replay = [json.loads(l) for l in (first_round.SHARED / "replay.jsonl").read_text().splitlines()]
    if ARM in CONCISE_ARMS:  # the same tasks and replay rows as guide_short, so only the answers' lengths change
        rows = form + replay
    elif ARM in ("guide_wide", "guide_r2_stack", "guide_band"):  # guide_short capped built at the 765 composed tasks; 3,151 built tasks had a right answer (runs/why/form_train_guide_wide.md)
        room = speed["tokens per second"] * 3600 * HOURS / EPOCHS - sum(r["tokens"] for r in replay)
        form = sorted(form, key=lambda r: random.Random(r["id"]).random())
        while form and sum(r["tokens"] for r in form) > room:
            form.pop()
        rows = form + replay
    else:
        demo = [r for r in form if r.get("set") == "demo" or r.get("on_top")]  # first_round.choose keeps only built, composed and invented rows; bet 170's demonstrations ride on top
        rows = first_round.choose([r for r in form if not (r.get("set") == "demo" or r.get("on_top"))], replay, "mix", speed["tokens per second"] * 3600 * HOURS / EPOCHS) + demo
    random.Random(0).shuffle(rows)
    (OUT / "rows.jsonl").write_text("".join(json.dumps({"messages": r["messages"]}) + "\n" for r in rows))
    count = lambda key: {str(v): sum(str(r.get(key)) == v for r in rows) for v in sorted({str(r.get(key)) for r in rows})}
    fr = [r for r in rows if "answer tokens" in r]
    report = {"arm": ARM, "rows": len(rows), "FORM rows": len(fr), "tokens with the guide": sum(r["tokens"] for r in rows), "mean answer tokens of the FORM rows": round(sum(r["answer tokens"] for r in fr) / max(1, len(fr))),
              "by set": count("set"), "by kind": count("kind"), "sha256 of the rows": hashlib.sha256((OUT / "rows.jsonl").read_bytes()).hexdigest()}
    (OUT / "rows_report.json").write_text(json.dumps(report, indent=1))
    print("ROWS", json.dumps(report), flush=True)
    import yaml
    config = yaml.safe_load((GIVEN / "first_round.yaml").read_text()) | speed["config"]
    if (OUT / "checkpointing").exists():
        config["gradient_checkpointing"] = True  # the run without it ran out of memory on these longer rows
    steps = max(1, round(first_round.SAVE_EVERY_S / (speed["seconds per step"] * report["tokens with the guide"] / max(1, sum(r["tokens"] - GUIDE_TOKENS * ("answer tokens" in r) for r in rows)))))
    config |= {"dataset": [str(OUT / "rows.jsonl")], "output_dir": str(first_round.RUN), "num_train_epochs": float(EPOCHS), "max_length": LONGEST,
               "save_strategy": "steps", "save_steps": steps, "save_total_limit": 2} | first_round.MORE.get("config", {})
    epoch = math.ceil(len(rows) * (1 - config["test_size"]) / (config["per_device_train_batch_size"] * config["gradient_accumulation_steps"]))
    config["save_steps"] = max(1, round(epoch / max(1, round(epoch / config["save_steps"]))))  # a checkpoint at about every end of an epoch, as in extra_arm.py
    (OUT / "config.json").write_text(json.dumps(config, indent=1))
    return config


KEEP_EPOCHS, NEAR = (1, 2), 0.04  # teardown (d): epochs 1, 2 and 3 are scored; NEAR as in form_extra/extra_arm.py, from which keep_epochs is copied


def keep_epochs():
    """Link the first checkpoint at the end of epochs 1 and 2 into /shared/models/<arm>_epoch<n>. Links survive when Halo deletes the checkpoint."""
    for path in sorted(first_round.RUN.glob("checkpoint-*/trainer_state.json"), key=lambda p: int(p.parent.name.split("-")[1])):
        try:
            epoch = json.loads(path.read_text())["epoch"]
            for wanted in KEEP_EPOCHS:
                target = first_round.SHARED / "models" / f"{ARM}_epoch{wanted}"
                if target.exists() or not wanted - NEAR <= epoch < wanted + 0.5 or time.time() - path.stat().st_mtime < first_round.MORE.get("settle", 20):
                    continue
                part = target.with_name(target.name + ".part")
                shutil.rmtree(part, ignore_errors=True)
                part.mkdir(parents=True)
                for file in path.parent.iterdir():
                    if file.is_file() and file.suffix in (".json", ".jinja", ".safetensors", ".model", ".txt") and file.name != "trainer_state.json":
                        os.link(file, part / file.name)
                part.rename(target)
                print(f"KEPT {target.name}: {path.parent.name}, epoch {epoch:.2f}", flush=True)
        except (OSError, ValueError) as error:
            print(f"a checkpoint could not be read or linked, next look in some seconds: {type(error).__name__}: {error}", flush=True)


def watch(stop):
    while not stop.wait(first_round.MORE.get("look every", 10)):
        keep_epochs()


def out_of_memory():
    log = OUT / "train.log"
    return log.exists() and "CUDA out of memory" in log.read_text(errors="replace")[-200000:]


if __name__ == "__main__":
    if ARM not in ARMS:
        sys.exit(f"{ARM} is not one of {ARMS}")
    if first_round.MIX != ARM:
        sys.exit("first_round.MIX must be the arm")
    first_round.prepare = prepare
    os.killpg = lambda pid, _: kill_tree(pid)  # as in extra_arm.py: the worker has a session of its own
    if not (first_round.SHARED / "models" / ARM / "config.json").exists():
        stop = threading.Event()
        threading.Thread(target=watch, args=(stop,), daemon=True).start()
        try:
            first_round.train()
        except SystemExit as stopped:
            if stopped.code == first_round.PAUSED or not out_of_memory() or (OUT / "checkpointing").exists():
                raise
            print("OUT OF MEMORY without activation checkpointing; again from the newest checkpoint with it", flush=True)
            (OUT / "checkpointing").touch()
            (OUT / "config.json").unlink()
            (OUT / "train.log").rename(OUT / "train_out_of_memory.log")
            first_round.train()
        stop.set()
        keep_epochs()
        if missing := [n for n in KEEP_EPOCHS if not (first_round.SHARED / "models" / f"{ARM}_epoch{n}").exists()]:
            print(f"MISSING: no checkpoint was kept for epoch {missing}", flush=True)
        first_round.finish()
