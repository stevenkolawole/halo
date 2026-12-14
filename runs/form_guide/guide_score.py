"""FORM scores and solving with the long guide in the prompt, inside the vLLM image. Usage: guide_score.py <input folder> <output folder> <job>
It runs from the folder in/form beside job.py and uses the same scripts, tasks and checker. Reasons and rules: runs/why/form_gscore_untrained.md

  gscore_untrained      gpt-oss-20b as released, on the 500 reserved tasks, 3 tries, with the guide: the baseline of the guide arms
  gscore_<arm>          a trained guide arm on the same tasks in the same way
  gscore_<model>_low    the same at reasoning effort low (untrained or an arm): the token half of the goal
  gfinal_<arm>          a trained guide arm once on the 727 public tasks with the guide. Needs /shared/form_gfinal_<arm>_allowed, which a person writes
  gmore_<k>of<n>_<set>  16 more tries (8 to 23) of the untrained model with the guide on one source of the training tasks: rows_more_<set>_<k>.jsonl
  gscore120b_reserved   gpt-oss-120b as released on the 500 reserved tasks, 3 tries, with the guide: the teacher's bound
  gsolve_<k>of<n>       the best round-1 guide arm (named in /shared/guide_best) solves part k of n of the training tasks again, 8 tries with the guide,
                        and leaves rows_gsolve_<k>.jsonl for the round-2 training

After each reserved score it looks whether the untrained baseline and both round-1 arms are scored. If so, and the better arm beats the baseline by
more than RULE_POINTS at one attempt, it writes /shared/guide_best, which starts round 2. The rule was written before any guide arm was trained.
"""
import collections, hashlib, json, os, re, subprocess, sys, time
from pathlib import Path

GIVEN, OUT, JOB = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
CODE, TASKS = GIVEN / "runs/form_data/code", GIVEN / "tasks"
SHARED = Path(os.environ.get("FORM_SHARED", "/shared"))
PUBLIC = GIVEN / "runs/form_test/tasks.jsonl"
CPUS = str(min(16, max(2, (os.cpu_count() or 4) // 12)))
MORE = json.loads(os.environ.get("FORM_REHEARSAL", "{}"))
ROUND_ONE, RULE_POINTS = ("guide_all", "guide_short"), 0.04
SCORES = SHARED / "guide_scores"


def lines(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines()]


def step_command(script, arguments, name, server=None):
    """The command of one step. With FORM_SERVER (a server that runs already on this machine, as bundle.py starts one) ask_tasks.py asks that server and loads no model."""
    server = server or os.environ.get("FORM_SERVER")
    use = ["--server", server] if server and script == "ask_tasks.py" and "--server" not in map(str, arguments) else []
    return [sys.executable, str(CODE / script), *map(str, arguments), *use, "--out", str(OUT / name), "--pause", str(OUT / "pause"), *MORE.get("all", []), *MORE.get(script, [])]


def step(name, script, *arguments):
    """Run one script into OUT/name, once; a finished step is skipped after a restart."""
    if (OUT / name / "finished").exists():
        return
    (OUT / name).mkdir(parents=True, exist_ok=True)
    print(f"STEP {name}", flush=True)
    code = subprocess.run(step_command(script, arguments, name)).returncode
    if code:
        print(f"STEP {name} ended with {code}", flush=True)
        sys.exit(code)
    (OUT / name / "finished").touch()


def leave(name, text):
    SHARED.mkdir(exist_ok=True)
    (SHARED / f"{name}.part").write_text(text)
    (SHARED / f"{name}.part").rename(SHARED / name)


def same_checker():
    now, then = hashlib.sha256((GIVEN / "runs/form_test/code/check_program.py").read_bytes()).hexdigest(), (SHARED / "checker.sha256").read_text().strip()
    if now != then:
        sys.exit(f"RULE the checker is the one that the other jobs used: FAILS, {now} here, {then} in {SHARED / 'checker.sha256'}")


def summary(name):
    """The scores of one step, and the mean length of the first answers, which is the token half of the goal."""
    report, tries = json.loads((OUT / name / "report.json").read_text()), lines(OUT / name / "tries.jsonl")
    first = [r for r in tries if r["attempt"] == 0]
    return {"one attempt": report["all"]["one attempt"], "after FORM's message": report["all"]["with FORM's message and a second attempt"],
            "by set": {k[4:]: round(v["one attempt"], 4) for k, v in report.items() if k.startswith("set ")},
            "first answers": len(first), "mean tokens of a first answer": round(sum(r["tokens"] for r in first) / max(1, len(first))),
            "mean tokens of a right first answer": round(sum(r["tokens"] for r in first if r["right"]) / max(1, sum(r["right"] for r in first)))}


EPOCH_TIE = 0.015  # teardown (d): an earlier epoch within 1.5 points of a later one is preferred


def best_epoch(arm, got):
    """The arm's best scored model of epochs 1, 2 and 3 (the end), the earlier one when within EPOCH_TIE; None until all three are scored."""
    names = [f"{arm}_epoch1", f"{arm}_epoch2", arm]
    if not all(n in got for n in names):
        return None
    top = max(got[n]["one attempt"] for n in names)
    return next(n for n in names if got[n]["one attempt"] >= top - EPOCH_TIE)


def choose():
    """Write /shared/guide_best when the baseline and the three epochs of both round-1 arms are scored and the better arm passes the rule."""
    got = {p.stem: json.loads(p.read_text()) for p in SCORES.glob("*.json")}
    if (SHARED / "guide_best").exists() or "untrained" not in got:
        return
    chosen = [best_epoch(arm, got) for arm in ROUND_ONE]
    if None in chosen:
        return
    best = max(chosen, key=lambda name: got[name]["one attempt"])
    gain = got[best]["one attempt"] - got["untrained"]["one attempt"]
    print(f"RULE round 2 starts when the better guide arm beats the untrained model by more than {RULE_POINTS:.0%}: {'holds' if gain > RULE_POINTS else 'FAILS'}, {best} {gain:+.1%}", flush=True)
    if gain > RULE_POINTS:
        leave("guide_best", f"{best} {gain:+.4f}\n")


GLIMMER = "/hf/hub/models--meta-models--Muse-Glimmer-30B/snapshots/1297fd7dfeac4598948a5d15886968435c81c2b7"
OTHER_FAMILIES = {"mistral": ("ministral-3-8b", "mistralai/Ministral-3-8B-Instruct-2512-BF16"), "gemma": ("gemma-4-12b", "google/gemma-4-12B-it")}  # runs/why/<model>_plan.md
BASELINES = ("untrained", "glimmer_untrained", "mistral_untrained", "gemma_untrained")  # released weights: scoring them on the public tasks selects nothing


def score(model, on):
    tasks = {"gscore": SHARED / "reserved.jsonl", "gfinal": PUBLIC, "ginvented": SHARED / "reserved_invented.jsonl", "gdrill": SHARED / "drill_dev300.jsonl", "gdrill4": SHARED / "drill_dev_v4.jsonl"}[on]  # gdrill4: drill v4 dev (dollar incl. termsin_, tutorial; 11 Dec)  # ginvented: 180 model-written tasks, 132 short (FORM lane, 10 Dec)
    if on == "gfinal" and model not in BASELINES and not (SHARED / f"form_gfinal_{model}_allowed").exists():  # untrained baselines need no gate, as out/form_untrained
        sys.exit(f"NOT ALLOWED: /shared/form_gfinal_{model}_allowed is missing; each model sees the public test once, on a person's word")
    guide = "long2" if model.endswith("_g2") else "long3" if model.endswith("_g3") else "long4" if model.endswith("_g4") else "long"  # _g4: the long guide plus a termsin_ line (11 Dec, research row 214)  # <model>_g2: the long guide with the Print and Bracket lines of bet 97 (guides/long2_guide.md); _g3: the long guide with lines for the errors FORM reports most often (guides/long3_guide.md, critic bet, 10 Dec)
    model = model.removesuffix("_g2").removesuffix("_g3").removesuffix("_g4")
    model, _, temp = model.partition("_temp")  # <model>_temp07: temperature 0.7 at sampling, equal to the unembedding scaled by 1/0.7 in the weights
    if temp:
        os.environ["FORM_TEMPERATURE"] = str(int(temp) / 10)
    label = model + (f"_temp{temp}" if temp else "") + {"long2": "_g2", "long3": "_g3", "long4": "_g4"}.get(guide, "")
    base, _, end_bias = model.partition("_endb")  # <model>_endb<x>: <|end|> logit raised by x, "05" = 0.5 (bet 83, runs/why/form_gscore_guide_short_epoch2_endb1.md)
    if end_bias:
        os.environ["FORM_END_BIAS"] = str(float(end_bias) / 10 if end_bias.startswith("0") else float(end_bias))
        model_for_weights = base
    else:
        model_for_weights = model
    weights = model_for_weights.removesuffix("_low")  # <model>_low: the same model at reasoning effort low, for the token half of the goal (runs/why/form_gscore_untrained_low.md)
    if weights != model_for_weights:
        os.environ["FORM_EFFORT"] = "low"
    path = () if weights == "untrained" else ("--path", SHARED / "models" / weights)
    if weights.startswith("glimmer_") or weights.endswith("_glimmer"):  # pair_glimmer and other <arm>_glimmer names are Glimmer too (11 Dec); ft-meta FORM: Muse Glimmer 30B, released (glimmer_untrained) or trained (/shared/models/glimmer_<arm>)
        path = ("--model", "muse-glimmer-30b", "--path", GLIMMER if weights == "glimmer_untrained" else SHARED / "models" / weights)
    for prefix, (served, released) in OTHER_FAMILIES.items():  # ft-mistral and ft-gemma: <family>_untrained or a trained /shared/models/<family>_<arm>
        if weights.startswith(prefix + "_"):
            path = ("--model", served, "--path", released if weights == prefix + "_untrained" else SHARED / "models" / weights)
    step(on, "ask_tasks.py", "--tasks", tasks, "--guide", guide, "--tries", 3, "--concurrency", 512, "--checkers", CPUS, *path)
    got = summary(on) | {"model": label, "on": str(tasks), "guide": guide}
    print(f"SCORE {label} {on} with the guide: " + json.dumps(got), flush=True)
    if on == "gscore":
        SCORES.mkdir(parents=True, exist_ok=True)
        (SCORES / f"{label}.json.part").write_text(json.dumps(got, indent=1))
        (SCORES / f"{label}.json.part").rename(SCORES / f"{label}.json")
        choose()
    else:
        (OUT / "final.json").write_text(json.dumps(got, indent=1))


def never_with(tasks):
    """never.json with the tasks of `tasks` added as training tasks (the drill tasks are made here and were not packed; twins.py dropped
    every drill row as 'not one of the packed training tasks', 10 Dec). Test-shape marks are unchanged, so a drill row whose program or
    reference has a test program's shape is still dropped."""
    sys.path.insert(0, str(CODE))
    from twins import mark
    never = json.loads((TASKS / "never.json").read_text())
    for t in lines(tasks):
        never["tasks"].setdefault(t["id"], mark(t["reference"]))
    path = OUT / "never_plus.json"
    path.write_text(json.dumps(never))
    return path


def guide_rows(tasks, tries, name, never=None):
    """Rows for the guide arms, built as the papers build them (runs/why/form_rows_guide.md, notes/research/teardown_form.md): a task with 1 right try
    counts, an answer that speaks of the guide is kept (the guide is in the prompt of training and score), and every distinct right first answer
    is kept, the shortest of each program shape, so that the arm chooses later. The overlap checks of heldout/check_training.py are unchanged."""
    run = lambda *a: subprocess.run([sys.executable, *map(str, a)], check=True)
    work = OUT / f"rows_{name}"
    work.mkdir(parents=True, exist_ok=True)
    run(CODE / "training_rows.py", "--tasks", tasks, "--tries", tries, "--checkers", CPUS, "--out", work / "all.jsonl", "--fewest-right", 1, "--keep-guide", "--per-task", 8, "--repairs-per-task", 4)
    run(GIVEN / "check_guide_rows.py", GIVEN, work / "all.jsonl", work / "checked.jsonl")
    run(CODE / "twins.py", work / "checked.jsonl", never or TASKS / "never.json", work / "rows.jsonl")
    return (work / "rows.jsonl").read_text()


def right_tries(tries_files):
    """Task id -> how many of its tries were right (after a repair too), and task id -> tries."""
    right, tried = {}, {}
    for path in tries_files:
        for r in lines(path):
            tried.setdefault(r["id"], set()).add(r["try"])
            if r["right"]:
                right.setdefault(r["id"], set()).add(r["try"])
    return {t: len(right.get(t, ())) for t in tried}


def growsguide(rows_only=False):
    """Job form_rows_guide on 1 card, after the 7 solve shards. The queue's command first copies out/form_solve_<k>of7/solve/tries.jsonl to
    /shared/tries_solve_<k>.jsonl. Leaves rows_solve_guide_<k>.jsonl and rows_guide_done (the guide arms wait for it), hard_tasks.jsonl (0 or 1
    right of 8, for the 120b job), then 4 tries at reasoning effort low on every task with a right try (form_solve_low, Munkhbat et al.),
    rows_low.jsonl and rows_low_done (guide_short waits for it)."""
    tasks = SHARED / "described.jsonl"
    files = sorted(SHARED.glob("tries_solve_*.jsonl"))
    if len(files) != 7:
        sys.exit(f"NOT READY: {len(files)} of 7 tries files of the solve in /shared")
    if not (SHARED / "rows_guide_done").exists():
        for path in files:
            k = path.stem.rsplit("_", 1)[1]
            fixed = SHARED / f"tries_solvefix_{k}.jsonl"  # the rule-fixed first answers in place (fixed_tries.py; orchestrator, 9 Dec)
            leave(f"rows_solve_guide_{k}.jsonl", guide_rows(tasks, fixed if fixed.exists() else path, f"solve_{k}"))
        counts = right_tries(files)
        sets = {t["id"]: t["set"] for t in lines(tasks)}
        report = {"tasks tried": len(counts), **{f"tasks with {n} right of 8": {s: sum(c == n and sets[t] == s for t, c in counts.items()) for s in ("built", "composed")} for n in (0, 1, 2)},
                  "old rows (rows_solve_*)": sum(len(lines(p)) for p in SHARED.glob("rows_solve_[0-9]*.jsonl")),
                  "new rows (rows_solve_guide_*)": sum(len(lines(p)) for p in SHARED.glob("rows_solve_guide_*.jsonl"))}
        leave("hard_tasks.jsonl", "".join(json.dumps(t) + "\n" for t in lines(tasks) if counts.get(t["id"], -1) in (0, 1)))
        leave("rows_guide_report.json", json.dumps(report, indent=1))
        leave("rows_guide_done", "")
        print("GUIDE ROWS " + json.dumps(report), flush=True)
    if rows_only:  # growsrows: the CPU part alone, on the host while the cards are in a speed window (9 December)
        return
    counts = right_tries(files)
    (OUT / "solved.jsonl").write_text("".join(json.dumps(t) + "\n" for t in lines(tasks) if counts.get(t["id"], 0) >= 1))
    os.environ["FORM_EFFORT"] = "low"
    step("low", "ask_tasks.py", "--tasks", OUT / "solved.jsonl", "--guide", "long", "--tries", 4, "--first-try", 100, "--concurrency", 512, "--checkers", CPUS)
    leave("rows_low.jsonl", guide_rows(OUT / "solved.jsonl", OUT / "low/tries.jsonl", "low"))
    leave("rows_low_done", "")
    print("LOW EFFORT TRIES: " + json.dumps(summary("low")), flush=True)


def gscore120b():
    """gpt-oss-120b as released on the 500 reserved tasks, 3 tries with the guide, as gscore_untrained (escalation round 5, 9 December): the teacher's
    one-attempt score bounds what distillation from it can reach. Kept out of SCORES so that choose() never reads it. Tensor parallel over the job's cards."""
    cards = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.split("\n")) - 1
    if cards > 1:
        os.environ["FORM_TENSOR_PARALLEL"] = str(cards)
    step("gscore", "ask_tasks.py", "--tasks", SHARED / "reserved.jsonl", "--model", "gpt-oss-120b", "--guide", "long", "--tries", 3, "--concurrency", 256, "--checkers", CPUS)
    got = summary("gscore") | {"model": "gpt-oss-120b", "on": str(SHARED / "reserved.jsonl"), "guide": "long"}
    print("SCORE gpt-oss-120b gscore with the guide: " + json.dumps(got), flush=True)
    leave("score_120b_reserved.json", json.dumps(got, indent=1))
    leave("tries_120b_reserved.jsonl", (OUT / "gscore/tries.jsonl").read_text())


def gpublic120b():
    """gpt-oss-120b as released on the 727 public tasks, 3 tries with the guide: measurement only (orchestrator under order 12, 10 December), to see what
    share of the tutorial and multi_step sets a stronger model solves. Its answers to the public tasks must never become training rows, so nothing is
    left in /shared but the summary. Needs /shared/form_gfinal_gpt_oss_120b_allowed."""
    if not (SHARED / "form_gfinal_gpt_oss_120b_allowed").exists():
        sys.exit("NOT ALLOWED: /shared/form_gfinal_gpt_oss_120b_allowed is missing")
    cards = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.split("\n")) - 1
    if cards > 1:
        os.environ["FORM_TENSOR_PARALLEL"] = str(cards)
    step("gfinal", "ask_tasks.py", "--tasks", PUBLIC, "--model", "gpt-oss-120b", "--guide", "long", "--tries", 3, "--concurrency", 256, "--checkers", CPUS)
    got = summary("gfinal") | {"model": "gpt-oss-120b", "on": str(PUBLIC), "guide": "long", "use": "measurement only, never training rows"}
    print("SCORE gpt-oss-120b gfinal with the guide: " + json.dumps(got), flush=True)
    leave("score_120b_public.json", json.dumps(got, indent=1))


def g120b(part, parts):
    """gpt-oss-120b, guide, medium effort, 8 tries on the tasks where the 20b had 0 or 1 right of 8 (/shared/hard_tasks.jsonl). Its rows are a
    source of their own (rows_120b_<k>.jsonl). On A100 40 GB cards it needs tensor parallel over the job's cards (runs/why/form_solve120b_hard.md)."""
    cards = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.split("\n")) - 1  # the cards docker gave this container; it sets no CUDA_VISIBLE_DEVICES
    if cards > 1:
        os.environ["FORM_TENSOR_PARALLEL"] = str(cards)
    tasks = SHARED / "hard_tasks.jsonl"
    step("big", "ask_tasks.py", "--tasks", tasks, "--part", part, parts, "--model", "gpt-oss-120b", "--guide", "long", "--tries", 8, "--concurrency", 256, "--checkers", CPUS)
    leave(f"rows_120b_{part}.jsonl", guide_rows(tasks, OUT / "big/tries.jsonl", "big"))
    leave(f"tries_120b_{part}.jsonl", (OUT / "big/tries.jsonl").read_text())
    print(f"120B part {part} of {parts}: " + json.dumps(summary("big")), flush=True)


def tensor_parallel_over_cards():
    """Tensor parallel over the cards docker gave this job (sk-p4d A100 pairs: guide_short_epoch2 in bf16 and Glimmer 30B do not fit one 40 GB card)."""
    cards = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.split("\n")) - 1
    if cards > 1:
        os.environ["FORM_TENSOR_PARALLEL"] = str(cards)


def csolve(model):
    """Efficiency lane round 2 (runs/why/form_csolve_guide_cstack_epoch2.md): <model> solves guide_short's 1,530 training tasks again, 8 tries with the
    long guide, and leaves rows_csolve_<model>.jsonl (gsolve's checks) for the next round of shortest-right rows. guide_best and rows_gsolve_* are untouched."""
    tensor_parallel_over_cards()
    tasks = SHARED / "guide_short_tasks_described.jsonl"
    step("solve", "ask_tasks.py", "--tasks", tasks, "--guide", "long", "--tries", 8, "--concurrency", 1024, "--checkers", CPUS, "--path", SHARED / "models" / model)
    fixed = OUT / "solve/tries_fixed.jsonl"
    if not fixed.exists():
        subprocess.run([sys.executable, str(GIVEN / "runs/form_search/rule_fix.py"), "--tasks", str(tasks), "--tries", str(OUT / "solve/tries.jsonl"),
                        "--out", str(OUT / "rule_fix"), "--workers", CPUS], check=True)
        subprocess.run([sys.executable, str(GIVEN / "fixed_tries.py"), str(OUT / "solve/tries.jsonl"), str(OUT / "rule_fix/fixed.jsonl"), str(fixed) + ".part"], check=True)
        Path(str(fixed) + ".part").rename(fixed)
    leave(f"rows_csolve_{model}.jsonl", guide_rows(tasks, fixed, "csolve"))
    print(f"SOLVED AGAIN by {model}: " + json.dumps(summary("solve")), flush=True)


def gsolve(part, parts):
    """As job.py solve, with the best round-1 guide arm: 8 tries with the guide, then rows that pass the same checks."""
    best = (SHARED / "guide_best").read_text().split()[0]
    tensor_parallel_over_cards()
    tasks = SHARED / "described.jsonl"
    step("solve", "ask_tasks.py", "--tasks", tasks, "--part", part, parts, "--guide", "long", "--tries", 8, "--concurrency", 1024, "--checkers", CPUS, "--path", SHARED / "models" / best)
    # the rule fix, as for the first solve (host_rows_uk_p5.sh): first answers FORM confirms right after the script count as right first answers
    fixed = OUT / "solve/tries_fixed.jsonl"
    if not fixed.exists():
        subprocess.run([sys.executable, str(GIVEN / "runs/form_search/rule_fix.py"), "--tasks", str(tasks), "--tries", str(OUT / "solve/tries.jsonl"),
                        "--out", str(OUT / "rule_fix"), "--workers", CPUS], check=True)
        subprocess.run([sys.executable, str(GIVEN / "fixed_tries.py"), str(OUT / "solve/tries.jsonl"), str(OUT / "rule_fix/fixed.jsonl"), str(fixed) + ".part"], check=True)
        Path(str(fixed) + ".part").rename(fixed)
    leave(f"rows_gsolve_{part}.jsonl", guide_rows(tasks, fixed, "gsolve"))
    leave(f"tries_gsolve_{part}.jsonl", (OUT / "solve/tries.jsonl").read_text())
    print(f"SOLVED AGAIN by {best}: " + json.dumps(summary("solve")), flush=True)


def gpsolve(part, parts, model="pair_gptoss"):
    """Pair round 2 (11 Dec): the round-1 pair model solves again only the band tasks (1 to 7 of 8 right in tries_gsolve_*; 6,939 of 11,974),
    8 tries with the guide, so the next pair round trains on its own right and refused programs. Leaves rows_gpsolve_<k> and tries_gpsolve_<k>."""
    band = SHARED / "described_band_r2.jsonl"
    if not band.exists():
        right, seen = collections.Counter(), set()
        for k in range(7):
            for line in (SHARED / f"tries_gsolve_{k}.jsonl").read_text().splitlines():
                r = json.loads(line)
                if r["attempt"] == 0:
                    seen.add(r["id"]); right[r["id"]] += bool(r["right"])
        keep = {t for t in seen if 1 <= right[t] <= 7}
        rows = [l for l in (SHARED / "described.jsonl").read_text().splitlines() if json.loads(l)["id"] in keep]
        part_file = Path(f"{band}.part{os.getpid()}")
        part_file.write_text("\n".join(rows) + "\n")
        part_file.rename(band)
        print(f"BAND {len(rows)} tasks with 1 to 7 of 8 right", flush=True)
    tensor_parallel_over_cards()
    step("solve", "ask_tasks.py", "--tasks", band, "--part", part, parts, "--guide", "long", "--tries", 8, "--concurrency", 1024, "--checkers", CPUS, "--path", SHARED / "models" / model)
    fixed = OUT / "solve/tries_fixed.jsonl"
    if not fixed.exists():
        subprocess.run([sys.executable, str(GIVEN / "runs/form_search/rule_fix.py"), "--tasks", str(band), "--tries", str(OUT / "solve/tries.jsonl"),
                        "--out", str(OUT / "rule_fix"), "--workers", CPUS], check=True)
        subprocess.run([sys.executable, str(GIVEN / "fixed_tries.py"), str(OUT / "solve/tries.jsonl"), str(OUT / "rule_fix/fixed.jsonl"), str(fixed) + ".part"], check=True)
        Path(str(fixed) + ".part").rename(fixed)
    leave(f"rows_gpsolve_{part}.jsonl", guide_rows(band, fixed, "gpsolve"))
    leave(f"tries_gpsolve_{part}.jsonl", (OUT / "solve/tries.jsonl").read_text())
    print(f"SOLVED AGAIN by {model}: " + json.dumps(summary("solve")), flush=True)


def hole_tasks():
    """The 4,725 training tasks with no right try of 8 in tries_gsolve_*, less the 701 DeepSeek-V4.1-Flash (Nebius) already solved; composed first."""
    hole = SHARED / "described_hole_r2.jsonl"
    if not hole.exists():
        right, seen = collections.Counter(), set()
        for k in range(7):
            for line in (SHARED / f"tries_gsolve_{k}.jsonl").read_text().splitlines():
                r = json.loads(line)
                if r["attempt"] == 0:
                    seen.add(r["id"]); right[r["id"]] += bool(r["right"])
        done = {json.loads(l)["id"] for l in (SHARED / "teacher_programs_deepseek.jsonl").read_text().splitlines()}
        tasks = [json.loads(l) for l in (SHARED / "described.jsonl").read_text().splitlines()]
        keep = sorted((t for t in tasks if t["id"] in seen and right[t["id"]] == 0 and t["id"] not in done),
                      key=lambda t: (t["set"] != "composed", hashlib.sha256(t["id"].encode()).hexdigest()))
        part_file = Path(f"{hole}.part{os.getpid()}")
        part_file.write_text("".join(json.dumps(t) + "\n" for t in keep))
        part_file.rename(hole)
        print(f"HOLE {len(keep)} tasks", flush=True)
    return hole


def gdsv4(part, parts, smoke=False):
    """Bet (11 Dec, FORM): DeepSeek-V4-Flash served on 2 H200s (data parallel 2, expert parallel) solves the hole tasks with the settings that gave
    46.6 right per 100 composed hole tasks on Nebius (runs/form_teach/teacher.py: thinking on, temperature 0.6, 2 repairs after FORM's message,
    the long guide and teacher.py's QUICK line; 26,000 answer tokens here against 32,000 there; V4-Flash weights here, V4.1-Flash-1017 there, whose
    510 GB of fp4 experts do not fit this path). Its right programs feed the gteach rescue ladder (gdteach). The smoke asks the first 100 hole tasks
    (composed first, as Nebius did) and leaves gdsv4_smoke_ok at 35 or more right per 100.
    History: the first smoke cut 498 of 500 answers at the judging cap of 4,096 tokens with thinking off (out/form_gdsv4smoke.failed_cutoff_0803)."""
    hole = hole_tasks()
    quick = SHARED / "described_hole_r2_quick.jsonl"
    if not quick.exists():
        line = ("\n\nFORM will run your program, and you will see its message if it refuses it. So do not work out the result by hand and do not check the syntax "
                "again and again: reply as soon as you have one whole program.")  # teacher.py's QUICK, here at the end of the task
        rows = [json.loads(l) | {"hint": line} for l in hole.read_text().splitlines()]
        Path(f"{quick}.part{os.getpid()}").write_text("".join(json.dumps(r) + "\n" for r in rows)); Path(f"{quick}.part{os.getpid()}").rename(quick)
    first = ["--first", 100] if smoke else ["--part", part, parts]
    step("solve", "ask_tasks.py", "--model", "DeepSeek-V4-Flash-think", "--cards", 2, "--tasks", quick, *first, "--guide", "long", "--tries", 4,
         "--repairs", 2, "--concurrency", 256, "--checkers", CPUS)
    tries = [json.loads(l) for l in (OUT / "solve/tries.jsonl").read_text().splitlines()]
    tasks, programs = {r["id"] for r in tries}, {}
    for r in tries:
        if r["right"] and r["id"] not in programs:
            programs[r["id"]] = r["program"]
    first_try = {r["id"] for r in tries if r["right"] and str(r["try"]) == "0"}
    rate = 100 * len(programs) / max(1, len(tasks))
    print(f"DSV4 {len(programs)} of {len(tasks)} hole tasks right in 4 tries ({rate:.1f} per 100); {100 * len(first_try) / max(1, len(tasks)):.1f} per 100 "
          f"on try 0 with its repairs (the Nebius measure); {len(tries)} answers", flush=True)
    if smoke:
        if 100 * len(first_try) / max(1, len(tasks)) >= 35:
            leave("gdsv4_smoke_ok", f"{rate:.1f}\n")
        return
    leave(f"teacher_programs_dsv4_{part}.jsonl", "".join(json.dumps({"id": i, "program": p}) + "\n" for i, p in programs.items()))
    leave(f"tries_gdsv4_{part}.jsonl", (OUT / "solve/tries.jsonl").read_text())


GLIMMER_ARGS = ("--model", "muse-glimmer-30b", "--path", GLIMMER)


def glsolve(part, parts):
    """Bet 99 (ft-meta FORM): untrained Muse Glimmer 30B with the guide solves the training tasks 4 times, as gsolve does for gpt-oss, so that
    Glimmer trains on its own verified right answers (notes/research/batch_22_glimmer_posttrain_whitecircle.md: foreign reasoning cost
    Learn2Zinc 6 points). Leaves rows_glsolve_<k>.jsonl and tries_glsolve_<k>.jsonl; the rows carry the reasoning as `thinking`."""
    tensor_parallel_over_cards()
    tasks = SHARED / "described.jsonl"
    step("solve", "ask_tasks.py", "--tasks", tasks, "--part", part, parts, "--guide", "long", "--tries", 4, "--concurrency", 512, "--checkers", CPUS, *GLIMMER_ARGS)
    fixed = OUT / "solve/tries_fixed.jsonl"
    if not fixed.exists():
        subprocess.run([sys.executable, str(GIVEN / "runs/form_search/rule_fix.py"), "--tasks", str(tasks), "--tries", str(OUT / "solve/tries.jsonl"),
                        "--out", str(OUT / "rule_fix"), "--workers", CPUS], check=True)
        subprocess.run([sys.executable, str(GIVEN / "fixed_tries.py"), str(OUT / "solve/tries.jsonl"), str(OUT / "rule_fix/fixed.jsonl"), str(fixed) + ".part"], check=True)
        Path(str(fixed) + ".part").rename(fixed)
    leave(f"rows_glsolve_{part}.jsonl", guide_rows(tasks, fixed, "glsolve"))
    leave(f"tries_glsolve_{part}.jsonl", (OUT / "solve/tries.jsonl").read_text())
    print(f"GLIMMER SOLVED part {part} of {parts}: " + json.dumps(summary("solve")), flush=True)


def glreplay():
    """Bet 99: Glimmer's own answers to the replay prompts (general-ability replay, as replay.jsonl is gpt-oss's own). Leaves glimmer_replay.jsonl."""
    step("replay", "answer_prompts.py", "--prompts", TASKS / "replay_prompts.jsonl", "--concurrency", 512, *GLIMMER_ARGS)
    leave("glimmer_replay.jsonl", (OUT / "replay/rows.jsonl").read_text())
    print(f"GLIMMER REPLAY: {len((OUT / 'replay/rows.jsonl').read_text().splitlines())} rows", flush=True)


def gtutorial(part, parts, smoke=False):
    """Tutorial-style training tasks (plan/lanes/form.md, "Bigger idea" 05:25, 10 Dec): Glimmer 30B writes tasks that pair a statement the public
    tutorial tasks need and our training tasks lack (slots.tutorial_slots: repeat, Discard, AutoDeclare, Tensors, while/goto, Multiply) with one
    of our features. FORM runs every reference (write_tasks.py check 1), and tasks like the public or reserved ones are dropped. Then the untrained
    gpt-oss-20b solves each 8 times with the guide, and its right answers become rows (as gdbase). Every tenth task is held out as a dev set.
    Leaves tutorial_tasks_<k>.jsonl, tutorial_dev_<k>.jsonl, rows_gtut_<k>.jsonl and tries_gtut_<k>.jsonl."""
    count = 40 if smoke else 2400 // int(parts)  # smoke: 40 slots, nothing left in /shared, to read the writer's pass rate and the untrained solve rate first
    reserved = [SHARED / "reserved.jsonl", SHARED / "reserved_invented.jsonl", SHARED / "own.jsonl", *TASKS.glob("reserved_*.jsonl")]
    step("write", "write_tasks.py", "--count", count, "--seed", 20271000 + 10 * int(part), "--tutorial", "--not-like", *[r for r in reserved if r.exists()],
         "--checkers", CPUS, *GLIMMER_ARGS)
    written = [t | {"size": t["set"], "set": "tutorial"} for t in lines(OUT / "write/written.jsonl")]
    train, dev = [t for n, t in enumerate(written) if n % 10], [t for n, t in enumerate(written) if not n % 10]
    if smoke:
        train, dev = written, []
    else:
        leave(f"tutorial_tasks_{part}.jsonl", "".join(json.dumps(t) + "\n" for t in train))
        leave(f"tutorial_dev_{part}.jsonl", "".join(json.dumps(t) + "\n" for t in dev))
    tasks = OUT / "tutorial_train.jsonl"
    tasks.write_text("".join(json.dumps(t) + "\n" for t in train))
    step("solve", "ask_tasks.py", "--tasks", tasks, "--guide", "long", "--tries", 8, "--concurrency", 512, "--checkers", CPUS)
    rows = guide_rows(tasks, OUT / "solve/tries.jsonl", "gtut", never_with(tasks))
    if not smoke:
        leave(f"rows_gtut_{part}.jsonl", rows)
        leave(f"tries_gtut_{part}.jsonl", (OUT / "solve/tries.jsonl").read_text())
    if smoke:  # the full parts wait for this marker: at least 12 of 40 slots written and kept, and the untrained solves 15 to 85% at one attempt
        solved_share = summary("solve")["one attempt"]
        verdict = len(written) >= 12 and 0.15 <= solved_share <= 0.85
        print(f"RULE tutorial smoke: {len(written)} of 40 kept (need 12), untrained one attempt {solved_share:.3f} (need 0.15 to 0.85): {'PASSES' if verdict else 'FAILS'}", flush=True)
        if verdict:
            leave("gtut_smoke_ok", f"{len(written)} {solved_share:.4f}\n")
    print(f"TUTORIAL part {part} of {parts}: {count} asked, {len(written)} written and kept, {len(train)} train, {len(dev)} dev; untrained: " + json.dumps(summary("solve")), flush=True)


WEAK_DRILL = ("tables", "dollar_variables", "coefficient_extraction", "preprocessor_loops")  # the features of drill v2 and v3 train_weak.jsonl


def gdbaseseed(seed):
    """Evergreen backfill for sk-p4d (coordinator, 10 Dec: idle cards 6 and 7): a new drill set from short_drill.py with its own seed, kept to the
    weak features as drill v2 and v3 were, then the untrained model solves it 8 times as gdbasev<N> does. Leaves drill_train_v<seed>_weak.jsonl and
    rows_gdbasev<seed>_0.jsonl, which r2_stack's drill pattern (rows_gdbasev*_*) picks up when it is built."""
    name = f"drill_train_v{seed}_weak.jsonl"
    if not (SHARED / name).exists():
        subprocess.run([sys.executable, str(CODE / "short_drill.py"), str(OUT / "drill"), "--seed", str(seed)], check=True)
        tasks = [t for t in lines(OUT / "drill/train.jsonl") if t["feature"] in WEAK_DRILL]
        for t in tasks:
            t["id"] = f"drill{seed}_" + t["id"].split("_", 1)[-1] if "_" in t["id"] else f"drill{seed}_{t['id']}"
        leave(name, "".join(json.dumps(t) + "\n" for t in tasks))
    gdbase(0, 1, tasks_file=name, label=f"gdbasev{seed}")


def gdbase(part, parts, tasks_file="drill_train_v1.jsonl", label="gdbase"):
    """Bet 93 on sk-p4d: the untrained model with the guide solves the drill tasks 8 times (no checkpoint copy needed; guide_short's own rows came
    from the untrained model's right first answers in the same way). Leaves rows_gdbase_<k>.jsonl and tries_gdbase_<k>.jsonl."""
    tasks = SHARED / tasks_file
    step("solve", "ask_tasks.py", "--tasks", tasks, "--part", part, parts, "--guide", "long", "--tries", 8, "--concurrency", 256, "--checkers", CPUS)
    leave(f"rows_{label}_{part}.jsonl", guide_rows(tasks, OUT / "solve/tries.jsonl", label, never_with(tasks)))
    leave(f"tries_{label}_{part}.jsonl", (OUT / "solve/tries.jsonl").read_text())
    print(f"DRILL SOLVED part {part} of {parts} by the untrained model: " + json.dumps(summary("solve")), flush=True)


def gldrill(part, parts):
    """Glimmer's big bet of 10 Dec (plan/lanes/form.md, rule stack): untrained Glimmer solves the short-feature drill tasks (drill_train_v1.jsonl)
    4 times with the guide; then fix_rows.py repairs its wrong first answers with the four checked rules (bare Print;, #$ dollar form, sparse
    table form, declare and order) and gives every right answer a bare Print;. Leaves tries_gldrill_<k>.jsonl and rows_fix_gldrill_<k>.jsonl."""
    tensor_parallel_over_cards()
    tasks = SHARED / "drill_train_v1.jsonl"
    step("solve", "ask_tasks.py", "--tasks", tasks, "--part", part, parts, "--guide", "long", "--tries", 4, "--concurrency", 512, "--checkers", CPUS, *GLIMMER_ARGS)
    leave(f"tries_gldrill_{part}.jsonl", (OUT / "solve/tries.jsonl").read_text())
    if not (SHARED / f"rows_fix_gldrill_{part}.jsonl").exists():
        subprocess.run([sys.executable, str(GIVEN / "fix_rows.py"), str(GIVEN), str(SHARED), str(OUT / "fix"), f"gldrill_{part}",
                        f"{tasks},{SHARED / 'described.jsonl'}", str(OUT / "solve/tries.jsonl"), "--workers", CPUS], check=True)
    print(f"GLIMMER DRILL part {part} of {parts}: " + json.dumps(summary("solve")), flush=True)


def glcut(part, parts):
    """Bet 151 step 2 (teardown_batch40): untrained Glimmer with the guide solves the reference cuts of tasks no model solved (form_cut_tasks.jsonl,
    written by runs/research/cut_rows.py; the cut's own FORM output is the answer), 8 tries each. Keep rule: 30% or more of cuts land in the
    1-to-7-of-8 band. Leaves tries_glcut_<k>.jsonl, rows_glcut_<k>.jsonl and glcut_band_<k>.json."""
    tensor_parallel_over_cards()
    tasks = SHARED / "form_cut_tasks.jsonl"
    step("solve", "ask_tasks.py", "--tasks", tasks, "--part", part, parts, "--guide", "long", "--tries", 8, "--concurrency", 512, "--checkers", CPUS, *GLIMMER_ARGS)
    right, seen = {}, set()
    for r in lines(OUT / "solve/tries.jsonl"):
        if int(r.get("attempt", 0)) == 0:
            seen.add(r["id"]); right[r["id"]] = right.get(r["id"], 0) + bool(r["right"])
    band = sum(1 <= right.get(t, 0) <= 7 for t in seen)
    verdict = {"cuts": len(seen), "in band 1 to 7 of 8": band, "share": round(band / max(1, len(seen)), 4), "none right": sum(right.get(t, 0) == 0 for t in seen),
               "all right": sum(right.get(t, 0) == 8 for t in seen), "keep rule (share at least 0.30)": "holds" if band >= 0.3 * max(1, len(seen)) else "FAILS"}
    (OUT / "band.json").write_text(json.dumps(verdict, indent=1))
    leave(f"glcut_band_{part}.json", json.dumps(verdict))
    leave(f"tries_glcut_{part}.jsonl", (OUT / "solve/tries.jsonl").read_text())
    leave(f"rows_glcut_{part}.jsonl", guide_rows(tasks, OUT / "solve/tries.jsonl", "glcut"))
    print("GLIMMER CUTS " + json.dumps(verdict) + " " + json.dumps(summary("solve")), flush=True)


def gnoguide(part, parts):
    """Bet 172, the side without the guide: untrained gpt-oss-20b, no guide, 4 tries on part k of n of the training tasks (fresh seeds from try 100).
    The side with the guide is gmore's tries (the same model with the long guide). Leaves tries_gnoguide_<k>.jsonl; the count is runs/form_guide/admit."""
    tasks = SHARED / "described.jsonl"
    step("solve", "ask_tasks.py", "--tasks", tasks, "--part", part, parts, "--guide", "none", "--tries", 4, "--first-try", 100, "--concurrency", 256, "--checkers", CPUS)
    leave(f"tries_gnoguide_{part}.jsonl", (OUT / "solve/tries.jsonl").read_text())
    print("NO GUIDE " + json.dumps(summary("solve")), flush=True)


def glfix(part, parts):
    """Declare-first rows for Glimmer (coordinator, 10 Dec 09:50): untrained Glimmer with the guide, 1 try on part k of n of the training tasks, then
    fix_rows.py repairs wrong first answers with the four rules (the decl rule took gpt-oss's guided training tries 9.04% to 16.44%, 0 broken;
    runs/form_guide/results/decl_train). Leaves tries_glfix_<k>.jsonl and rows_fix_glfix_<k>.jsonl for glimmer_arm.py glimmer_fix2."""
    tensor_parallel_over_cards()
    tasks = SHARED / "described.jsonl"
    step("solve", "ask_tasks.py", "--tasks", tasks, "--part", part, parts, "--guide", "long", "--tries", 1, "--concurrency", 512, "--checkers", CPUS, *GLIMMER_ARGS)
    leave(f"tries_glfix_{part}.jsonl", (OUT / "solve/tries.jsonl").read_text())
    if not (SHARED / f"rows_fix_glfix_{part}.jsonl").exists():
        subprocess.run([sys.executable, str(GIVEN / "fix_rows.py"), str(GIVEN), str(SHARED), str(OUT / "fix"), f"glfix_{part}", str(tasks),
                        str(OUT / "solve/tries.jsonl"), "--workers", CPUS], check=True)
    print(f"GLIMMER FIX part {part} of {parts}: " + json.dumps(summary("solve")), flush=True)


def gdsolve(part, parts):
    """Bet 93: guide_short epoch 2 solves the short-feature drill tasks (drill_train_v1.jsonl, runs/form_data/code/short_drill.py) 8 times with
    the guide and one answer to FORM's message; leaves rows_gdrill_<k>.jsonl (the same row checks as gsolve) and tries_gdrill_<k>.jsonl."""
    tasks = SHARED / "drill_train_v1.jsonl"
    step("solve", "ask_tasks.py", "--tasks", tasks, "--part", part, parts, "--guide", "long", "--tries", 8, "--concurrency", 512, "--checkers", CPUS, "--path", SHARED / "models" / "guide_short_epoch2")
    leave(f"rows_gdrill_{part}.jsonl", guide_rows(tasks, OUT / "solve/tries.jsonl", "gdrill", never_with(tasks)))
    leave(f"tries_gdrill_{part}.jsonl", (OUT / "solve/tries.jsonl").read_text())
    print(f"DRILL SOLVED part {part} of {parts} by guide_short_epoch2: " + json.dumps(summary("solve")), flush=True)


def gmore(part, parts, only):
    """More tries for the untrained model with the guide on one source of the training tasks: tries 8 to 23, so their seeds differ from the solve's
    tries 0 to 7. Hard tasks (most composed ones) then reach 2 right tries more often. Leaves rows_more_<source>_<k>.jsonl and the tries."""
    tasks = SHARED / "described.jsonl"
    step("more", "ask_tasks.py", "--tasks", tasks, "--only-set", only, "--part", part, parts, "--guide", "long", "--tries", 16, "--first-try", 8, "--concurrency", 256, "--checkers", CPUS)
    leave(f"rows_more_{only}_{part}.jsonl", guide_rows(tasks, OUT / "more/tries.jsonl", "more"))
    leave(f"tries_more_{only}_{part}.jsonl", (OUT / "more/tries.jsonl").read_text())
    print(f"MORE TRIES {only} part {part} of {parts}: " + json.dumps(summary("more")), flush=True)


HINT = ("\n\nA FORM program that does this task and that FORM accepted:\n```form\n{}```\n"
        "Write your own answer: work out the method yourself, then reply with your whole program in one ```form block.")
HINTS = {"decl": ("\n\nThe declarations of a FORM program that does this task and that FORM accepted:\n```form\n{}```\n"
                  "Write your own answer: work out the method yourself, then reply with your whole program in one ```form block."),
         "half": ("\n\nThe first half of a FORM program that does this task and that FORM accepted:\n```form\n{}```\n"
                  "Write your own answer: work out the method yourself, then reply with your whole program in one ```form block."),
         "full": HINT}
HINT_TALK = re.compile(r"\b(given|provided|supplied|sample|example|reference|above|accepted|hint(ed)?)\s+(program|code|solution)\b|\bhint\b|\bthe program (above|given|provided)\b"
                       r"|\b(given|provided|supplied|above)\s+(declarations|first half|start)\b", re.I)
DECLARATION = re.compile(r"^\s*(auto)?(s|symbols?|cf|cfunctions?|f|functions?|v|vectors?|i|ind|indices|index|t|tensors?|ctensors?|ntensors?|table|ctable|ntable|"
                         r"dimension|set|sets|nf|nfunctions?|ct|nt|autodeclare)\b", re.I)


def hint_part(program, level):
    """Bet 118's ladder (plan/BIG_BETS.md row 118, K-OPSD and LSPO with QuestA's half program): the declarations, the first half of the lines, the whole program."""
    lines_ = program.rstrip("\n").split("\n")
    if level == "decl":
        return "".join(l + "\n" for l in lines_ if DECLARATION.match(l)) or None
    if level == "half":  # the declarations and the first half of the other lines, so that each rung gives more than the one before
        body = [l for l in lines_ if not DECLARATION.match(l)]
        keep, seen = [], 0
        for l in lines_:
            if DECLARATION.match(l):
                keep.append(l)
            elif seen < max(1, len(body) // 2):
                keep.append(l); seen += 1
        return "".join(l + "\n" for l in keep)
    return program if program.endswith("\n") else program + "\n"



def unsolved_references(out_name="teacher_programs_ref_glimmer.jsonl"):
    """Glimmer's big bet of 10 Dec (plan/lanes/form.md 07:20): the tasks that no model has ever got right (no right try, first attempt or
    repair, in any tries file in /shared: the 20b solves, the 120b, Glimmer's glsolve, the second solve, drills and teach ladders), with
    the task's own reference program as the teacher program of the hint ladder. Written once, by part 0; the other parts wait for it."""
    target = SHARED / out_name
    if target.exists():
        return
    right = set()
    for path in sorted(SHARED.glob("tries_*.jsonl")):
        for r in lines(path):
            if r.get("right"):
                right.add(r["id"])
    rows = [{"id": t["id"], "program": t["reference"], "source": "reference"} for t in lines(SHARED / "described.jsonl") if t["id"] not in right and t.get("reference")]
    # Hosted-teacher A/B (FORM lane, 10 Dec 07:45): DeepSeek-V4.1-Flash's checked programs (runs/form_teach, $40 of held Nebius credit, 9 Dec) replace
    # the reference on the tasks whose id hashes even, so ladder.json compares rescues by hint source; a clear win prices more teacher calls.
    deepseek = {r["id"]: r["program"] for r in lines(SHARED / "teacher_programs_deepseek.jsonl")} if (SHARED / "teacher_programs_deepseek.jsonl").exists() else {}
    for r in rows:
        if r["id"] in deepseek and int(hashlib.sha256(r["id"].encode()).hexdigest(), 16) % 2 == 0:
            r["program"], r["source"] = deepseek[r["id"]], "deepseek"
    tmp = target.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.rename(target)
    print(f"UNSOLVED {len(rows)} tasks with a reference and no right try in {len(list(SHARED.glob('tries_*.jsonl')))} tries files", flush=True)

def gteach(part, parts, teacher_file="teacher_programs.jsonl", model_args=(), label="teach"):
    """Rows for tasks that gpt-oss-20b never solved, through bet 118's rescue ladder: it gets the least of a teacher's checked program that
    rescues the task (teacher.py, bet 17; Glimmer's programs, bet 50) and writes its own answer, 4 tries with the guide per rung. Rungs: the
    program's declarations, then its first half, then the whole program; a task with a right first answer leaves the ladder. A right answer
    becomes a row whose prompt is the task with the guide and without the hint. An answer whose reasoning speaks of the hint is left out, because
    the trained model will not see one. ladder.json counts the rescues per rung."""
    teacher = {r["id"]: r["program"] for r in lines(SHARED / teacher_file)}  # glteach: gpt-oss's programs for the tasks Glimmer never solved, Glimmer answers
    source = {r["id"]: r.get("source", "given") for r in lines(SHARED / teacher_file)}  # glref: reference or deepseek, counted per rung below
    tasks = [t for t in lines(SHARED / "described.jsonl") if t["id"] in teacher]
    tasks = tasks[int(part)::int(parts)]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "plain.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    left, counts, all_tries = list(tasks), {}, []
    for level in ("decl", "half", "full"):
        asked = [t | {"hint": HINTS[level].format(h)} for t in left if (h := hint_part(teacher[t["id"]], level))]
        name = "teach" if level == "full" else f"teach_{level}"
        if asked:
            (OUT / f"hinted_{level}.jsonl").write_text("".join(json.dumps(t) + "\n" for t in asked))
            step(name, "ask_tasks.py", "--tasks", OUT / f"hinted_{level}.jsonl", "--guide", "long", "--tries", 4, "--concurrency", 256, "--checkers", CPUS, *model_args)
            tries = lines(OUT / name / "tries.jsonl")
            all_tries += tries
            rescued = {r["id"] for r in tries if r["attempt"] == 0 and r["right"]}
        else:
            rescued = set()
        counts[level] = {"asked": len(asked), "rescued": len(rescued),
                         "by source": {k: [sum(source[t["id"]] == k for t in asked), sum(source[i] == k for i in rescued)] for k in sorted(set(source.values()))}}
        left = [t for t in left if t["id"] not in rescued]
    counts["never rescued"] = len(left)
    (OUT / "ladder.json").write_text(json.dumps(counts, indent=1))
    (OUT / "ladder_tries.jsonl").write_text("".join(json.dumps(r) + "\n" for r in all_tries))
    run = lambda *a: subprocess.run([sys.executable, *map(str, a)], check=True)
    run(CODE / "training_rows.py", "--tasks", OUT / "plain.jsonl", "--tries", OUT / "ladder_tries.jsonl", "--checkers", CPUS, "--out", OUT / "rows_all.jsonl", "--fewest-right", 1, "--keep-guide", "--per-task", 2)
    rows = lines(OUT / "rows_all.jsonl")
    kept = [r for r in rows if not HINT_TALK.search(r["messages"][-1].get("thinking", "") + "\n" + r["messages"][-1]["content"]) and "hint" not in json.dumps(r["messages"][:-1])]
    (OUT / "rows_unhinted.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept))
    run(GIVEN / "check_guide_rows.py", GIVEN, OUT / "rows_unhinted.jsonl", OUT / "rows_checked.jsonl")
    run(CODE / "twins.py", OUT / "rows_checked.jsonl", TASKS / "never.json", OUT / "rows.jsonl")
    leave(f"rows_{label}_{part}.jsonl", (OUT / "rows.jsonl").read_text())
    print(f"TEACH ROWS ({label}) part {part} of {parts}: {len(tasks)} tasks, ladder {json.dumps(counts)}, {len(rows)} right rows, {len(kept)} without talk of the hint, "
          f"{len(lines(OUT / 'rows.jsonl'))} kept", flush=True)


def main():
    same_checker()
    form = GIVEN / "runs/form_test/tools/form-5.0.2/form-5.0.2-x86_64-linux/form"
    probe = subprocess.run([sys.executable, str(GIVEN / "runs/form_test/code/probe_sandbox.py"), str(form)], capture_output=True, text=True)
    if probe.returncode:
        sys.exit("RULE the sandbox blocks the shell, files and the network: FAILS, " + (probe.stdout + probe.stderr).strip()[-200:])
    kind, _, rest = JOB.partition("_")
    if kind in ("gscore", "gfinal", "ginvented", "gdrill", "gdrill4"):
        score(rest, kind)
    elif kind == "gsolve":
        gsolve(*rest.split("of"))
    elif kind == "csolve":  # csolve_<model>: efficiency lane round 2
        csolve(rest)
    elif kind == "gdsv4":  # gdsv4_<k>of<n>: DeepSeek-V4-Flash on 2 H200s solves the hole tasks
        gdsv4(*rest.split("of"))
    elif kind == "gdsv4smoke":
        gdsv4(0, 1, smoke=True)
    elif kind == "gdteach":  # gdteach_<k>: gpt-oss climbs the rescue ladder on DeepSeek-V4-Flash's programs of shard k, as soon as that shard lands
        gteach(0, 1, teacher_file=f"teacher_programs_dsv4_{rest}.jsonl", label=f"gdteach{rest}")
    elif kind == "ghole32":  # ghole32_<k>of<n>: hardware-path bet (11 Dec): guide_short epoch 2, 32 more tries (seeds 8 to 39) on 1,000 hole tasks (250 per part of 4)
        hole = hole_tasks()
        tensor_parallel_over_cards()
        step("solve", "ask_tasks.py", "--tasks", hole, "--first", 250, "--part", *rest.split("of"), "--guide", "long", "--tries", 32, "--first-try", 8,
             "--concurrency", 1024, "--checkers", CPUS, "--path", SHARED / "models" / "guide_short_epoch2")
        k = rest.split("of")[0]
        leave(f"rows_ghole32_{k}.jsonl", guide_rows(hole, OUT / "solve/tries.jsonl", f"ghole32_{k}"))
        leave(f"tries_ghole32_{k}.jsonl", (OUT / "solve/tries.jsonl").read_text())
        print("HOLE32 " + json.dumps(summary("solve")), flush=True)
    elif kind == "gpsolve":  # gpsolve_<k>of<n>: pair round 2 solve on the band tasks
        gpsolve(*rest.split("of"))
    elif kind == "growsguide":
        growsguide()
    elif kind == "growsrows":
        growsguide(rows_only=True)
    elif kind == "gpublic120b":  # gpublic120b_measure
        gpublic120b()
    elif kind == "gscore120b":  # gscore120b_reserved
        gscore120b()
    elif kind == "g120b":  # g120b_<k>of<n>
        g120b(*rest.split("of"))
    elif kind == "gteach":  # gteach_<k>of<n>
        gteach(*rest.split("of"))
    elif kind == "glsolve":  # glsolve_<k>of<n>
        glsolve(*rest.split("of"))
    elif kind == "glreplay":
        glreplay()
    elif kind == "gdbaseseed":  # gdbaseseed_<seed>: evergreen sk-p4d backfill
        gdbaseseed(int(rest))
    elif kind.startswith("gdbasev"):  # gdbasev<N>_<k>of<n>: the untrained model on drill_train_v<N>_weak.jsonl (v2: 597 tasks, seed 1; v3: 1,132, seed 2)
        gdbase(*rest.split("of"), tasks_file=f"drill_train_v{kind[7:]}_weak.jsonl", label=kind)
    elif kind == "gtutorial":  # gtutorial_<k>of<n>
        gtutorial(*rest.split("of"))
    elif kind == "glteach":  # glteach_<k>of<n>: Glimmer climbs the hint ladder on gpt-oss's programs for the tasks it never solved; rows_glteach_<k>
        tensor_parallel_over_cards()
        gteach(*rest.split("of"), teacher_file="teacher_programs_for_glimmer.jsonl", model_args=GLIMMER_ARGS, label="glteach")
    elif kind == "gnoguide":  # gnoguide_<k>of<n>: bet 172's side without the guide
        gnoguide(*rest.split("of"))
    elif kind == "glfix":  # glfix_<k>of<n>: Glimmer, 1 try on training tasks, rule-repaired rows
        glfix(*rest.split("of"))
    elif kind == "glcut":  # glcut_<k>of<n>: bet 151, Glimmer solves the reference cuts 8 times; band share decides
        glcut(*rest.split("of"))
    elif kind == "gldrill":  # gldrill_<k>of<n>: Glimmer solves the drill tasks, fix_rows.py repairs and rewrites its answers
        gldrill(*rest.split("of"))
    elif kind == "glref":  # glref_<k>of<n>: Glimmer climbs the hint ladder on the reference programs of tasks no model ever solved; rows_glref_<k>
        tensor_parallel_over_cards()
        if rest.split("of")[0] == "0":
            unsolved_references()
        while not (SHARED / "teacher_programs_ref_glimmer.jsonl").exists():
            time.sleep(30)
        gteach(*rest.split("of"), teacher_file="teacher_programs_ref_glimmer.jsonl", model_args=GLIMMER_ARGS, label="glref")
    elif kind == "gtutsmoke":  # 40 slots, nothing left in /shared
        gtutorial(0, 1, smoke=True)
    elif kind == "gdbase":  # gdbase_<k>of<n>
        gdbase(*rest.split("of"))
    elif kind == "gdsolve":  # gdsolve_<k>of<n>
        gdsolve(*rest.split("of"))
    elif kind == "gmore":  # gmore_<k>of<n>_<source>
        numbers, _, only = rest.partition("_")
        gmore(*numbers.split("of"), only)
    else:
        sys.exit(f"unknown job {JOB}")
    print("JOB DONE", flush=True)


main()
