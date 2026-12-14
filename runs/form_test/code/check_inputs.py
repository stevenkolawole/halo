"""Find programs that print the right result without computing it. For training data only: the score and the rule do not use it.

Three tests, each with the reference program as the measure:
1. the printed result stands in the program as a formula, but not in the reference;
2. a function that the task names and the reference uses is missing;
3. a number from the task is raised by 1 in the program and in the reference, and the two results no longer agree.
"""
import re
from check_program import check, printed_expressions, without_text_writers, written_result

NUMBER = r"(?<![\w$])(?<!\d\.)%s(?!\w|\.\d)"
FUNCTION = re.compile(r"\b[A-Za-z]\w*(?=\s*\()")
NOT_FUNCTIONS = {"if", "elseif", "while", "count", "match", "occurs", "expression", "table", "ctable", "ntable"}


def missing_function(task, program):
    used = {f.lower() for f in FUNCTION.findall(program)}
    stated = {f.lower() for f in FUNCTION.findall(task["instruction"])} & {f.lower() for f in FUNCTION.findall(task["reference"])}
    missing = sorted(stated - used - NOT_FUNCTIONS)
    return f"the program does not use {', '.join(missing)}" if missing else None


def altered_numbers(runner, task, program):
    """(number of alterations that change the reference's result, the first one where the program disagrees)."""
    stated = [int(n) for n in dict.fromkeys(re.findall(NUMBER % r"\d+", task["instruction"]))]
    usable = 0
    for n in [n for n in stated if 2 <= n <= 50][:6]:
        def raised(text):
            return re.sub(NUMBER % n, str(n + 1), text)
        reference = raised(task["reference"])
        if reference == task["reference"]:
            continue
        r = runner.run(without_text_writers(reference))
        printed = printed_expressions(r["stdout"])
        if r["status"] != "ok" or printed.keys() != task["printed"].keys() or printed == task["printed"]:
            continue
        usable += 1
        changed = task | {"reference": reference, "printed": printed}
        if not check(runner, changed, raised(program))["right"]:
            return usable, f"the results differ when {n} becomes {n + 1}"
        if usable == 3:
            break
    return usable, None


def computes_result(runner, task, program):
    """For a program that `check` calls right: {"keep": bool, "why": text, "altered": number of alterations passed}."""
    why = written_result(task, program) or missing_function(task, program)
    altered = 0
    if not why:
        altered, why = altered_numbers(runner, task, program)
    return {"keep": not why, "why": why or "", "altered": altered}
