"""Per family of round two: FORM agrees with Python, and Python notices a program with one number changed."""
import random, re

import pytest
import sympy as sp
from build_programs import FORM, FormRunner, agrees, printed_expressions
from composed_programs import draft
from round_two_families import TEST_ONLY, TRAINED


@pytest.mark.parametrize("family", TRAINED + TEST_ONLY, ids=lambda f: f.__name__)
def test_family(family):
    runner, changed, made_tasks = FormRunner(FORM, 1), 0, 0
    for seed in range(40):
        rng = random.Random(f"{family.__name__}-{seed}")
        if (made := draft(rng, 1, [family])) is None:
            continue
        d, program, _ = made
        right = printed_expressions(runner.run(program)["stdout"])
        assert agrees(d, right), program
        made_tasks += 1
        at = rng.choice(list(re.finditer(r"(?<![\w`])\d+(?!\w)", program)))
        r = runner.run(program[:at.start()] + str(int(at[0]) + 1) + program[at.end():])
        wrong = printed_expressions(r["stdout"])
        if r["status"] == "ok" and wrong.keys() == right.keys() and wrong != right:
            try:
                same = agrees(d, wrong)
            except (sp.SympifyError, TypeError):
                continue
            changed += 1
            assert not same, program
    runner.close()
    print(family.__name__, made_tasks, "agree,", changed, "wrong programs, all found")
    assert made_tasks >= 15 and changed >= 5
