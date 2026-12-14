"""The two checks behind build_programs.py: its trace rule against explicit matrices, and that a wrong number in a program is found."""
import itertools, random, re
import numpy as np
import sympy as sp
from build_programs import FORM, agrees, check, draft, dot, printed_expressions, shape_of, trace_value
import composed_programs, more_families
from run_form import FormRunner


def test_trace_rule_equals_explicit_matrices():
    one, s1, s2, s3 = np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])
    g = [np.kron(s1, s1), np.kron(s1, s2), np.kron(s1, s3), np.kron(s2, one)]
    v = {name: np.random.default_rng(i).integers(-4, 5, 4) for i, name in enumerate("pqkl")}
    numbers = {dot(a, b): int(v[a] @ v[b]) for a, b in itertools.combinations_with_replacement("pqkl", 2)}
    slash = lambda name: sum(x * m for x, m in zip(v[name], g))
    for lines in ([["p", "mu", "k", "mu", "q", "p"]], [["p", "mu", "q", "nu", "k", "mu", "l", "nu"]], [[("p", 2), "mu", ("q", -2), "nu"], [("k", 3), "mu", ("l", -3), "nu"]]):
        total = 0
        for index in itertools.product(range(4), repeat=2):
            at, value = dict(zip(("mu", "nu"), index)), 1
            for line in lines:
                matrix = np.eye(4)
                for s in line:
                    matrix = matrix @ (g[at[s]] if s in at else slash(s) if isinstance(s, str) else slash(s[0]) + s[1] * np.eye(4))
                value *= np.trace(matrix)
            total += value
        if not any("nu" in line for line in lines):
            total /= 4
        assert abs(total - int(trace_value(*lines).subs(numbers))) < 1e-6


def test_shape_ignores_names_numbers_and_declarations():
    one = "Symbols a,b;\nLocal F = (a+2*b)^3;\nid a = b^2;\nPrint;\n.end\n"
    assert shape_of(one) == shape_of("Symbols r,x;\nLocal G = (x+5*r)^4;\nid x = r^3;\nPrint;\n.end\n")
    assert shape_of(one) != shape_of(one.replace("id a = b^2;", "id b = a^2;"))


def test_a_changed_number_is_found_in_the_new_families():
    """Per family: programs with one number changed, whose result FORM changes. The Python value has to notice each."""
    runner = FormRunner(FORM, 1)
    for family in more_families.TRAINED + more_families.RESERVED:
        changed = 0
        for seed in range(25):
            rng = random.Random(f"{family.__name__}-{seed}")
            if (made := composed_programs.draft(rng, 1, [family])) is None:
                continue
            d, program, _ = made
            right = printed_expressions(runner.run(program)["stdout"])
            assert agrees(d, right), program
            at = rng.choice(list(re.finditer(r"(?<![\w`])\d+(?!\w)", program)) or [None])
            if at is None:
                continue
            r = runner.run(program[:at.start()] + str(int(at[0]) + 1) + program[at.end():])
            wrong = printed_expressions(r["stdout"])
            if r["status"] == "ok" and wrong.keys() == right.keys() and wrong != right:
                try:
                    same = agrees(d, wrong)
                except (sp.SympifyError, TypeError):  # an unfinished trace or a bare function, which no right result holds
                    continue
                changed += 1
                assert not same, program
        print(family.__name__, changed, "wrong programs, all found")
        assert changed >= 5
    runner.close()


def test_a_changed_number_is_found():
    runner, changed, found = FormRunner(FORM, 1), 0, 0
    for seed in range(150):
        rng = random.Random(seed)
        if (made := draft(rng, rng.choice((1, 2, 3)))) is None:
            continue
        d, program, _ = made
        right = printed_expressions(runner.run(program)["stdout"])
        assert agrees(d, right), program
        if not (numbers := list(re.finditer(r"(?<![\w`])\d+(?!\w)", program))):
            continue
        at = rng.choice(numbers)
        broken = program[:at.start()] + str(int(at[0]) + 1) + program[at.end():]
        r = runner.run(broken)
        wrong = printed_expressions(r["stdout"])
        if r["status"] == "ok" and wrong.keys() == right.keys() and not check(runner, {"instruction": "", "reference": program, "printed": right}, broken)["right"]:
            changed += 1
            found += not agrees(d, wrong)
    runner.close()
    print(changed, "programs with a wrong number,", found, "found")
    assert changed > 40 and found == changed
