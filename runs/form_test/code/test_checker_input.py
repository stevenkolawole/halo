"""The part of the checker that reads a program as text must not crash or hang on any text. Usage: pytest test_checker_input.py"""
import json, random, time
from fractions import Fraction
from pathlib import Path

from check_program import formula, written_result

tasks = [json.loads(line) for line in (Path(__file__).resolve().parent.parent / "tasks.jsonl").read_text().splitlines()]


def test_damaged_programs():
    rng, slowest = random.Random(0), 0
    for number in range(6000):
        task, text = rng.choice(tasks), list(rng.choice(tasks)["reference"])
        for _ in range(rng.randint(1, 12)):
            at = rng.randrange(len(text))
            text[at:at + rng.randint(0, 3)] = rng.choice(["(", ")", "^", "/0", "*", "-", "+", ",", "=", "`a'", "$x", '"', "[", "]", ";", "0^-1", "^(-3)", "é", "\\\n", "#define a \"`a'`a'\"\n", "**"])
        started = time.monotonic()
        written_result(task, "".join(text))
        slowest = max(slowest, time.monotonic() - started)
    assert slowest < 2


def test_large_and_deep_programs():
    for text in ("(" * 20_000 + "x" + ")" * 20_000, "f(" * 150 + "x+1" + ")" * 150, "(x+" * 150 + "1" + ")" * 150, "+".join(f"{i}*x^{i}" for i in range(8000)), "(" * 5000, "9" * 5000 + "*x"):
        started = time.monotonic()
        written_result(tasks[0], f"Symbols x;\nLocal F = {text};\nPrint;\n.end\n")
        assert time.monotonic() - started < 10


def test_formula():
    x, y = (("x", 1),), (("y", 1),)
    assert formula("2*(x+y)-(x+y)") == formula("(y+x)*1") == {x: 1, y: 1}
    assert formula("x*x/2+(3)*x^2") == {(("x", 2),): Fraction(7, 2)}
    assert formula("p.q+q.p") == {(("p.q", 1),): 2} and formula("f(x+1)-f(1+x)") == {}
    assert len(formula("(x+y)^2")) == len(formula("(x+y)*(x-y)")) == 1  # multiplying out is FORM's work
