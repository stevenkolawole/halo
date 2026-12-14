"""Short-style FORM tasks for the six features where guide_short epoch 2 loses most public points (bet 93, FORM lane, 10 December 2026).

Usage: python3 -I short_drill.py <out folder> [--per-template 60] [--seed 0]
Writes <out>/train.jsonl and <out>/dev.jsonl (the dev set uses templates that never appear in train) and <out>/report.json.
Every task: id, set "drill", feature, template, instruction, reference, printed. The reference is written by the template; printed is what FORM
5.0.2 prints when it runs the reference (check_program.all_printed), so the answer comes from FORM, not from Python. A task is kept only if
FORM runs its reference and prints every expression. Instructions are written here from the feature names; no public task text is used, and
twins.py / refuse_twins should still be run against the public tasks before any training.
The weak points it drills (measured on the gfinal tries): `#$k = N;` before Local (not `$k = N;`), table declarations, `#do` loops,
several expressions with a bare `Print;`, Bracket output, and Dimension with d_ contractions."""
import argparse, json, random, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parents[2] / "form_test"
sys.path.insert(0, str(HERE / "code"))
from check_program import all_printed  # noqa: E402
from run_form import FormRunner  # noqa: E402

SYMBOLS = list("abcmnpqrstuvwxyz")
NAMES = ["E", "F", "G", "H", "R", "S", "T", "Q", "W", "P"]
INDICES = ["mu", "nu", "rho", "sigma", "alpha", "beta", "i1", "j1"]


def syms(rng, k):
    return rng.sample(SYMBOLS, k)


def decl(xs):
    return f"Symbol{'s' if len(xs) > 1 else ''} {', '.join(xs)};"


def poly(rng, x, deg=3):
    terms = []
    for p in range(deg, -1, -1):
        c = rng.randint(-5, 6)
        if c == 0:
            continue
        terms.append(f"{c}" if p == 0 else f"{c}*{x}" + (f"^{p}" if p > 1 else ""))
    return " + ".join(terms).replace("+ -", "- ") or x


# Each template returns (instruction, reference). Templates whose name ends in "_dev" are kept for the dev set only.
def dollar_power(rng):
    x, = syms(rng, 1); k = rng.randint(2, 4); c = rng.randint(1, 7); e = rng.choice(NAMES[:4])
    return (f"Declare symbol {x}. Set the dollar variable $k to {k}. Define {e} = ({x} + {c})^$k. Print {e}.",
            f"{decl([x])}\n#$k = {k};\nLocal {e} = ({x} + {c})^$k;\nPrint;\n.end")


def dollar_two(rng):
    a, b = syms(rng, 2); m, n = rng.randint(1, 4), rng.randint(1, 4)
    return (f"Declare symbols {a}, {b}. Set $m = {m} and $n = {n}. Define E = {a}^$m*{b}^$n - $m*{a} + $n*{b}. Print E.",
            f"{decl([a, b])}\n#$m = {m};\n#$n = {n};\nLocal E = {a}^$m*{b}^$n - $m*{a} + $n*{b};\nPrint;\n.end")


def dollar_shift_dev(rng):
    x, = syms(rng, 1); c = rng.randint(2, 9); p = poly(rng, x, 2)
    return (f"Declare symbol {x}. Set the dollar variable $s to {c}. Define E = {p}. Compute G = E*$s - {x}. Print G.",
            f"{decl([x])}\n#$s = {c};\nLocal E = {p};\nLocal G = E*$s - {x};\nPrint;\n.end")


def table_fill(rng):
    t = rng.choice("ABCDKLMNPV"); vals = [rng.randint(1, 20) for _ in range(3)]; lo = rng.choice([0, 1])
    idx = list(range(lo, lo + 3)); op1, op2 = rng.choice("+-*"), rng.choice("+-")
    fills = "\n".join(f"Fill {t}({i}) = {v};" for i, v in zip(idx, vals))
    return (f"Create a table {t} with one index running from {idx[0]} to {idx[-1]}. Fill " + ", ".join(f"{t}({i}) = {v}" for i, v in zip(idx, vals))
            + f". Define E = {t}({idx[0]}) {op1} {t}({idx[1]}) {op2} {t}({idx[2]}). Print the result.",
            f"Table {t}({idx[0]}:{idx[-1]});\n{fills}\nLocal E = {t}({idx[0]}) {op1} {t}({idx[1]}) {op2} {t}({idx[2]});\nPrint;\n.end")


def table_sparse(rng):
    t = rng.choice("ABCDKLMNPV"); vals = [rng.randint(1, 20) for _ in range(3)]; idx = sorted(rng.sample(range(0, 9), 3)); x, = syms(rng, 1)
    fills = "\n".join(f"Fill {t}({i}) = {v};" for i, v in zip(idx, vals))
    return (f"Declare symbol {x}. Create a sparse table {t} with one index. Fill " + ", ".join(f"{t}({i}) = {v}" for i, v in zip(idx, vals))
            + f". Define E = {t}({idx[0]})*{x}^2 + {t}({idx[1]})*{x} - {t}({idx[2]}). Print the result.",
            f"{decl([x])}\nTable,sparse,{t}(1);\n{fills}\nLocal E = {t}({idx[0]})*{x}^2 + {t}({idx[1]})*{x} - {t}({idx[2]});\nPrint;\n.end")


def table_symbolic_dev(rng):
    t = rng.choice("ABCDKLMNPV"); x, y = syms(rng, 2)
    return (f"Declare symbols {x}, {y}. Create a sparse table {t} with one index. Fill {t}(1) = {x} + {y}, {t}(2) = {x} - {y}. Define E = {t}(1)*{t}(2) + {t}(1)^2. Print E.",
            f"{decl([x, y])}\nTable,sparse,{t}(1);\nFill {t}(1) = {x} + {y};\nFill {t}(2) = {x} - {y};\nLocal E = {t}(1)*{t}(2) + {t}(1)^2;\nPrint;\n.end")


def loop_powers(rng):
    x, = syms(rng, 1); k = rng.randint(2, 4); m = rng.randint(1, 3); e = rng.choice("FGHR")
    shown = ", ".join(f"{e}{n} = {x}^{m * n}" for n in range(1, k + 1))
    return (f"Declare a symbol {x}. Use a #do loop to create {k} expressions {shown}. Use the loop variable n to write the exponent as {m}*n. Print all of them.",
            f"{decl([x])}\n#do n = 1, {k}\n  Local {e}`n' = {x}^({m}*`n');\n#enddo\nPrint;\n.end")


def loop_sum(rng):
    x, = syms(rng, 1); k = rng.randint(3, 6); p = rng.randint(1, 3)
    return (f"Declare a symbol {x}. Use a #do loop over i from 1 to {k} to build S as the sum of i^{p}*{x}^i. Print S.",
            f"{decl([x])}\nLocal S = 0;\n.sort\n#do i = 1, {k}\n  Local S = S + `i'^{p}*{x}^`i';\n  .sort\n#enddo\nPrint;\n.end")


def loop_product_dev(rng):
    x, = syms(rng, 1); k = rng.randint(2, 4)
    return (f"Declare a symbol {x}. Use a #do loop over j from 1 to {k} to build P as the product of ({x} + j). Print P.",
            f"{decl([x])}\nLocal P = 1;\n.sort\n#do j = 1, {k}\n  Local P = P*({x} + `j');\n  .sort\n#enddo\nPrint;\n.end")


def multi_three(rng):
    a, b = syms(rng, 2); n = rng.randint(2, 4); e = rng.choice("QRWT")
    return (f"Declare symbols {a}, {b}. Define {e}1 = ({a} + {b})^{n} and {e}2 = ({a} - {b})^{n}. Print both expressions, then compute {e}3 = {e}1 + {e}2 and print {e}3.",
            f"{decl([a, b])}\nLocal {e}1 = ({a} + {b})^{n};\nLocal {e}2 = ({a} - {b})^{n};\nPrint;\n.sort\nLocal {e}3 = {e}1 + {e}2;\nPrint;\n.end")


def multi_chain_dev(rng):
    x, y = syms(rng, 2); c = rng.randint(2, 5)
    return (f"Declare symbols {x}, {y}. Define A = {x} + {c}*{y}, then B = A^2 - {x}^2, then C = B - {c}^2*{y}^2. Print A, B and C.",
            f"{decl([x, y])}\nLocal A = {x} + {c}*{y};\nLocal B = A^2 - {x}^2;\nLocal C = B - {c}^2*{y}^2;\nPrint;\n.end")


def bracket_poly(rng):
    x, p, q, r = syms(rng, 4); n = rng.randint(2, 3)
    return (f"Declare symbols {x}, {p}, {q}, {r}. Define E = ({p}*{x} + {q})^{n} + {r}*{x}. Group the terms by powers of {x} using the bracket statement, then print E.",
            f"Symbols {x}, {p}, {q}, {r};\nLocal E = ({p}*{x} + {q})^{n} + {r}*{x};\nBracket {x};\nPrint;\n.end")


def bracket_two_dev(rng):
    x, y, a = syms(rng, 3)
    return (f"Declare symbols {x}, {y}, {a}. Define F = ({x} + {a}*{y})^2*({x} - {y}). Bracket in {x} and {y}, then print F.",
            f"Symbols {x}, {y}, {a};\nLocal F = ({x} + {a}*{y})^2*({x} - {y});\nBracket {x}, {y};\nPrint;\n.end")


def dim_trace(rng):
    d = rng.randint(2, 11); i = rng.choice(INDICES); e = rng.choice("TFGE")
    return (f"Set the dimension to {d}. Declare an index named {i}. Define the expression {e} = d_({i}, {i}). Contract the index and print the result.",
            f"Dimension {d};\nIndex {i};\nLocal {e} = d_({i}, {i});\ncontract;\nPrint;\n.end")


def dim_vectors(rng):
    d = rng.randint(3, 6); i, j = rng.sample(INDICES, 2)
    return (f"Set the dimension to {d}. Declare indices {i}, {j} and vectors p, q. Define E = p({i})*q({i})*d_({j}, {j}). Contract and print E.",
            f"Dimension {d};\nIndices {i}, {j};\nVectors p, q;\nLocal E = p({i})*q({i})*d_({j}, {j});\ncontract;\nPrint;\n.end")


def dim_symbolic_dev(rng):
    i, j = rng.sample(INDICES, 2)
    return (f"Declare a symbol D and set the dimension to D. Declare indices {i}, {j}. Define E = d_({i}, {j})*d_({i}, {j}). Contract and print E.",
            f"Symbol D;\nDimension D;\nIndices {i}, {j};\nLocal E = d_({i}, {j})*d_({i}, {j});\ncontract;\nPrint;\n.end")


TEMPLATES = {"dollar_variables": [dollar_power, dollar_two, dollar_shift_dev], "tables": [table_fill, table_sparse, table_symbolic_dev],
             "preprocessor_loops": [loop_powers, loop_sum, loop_product_dev], "multi_expression": [multi_three, multi_chain_dev],
             "coefficient_extraction": [bracket_poly, bracket_two_dev], "dimension_setting": [dim_trace, dim_vectors, dim_symbolic_dev]}


# Version 4 (11 December 2026): dollar variables and tutorial-style programs, written from the FORM manual and general FORM knowledge.
# These templates return (instruction, reference, names), where names are the expressions the instruction asks to print.
# They live in their own dict, chosen with --set v4, so the random stream of the templates above, and v1 to v3, do not change.
def dpoly(rng, x, degs):
    """A polynomial in x with nonzero coefficients at the given powers."""
    out = ""
    for p in sorted(degs, reverse=True):
        c = rng.choice([c for c in range(-7, 8) if c])
        t = f"{abs(c)}" if p == 0 else (f"{abs(c)}*" if abs(c) != 1 else "") + x + (f"^{p}" if p > 1 else "")
        out += (" - " if c < 0 else " + ") + t if out else ("-" if c < 0 else "") + t
    return out


def syms_except(rng, k, avoid):
    """k distinct symbols that do not clash with the helper names (wildcards, procedure arguments) a template uses."""
    return rng.sample([x for x in SYMBOLS if x not in avoid], k)


def dollar_preproc_chain(rng):
    x, = syms(rng, 1); a = rng.randint(1, 3); c = rng.randint(1, 4); k = rng.randint(2, 9); e = rng.choice(NAMES[:6])
    return (f"Declare symbol {x}. With preprocessor dollar assignments, set $a to {a}, then set $b to $a^2 + {c}. "
            f"Define {e} = {x}^$a + {k}*{x}^$b + $a*$b. Print {e}.",
            f"{decl([x])}\n#$a = {a};\n#$b = $a^2 + {c};\nLocal {e} = {x}^$a + {k}*{x}^$b + $a*$b;\nPrint;\n.end", [e])


def dollar_runtime_count(rng):
    x, y = syms(rng, 2); n = rng.randint(2, 6); c = rng.randint(1, 5)
    return (f"Declare symbols {x}, {y}. Define E = ({x} + {c}*{y})^{n} + {x}^{n + 2}. After a .sort, count the terms of E at run time in a dollar variable $n "
            f"(start it at 0 with a preprocessor assignment and add 1 for every term). In the next module define N = $n*{y}. Print E and N.",
            f"{decl([x, y])}\nLocal E = ({x} + {c}*{y})^{n} + {x}^{n + 2};\n.sort\n#$n = 0;\n$n = $n + 1;\nModuleOption sum $n;\n.sort\n"
            f"Local N = $n*{y};\nPrint;\n.end", ["E", "N"])


def dollar_termsin(rng):
    """termsin_ (FORM 5 manual, functions: the number of terms of an expression), used in a preprocessor dollar assignment after a .sort.
    Added 11 Dec 2026: termsin_ is in 0 of 16,600 training references (research row 214). Declarations are singular `Symbol`, which FORM reads
    as `Symbols` (checked on the FORM binary, same output)."""
    x, y = syms(rng, 2); n = rng.randint(2, 6); c = rng.randint(1, 5); e = rng.choice("EFGH")
    return (f"Declare the symbols {x} and {y}. Define {e} = ({x} + {c}*{y})^{n}. After a .sort, store the number of terms of {e} in the dollar "
            f"variable $n with the termsin_ function. In the next module define T = $n*{x} + {y}^$n. Print {e} and T.",
            f"Symbol {x};\nSymbol {y};\nLocal {e} = ({x} + {c}*{y})^{n};\n.sort\n#$n = termsin_({e});\nLocal T = $n*{x} + {y}^$n;\nPrint;\n.end", [e, "T"])


def dollar_termsin_two(rng):
    x, = syms(rng, 1); a, b = rng.randint(2, 5), rng.randint(3, 7)
    return (f"Declare the symbol {x}. Define A = (1 + {x})^{a} and B = (1 - {x})^{b} - 1. After a .sort, put the number of terms of A in $a and of B in $b "
            f"with termsin_. In the next module define S = $a + $b and P = {x}^($a*$b). Print A, B, S and P.",
            f"Symbol {x};\nLocal A = (1 + {x})^{a};\nLocal B = (1 - {x})^{b} - 1;\n.sort\n#$a = termsin_(A);\n#$b = termsin_(B);\n"
            f"Local S = $a + $b;\nLocal P = {x}^($a*$b);\nPrint;\n.end", ["A", "B", "S", "P"])


def dollar_termsin_dev(rng):
    x, y = syms(rng, 2); n = rng.randint(3, 6)
    return (f"Declare the symbols {x} and {y}. Define E = ({x} - {y})^{n} + {x}*{y}. After a .sort, count the terms of E with termsin_ into $t, "
            f"then define G = E*$t in the next module. Print G.",
            f"Symbol {x};\nSymbol {y};\nLocal E = ({x} - {y})^{n} + {x}*{y};\n.sort\n#$t = termsin_(E);\nLocal G = E*$t;\nPrint G;\n.end", ["G"])


def dollar_runtime_max(rng):
    x, = syms(rng, 1); degs = rng.sample(range(0, 9), rng.randint(3, 5)); e = rng.choice("ABFG"); pol = dpoly(rng, x, degs)
    return (f"Declare symbol {x}. Define {e} = {pol}. After a .sort, find the highest power of {x} in {e} at run time and store it in "
            f"the dollar variable $m. In the next module define M = $m and D = {x}^$m - {e}. Print all three expressions.",
            f"{decl([x])}\nLocal {e} = {pol};\n.sort\n#$m = 0;\nif ( count({x},1) > $m ) $m = count_({x},1);\nModuleOption maximum $m;\n.sort\n"
            f"Local M = $m;\nLocal D = {x}^$m - {e};\nPrint;\n.end", [e, "M", "D"])


def dollar_runtime_coeff(rng):
    x, y = syms(rng, 2); n = rng.randint(3, 6); c = rng.randint(2, 5); k = rng.randint(1, n - 1)
    return (f"Declare symbols {x}, {y}. Define E = ({x} + {c})^{n}. After a .sort, store the numerical coefficient of {x}^{k} in E in the dollar variable $c "
            f"at run time. In the next module define C = $c*{y} + 1. Print E and C.",
            f"{decl([x, y])}\nLocal E = ({x} + {c})^{n};\n.sort\n#$c = 0;\nif ( count({x},1) == {k} ) $c = coeff_;\n.sort\nLocal C = $c*{y} + 1;\nPrint;\n.end",
            ["E", "C"])


def dollar_in_id(rng):
    x, y = syms(rng, 2); n = rng.randint(2, 5); r = rng.randint(2, 9); e = rng.choice("EFGH")
    return (f"Declare symbols {x}, {y}. Set the preprocessor dollar variable $r to {r}. Define {e} = ({x} + {y})^{n}, then in the same module replace "
            f"{y} by $r*{x} - 1 with an id statement. Print {e}.",
            f"{decl([x, y])}\n#$r = {r};\nLocal {e} = ({x} + {y})^{n};\nid {y} = $r*{x} - 1;\nPrint;\n.end", [e])


def dollar_do_accumulate(rng):
    x, = syms(rng, 1); k = rng.randint(3, 7); p = rng.randint(1, 3); c = rng.randint(1, 6)
    return (f"Declare symbol {x}. Set the dollar variable $s to 0 in the preprocessor, then use a #do loop over i from 1 to {k} that adds {"i" if p == 1 else f"i^{p}"} to $s "
            f"with preprocessor dollar assignments. Define E = $s*{x} + {c}*{x}^2 - $s. Print E.",
            f"{decl([x])}\n#$s = 0;\n#do i = 1, {k}\n  #$s = $s + `i'^{p};\n#enddo\nLocal E = $s*{x} + {c}*{x}^2 - $s;\nPrint;\n.end", ["E"])


def dollar_runtime_sum(rng):
    x, y = syms(rng, 2); degs = rng.sample(range(0, 7), rng.randint(3, 5)); p = rng.randint(2, 3)
    pol = dpoly(rng, x, degs)
    return (f"Declare symbols {x}, {y}. Define A = {pol}. After a .sort, add up the numerical coefficients of all terms of A in the dollar variable $s "
            f"at run time. In the next module define B = ({y} + $s)^{p}. Print A and B.",
            f"{decl([x, y])}\nLocal A = {pol};\n.sort\n#$s = 0;\n$s = $s + coeff_;\nModuleOption sum $s;\n.sort\nLocal B = ({y} + $s)^{p};\nPrint;\n.end",
            ["A", "B"])


def dollar_multi_print(rng):
    x, y = syms(rng, 2); k = rng.randint(2, 4); e = rng.choice("QRTW")
    return (f"Declare symbols {x}, {y}. Set the preprocessor dollar variable $k to {k}. Define {e}1 = ({x} + {y})^$k and {e}2 = ({x} - {y})^$k. "
            f"After a .sort define {e}3 = {e}1 - {e}2. Print all three expressions.",
            f"{decl([x, y])}\n#$k = {k};\nLocal {e}1 = ({x} + {y})^$k;\nLocal {e}2 = ({x} - {y})^$k;\n.sort\nLocal {e}3 = {e}1 - {e}2;\nPrint;\n.end",
            [f"{e}1", f"{e}2", f"{e}3"])


def dollar_runtime_id(rng):
    x, y = syms(rng, 2); n = rng.randint(2, 5); c = rng.randint(1, 5); k = rng.randint(2, 4)
    return (f"Declare symbols {x}, {y}. Define A = ({x} + {c})^{n} and B = {y}^2 + {k}*{y}. After a .sort, count the terms of A at run time in the dollar "
            f"variable $t. In the next module replace {y} by $t*{x} with an id statement. Print A and B.",
            f"{decl([x, y])}\nLocal A = ({x} + {c})^{n};\nLocal B = {y}^2 + {k}*{y};\n.sort\n#$t = 0;\nif ( expression(A) ) $t = $t + 1;\nModuleOption sum $t;\n.sort\n"
            f"id {y} = $t*{x};\nPrint;\n.end", ["A", "B"])


def dollar_preproc_if_dev(rng):
    x, y = syms(rng, 2); n = rng.randint(1, 5); t = rng.randint(2, 4)
    big, small = f"({x} + {y})^$n", f"({x} - {y})^$n + {x}"
    return (f"Declare symbols {x}, {y}. Set the preprocessor dollar variable $n to {n}. With a preprocessor #if on $n, define E = {big} when $n is larger "
            f"than {t}, and E = {small} otherwise. Print E.",
            f"{decl([x, y])}\n#$n = {n};\n#if `$n' > {t}\nLocal E = {big};\n#else\nLocal E = {small};\n#endif\nPrint;\n.end", ["E"])


def dollar_runtime_min_dev(rng):
    x, = syms(rng, 1); degs = rng.sample(range(1, 9), rng.randint(3, 4)); pol = dpoly(rng, x, degs)
    return (f"Declare symbol {x}. Define E = {pol}. After a .sort, find the lowest power of {x} in E at run time and store it in the dollar variable $m. "
            f"In the next module define F = E*{x}^(-$m). Print E and F.",
            f"{decl([x])}\nLocal E = {pol};\n.sort\n#$m = 100;\nif ( count({x},1) < $m ) $m = count_({x},1);\nModuleOption minimum $m;\n.sort\n"
            f"Local F = E*{x}^(-$m);\nPrint;\n.end", ["E", "F"])


def tut_substitute_bracket(rng):
    a, b, c = syms(rng, 3); n = rng.randint(2, 4); k = rng.randint(2, 4)
    return (f"Declare symbols {a}, {b}, {c}. Define E = ({a} + {b})^{n}. In a second module replace {b} by {c} - {k}*{a}. In a third module, bracket the "
            f"result in {a} and print E with one term per line (Print +s).",
            f"Symbols {a}, {b}, {c};\nLocal E = ({a} + {b})^{n};\n.sort\nid {b} = {c} - {k}*{a};\n.sort\nBracket {a};\nPrint +s;\n.end", ["E"])


def tut_procedure_shift(rng):
    x, y = syms_except(rng, 2, "vs"); c, d = rng.randint(1, 5), rng.randint(1, 5); degs = rng.sample(range(0, 4), 3)
    pol = dpoly(rng, x, degs)
    return (f"Declare symbols {x}, {y}. Write a procedure shift(v, s) that replaces the symbol v by v + s. Define E = ({pol})*{y}. After a .sort, call "
            f"shift({x}, {c}); after another .sort call shift({y}, {d}). Print E with Print +s.",
            f"Symbols {x}, {y};\n#procedure shift(v, s)\n  id `v' = `v' + `s';\n#endprocedure\nLocal E = ({pol})*{y};\n.sort\n#call shift({x}, {c})\n.sort\n"
            f"#call shift({y}, {d})\nPrint +s;\n.end", ["E"])


def tut_factorial_repeat(rng):
    x, = syms(rng, 1); n1, n2 = rng.sample(range(2, 8), 2); m = rng.randint(2, 5); f = rng.choice(["fac", "fact", "g"])
    return (f"Declare symbol {x} and a commuting function {f}. Define E = {f}({n1})*{x} + {f}({n2})*{x}^2. Evaluate {f} as a factorial with a repeat loop "
            f"using {f}(k) = k*{f}(k-1) for positive k, and {f}(0) = 1. After a .sort multiply E by ({x} - {m}). In a last module bracket in {x} and print E "
            f"with Print +s.",
            f"Symbols {x}, k;\nCFunction {f};\nLocal E = {f}({n1})*{x} + {f}({n2})*{x}^2;\nrepeat;\n  id {f}(k?pos_) = k*{f}(k-1);\nendrepeat;\nid {f}(0) = 1;\n"
            f".sort\nMultiply ({x} - {m});\n.sort\nBracket {x};\nPrint +s;\n.end", ["E"])


def tut_recursion_do(rng):
    x, = syms(rng, 1); a, b = rng.randint(1, 3), rng.randint(1, 3); c = rng.randint(1, 2); N = rng.randint(3, 6); P = rng.choice("PTHL"); c1 = x if c == 1 else f"{c}*{x}"
    return (f"Declare symbol {x}. Define {P}0 = 1 and {P}1 = {c1}. Use a #do loop over i from 2 to {N}, with a .sort in each pass, to define "
            f"{P}i = {a}*{x}*{P}(i-1) - {b}*{P}(i-2). Print only {P}{N}.",
            f"{decl([x])}\nLocal {P}0 = 1;\nLocal {P}1 = {c1};\n.sort\n#do i = 2, {N}\n  Local {P}`i' = {a}*{x}*{P}{{`i'-1}} - {b}*{P}{{`i'-2}};\n  .sort\n#enddo\n"
            f"Print {P}{N};\n.end", [f"{P}{N}"])


def tut_derivative(rng):
    x, = syms_except(rng, 1, "n"); degs = rng.sample(range(0, 6), rng.randint(3, 5)); pol = dpoly(rng, x, degs)
    return (f"Declare symbol {x}. Define E = {pol}. Differentiate with respect to {x} using pattern matching: in a second module define D = E*dx, replace "
            f"{x}^n?*dx by n*{x}^(n-1) and set the leftover dx to 0. In a third module do the same to D to get D2. Print E, D and D2.",
            f"Symbols {x}, dx, n;\nLocal E = {pol};\n.sort\nLocal D = E*dx;\nid {x}^n?*dx = n*{x}^(n-1);\nid dx = 0;\n.sort\nLocal D2 = D*dx;\n"
            f"id {x}^n?*dx = n*{x}^(n-1);\nid dx = 0;\nPrint;\n.end", ["E", "D", "D2"])


def tut_table_function(rng):
    x, y = syms(rng, 2); t = rng.choice("TUV"); vals = [rng.randint(1, 6) for _ in range(3)]; f = rng.choice(["f", "h"])
    fills = [f"{x} + {vals[0]}", f"{x} - {vals[1]}*{y}", f"{vals[2]}*{y}^2" if vals[2] > 1 else f"{y}^2"]
    i, j = rng.sample([1, 2, 3], 2)
    return (f"Declare symbols {x}, {y}, a table {t} with one index from 1 to 3, and a commuting function {f}. Fill {t}(1) = {fills[0]}, {t}(2) = {fills[1]}, "
            f"{t}(3) = {fills[2]}. Define E = {f}({i})*{f}({j}) + {f}(3). After a .sort replace {f}(k) by {t}(k) for every k. In a last module bracket "
            f"in {x} and print E with Print +s.",
            f"Symbols {x}, {y}, k;\nCFunction {f};\nTable {t}(1:3);\nFill {t}(1) = {fills[0]};\nFill {t}(2) = {fills[1]};\nFill {t}(3) = {fills[2]};\n"
            f"Local E = {f}({i})*{f}({j}) + {f}(3);\n.sort\nid {f}(k?) = {t}(k);\n.sort\nBracket {x};\nPrint +s;\n.end", ["E"])


def tut_bracket_extract(rng):
    x, y = syms(rng, 2); n = rng.randint(3, 5); a = rng.randint(1, 4); k = rng.randint(1, n - 1); m = rng.randint(2, 5)
    return (f"Declare symbols {x}, {y}. Define E = ({x} + {a}*{y})^{n} + {y}. Bracket in {x} and sort. In the next module take C = the coefficient of {x}^{k} "
            f"in E and R = the part of E without {x}, using E[...], and drop E. In a last module replace {y} by {m}*{y} + 1 and print C and R with Print +s.",
            f"Symbols {x}, {y};\nLocal E = ({x} + {a}*{y})^{n} + {y};\nBracket {x};\n.sort\nDrop E;\nLocal C = E[{x}^{k}];\nLocal R = E[1];\n.sort\n"
            f"id {y} = {m}*{y} + 1;\nPrint +s;\n.end", ["C", "R"])


def tut_symmetric_function(rng):
    a, b, c = syms(rng, 3); k = rng.randint(2, 6); m = rng.randint(1, 4); f = rng.choice(["f", "g", "phi"])
    return (f"Declare symbols {a}, {b}, {c} and a symmetric commuting function {f}. Define E = {f}({b}, {a}) + {k}*{f}({a}, {b}) + {m}*{f}({c}, {a}). "
            f"Print E after the first module. In a second module replace {f}(x1?, x2?) by x1*x2 + x1 + x2. In a third module bracket in {a} and print E with Print +s.",
            f"Symbols {a}, {b}, {c}, x1, x2;\nCFunction {f}(symmetric);\nLocal E = {f}({b}, {a}) + {k}*{f}({a}, {b}) + {m}*{f}({c}, {a});\nPrint;\n.sort\n"
            f"id {f}(x1?, x2?) = x1*x2 + x1 + x2;\n.sort\nBracket {a};\nPrint +s;\n.end", ["E"])


def tut_procedure_truncate_dev(rng):
    x, y = syms_except(rng, 2, "vn"); m, k = rng.randint(2, 5), rng.randint(2, 4); n = rng.randint(2, 4)
    return (f"Declare symbols {x}, {y}. Write a procedure trunc(v, n) that discards every term with a power of v above n. Define E = (1 + {x})^{m}*(1 - {y}*{x})^{k}. "
            f"After a .sort call trunc({x}, {n}). After another .sort bracket in {x} and print E with Print +s.",
            f"Symbols {x}, {y};\n#procedure trunc(v, n)\n  if ( count(`v',1) > `n' ) discard;\n#endprocedure\nLocal E = (1 + {x})^{m}*(1 - {y}*{x})^{k};\n"
            f".sort\n#call trunc({x}, {n})\n.sort\nBracket {x};\nPrint +s;\n.end", ["E"])


def tut_fibonacci_repeat_dev(rng):
    x, = syms(rng, 1); n1, n2 = rng.sample(range(3, 12), 2); c = rng.randint(1, 5)
    return (f"Declare symbol {x} and a commuting function fib. Define E = fib({n1})*{x} + fib({n2}). Evaluate fib with a repeat loop using "
            f"fib(k) = fib(k-1) + fib(k-2) for k larger than 1, fib(1) = 1 and fib(0) = 0. After a .sort replace {x} by {x} + {c}. In a last module print E "
            f"with Print +s.",
            f"Symbols {x}, k;\nCFunction fib;\nLocal E = fib({n1})*{x} + fib({n2});\nrepeat;\n  id fib(k?{{>1}}) = fib(k-1) + fib(k-2);\nendrepeat;\n"
            f"id fib(1) = 1;\nid fib(0) = 0;\n.sort\nid {x} = {x} + {c};\n.sort\nPrint +s;\n.end", ["E"])


V4_TEMPLATES = {"dollar_variables": [dollar_termsin, dollar_termsin_two, dollar_termsin_dev, dollar_preproc_chain, dollar_runtime_count, dollar_runtime_max, dollar_runtime_coeff, dollar_in_id, dollar_do_accumulate,
                                     dollar_runtime_sum, dollar_multi_print, dollar_runtime_id, dollar_preproc_if_dev, dollar_runtime_min_dev],
                "tutorial": [tut_substitute_bracket, tut_procedure_shift, tut_factorial_repeat, tut_recursion_do, tut_derivative, tut_table_function,
                             tut_bracket_extract, tut_symmetric_function, tut_procedure_truncate_dev, tut_fibonacci_repeat_dev]}



# Version 5 (12 December 2026): substitution, nested patterns, numerical evaluation, vector operations and symmetric functions, the public
# features with no bank task near them (plan/lanes/form_training.md, 11:00). Written from the FORM 5 manual; no public task text is used.
def frac(rng):
    a, b = rng.randint(1, 9), rng.choice([2, 3, 4, 5, 6, 7])
    return f"{a}/{b}"


def sub_shift(rng):
    x, y = syms(rng, 2); c = rng.randint(1, 6); p = poly(rng, x, rng.randint(2, 3)); e = rng.choice(NAMES[:4])
    return (f"Declare symbols {x}, {y}. Define {e} = {p}. Replace {x} by {y} + {c}. Print {e}.",
            f"Symbols {x}, {y};\nLocal {e} = {p};\nid {x} = {y} + {c};\nPrint;\n.end", [e])


def sub_function(rng):
    x, y = syms(rng, 2); c = rng.randint(1, 5); k = rng.randint(2, 4)
    return (f"Declare symbols {x}, {y} and the function f. Define E = f({x}) + {k}*f({y}). Replace every f(z), for any symbol z, by z^2 + {c}. Print E.",
            f"Symbols {x}, {y}, z;\nCFunction f;\nLocal E = f({x}) + {k}*f({y});\nid f(z?) = z^2 + {c};\nPrint;\n.end", ["E"])


def sub_two_steps(rng):
    x, y, w = syms_except(rng, 3, "z"); a, b = rng.randint(1, 4), rng.randint(1, 4); n = rng.randint(2, 3)
    return (f"Declare symbols {x}, {y}, {w}. Define E = ({x} + {a})^{n}. Replace {x} by {y} - {b}. Then, in a new module, replace {y} by 2*{w}. Print E.",
            f"Symbols {x}, {y}, {w};\nLocal E = ({x} + {a})^{n};\nid {x} = {y} - {b};\n.sort\nid {y} = 2*{w};\nPrint;\n.end", ["E"])


def sub_product_dev(rng):
    x, y, w = syms(rng, 3); n = rng.randint(2, 3); c = rng.randint(2, 5)
    return (f"Declare symbols {x}, {y}, {w}. Define F = ({x} + {y})^{n}. Replace the product {x}*{y} by {c}*{w}. Print F.",
            f"Symbols {x}, {y}, {w};\nLocal F = ({x} + {y})^{n};\nid {x}*{y} = {c}*{w};\nPrint;\n.end", ["F"])


def nest_inner(rng):
    a, b = syms_except(rng, 2, "z"); k = rng.randint(2, 4)
    return (f"Declare symbols {a}, {b} and functions f, g. Define E = f(g({a})) + {k}*f(g({b})). Replace every f(g(z)), for any symbol z, by z^2. Print E.",
            f"Symbols {a}, {b}, z;\nCFunctions f, g;\nLocal E = f(g({a})) + {k}*f(g({b}));\nid f(g(z?)) = z^2;\nPrint;\n.end", ["E"])


def nest_two_args(rng):
    a, b, c = syms_except(rng, 3, "uv"); k = rng.randint(2, 5)
    return (f"Declare symbols {a}, {b}, {c} and the function f. Define E = f({a}, {b}) + f({b}, {c}). Replace every f(u, v), for any symbols u and v, by u*v + {k}*u. Print E.",
            f"Symbols {a}, {b}, {c}, u, v;\nCFunction f;\nLocal E = f({a}, {b}) + f({b}, {c});\nid f(u?, v?) = u*v + {k}*u;\nPrint;\n.end", ["E"])


def nest_repeat_dev(rng):
    a, = syms_except(rng, 1, "z"); n = rng.randint(2, 4); inner = a
    for _ in range(n):
        inner = f"f({inner})"
    return (f"Declare the symbol {a} and the function f. Define E = {inner}. Using repeat, replace f(z) by z + 1 for any symbol z until no f remains. Print E.",
            f"Symbols {a}, z;\nCFunction f;\nLocal E = {inner};\nrepeat;\n  id f(z?) = z + 1;\nendrepeat;\nPrint;\n.end", ["E"])


def num_rational(rng):
    a, b, c = frac(rng), frac(rng), frac(rng)
    return (f"Compute E = {a} + {b} - {c} exactly as a rational number. Print E.",
            f"Local E = {a} + {b} - {c};\nPrint;\n.end", ["E"])


def num_at_point(rng):
    x, = syms(rng, 1); p = poly(rng, x, 3); v = frac(rng)
    return (f"Declare symbol {x}. Define E = {p}. Evaluate E at {x} = {v} exactly. Print E.",
            f"Symbol {x};\nLocal E = {p};\nid {x} = {v};\nPrint;\n.end", ["E"])


def num_power_dev(rng):
    a = frac(rng); n = rng.randint(2, 4); c = rng.randint(1, 9)
    return (f"Compute G = ({a})^{n} - {c} exactly. Print G.", f"Local G = ({a})^{n} - {c};\nPrint;\n.end", ["G"])


def vec_dot(rng):
    a, b = syms(rng, 2); c, d = rng.randint(1, 4), rng.randint(1, 4)
    return (f"Declare vectors p, q and symbols {a}, {b}. Define E = ({a}*p + {c}*q).({b}*p - {d}*q), a dot product. Print E.",
            f"Vectors p, q;\nSymbols {a}, {b};\nIndex mu;\nLocal E = ({a}*p(mu) + {c}*q(mu))*({b}*p(mu) - {d}*q(mu));\nPrint;\n.end", ["E"])


def vec_index(rng):
    c, d = rng.randint(1, 4), rng.randint(1, 4); i = rng.choice(INDICES[:4])
    return (f"Declare vectors p, q and the index {i}. Define E = (p({i}) + {c}*q({i}))*(p({i}) - {d}*q({i})), summed over {i}. Print E in dot products.",
            f"Vectors p, q;\nIndex {i};\nLocal E = (p({i}) + {c}*q({i}))*(p({i}) - {d}*q({i}));\nPrint;\n.end", ["E"])


def vec_replace_dev(rng):
    s, = syms_except(rng, 1, "pqk"); c = rng.randint(2, 5)
    return (f"Declare vectors p, q, k and the symbol {s}. Define F = (p + q).(k + {c}*q). Replace the dot product p.q by {s}. Print F.",
            f"Vectors p, q, k;\nSymbol {s};\nIndex mu;\nLocal F = (p(mu) + q(mu))*(k(mu) + {c}*q(mu));\nid p.q = {s};\nPrint;\n.end", ["F"])


def sym_function(rng):
    a, b = syms(rng, 2); k = rng.randint(2, 5)
    return (f"Declare symbols {a}, {b} and a symmetric function f. Define E = f({b}, {a}) + {k}*f({a}, {b}). Print E.",
            f"Symbols {a}, {b};\nCFunction f(symmetric);\nLocal E = f({b}, {a}) + {k}*f({a}, {b});\nPrint;\n.end", ["E"])


def antisym_function(rng):
    a, b = syms(rng, 2); k = rng.randint(2, 5)
    return (f"Declare symbols {a}, {b} and an antisymmetric function g. Define E = g({b}, {a}) + {k}*g({a}, {b}) + g({a}, {a}). Print E.",
            f"Symbols {a}, {b};\nCFunction g(antisymmetric);\nLocal E = g({b}, {a}) + {k}*g({a}, {b}) + g({a}, {a});\nPrint;\n.end", ["E"])


def sym_tensor_dev(rng):
    i, j = rng.sample(INDICES[:4], 2); k = rng.randint(2, 4)
    return (f"Declare the indices {i}, {j}, a symmetric tensor t and an antisymmetric tensor u. Define E = t({j},{i}) - {k}*t({i},{j}) + u({j},{i}) + u({i},{j}). Print E.",
            f"Indices {i}, {j};\nTensor t(symmetric), u(antisymmetric);\nLocal E = t({j},{i}) - {k}*t({i},{j}) + u({j},{i}) + u({i},{j});\nPrint;\n.end", ["E"])


V5_TEMPLATES = {"substitution": [sub_shift, sub_function, sub_two_steps, sub_product_dev], "nested_patterns": [nest_inner, nest_two_args, nest_repeat_dev],
                "numerical_eval": [num_rational, num_at_point, num_power_dev], "vector_operations": [vec_dot, vec_index, vec_replace_dev],
                "symmetric_antisymmetric": [sym_function, antisym_function, sym_tensor_dev]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--per-template", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", choices=["v1", "v4", "v5"], default="v1", help="v1: the templates of v1 to v3; v4: dollar variables and tutorial programs; v5: substitution, nested patterns, numbers, vectors, symmetry")
    ap.add_argument("--never", type=Path, help="never.json; drop tasks whose reference has the shape of a public, held-out or reserved program")
    args = ap.parse_args()
    table = {"v1": TEMPLATES, "v4": V4_TEMPLATES, "v5": V5_TEMPLATES}[args.set]
    rng = random.Random(args.seed)
    made, seen, wanted = [], set(), []
    for feature, templates in table.items():
        for template in templates:
            for _ in range(args.per_template * 3):
                instruction, reference, *names = template(rng)
                if instruction in seen:
                    continue
                seen.add(instruction)
                made.append({"feature": feature, "template": template.__name__, "instruction": instruction, "reference": reference})
                wanted.append(names[0] if names else [])
                if sum(m["template"] == template.__name__ for m in made) >= args.per_template:
                    break
    runner = FormRunner(HERE / "tools/form-5.0.2/form-5.0.2-x86_64-linux/form", slots=4)

    def answer(task):
        r = runner.run(task["reference"])
        return dict(all_printed(r["stdout"])) if r["status"] == "ok" else None
    with ThreadPoolExecutor(4) as pool:
        printed = list(pool.map(answer, made))
    forbidden = set(json.loads(args.never.read_text())["never"]) if args.never else None
    if forbidden is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from twins import mark
    kept = {"train": [], "dev": []}
    dropped, twins_dropped = [], []
    for i, (task, got, names) in enumerate(zip(made, printed, wanted)):
        if not got or any(n not in got for n in names):
            dropped.append(task["template"])
            continue
        if forbidden is not None and mark(task["reference"]) in forbidden:
            twins_dropped.append(task["template"])
            continue
        split = "dev" if task["template"].endswith("_dev") else "train"
        kept[split].append({"id": f"drill_{split}_{i}", "set": "drill", **task, "printed": got})
    args.out.mkdir(parents=True, exist_ok=True)
    for split, rows in kept.items():
        (args.out / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = {"made": len(made), "train": len(kept["train"]), "dev": len(kept["dev"]), "dropped by template": {t: dropped.count(t) for t in set(dropped)},
              "by feature": {f: [sum(r["feature"] == f for r in kept[s]) for s in ("train", "dev")] for f in table}}
    if forbidden is not None:
        report["twins dropped by template"] = {t: twins_dropped.count(t) for t in sorted(set(twins_dropped))}
        report["kept by template"] = {t.__name__: sum(r["template"] == t.__name__ for s in kept.values() for r in s) for ts in table.values() for t in ts}
        report["never file"] = str(args.never)
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    print("DRILL " + json.dumps(report))

if __name__ == "__main__":
    main()
