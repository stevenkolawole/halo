"""Build FORM tasks from pieces, so that the result is known by construction. No model is asked and nothing is paid.

A task is a source (a polynomial, or a tensor expression), 0 to 3 steps that change it, and a way to print it. Every piece gives
the FORM code, the same thing in plain words and the same thing in Python. A task is kept only if FORM's result equals the
Python result, which never sees the FORM program. So the words, the program and the result are three separate tellings of one rule.
A model later rewrites the words (solve_tasks.py checks that the result can still be found from them).
"""
import argparse, collections, itertools, json, math, random, re, sys
from pathlib import Path

import sympy as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "form_test/code"))
from check_program import check, printed_expressions
from overlap import book_match, matches, public_tasks
from run_form import FormRunner
from twins import shape_of

FORM = HERE.parents[1] / "form_test/tools/form-5.0.2/form-5.0.2-x86_64-linux/form"
TENSORS = 0.25  # share of tasks with vectors, indices and traces
LETTERS, EXPRESSIONS = list("abcrstuvwxyz"), ["F", "G", "H", "Q", "R", "W", "E", "Poly", "Res", "Amp"]


class Draft:
    """One task under construction. `value` is the current expression as sympy sees it."""

    def __init__(self, rng):
        self.rng, self.names = rng, rng.sample(LETTERS, 4)
        self.expressions = rng.sample(EXPRESSIONS, 6)
        self.x, self.y, self.z, self.w = map(sp.Symbol, self.names)
        self.name = self.expressions.pop()
        self.symbols, self.limits, self.declared = set(), {}, []
        self.code, self.words, self.tools, self.features, self.prints = [], [], [], [], {}
        self.value, self.others, self.bracket = None, {}, None
        self.letters = {}

    def use(self, *symbols):
        self.symbols |= {str(s) for s in symbols}

    def functions(self, *names):
        """Commuting or not makes no difference here, because no term ever holds two of them. People write both."""
        self.declared.append(f"{self.rng.choice(['CFunctions', 'Functions'])} {','.join(names)};")

    def add(self, feature, code, words, tool=""):
        self.features.append(feature)
        self.code.append(code.strip("\n"))
        self.words.append(words)
        if tool:
            self.tools.append(tool)

    def rename(self):
        """The current expression gets a successor with a new name."""
        old, self.name = self.name, self.expressions.pop()
        return old, self.name

    def number(self, low=1, high=6):
        return self.rng.randint(low, high)

    def linear(self, *symbols):
        """A short sum such as 2*x - 3*y + 1, as (text, sympy)."""
        value = sum(self.rng.choice([-3, -2, -1, 1, 2, 3]) * s for s in symbols) + self.rng.choice([0, 1, 2, -1])
        self.use(*symbols)
        return text(value), value


def signed(number):
    return f"+ {number}" if number >= 0 else f"- {-number}"


def times(number, what):
    return what if number == 1 else f"-{what}" if number == -1 else f"{number}*{what}"


def text(value):
    return str(value).replace("**", "^").replace(" ", "")


def degrees(value, symbol):
    return sorted({m[0] for m in sp.Poly(value, symbol).monoms()})


def by_power(value, symbol, change):
    """The sum over powers n of symbol of change(n, coefficient)."""
    return sp.expand(sum(change(m[0], c) for m, c in sp.Poly(value, symbol).terms()))


def by_term(value, symbols, change):
    """The sum over the terms of change(powers, the term)."""
    return sp.expand(sum(change(m, c * sp.prod([s ** k for s, k in zip(symbols, m)])) for m, c in sp.Poly(value, *symbols).terms()))


# ---- sources ----

def product(d):
    (a, va), (b, vb) = d.linear(d.x, d.y), d.linear(d.x, d.y)
    n, m = d.number(2, 3), d.number(1, 3)
    d.value = sp.expand(va ** n * vb ** m)
    d.add("algebra", f"Local {d.name} = ({a})^{n}*({b})^{m};", f"Let {d.name} = ({a})^{n}*({b})^{m}, expanded.")


def loop_sum(d):
    n, a, b, p = d.number(3, 6), d.number(1, 4), d.number(0, 5), d.number(1, 2)
    d.use(d.x, d.y)
    d.value = sp.expand(sum((a * i + b) * d.x ** i * d.y ** (p * (n - i)) for i in range(1, n + 1)))
    other = f"{p}*({n}-`i')" if p > 1 else f"{n}-`i'"
    d.add("preprocessor loop", f"Local {d.name} =\n#do i = 1,{n}\n  + {{{a}*`i'+{b}}}*{d.x}^`i'*{d.y}^{{{other}}}\n#enddo\n  ;",
          f"Let {d.name} be the sum over i from 1 to {n} of ({a}*i+{b})*{d.x}^i*{d.y}^({p}*({n}-i)).", "Write the sum with a #do loop.")


def nested_loop(d):
    n, a = d.number(3, 4), d.number(1, 3)
    d.use(d.x, d.y)
    d.value = sp.expand(sum((i + a * j) * d.x ** i * d.y ** j for i in range(1, n + 1) for j in range(i, n + 1)))
    d.add("nested preprocessor loops", f"Local {d.name} =\n#do i = 1,{n}\n#do j = `i',{n}\n  + {{`i'+{a}*`j'}}*{d.x}^`i'*{d.y}^`j'\n#enddo\n#enddo\n  ;",
          f"Let {d.name} be the sum over all pairs i, j with 1 <= i <= j <= {n} of (i+{a}*j)*{d.x}^i*{d.y}^j.", "Use two nested #do loops.")


def table_values(d):
    n = d.number(3, 5)
    values = [d.number(-9, 12) or 7 for _ in range(n)]
    d.use(d.x, d.y)
    d.value = sp.expand(sum(v * d.x ** k * d.y for k, v in enumerate(values, 1)) + values[0] * values[-1])
    fills = "\n".join(f"Fill tab({k}) = {v};" for k, v in enumerate(values, 1))
    d.add("table", f"Table tab(1:{n});\n{fills}\nLocal {d.name} = tab(1)*tab({n}) + {d.y}*(" + "+".join(f"tab({k})*{d.x}^{k}" for k in range(1, n + 1)) + ");",
          f"A table tab has the entries " + ", ".join(f"tab({k}) = {v}" for k, v in enumerate(values, 1)) +
          f". Let {d.name} = tab(1)*tab({n}) + {d.y}*(sum over k from 1 to {n} of tab(k)*{d.x}^k).", "Declare tab with Table and give its entries with Fill.")


def table_recursion(d):
    n, a, b, c0, c1 = d.number(4, 7), d.number(1, 3), d.number(-2, 3) or 1, d.number(0, 2), d.number(1, 3)
    c = [c0, c1]
    for k in range(2, n + 1):
        c.append(a * c[-1] + b * c[-2])
    d.use(d.x)
    d.value = sp.expand(sum(v * d.x ** k for k, v in enumerate(c)))
    d.add("recursive table", f"Table rec(0:{n});\nFill rec(0) = {c0};\nFill rec(1) = {c1};\n#do k = 2,{n}\n  Fill rec(`k') = {a}*rec({{`k'-1}}) + ({b})*rec({{`k'-2}});\n#enddo\n"
          f"Local {d.name} = " + " + ".join(f"rec({k})*{d.x}^{k}" for k in range(n + 1)) + ";",
          f"The numbers rec(k) are given by rec(0) = {c0}, rec(1) = {c1} and rec(k) = {a}*rec(k-1) + ({b})*rec(k-2) for k >= 2. Let {d.name} be the sum over k from 0 to {n} of rec(k)*{d.x}^k.",
          "Store rec in a table that is filled inside a #do loop.")


def table_two_arguments(d):
    n, a = d.number(2, 3), d.number(1, 4)
    d.use(d.x, d.y)
    rows = [a * d.x, d.x ** 2 - a, d.x ** 3 + a * d.x][:n]
    k1, k2 = d.number(1, n), d.number(1, n)
    d.value = sp.expand(rows[k1 - 1].subs(d.x, d.y + 1) * rows[k2 - 1].subs(d.x, 2 * d.y))
    d.add("table with an argument", f"Table tab(1:{n},{d.x}?);\n" + "\n".join(f"Fill tab({k}) = {text(r)};" for k, r in enumerate(rows, 1)) +
          f"\nLocal {d.name} = tab({k1},{d.y}+1)*tab({k2},2*{d.y});",
          "The polynomials tab(k," + str(d.x) + ") are " + ", ".join(f"tab({k},{d.x}) = {text(r)}" for k, r in enumerate(rows, 1)) + f". Let {d.name} = tab({k1},{d.y}+1)*tab({k2},2*{d.y}).",
          "Use a table with one index and one extra argument.")


def expression_recursion(d):
    n, a, b = d.number(3, 5), d.number(1, 3), d.number(1, 3)
    base, last = f"{d.name}a", d.name
    d.use(d.x)
    p = [sp.Integer(1), d.x]
    for k in range(2, n + 1):
        p.append(sp.expand(a * d.x * p[-1] - b * (k - 1) * p[-2]))
    d.value = p[n]
    drop = ",".join(f"pol{k}" for k in range(n + 1))
    d.add("recursion over expressions", f"Local pol0 = 1;\nLocal pol1 = {d.x};\n.sort\n#do k = 2,{n}\n  Skip;\n  Local pol`k' = {a}*{d.x}*pol{{`k'-1}} - {b}*{{`k'-1}}*pol{{`k'-2}};\n  .sort\n#enddo\n"
          f"Local {last} = pol{n};\n.sort\nDrop {drop};",
          f"Polynomials pol(k) are given by pol(0) = 1, pol(1) = {d.x} and pol(k) = {a}*{d.x}*pol(k-1) - {b}*(k-1)*pol(k-2). Let {last} = pol({n}).",
          "Build one polynomial per module from the two before it.")


def function_recursion(d):
    n, a, b = d.number(4, 6), d.number(1, 3), d.number(1, 3)
    d.functions("rf")
    d.use(d.x, d.y)
    f = [sp.Integer(1), d.x]
    for k in range(2, n + 1):
        f.append(sp.expand(a * d.x * f[-1] + b * d.y * f[-2]))
    d.value = f[n]
    d.add("recursion with repeat", f"Local {d.name} = rf({n});\nrepeat;\n  id rf(0) = 1;\n  id rf(1) = {d.x};\n  id rf(n?) = {a}*{d.x}*rf(n-1) + {b}*{d.y}*rf(n-2);\nendrepeat;",
          f"A function satisfies rf(0) = 1, rf(1) = {d.x} and rf(n) = {a}*{d.x}*rf(n-1) + {b}*{d.y}*rf(n-2) for n >= 2. Let {d.name} = rf({n}), worked out completely.",
          "Use the recursion as an id statement inside repeat.")


def cut_series(d):
    n, a, b = d.number(3, 5), d.number(2, 4), d.number(1, 3)
    d.limits[str(d.x)] = n
    d.use(d.x, d.y)
    one, two = sum((a * d.x * d.y) ** j for j in range(n + 1)), sum(sp.Rational(b ** j, math.factorial(j)) * d.x ** j for j in range(n + 1))
    d.value = by_power(one * two, d.x, lambda k, c: c * d.x ** k if k <= n else 0)
    d.add("cut power series", f"Local {d.name} = sum_(j,0,{n},({a}*{d.x}*{d.y})^j)*sum_(j,0,{n},{b}^j*{d.x}^j*invfac_(j));",
          f"Let {d.name} be the product of the power series of 1/(1-{a}*{d.x}*{d.y}) and exp({b}*{d.x}) in {d.x}, with all powers of {d.x} above {n} dropped, also in everything that follows.",
          f"Declare {d.x} with a highest power of {n}.")


def argument_list(d):
    items = d.rng.sample([d.y, d.z, 2, 3, 5, 7, d.y + 1], d.number(3, 4))
    d.functions("al")
    d.use(d.x, d.y, d.z)
    k = d.number(1, 2)
    value = sp.Integer(1)
    for item in reversed(items):
        value = sp.expand(item ** k + d.x * value)
    d.value = value
    d.add("argument-field wildcards", f"Local {d.name} = al({','.join(text(i) for i in items)});\nrepeat id al(x1?,?rest) = x1^{k} + {d.x}*al(?rest);\nid al = 1;",
          f"For a list of arguments, al(first, rest) = first^{k} + {d.x}*al(rest), and al without arguments is 1. Let {d.name} = al({', '.join(text(i) for i in items)}), worked out completely.",
          "Use an argument-field wildcard such as ?rest.")
    d.symbols.add("x1")


def nested_functions(d):
    pairs = [(d.number(2, 9), d.rng.choice([d.x, d.y, d.z]), d.number(1, 5)) for _ in range(3)]
    d.functions("outer", "inner")
    d.use(d.x, d.y, d.z)
    d.symbols.add("x1")
    p = d.number(1, 2)
    d.value = sp.expand(sum(c * (n * s ** p + n ** 2) for c, s, n in pairs))
    d.add("nested patterns", f"Local {d.name} = " + " + ".join(f"{c}*outer(inner({s},{n}))" for c, s, n in pairs) + f";\nid outer(inner(x1?,n?)) = n*x1^{p} + n^2;",
          f"Let {d.name} = " + " + ".join(f"{c}*outer(inner({s},{n}))" for c, s, n in pairs) + f", and replace every outer(inner(u1,n)), for any u1 and any number n, by n*u1^{p} + n^2.",
          "Match the inner function inside the argument of the outer one.")


def wildcard_set(d):
    ks = d.rng.sample(range(1, 10), 4)
    few = sorted(d.rng.sample(ks, 2))
    d.functions("wf")
    d.use(d.x, d.y)
    a = d.number(2, 4)
    d.value = sp.expand(sum((k * d.x if k in few else d.y ** 2 + a * k) for k in ks))
    d.add("wildcards and sets", f"Local {d.name} = " + " + ".join(f"wf({k})" for k in ks) + f";\nid wf(n?{{{few[0]},{few[1]}}}) = n*{d.x};\nid wf(n?) = {d.y}^2 + {a}*n;",
          f"Let {d.name} = " + " + ".join(f"wf({k})" for k in ks) + f", where wf(n) is n*{d.x} if n is {few[0]} or {few[1]}, and {d.y}^2 + {a}*n for every other n.",
          "Restrict a wildcard to a set.")


def loop_with_if(d):
    n, cut, a = d.number(5, 7), d.number(2, 4), d.number(2, 5)
    d.use(d.x, d.y)
    d.value = sp.expand(sum((i * d.x ** i if i <= cut else a * d.y ** (i - cut)) for i in range(1, n + 1)))
    d.add("preprocessor if in a loop", f"Local {d.name} =\n#do i = 1,{n}\n#if ( `i' <= {cut} )\n  + `i'*{d.x}^`i'\n#else\n  + {a}*{d.y}^{{`i'-{cut}}}\n#endif\n#enddo\n  ;",
          f"Let {d.name} be the sum over i from 1 to {n} of i*{d.x}^i when i is at most {cut}, and of {a}*{d.y}^(i-{cut}) otherwise.", "Use #if inside a #do loop.")


SOURCES = [loop_with_if, product, loop_sum, nested_loop, table_values, table_recursion, table_two_arguments, expression_recursion, function_recursion, cut_series, argument_list, nested_functions, wildcard_set]


# ---- steps: they change the current polynomial ----

def substitute(d):
    s, (new, value) = d.x, d.linear(d.y, d.z)
    d.value = sp.expand(d.value.subs(s, value))
    d.add("substitution", f"id {s} = {new};", f"Replace {s} by {new}.")


def reduce_power(d):
    top = max(degrees(d.value, d.x))
    if top < 2:
        return False
    k = d.number(2, min(3, top))
    new, value = d.linear(d.y)
    d.value = by_power(d.value, d.x, lambda n, c: c * d.x ** (n % k) * value ** (n // k))
    d.add("powers as a pattern", f"id {d.x}^{k} = {new};", f"Replace {d.x}^{k} by {new} as often as it fits in each term, so that no power of {d.x} above {k - 1} is left.")


def only_power(d):
    k = d.rng.choice([n for n in degrees(d.value, d.x) if n > 0] or [0])
    if k < 2:
        return False
    new, value = d.linear(d.z)
    d.value = by_power(d.value, d.x, lambda n, c: c * (value if n == k else d.x ** n))
    d.add("options of id", f"id,only {d.x}^{k} = {new};", f"In the terms where the power of {d.x} is exactly {k}, replace {d.x}^{k} by {new}. Leave all other terms as they are.", "Use id with the option only.")


def differentiate(d):
    k = d.number(1, 2)
    d.value = sp.expand(sp.diff(d.value, d.x, k))
    if k == 1:
        d.add("derivative", f"id {d.x}^n? = n*{d.x}^(n-1);", f"Differentiate it with respect to {d.x}.")
    else:
        d.declared.append("#procedure deriv(v)\n  id `v'^n? = n*`v'^(n-1);\n#endprocedure")
        d.add("procedure", f"#do i = 1,{k}\n  #call deriv({d.x})\n#enddo", f"Differentiate it {k} times with respect to {d.x}.", "Write the derivative as a procedure and call it in a loop.")


def integrate(d):
    d.value = sp.expand(sp.integrate(d.value, (d.x, 0, d.x)))
    d.add("integral", f"id {d.x}^n? = {d.x}^(n+1)/(n+1);", f"Integrate it over {d.x} from 0 to {d.x}.")


def drop_terms(d):
    a, b = d.number(1, 2), d.number(1, 3)
    d.use(d.x, d.y)
    sizes = sorted({a * m[0] + b * m[1] for m in sp.Poly(d.value, d.x, d.y).monoms()})
    if len(sizes) < 3:
        return False
    limit = d.rng.choice(sizes[1:-1])
    d.value = by_term(d.value, (d.x, d.y), lambda m, t: 0 if a * m[0] + b * m[1] > limit else t)
    d.add("conditions on terms", f"if ( count({d.x},{a},{d.y},{b}) > {limit} ) Discard;",
          f"Drop every term for which {a} times its power of {d.x} plus {b} times its power of {d.y} is larger than {limit}.", "Use if with count.")


def treat_apart(d):
    found = degrees(d.value, d.x)
    if len(found) < 2:
        return False
    limit, a, b = d.rng.choice(found[:-1]), d.number(2, 5), d.number(1, 3)
    d.use(d.y)
    d.value = by_power(d.value, d.x, lambda n, c: c * d.x ** n * (a if n > limit else d.y ** b))
    d.add("if and else", f"if ( count({d.x},1) > {limit} );\n  Multiply {a};\nelse;\n  Multiply {d.y}^{b};\nendif;",
          f"Multiply the terms with a power of {d.x} above {limit} by {a}, and all other terms by {d.y}^{b}.")


def swap(d):
    if not d.value.has(d.x) or not d.value.has(d.y) or str(d.x) in d.limits:
        return False
    d.value = sp.expand(d.value.subs({d.x: d.y, d.y: d.x}, simultaneous=True))
    d.add("id and also", f"id {d.x} = {d.y};\nalso {d.y} = {d.x};", f"Exchange {d.x} and {d.y} everywhere, both at the same time.")


def average(d):
    if max(degrees(d.value, d.x)) < 2:
        return False
    d.functions("mom")
    s = d.number(2, 5)
    moment = lambda n: 0 if n % 2 else sp.factorial2(n - 1) * s ** (n // 2) if n else 1
    d.value = by_power(d.value, d.x, lambda n, c: c * moment(n))
    d.add("powers to a recursion", f"id {d.x}^n? = mom(n);\nrepeat;\n  id mom(0) = 1;\n  id mom(1) = 0;\n  id mom(n?) = {s}*(n-1)*mom(n-2);\nendrepeat;",
          f"Replace each power {d.x}^n, also n = 0, by the number mom(n), where mom(0) = 1, mom(1) = 0 and mom(n) = {s}*(n-1)*mom(n-2).", "Work the recursion out with repeat.")


def table_map(d):
    top = max(degrees(d.value, d.x))
    if top < 1 or top > 8:
        return False
    values = [d.number(1, 12) for _ in range(top + 1)]
    d.value = by_power(d.value, d.x, lambda n, c: c * values[n])
    d.add("table in a pattern", f"Table mp(0:{top});\n" + "\n".join(f"Fill mp({k}) = {v};" for k, v in enumerate(values)) + f"\nid {d.x}^n? = mp(n);",
          f"Replace each power {d.x}^n, also n = 0, by the number mp(n), with " + ", ".join(f"mp({k}) = {v}" for k, v in enumerate(values)) + ".", "Keep the numbers in a table.")


def coefficient(d):
    found = [n for n in degrees(d.value, d.x) if n > 0]
    if len(found) < 2:
        return False
    k = d.rng.choice(found)
    old, new = d.rename()
    d.value = sp.expand(sp.Poly(d.value, d.x).coeff_monomial(d.x ** k))
    d.add("coefficient of a bracket", f"Bracket {d.x};\n.sort\nLocal {new} = {old}[{d.x}^{k}];\n.sort\nDrop {old};", f"Let {new} be the coefficient of {d.x}^{k} in {old}.", "Bracket the expression and take the content of one bracket.")


def highest_power(d):
    top = max(degrees(d.value, d.x))
    if top < 1:
        return False
    old, new = d.rename()
    a = d.number(2, 5)
    d.use(d.y)
    d.value = sp.expand(a * top * d.y + d.value * d.x ** top)
    limit = d.limits.get(str(d.x))
    if limit:
        d.value = by_power(d.value, d.x, lambda n, c: c * d.x ** n if n <= limit else 0)
    d.add("dollar variable set in a module", f"#$top = 0;\nif ( count({d.x},1) > $top ) $top = count_({d.x},1);\n.sort\nLocal {new} = {a}*$top*{d.y} + {old}*{d.x}^`$top';\n.sort\nDrop {old};",
          f"Let M be the highest power of {d.x} that occurs in {old}, found by the program itself, and let {new} = {a}*M*{d.y} + {old}*{d.x}^M.", "Find M with a dollar variable while a module runs.")


def count_terms(d):
    terms = len(sp.Add.make_args(sp.expand(d.value)))
    if terms < 2:
        return False
    old, new = d.rename()
    d.use(d.y)
    d.value = sp.expand(d.value + terms * d.y ** 2)
    d.add("dollar variable that counts", f"#$number = 0;\n$number = $number + 1;\n.sort\nLocal {new} = {old} + $number*{d.y}^2;\n.sort\nDrop {old};",
          f"Let K be the number of terms of {old} when it is fully expanded, counted by the program itself, and let {new} = {old} + K*{d.y}^2.", "Count the terms with a dollar variable.")


def dollar_parameter(d):
    k, a = d.number(2, 4), d.number(2, 5)
    old, new = d.rename()
    d.use(d.z)
    d.value = sp.expand(d.value * (d.z + a * k) + k ** 2)
    d.add("dollar variable set before", f"#$k = {k};\n#$big = {a}*$k;\nLocal {new} = {old}*({d.z}+$big) + $k^2;\n.sort\nDrop {old};",
          f"With k = {k} and big = {a}*k, let {new} = {old}*({d.z}+big) + k^2.", "Keep k and big in dollar variables.")


STEPS = [substitute, reduce_power, only_power, differentiate, integrate, drop_terms, treat_apart, swap, average, table_map, coefficient, highest_power, count_terms, dollar_parameter]


# ---- tasks that do not fit the polynomial line ----

def symmetric(d):
    names = [str(s) for s in (d.x, d.y, d.z)]
    d.declared.append(f"Symbols {','.join(names)};")
    kind = d.rng.choice(["symmetric", "antisymmetric"])
    d.declared.append(f"CFunctions sf({kind});")
    orders = d.rng.sample(list(itertools.permutations(names)), 4)
    factors = [d.rng.choice([-4, -3, 2, 3, 5, 7]) for _ in orders]
    sign = lambda o: 1 if kind == "symmetric" else (-1) ** sum(names.index(o[i]) > names.index(o[j]) for i in range(3) for j in range(i + 1, 3))
    d.value = sum(f * sign(o) for f, o in zip(factors, orders)) * sp.Function("sf")(*map(sp.Symbol, names))
    total = " + ".join(f"({f})*sf({','.join(o)})" for f, o in zip(factors, orders))
    d.add("symmetric and antisymmetric functions", f"Local {d.name} = {total};", f"The function sf is {kind} in all its arguments. Let {d.name} = {total}. Write it with one standard order of the arguments of sf, the order in which {', '.join(names)} are named here.",
          "Give the symmetry in the declaration of sf.")


def in_arguments(d):
    d.functions("af", "ag")
    d.use(d.x, d.y, d.z)
    a, b, k = d.number(2, 6), d.number(2, 6), d.number(2, 3)
    f, g = sp.Function("af"), sp.Function("ag")
    d.value = a * d.x + f(d.y ** k + g(b))
    d.add("inside arguments", f"Local {d.name} = {a}*{d.x} + af({d.x}^1 + ag({d.x}));\nArgument af;\n  id {d.x} = {d.y}^{k};\n  Argument ag;\n    id {d.x} = {b};\n  EndArgument;\nEndArgument;",
          f"Let {d.name} = {a}*{d.x} + af({d.x} + ag({d.x})). Inside ag replace {d.x} by {b}. In the argument of af, but outside ag, replace {d.x} by {d.y}^{k}. Leave the {d.x} outside af as it is.", "Use Argument environments.")


def ladder(d):
    word = d.rng.choice([w for n in (4, 5, 6) for w in itertools.product(("an", "cr"), repeat=n) if w[0] == "an" and w[-1] == "cr"])
    c = d.number(1, 4)
    d.declared.append("Functions an,cr;")
    an, cr = sp.symbols("an cr", commutative=False)
    d.letters, ordered = {"an": an, "cr": cr}, {(0, 0): 1}  # (number of cr, number of an) -> coefficient
    for letter in word:
        grown = collections.Counter()
        for (left, right), k in ordered.items():
            if letter == "an":
                grown[left, right + 1] += k
            else:  # an^r * cr = cr * an^r + r*c*an^(r-1)
                grown[left + 1, right] += k
                if right:
                    grown[left, right - 1] += k * right * c
        ordered = grown
    d.value = sum(k * cr ** left * an ** right for (left, right), k in ordered.items())
    d.add("noncommuting algebra", f"Local {d.name} = {'*'.join(word)};\nrepeat id an*cr = cr*an + {c};",
          f"The operators an and cr do not commute: an*cr = cr*an + {c}. Let {d.name} = {'*'.join(word)}, written with every cr to the left of every an.", "Declare noncommuting functions and repeat the rule.")


INDICES = ("mu", "nu", "ro")
EVERY_INDEX = (*INDICES, "al", "be", "si")


def tensors(d):
    """One or two terms with contracted indices, in a stated dimension."""
    size = d.rng.choice(["dm", "dm", "4", str(d.number(3, 9))])
    count, shown, total = d.rng.choice([1, 2, 2, 3]), [], 0
    names = INDICES[:count]
    for _ in range(d.number(1, 3)):
        slots, pairs = d.rng.sample(names * 2, 2 * count), []
        while slots:
            a = slots.pop()
            pairs.append((a, slots.pop()) if slots and d.rng.random() < 0.5 else (d.rng.choice("pqk"), a))
        factor = d.rng.choice([-3, -2, -1, 1, 2, 3, 5])
        shown.append((factor, "*".join(f"d_({a},{b})" if a in INDICES else f"{a}({b})" for a, b in pairs)))
        total += factor * summed(pairs, sp.Symbol("dm") if size == "dm" else int(size))
    d.value = sp.expand(total)
    if d.value == 0:
        return False
    if size == "dm":
        d.symbols.add("dm")
    d.declared += [f"Dimension {size};", "Vectors p,q,k;", f"Indices {','.join(names)};"]
    right = " + ".join(f"({f})*{t}" for f, t in shown)
    d.add("contraction and dimension", f"Local {d.name} = {right};",
          f"Work in {size} dimensions" + (" (dm is a symbol)" if size == "dm" else "") + f" with vectors p, q and k, and with d_(mu,nu) as the metric tensor. Let {d.name} = {right}, where every index that appears twice in a term is summed. Give it in dot products.")


def on_shell(d):
    found = sorted((s for s in d.value.free_symbols if "__" in s.name), key=str)
    if not found:
        return False
    rules = {s: d.rng.choice([0, d.number(1, 6), d.x, d.y ** 2]) for s in d.rng.sample(found, d.number(1, min(3, len(found))))}
    d.use(*[v for v in rules.values() if v in (d.x,)], *[d.y for v in rules.values() if v == d.y ** 2])
    d.value = sp.expand(d.value.subs(rules, simultaneous=True))
    shown = [(s.name.replace("__", "."), text(sp.sympify(v))) for s, v in rules.items()]
    d.add("dot products replaced", "\n".join(f"id {a} = {b};" for a, b in shown), "Set " + " and ".join(f"{a} = {b}" for a, b in shown) + ".")


def replace_vector(d):
    if not any("k" in s.name.split("__") for s in d.value.free_symbols if "__" in s.name):
        return False
    a, b = d.number(1, 3), d.rng.choice([-2, -1, 1, 2])
    value = {"k": [(a, "p"), (b, "q")], "p": [(1, "p")], "q": [(1, "q")]}
    rules = {dot(u, "k"): sum(f * g * dot(s, t) for f, s in value[u] for g, t in value["k"]) for u in "pqk"}
    d.value = sp.expand(d.value.subs(rules, simultaneous=True))
    d.add("vector replaced by a sum", f"id k = {a}*p + ({b})*q;", f"Put k = {a}*p + ({b})*q.")


def square_bracket(d):
    if not d.value.has(sp.Symbol("dm")) or len(degrees(d.value, sp.Symbol("dm"))) < 2:
        return False
    d.bracket = "dm"
    d.features.append("bracketed output")


TENSOR_STEPS = [on_shell, replace_vector, square_bracket]


def dot(a, b):
    return sp.Symbol("__".join(sorted((a, b), key="pqkl".index)))


def pairings(slots):
    """The trace of gamma matrices divided by 4: a list of (sign, pairs)."""
    if not slots:
        return [(1, [])]
    if len(slots) % 2:
        return []
    return [((-1) ** (j - 1) * sign, [(slots[0], slots[j]), *pairs]) for j in range(1, len(slots)) for sign, pairs in pairings(slots[1:j] + slots[j + 1:])]


def summed(pairs, size=4):
    """The product of metric tensors and vectors in `pairs`, with every index, which occurs twice, summed over `size` values."""
    pairs, value = list(pairs), 1
    while pairs:
        a, b = pairs.pop()
        if a in EVERY_INDEX:
            a, b = b, a
        if a == b and a in EVERY_INDEX:
            value *= size
        elif b in EVERY_INDEX:
            at = next(i for i, pair in enumerate(pairs) if b in pair)
            other = list(pairs.pop(at))
            other.remove(b)
            pairs.append((a, other[0]))
        else:
            value *= dot(a, b)
    return value


def trace_value(*lines):
    """The product of traces in 4 dimensions. A slot is a vector or an index, or (vector, mass) for a propagator."""
    total = 0
    expanded = [[[(1, s)] if isinstance(s, str) else [(1, s[0]), (s[1], None)] for s in line] for line in lines]
    traces = []
    for line in expanded:
        terms = []
        for choice in itertools.product(*line):
            factor = sp.prod([c for c, _ in choice])
            terms += [(4 * factor * sign, pairs) for sign, pairs in pairings([s for _, s in choice if s])]
        traces.append(terms)
    for choice in itertools.product(*traces):
        total += sp.prod([c for c, _ in choice]) * summed([p for _, pairs in choice for p in pairs])
    return sp.expand(total)


def trace(d):
    chain = d.rng.choice([["p", "mu", "q", "mu"], ["p", "q", "k", "q"], ["p", "mu", "q", "k", "mu", "q"], ["p", "q", "p", "k"], ["p", "mu", "k", "mu", "q", "p"], ["mu", "p", "q", "mu", "k", "p"]])
    c = d.number(2, 6)
    d.declared += ["Vectors p,q,k;", "Indices mu;"]
    d.value = sp.expand(c * trace_value(chain))
    words = "*".join(f"g({s})" if s == "mu" else f"{s}slash" for s in chain)
    d.add("gamma trace", f"Local {d.name} = {c}*" + "*".join(f"g_(1,{s})" for s in chain) + ";\ntrace4,1;",
          f"Let {d.name} be {c} times the trace in 4 dimensions of the product {words} of gamma matrices, where pslash is the contraction of p with a gamma matrix" + (" and g(mu) appears twice, summed over mu" if "mu" in chain else "") +
          ". The trace of the unit matrix is 4. Give it in dot products of the vectors.")


def two_traces(d):
    """The sum over spins of a squared amplitude with two fermion lines, then on-shell rules."""
    a, b = d.rng.sample([0, 1, 2, 3], 2)
    s = d.x
    d.use(s)
    d.declared += ["Vectors p,q,k,l;", "Indices mu,nu;"]
    lines = [("p", a), "mu", ("q", -a), "nu"], [("k", b), "mu", ("l", -b), "nu"]
    rules = {dot("p", "p"): a ** 2, dot("q", "q"): a ** 2, dot("k", "k"): b ** 2, dot("l", "l"): b ** 2, dot("p", "q"): s, dot("k", "l"): s + a ** 2 - b ** 2}
    d.value = sp.expand(trace_value(*lines).subs(rules, simultaneous=True))
    slot = lambda n, v: f"g_({n},{v})" if isinstance(v, str) else f"(g_({n},{v[0]}) {'+' if v[1] >= 0 else '-'} {abs(v[1])}*gi_({n}))"
    say = lambda v: f"g({v})" if isinstance(v, str) else f"({v[0]}slash {'+' if v[1] >= 0 else '-'} {abs(v[1])})"
    form = {"p.p": a ** 2, "q.q": a ** 2, "k.k": b ** 2, "l.l": b ** 2, "p.q": s, "k.l": text(s + a ** 2 - b ** 2)}
    d.add("two traces with on-shell rules", f"Local {d.name} = " + "\n  *".join("*".join(slot(n, v) for v in line) for n, line in enumerate(lines, 1)) + ";\ntrace4,1;\ntrace4,2;\n.sort\n" + "\n".join(f"id {l} = {r};" for l, r in form.items()),
          f"In 4 dimensions let {d.name} be the product of two traces of gamma matrices, Tr[{'*'.join(map(say, lines[0]))}] and Tr[{'*'.join(map(say, lines[1]))}], summed over mu and nu. Here pslash is the contraction of p with a gamma matrix, numbers stand for multiples of the unit matrix, "
          f"and the trace of the unit matrix is 4. Then use " + ", ".join(f"{l} = {r}" for l, r in form.items()) + ". Leave the other dot products.")


def epsilon(d):
    c, m = d.number(2, 5), d.number(1, 4)
    d.declared += ["Vectors p,q;", "Indices mu,nu;"]
    pp, qq, pq = sp.symbols("p__p q__q p__q")
    d.value = sp.expand(2 * c * (pp * qq - pq ** 2) + m * pq)
    d.add("Levi-Civita tensor", f"Local {d.name} = {c}*e_(p,q,mu,nu)*e_(p,q,mu,nu) + {m}*p(mu)*q(mu);\ncontract;",
          f"In 4 dimensions let {d.name} = {c}*e(p,q,mu,nu)*e(p,q,mu,nu) + {m}*p(mu)*q(mu), where e is the totally antisymmetric tensor and repeated indices are summed. "
          "The product of two such tensors is the determinant of metric tensors, with a plus sign. Give the result in dot products.")


def momenta(d):
    a, b, m = d.number(1, 3), d.number(1, 3), d.number(1, 5)
    d.declared += ["Vectors p,q,k;"]
    d.use(d.x)
    d.value = sp.expand((a ** 2 + b ** 2) * m + 2 * a * b * d.x)
    d.add("vectors and dot products", f"Local {d.name} = k.k;\nid k = {a}*p + {b}*q;\nid p.p = {m};\nid q.q = {m};\nid p.q = {d.x};",
          f"For vectors with k = {a}*p + {b}*q, p.p = q.q = {m} and p.q = {d.x}, let {d.name} = k.k.", "Replace the vector k with id.")


ALONE = [symmetric, in_arguments, ladder, trace, epsilon, momenta]
ALONE_HARDER = [two_traces, ladder]


# ---- a whole task ----

def second_expression(d):
    """Print a second expression that is built from the first."""
    old, new = d.rename()
    a = d.number(2, 5)
    kind = d.rng.choice(["square", "shift"])
    if kind == "square" and len(sp.Add.make_args(d.value)) <= 5:
        value, right, words = sp.expand(d.value ** 2 - a * d.value), f"{old}^2 - {a}*{old}", f"{old}^2 - {a}*{old}"
    else:
        value, right, words = sp.expand(a * d.value + d.y * d.value), f"({a}+{d.y})*{old}", f"({a}+{d.y})*{old}"
    for symbol, limit in d.limits.items():
        s = sp.Symbol(symbol)
        value = by_power(value, s, lambda n, c: c * s ** n if n <= limit else 0)
    d.use(d.y)
    d.others[old], d.value = d.value, value
    d.add("several expressions", f"Local {new} = {right};", f"Let {new} = {words}, and keep {old} too.", f"{old} must be finished in an earlier module.")


def tidy(line):
    """Without factors of 1, sums with 0 and numbers in brackets that a person would not write."""
    line = re.sub(r"(?<=[-+(={ ])1\*(?=[\w`(])", "", line)
    line = re.sub(r"\+0(?=[)}])", "", line)
    line = re.sub(r"\+ \(-(\d+)\)\*", r"- \1*", line)
    line = re.sub(r"(?<=[-+=] )\((-?\d+)\)\*", r"\1*", line)
    return re.sub(r"(?<=[-+=(] )1\*|(?<== -)1\*", "", line)


def assemble(d, with_tools):
    """(program, statement) from the pieces. Every piece is its own module."""
    d.symbols -= set(re.findall(r"\w+", " ".join(x for x in d.declared if x.startswith("Symbols"))))
    declared = [f"{s}(:{d.limits[s]})" if s in d.limits else s for s in sorted(d.symbols | {"n", "j"})]
    used = "\n".join(d.code + d.declared)
    declared = [s for s in declared if re.search(rf"(?<!\w){re.escape(s.split('(')[0])}(?!\w)", used)]
    top = ([f"Symbols {','.join(declared)};"] if declared else []) + list(dict.fromkeys(d.declared))
    printed = [*d.others, d.name]
    end, say = f"Print {','.join(printed)};\n.end", f"Print {' and '.join(printed)}."
    if d.bracket:
        end, say = f"Bracket {d.bracket};\n{end}", f"Print {' and '.join(printed)} with the output grouped by powers of {d.bracket}."
    body = "\n.sort\n".join(d.code)
    statement = " ".join(d.words + (d.tools if with_tools else []) + [say])
    return tidy("\n".join(top) + f"\n{body}\n{end}\n"), tidy(statement)


def draft(rng, level):
    """A task with `level` pieces, or None when a piece does not fit."""
    d = Draft(rng)
    if rng.random() < TENSORS:
        steps = rng.sample(TENSOR_STEPS, min(level - 1, 3))
        if rng.choice([tensors, tensors, tensors, trace, epsilon])(d) is False or any(step(d) is False for step in steps):
            return None
        if level == 4 and not d.bracket:
            second_expression(d)
    elif rng.random() < (0.4 if level == 1 else 0.1 if level == 3 else 0):
        rng.choice(ALONE if level == 1 else ALONE_HARDER)(d)
    else:
        rng.choice(SOURCES)(d)
        used = []
        for _ in range(level - 1):
            if level > 2 and len(used) == level - 2 and rng.random() < 0.4:
                second_expression(d)
                break
            step = rng.choice([s for s in STEPS if s not in used])
            if d.value.is_number or (step in (reduce_power, only_power, differentiate, integrate, treat_apart, swap, average, table_map, coefficient, highest_power, drop_terms) and not d.value.has(d.x)):
                return None
            if d.limits and step in (integrate, substitute, reduce_power) or step(d) is False:
                return None
            used.append(step)
        if not d.others and d.value.has(d.x) and len(degrees(d.value, d.x)) > 1 and rng.random() < 0.25:
            d.bracket = str(d.x)
            d.features.append("bracketed output")
    program, statement = assemble(d, rng.random() < 0.5)
    return d, program, statement


def as_sympy(value, letters):
    """FORM's printed value as sympy reads it. A dot product a.b becomes the symbol a__b."""
    value = re.sub(r"\b([pqkl])\.([pqkl])\b", lambda m: "__".join(sorted(m.groups(), key=lambda v: "pqkl".index(v))), value).replace("^", "**")
    names = {n: letters.get(n, sp.Symbol(n)) for n in set(re.findall(r"[A-Za-z]\w*", value))}
    names |= {n: sp.Function(n) for n in re.findall(r"([A-Za-z]\w*)\(", value)}
    return sp.expand(sp.sympify(value, locals=names))


def agrees(d, printed):
    """Whether FORM's results equal the ones that Python worked out."""
    if printed.keys() != {*d.others, d.name}:
        return False
    return all(sp.expand(as_sympy(printed[name], d.letters) - value) == 0 for name, value in {**d.others, d.name: d.value}.items())


def build(count, seed, runner, levels=(0.3, 0.35, 0.25, 0.1), prefix="built", per_shape=1, taken=(), make=None):
    """`count` tasks that differ from the public test, the book and each other, and why the other drafts were left out.
    The shape of a program is what is left when its names and numbers are replaced; at most `per_shape` tasks share one,
    and none has the shape or the result of a task in `taken`."""
    rng, kept, seen, shapes, reasons = random.Random(seed), [], set(), collections.Counter(), collections.Counter()
    for task in taken:
        shapes[shape_of(task["reference"])] = per_shape
        seen.add(tuple(sorted(task["printed"].values())))
    public = public_tasks()
    for number in itertools.count():
        if len(kept) == count:
            return kept, reasons
        level = rng.choices((1, 2, 3, 4), levels)[0]
        made = (make or draft)(random.Random(f"{seed}-{number}"), level)
        if made is None:
            reasons["a piece does not fit"] += 1
            continue
        d, program, statement = made
        r = runner.run(program)
        printed = printed_expressions(r["stdout"])
        if r["status"] != "ok" or not printed:
            reasons[f"FORM {r['status']}: {'+'.join(d.features)}"] += 1
            continue
        if not agrees(d, printed):
            reasons[f"DISAGREES: {'+'.join(d.features)}"] += 1
            continue
        size = sum(map(len, printed.values()))
        if size > 1500 or all(re.fullmatch(r"-?\d", v) for v in printed.values()):
            reasons["result too long or too simple"] += 1
            continue
        task = {"id": f"{prefix}_{seed}_{number}", "set": f"level {level}", "feature": " + ".join(d.features), "features": d.features, "instruction": statement, "reference": program, "printed": printed}
        if matches(task, public) or book_match(program):
            reasons["overlap with the test or the book"] += 1
            continue
        shape, results = shape_of(program), tuple(sorted(printed.values()))
        if shapes[shape] >= per_shape or results in seen:
            reasons["same program shape or same result as an earlier one"] += 1
            continue
        if not check(runner, task, program)["right"]:
            reasons["the checker cannot compare the result"] += 1
            continue
        kept.append(task)
        seen.add(results)
        shapes[shape] += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--per-shape", type=int, default=1)
    parser.add_argument("--not-like", type=Path, nargs="*", default=[], help="task files, such as the reserved ones, whose program shapes and results may not appear")
    parser.add_argument("--out", type=Path, default=HERE.parent / "programs/built.jsonl")
    args = parser.parse_args()
    runner = FormRunner(FORM, 1)
    try:
        kept, reasons = build(args.count, args.seed, runner, per_shape=args.per_shape, taken=[json.loads(l) for p in args.not_like for l in p.read_text().splitlines()])
    finally:
        runner.close()
    args.out.write_text("".join(json.dumps(t) + "\n" for t in kept))
    print(len(kept), "kept", collections.Counter(t["set"] for t in kept))
    for why, number in reasons.most_common():
        print(number, why)


if __name__ == "__main__":
    main()
