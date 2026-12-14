"""Families for round two: polynomial and rational-function arithmetic, module options, conversion to polynomials, and loop integrals reduced by procedures.
Real FORM programs use them and the first round has none (runs/form_real/README.md). They are written from the manual's rules; no collected program was copied.
The first round does not read this file or its tasks. Usage: python round_two_families.py --count 300 --seed 51 --out ../programs/round2_tasks.jsonl --not-like <files>"""
import argparse, json
from pathlib import Path

import sympy as sp
from build_programs import FORM, FormRunner, build, text
from composed_programs import draft

RAT = sp.Function("rat")


def rat(value, x):
    """value as FORM's PolyRatFun writes it in one variable: whole coefficients without a common factor, and a denominator that starts with a positive number."""
    above, below = (sp.Poly(part, x) for part in sp.fraction(sp.cancel(sp.together(value))))
    if above.is_zero:
        return sp.Integer(0)
    scale = sp.ilcm(*[sp.fraction(c)[1] for c in above.all_coeffs() + below.all_coeffs()])
    above, below = above * scale, below * scale
    common = sp.igcd(*above.all_coeffs(), *below.all_coeffs()) * (1 if below.LC() > 0 else -1)
    return RAT(sp.expand(above.as_expr() / common), sp.expand(below.as_expr() / common))


def primitive(value, x):
    """The polynomial with whole coefficients, no common number and a positive first one, as gcd_ and FactArg write it."""
    whole = sp.Poly(value, x).clear_denoms()[1].primitive()[1]
    return (whole if whole.LC() > 0 else -whole).as_expr()


def some_polynomial(rng, x, degree):
    return sp.expand(x ** degree * rng.choice([1, 1, 1, 2, 3]) + sum(rng.choice([-3, -2, -1, 0, 1, 2, 3]) * x ** n for n in range(degree)))


def gamma_ratio(z, n):
    """Gamma(z+n)/Gamma(z) for a whole number n."""
    return sp.Mul(*[z + i for i in range(n)]) if n >= 0 else 1 / sp.Mul(*[z - i for i in range(1, -n + 1)])


# ---- polynomials and rational functions ----

def common_divisor(d):
    """Greatest common divisor of given polynomials, and what is left of them. gcd_ does not fix the sign, so the program divides by the first coefficient. Python knows the factors."""
    rng, x, t = d.rng, d.x, d.y
    shared, count = some_polynomial(rng, x, rng.choice([1, 2, 2])), rng.choice([2, 2, 3])
    given = [sp.expand(shared * some_polynomial(rng, x, rng.choice([1, 2, 2, 3]))) for _ in range(count)]
    names, raw = [d.expressions.pop(0) for _ in given], "raw"
    d.use(x)
    monic = lambda polynomials: sp.Poly(sp.gcd_list(polynomials), x).monic().as_expr()
    top = d.value = sp.expand(monic(given))
    if sp.degree(top, x) < 1:
        return False
    d.add("greatest common divisor", "\n".join(f"Local {n} = {text(g)};" for n, g in zip(names, given)) + f"\n.sort\nLocal {raw} = gcd_({','.join(names)});\n.sort\n#$top = -1;\nSkip {','.join(names)};\n"
          f"if (count({x},1) > $top);\n  $top = count_({x},1);\n  $first = coeff_;\nendif;\n.sort\nDrop {raw};\nLocal {d.name} = {raw}/$first;",
          f"Let {', '.join(f'{n} = {text(g)}' for n, g in zip(names, given))}. Let {d.name} be their greatest common divisor, with the coefficient 1 for the highest power of {x}.")
    last = rng.choice(["none", "rest", "rest", "multiple"])
    if last == "none":
        d.code[-1] += f"\n.sort\nDrop {','.join(names)};"
        return
    old, new = d.rename()
    d.others[old] = top
    if last == "rest":
        d.use(t)
        d.value = sp.expand(sum(t ** i * sp.quo(g, top, x) for i, g in enumerate(given)))
        front = ["", f"{t}*", f"{t}^2*"]
        d.add("polynomial division", f"Drop {','.join(names)};\nLocal {new} = " + " + ".join(f"{f}div_({n},{old})" for f, n in zip(front, names)) + ";",
              f"Keep {old}, and let {new} = " + " + ".join(f"{f}{n}/{old}" for f, n in zip(front, names)) + ".")
    else:
        squared = old if count == 2 else f"{old}^2"
        d.value = sp.expand(sp.quo(sp.expand(sp.Mul(*given)), top if count == 2 else sp.expand(top ** 2), x))
        d.add("polynomial division", f"Drop {','.join(names)};\nLocal {new} = div_({'*'.join(names)},{squared});", f"Keep {old}, and let {new} be {'*'.join(names)} divided by {squared}.")


def remainders(d):
    """A power modulo a polynomial by repeated remainders, or a polynomial written in powers of another one. Python takes one large remainder, or divides from the top."""
    rng, x, t = d.rng, d.x, d.y
    modulus = some_polynomial(rng, x, rng.choice([2, 2, 3]))
    d.use(x)
    if rng.random() < 0.5:
        base, power = some_polynomial(rng, x, 1), rng.choice([4, 5, 6, 7])
        start = rng.choice([sp.Integer(1), x, some_polynomial(rng, x, 1)])
        d.value = sp.expand(sp.rem(sp.expand(start * base ** power), modulus, x))
        d.add("polynomial remainder", f"Local {d.name} = {text(start)};\n.sort\n#do i = 1,{power}\n  Local next = rem_({d.name}*({text(base)}),{text(modulus)});\n  .sort\n  Drop next;\n  Local {d.name} = next;\n  .sort\n#enddo",
              f"Let {d.name} be the remainder of " + ("" if start == 1 else f"({text(start)})*") + f"({text(base)})^{power} after division by {text(modulus)}, as polynomials in {x}.")
    else:
        whole = some_polynomial(rng, x, sp.degree(modulus, x) * 2 + rng.choice([0, 1]))
        left, value, n = whole, 0, 0
        while left != 0:
            left, digit = sp.div(left, modulus, x)
            value, n = value + t ** n * digit, n + 1
        d.use(t)
        d.value = sp.expand(value)
        d.add("polynomial division", f"Local q0 = {text(whole)};\n.sort\n#do i = 1,{n - 1}\n  Local q`i' = div_(q{{`i'-1}},{text(modulus)});\n  .sort\n#enddo\n#do i = 0,{n - 1}\n  Drop q`i';\n#enddo\nLocal {d.name} =\n#do i = 0,{n - 1}\n  + {t}^`i'*rem_(q`i',{text(modulus)})\n#enddo\n  ;",
              f"Write {text(whole)} in powers of m = {text(modulus)}, so that every coefficient is a polynomial in {x} of lower degree than m. Let {d.name} be the result with {t} in the place of m.")
    return d.value != 0


def rational_sum(d):
    """A sum of fractions with symbolic denominators, kept in one rat per power. Python adds them with sympy."""
    rng, x, t = d.rng, d.x, d.y
    last, gap, a, b = rng.choice([2, 3, 4]), rng.choice([1, 2]), rng.choice([1, 2, 3]), rng.choice([0, 1, -1, 2])
    kind = rng.choice(["telescope", "powers", "powers", "squares"])
    below = {"telescope": lambda i: (x + i) * (x + i + gap), "powers": lambda i: a * x + i, "squares": lambda i: (x + i) ** 2}[kind]
    shown = {"telescope": lambda i: f"({x}+{i})*({x}+{i}+{gap})", "powers": lambda i: f"{a}*{x}+{i}", "squares": lambda i: f"({x}+{i})^2"}[kind]
    top = lambda i: x * b + i
    step = rng.choice([1, 1, 2])
    coefficients = {}
    for i in range(1, last + 1):
        power = (i + step - 1) // step if kind == "powers" else 0
        coefficients[power] = coefficients.get(power, 0) + top(i) / below(i)
    d.use(x)
    above = "`i'" if b == 0 else f"{text(b * x)}+`i'"
    say = "i" if b == 0 else f"({text(b * x)}+i)"
    d.declared += ["CFunctions rat;", "PolyRatFun rat;"]
    front = "" if kind != "powers" else f"{t}^{{(`i'+{step - 1})/{step}}}*" if step > 1 else f"{t}^`i'*"
    if front:
        d.use(t)
    d.value = sum(t ** n * rat(c, x) for n, c in coefficients.items())
    power = "" if not front else f"{t}^i*" if step == 1 else f"{t}^e*"
    d.add("rational functions", f"Local {d.name} =\n#do i = 1,{last}\n  + {front}rat({above},{shown(chr(96) + 'i' + chr(39))})\n#enddo\n  ;",
          f"Let {d.name} be the sum over i from 1 to {last} of {power}{say}/({shown('i')})" + (", where e is (i+1)/2 rounded down" if front and step == 2 else "") +
          f". Put the coefficient{' of each power of ' + str(t) if front else ''} over one denominator with a PolyRatFun called rat, so that rat(a,b) stands for a/b.")
    if front and rng.random() < 0.6:
        old, new = d.rename()
        choice = rng.choice(["one", "integral"])
        d.others[old] = d.value
        d.value = rat(sum(c / (1 if choice == "one" else n + x) for n, c in coefficients.items()), x)
        rule = f"id {t} = 1;" if choice == "one" else f"id {t}^n? = rat(1,n+{x});"
        d.add("replacement rules", f"Skip {old};\nLocal {new} = {old};\n{rule}", f"Keep {old}, and let {new} be " + (f"its value for {t} = 1" if choice == "one" else f"what you get when every {t}^n becomes 1/(n+{x})") + ", again as one rat.")
    return d.value != 0


def series_coefficients(d):
    """The series that a recurrence with a symbolic parameter gives. Python uses the closed form with rising factorials."""
    rng, x, t = d.rng, d.x, d.y
    order, a, b, c = rng.choice([2, 3, 4]), rng.choice([1, 2, 3]), rng.choice([0, 1, 2, 3]), rng.choice([1, 2, -1, -2])
    if a == b:
        return False
    upper, over_factorial = rng.random() < 0.6, rng.random() < 0.6
    closed = lambda n: sp.Integer(c) ** n * (sp.rf(x + a, n) if upper else 1) / sp.rf(x + b, n) / (sp.factorial(n) if over_factorial else 1)
    d.use(x, t)
    above = f"{c}*({x}+{a}+n-1)" if upper else str(c)
    below = (f"n*({x}+{b}+n-1)" if over_factorial else f"{x}+{b}+n-1").replace("+0", "")
    d.declared += ["CFunctions rat,co;", "PolyRatFun rat;"]
    d.value = sum(t ** n * rat(sp.expand_func(closed(n)), x) for n in range(order + 1))
    d.add("recurrence", f"Local {d.name} =\n#do i = 0,{order}\n  + {t}^`i'*co(`i')\n#enddo\n  ;\nrepeat id co(n?pos_) = co(n-1)*rat({above},{below});\nid co(0) = 1;",
          f"The numbers co(n) follow from co(0) = 1 and co(n) = co(n-1)*({above})/({below}). Let {d.name} be the sum over n from 0 to {order} of {t}^n*co(n). Write each coefficient as one fraction with a PolyRatFun called rat, so that rat(a,b) stands for a/b.")


def factor_arguments(d):
    """Polynomials inside a function, factorised. Python uses sympy's factor_list."""
    rng, x, t, u = d.rng, d.x, d.y, d.z
    f, value, pieces, counted, shown = sp.Function("f"), 0, [], 0, []
    for power in range(rng.choice([1, 2, 2, 3])):
        polynomial = sp.expand(rng.choice([1, 1, 2, 3]) * sp.prod([some_polynomial(rng, x, rng.choice([1, 1, 2])) ** rng.choice([1, 1, 2]) for _ in range(2)]))
        number, factors = sp.factor_list(polynomial, x)
        factors = [(primitive(p, x), n) for p, n in factors]
        number = sp.cancel(polynomial / sp.prod([p ** n for p, n in factors]))
        value += t ** power * number * sp.prod([f(sp.expand(p)) ** n for p, n in factors])
        counted += t ** power * number * u ** sum(n for _, n in factors)
        shown.append((f"{t}^{power}*" if power > 1 else f"{t}*" if power else "") + f"f({text(polynomial)})")
    d.use(x)
    if len(shown) > 1:
        d.use(t)
    d.value = value
    d.declared += ["CFunctions f;"]
    d.add("factorisation", f"Local {d.name} = {' + '.join(shown)};\nFactArg f;\nChainOut f;\nid f(n?number_) = n;",
          f"Let {d.name} = {' + '.join(shown)}. Replace each f by the product of f(p) over the irreducible factors p of its argument, repeated factors included. The factors have whole coefficients without a common factor and a positive coefficient of the highest power, and the number that is left stands in front without f.")
    if rng.random() < 0.5:
        old, new = d.rename()
        d.use(u)
        d.others[old], d.value = d.value, sp.expand(counted)
        d.add("several expressions", f"Skip {old};\nLocal {new} = {old};\nid f(?a) = {u};", f"Keep {old}, and let {new} be the same with {u} in the place of every f.")


# ---- module options and conversion to polynomials ----

def functions_as_symbols(d):
    """A common factor of two expressions in functions or dot products, found after ToPolynomial. All coefficients are positive, so signs cannot differ."""
    rng, t = d.rng, d.y
    kind = rng.choice(["functions", "functions", "dots"])
    if kind == "dots":
        a, b, c = sp.Symbol("p__p"), sp.Symbol("p__q"), sp.Symbol("q__q")
        d.declared += ["Vectors p,q;"]
    else:
        g = sp.Function("g")
        a, b, c = (g(i) for i in rng.sample(range(1, 7), 3))
        d.declared += ["CFunctions g;"]
    show = lambda v: text(v).replace("p__p", "p.p").replace("p__q", "p.q").replace("q__q", "q.q")
    number = lambda: rng.choice([1, 1, 2, 3])
    shared = a + number() * b
    first, second = [(a + number() * c, b + number() * c), (b + number() * c, a ** 2 + number() * b * c), (c + number(), a + number() * c)][rng.randrange(3)]
    one, two = sp.expand(shared * first), sp.expand(shared * second)
    A, B = d.expressions.pop(0), d.expressions.pop(0)
    d.value = shared
    d.add("conversion to polynomials", f"Local {A} = {show(one)};\nLocal {B} = {show(two)};\n.sort\nToPolynomial;\n.sort\nSkip {A},{B};\nLocal {d.name} = gcd_({A},{B});\n.sort",
          f"Let {A} = {show(one)} and {B} = {show(two)}. Let {d.name} be their greatest common divisor, where " + ("the dot products count" if kind == "dots" else "each g with another argument counts") + " as independent variables. Its coefficients are whole numbers without a common factor.")
    if rng.random() < 0.6:
        old, new = d.rename()
        d.use(t)
        d.others[old], d.value = shared, sp.expand(t * first + second)
        d.code[-1] += f"\nSkip {A},{B},{old};\nLocal {new} = {t}*div_({A},{old}) + div_({B},{old});\n.sort"
        d.words.append(f"Keep {old}, and let {new} = {t}*{A}/{old} + {B}/{old}.")
        d.features.append("polynomial division")
    d.code[-1] += f"\nDrop {A},{B};\nFromPolynomial;"


def module_options(d):
    """Numbers collected from all terms in dollar variables, with the module option that a parallel run needs. Python reads the powers with sympy."""
    rng, x, y, z = d.rng, d.x, d.y, d.z
    low = rng.choice([0, 1, 2])
    first, second = rng.choice([1, 2, 3]), rng.choice([1, -1, 2])
    n, m = rng.choice([2, 3, 4]), rng.choice([1, 2])
    start = x ** low * (first * x + second * y) ** n * (y + z * x) ** m
    cut = rng.choice([0, n // 2 + 1])
    d.use(x, y, z)
    shown = f"{text(x ** low) + '*' if low else ''}({text(first * x + second * y)})^{n}*({y}+{z}*{x})" + (f"^{m}" if m > 1 else "")
    value = sp.expand(start)
    rule = words = ""
    if cut:
        value = sp.expand(sum(term for term in sp.Add.make_args(value) if sp.degree(term, y) < cut + 1))
        rule, words = f"\nif (count({y},1) > {cut}) Discard;", f" without the terms that have more than {cut} powers of {y}"
    powers = [sp.degree(term, x) for term in sp.Add.make_args(value)]
    if value == 0 or len(set(powers)) < 2:
        return False
    d.value = value
    d.add("expanded product", f"Local {d.name} = {shown};{rule}", f"Let {d.name} = {shown}{words}.")
    old, new = d.rename()
    d.others[old] = value
    kind = rng.choice(["maximum", "minimum", "both", "sum"])
    scan = {"maximum": ("#$high = -1000;", f"if (count({x},1) > $high) $high = count_({x},1);", "ModuleOption maximum,$high;"),
            "minimum": ("#$low = 1000;", f"if (count({x},1) < $low) $low = count_({x},1);", "ModuleOption minimum,$low;"),
            "sum": ("#$terms = 0;", "$terms = $terms + 1;", "ModuleOption sum,$terms;")}
    used = ["maximum", "minimum"] if kind == "both" else [kind]
    code = "\n".join([scan[k][0] for k in used] + [scan[k][1] for k in used] + [scan[k][2] for k in used]) + "\n.sort\n"
    high, least = max(powers), min(powers)
    if kind == "maximum":
        d.value, code, words = value.coeff(x, high), code + f"Skip {old};\nLocal {new} = {old};\nif (count({x},1) != $high) Discard;\nid {x} = 1;", f"the coefficient of the highest power of {x} in it"
    elif kind == "minimum":
        d.value, code, words = sp.expand(value / x ** least), code + f"Skip {old};\nLocal {new} = {old}/{x}^$low;", f"{old} divided by the lowest power of {x} that occurs in it"
    elif kind == "both":
        d.value, code, words = value.coeff(x, high) - value.coeff(x, least), code + f"Skip {old};\nLocal {new} = {old};\nif (count({x},1) == $high);\n  id {x} = 1;\nelseif (count({x},1) == $low);\n  Multiply -1;\n  id {x} = 1;\nelse;\n  Discard;\nendif;", f"the coefficient of the highest power of {x} in it minus the coefficient of the lowest one"
    else:
        d.value, code, words = sp.expand(value * len(powers)), code + f"Skip {old};\nLocal {new} = $terms*{old};", f"{old} times the number of its terms after expansion"
    d.value = sp.expand(d.value)
    d.add("module options", code, f"Keep {old}, and let {new} be {words}. Let the program find these numbers from the terms.")
    return d.value != 0


# ---- loop integrals ----

def integrals(rng, make):
    """Two or three different integrals with small coefficients: (coefficient, indices)."""
    chosen = list(dict.fromkeys(make() for _ in range(rng.choice([1, 2, 2, 3]))))
    return [(rng.choice([1, 1, 2, 3, -1, -2]), i) for i in chosen]


def combination(terms, name):
    return " ".join((f"+ {c}*" if c > 1 else "+ " if c == 1 else "- " if c == -1 else f"- {-c}*") + f"{name}({','.join(map(str, i))})" for c, i in terms).removeprefix("+ ")


def bubble_by_parts(d):
    """Massless one-loop integrals with raised powers. FORM uses integration by parts, Python the closed form with Gamma functions."""
    rng, D, psq = d.rng, *sp.symbols("D psq")
    terms = integrals(rng, lambda: (rng.randint(1, 4), rng.randint(1, 3)))
    if all(i == (1, 1) for _, i in terms):
        return False
    h = D / 2
    closed = lambda a, b: gamma_ratio(h - 1, 1 - a) * gamma_ratio(h - 1, 1 - b) * gamma_ratio(2 - h, a + b - 2) / gamma_ratio(D - 2, 2 - a - b) / sp.factorial(a - 1) / sp.factorial(b - 1)
    powers = {}
    for c, (a, b) in terms:
        powers[2 - a - b] = powers.get(2 - a - b, 0) + c * closed(a, b)
    d.value = sum(psq ** n * sp.Function("B")(1, 1) * rat(c, D) for n, c in powers.items())
    d.declared += ["Symbols D,psq,a,b;", "CFunctions B,rat;", "PolyRatFun rat;"]
    steps = max(sum(i) for _, i in terms) - 2
    d.add("integration by parts", "#procedure lower\n  id B(a?,b?neg0_) = 0;\n  id B(a?neg0_,b?) = 0;\n  id B(a?,1) = B(1,a);\n  id B(a?,b?{>1}) = 1/psq*(B(a-1,b) - rat(D-2*a-b+1,b-1)*B(a,b-1));\n#endprocedure\n"
          f"Local {d.name} = {combination(terms, 'B')};\n#do i = 1,{2 * steps + 1}\n  #call lower\n  .sort\n#enddo\nid B(a?,b?neg0_) = 0;\nid B(a?neg0_,b?) = 0;",
          f"B(a,b) is the massless one-loop integral over k in D dimensions of 1/((k^2)^a*((k-p)^2)^b) with p^2 = psq, in Euclidean space. It is symmetric in a and b, it is 0 when a or b is 0 or negative, and integration by parts gives "
          f"(D-2*a-b)*B(a,b) = b*(B(a-1,b+1) - psq*B(a,b+1)). Reduce {d.name} = {combination(terms, 'B')} to B(1,1). Write each coefficient with a PolyRatFun called rat, so that rat(u,v) stands for u/v.")
    return d.value != 0


def tadpole_by_parts(d):
    """Massive one-loop integrals with powers of k^2 above. Python uses the closed form again."""
    rng, D, M = d.rng, *sp.symbols("D M")
    terms = integrals(rng, lambda: (rng.randint(0, 3), rng.randint(1, 5)))
    if all(i == (0, 1) for _, i in terms):
        return False
    h, powers = D / 2, {}
    for c, (s, a) in terms:
        powers[s - a + 1] = powers.get(s - a + 1, 0) + c * gamma_ratio(h, s) * gamma_ratio(1 - h, a - s - 1) / sp.factorial(a - 1)
    d.value = sum(M ** n * sp.Function("T")(0, 1) * rat(c, D) for n, c in powers.items())
    d.declared += ["Symbols D,M,a,s;", "CFunctions T,rat;", "PolyRatFun rat;"]
    d.add("integration by parts", "#procedure numerator\n  repeat;\n    id T(s?pos_,a?pos_) = T(s-1,a-1) - M*T(s-1,a);\n    id T(s?,a?neg0_) = 0;\n  endrepeat;\n#endprocedure\n#procedure power\n  repeat id T(0,a?{>1}) = 1/M*rat(2*a-2-D,2*a-2)*T(0,a-1);\n#endprocedure\n"
          f"Local {d.name} = {combination(terms, 'T')};\n#call numerator\n.sort\n#call power",
          f"T(s,a) is the one-loop integral over k in D dimensions of (k^2)^s/(k^2+M)^a in Euclidean space. It is 0 when a is 0 or negative, and integration by parts gives 2*a*M*T(0,a+1) = (2*a-D)*T(0,a). "
          f"Reduce {d.name} = {combination(terms, 'T')} to T(0,1). Write each coefficient with a PolyRatFun called rat, so that rat(u,v) stands for u/v.")
    return d.value != 0


def two_loop_vacuum(d):
    """Two-loop integrals with two massive lines and a massless one, down to products of one-loop integrals. Python uses the closed form."""
    rng, D, M = d.rng, *sp.symbols("D M")
    terms = integrals(rng, lambda: (rng.randint(1, 3), rng.randint(1, 3), rng.randint(1, 2)))
    h, powers = D / 2, {}
    for c, (a, b, e) in terms:
        closed = gamma_ratio(1 - h, a + e - 1) * gamma_ratio(1 - h, b + e - 1) * gamma_ratio(h, -e) / gamma_ratio(a + b + e - D, e) / sp.factorial(a - 1) / sp.factorial(b - 1)
        powers[2 - a - b - e] = powers.get(2 - a - b - e, 0) + c * closed
    d.value = sum(M ** n * sp.Function("T")(1) ** 2 * rat(c, D) for n, c in powers.items())
    d.declared += ["Symbols D,M,a,b,c;", "CFunctions V,T,rat;", "PolyRatFun rat;"]
    d.add("integration by parts", "#procedure massless\n  repeat;\n    id V(a?,0,c?) = 0;\n    id V(a?,b?,c?pos_) = rat(a,D-a-2*c)*(V(a+1,b,c-1) - V(a+1,b-1,c));\n  endrepeat;\n  id V(a?,0,c?pos_) = 0;\n  id V(a?,b?,0) = T(a)*T(b);\n#endprocedure\n#procedure massive\n  repeat id T(a?{>1}) = 1/M*rat(2*a-2-D,2*a-2)*T(a-1);\n#endprocedure\n"
          f"Local {d.name} = {combination(terms, 'V')};\n#call massless\n.sort\n#call massive",
          f"V(a,b,c) is the two-loop integral over k and l in D dimensions of 1/((k^2+M)^a*(l^2+M)^b*((k-l)^2)^c) in Euclidean space, and T(a) is the one-loop integral of 1/(k^2+M)^a. Integration by parts gives (D-a-2*c)*V(a,b,c) = a*(V(a+1,b,c-1) - V(a+1,b-1,c)) "
          f"and 2*a*M*T(a+1) = (2*a-D)*T(a). V(a,b,0) = T(a)*T(b), and V(a,0,c) = 0 for c > 0. Reduce {d.name} = {combination(terms, 'V')} to T(1)^2. Write each coefficient with a PolyRatFun called rat, so that rat(u,v) stands for u/v.")
    return d.value != 0


# ---- kept for testing only ----

def field_inverse(d):
    """Arithmetic with a root of a polynomial: fractions become polynomials in the root. Python solves for the inverse with sympy's invert."""
    rng, x, t = d.rng, d.x, d.y
    modulus = sp.expand(x ** rng.choice([2, 3, 3]) + sum(rng.choice([-2, -1, 0, 1, 2]) * x ** n for n in (0, 1)))
    below, above = some_polynomial(rng, x, 1), some_polynomial(rng, x, rng.choice([1, 2]))
    if not sp.Poly(modulus, x).is_irreducible:
        return False
    inverse = sp.invert(below, modulus, x)
    d.use(x)
    d.value = sp.expand(sp.rem(sp.expand(inverse * above), modulus, x))
    d.add("inverse of a polynomial", f"Local {d.name} = inverse_({text(below)},{text(modulus)});\n.sort\nLocal up = rem_({d.name}*({text(above)}),{text(modulus)});\n.sort\nDrop up;\nLocal {d.name} = up;",
          f"Let {x} be a root of {text(modulus)}. Write {d.name} = ({text(above)})/({text(below)}) as a polynomial in {x} of lower degree than that polynomial.")
    if rng.random() < 0.6:
        k = rng.choice([2, 3])
        old, new = d.rename()
        d.others[old], d.value = d.value, sp.expand(sp.rem(sp.expand(d.value ** k), modulus, x))
        d.add("polynomial remainder", f"Local {new} = rem_({old}^{k},{text(modulus)});", f"Keep {old}, and let {new} be {old}^{k}, written in the same way.")
    return d.value != 0


TRAINED = [common_divisor, remainders, rational_sum, series_coefficients, factor_arguments, functions_as_symbols, module_options, bubble_by_parts, tadpole_by_parts, two_loop_vacuum]
TEST_ONLY = [field_inverse]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=51)
    parser.add_argument("--per-shape", type=int, default=2)
    parser.add_argument("--not-like", type=Path, nargs="*", default=[])
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--only", nargs="*", help="names of families")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.name.startswith(("train_", "composed_", "reserved_")):
        raise SystemExit("the first round reads files with this name")
    taken = [json.loads(line) for path in args.not_like for line in path.read_text().splitlines()]
    families = [f for f in (TEST_ONLY if args.test_only else TRAINED) if not args.only or f.__name__ in args.only]
    runner = FormRunner(FORM, 1)
    kept, reasons = build(args.count, args.seed, runner, prefix="round2", per_shape=args.per_shape, taken=taken, make=lambda rng, level: draft(rng, level, families))
    runner.close()
    args.out.write_text("".join(json.dumps(t | {"set": "round two, test only" if args.test_only else "round two"}) + "\n" for t in kept))
    print(len(kept), "tasks; left out:", dict(reasons.most_common()))


if __name__ == "__main__":
    main()
