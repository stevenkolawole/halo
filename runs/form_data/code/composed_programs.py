"""Longer FORM programs in the shapes that physicists use, with results known by construction. Source "composed" of the training data.

A task is one calculation with 4 to 8 connected steps, not a source with steps attached as in build_programs.py. The Python side uses another
method than the FORM program wherever one exists: closed loops are counted instead of applying the colour identity, operators act on states
instead of being ordered, words are shuffled by choosing positions. Filters, overlap checks and output are those of build_programs.build.
Usage: composed_programs.py --count N --seed S [--per-shape K] [--not-like FILES] [--never-trained] --out FILE
"""
import argparse, itertools, json, math
from pathlib import Path

import sympy as sp
from build_programs import FORM, Draft, assemble, build, dot, signed, text, times, trace_value
from more_families import RESERVED, TRAINED
from run_form import FormRunner


def colour(d):
    """Colour factors of closed quark lines, with the Fierz identity."""
    rng, (N, NI) = d.rng, sp.symbols("N NI")
    gluons = rng.choice([2, 3, 3, 4])
    ends = [f"a{g}" for g in range(1, gluons + 1) for _ in range(2)]
    rng.shuffle(ends)
    cut = rng.choice([0, 0, *range(2, len(ends) - 1)])
    lines = [ends[:cut], ends[cut:]] if cut else [ends]
    factors, start = [], 0
    for line in lines:
        for k, a in enumerate(line):
            i, j = start + k + 1, start + (k + 1) % len(line) + 1
            factors.append((a, i, j))
        start += len(line)
    total = 0
    for choice in itertools.product((0, 1), repeat=gluons):  # per gluon: exchange the ends (1/2) or cut the gluon out (-1/2/N)
        join = {}
        for g, kind in enumerate(choice, 1):
            (_, i, j), (_, k, l) = [f for f in factors if f[0] == f"a{g}"]
            join |= {i: l, k: j} if kind == 0 else {i: j, k: l}
        left, loops = set(join), 0
        while left:
            loops, at = loops + 1, next(iter(left))
            while at in left:
                left.remove(at)
                at = join[at]
        total += sp.Rational(1, 2) ** gluons * (-1) ** sum(choice) * N ** (loops - sum(choice))
    g = d.x
    d.use(g)
    closed = lambda value: sp.expand(sum(c * (N ** k if k >= 0 else NI ** -k) for k, c in by_exponent(value, N)))
    value, factor = total * g ** (2 * gluons), rng.choice([1, 2, 3, 4])
    d.declared += ["Symbols N,NI;", "Dimension N;", f"Indices {','.join(f'i{n}' for n in range(1, start + 1))},ia,ja,ka,la;", f"Indices {','.join(f'a{n}=0' for n in range(1, gluons + 1))},a0=0;", "CFunctions T;"]
    says = " and ".join("Tr[" + " ".join(f"T({a})" for a in line) + "]" for line in lines)
    d.add("colour algebra", f"Local {d.name} = {times(factor, f'{g}^{2 * gluons}')}*" + "*".join(f"T({a},i{i},i{j})" for a, i, j in factors) +
          ";\nrepeat;\n  id,once T(a0?,ia?,ja?)*T(a0?,ka?,la?) = 1/2*d_(ia,la)*d_(ja,ka) - 1/2*NI*d_(ia,ja)*d_(ka,la);\nendrepeat;\n.sort\nrepeat id N*NI = 1;",
          f"Take the colour factor {times(factor, f'{g}^{2 * gluons}')} times {says}, where T(a) are the generators of SU(N) in the fundamental representation and every repeated gluon index is summed. "
          "The generators obey sum over a of T(a)_ij T(a)_kl = 1/2*(delta_il delta_jk - 1/N delta_ij delta_kl), and delta_ii = N. "
          f"Call the result {d.name} and write it with N and NI, where NI stands for 1/N and no term has both.")
    d.value = closed(factor * value)
    more = rng.choice(["number", "large", "divide", "flavours"])
    if more == "number":
        n = rng.choice([2, 3, 4])
        old, new = d.rename()
        d.others[old], d.value = d.value, sp.expand(factor * value.subs(N, n))
        d.add("several expressions", f"Skip {old};\nLocal {new} = {old};\nid N = {n};\nid NI = 1/{n};", f"Keep {old}, and let {new} be its value for N = {n}.")
    elif more == "large":
        top = max(k for k, _ in by_exponent(factor * value, N))
        d.value = closed(sum(c * N ** k for k, c in by_exponent(factor * value, N) if k > top - 3))
        d.add("conditions on terms", f"if (count(N,1,NI,-1) < {top - 2}) Discard;", f"For large N keep only the powers N^{top} down to N^{top - 2}, and drop the rest.")
    elif more == "divide":
        d.value = closed(factor * value / N)
        d.add("conditions on terms", "Multiply NI;\nrepeat id N*NI = 1;", "Average over the N colours of one incoming quark, which means dividing by N.")
    else:
        nf = d.y
        d.use(nf)
        old, new = d.rename()
        d.others[old], d.value = d.value, closed(factor * value * (nf - N))
        d.add("several expressions", f"Skip {old};\nLocal {new} = {old}*({nf} - N);\nrepeat id N*NI = 1;", f"Keep {old}, and let {new} = {old}*({nf} - N), again without terms that hold both N and NI.")


def by_exponent(value, symbol):
    """(exponent, coefficient) of every power of symbol, negative ones too."""
    shift = 12
    return [(m[0] - shift, c) for m, c in sp.Poly(sp.expand(value * symbol ** shift), symbol).terms()]


def oscillator(d):
    """Vacuum expectation value of products of oscillator operators. Python lets them act on states."""
    rng, h = d.rng, d.y
    u, v, x = rng.choice([1, 1, 2]), rng.choice([1, 1, -1, 3]), d.x
    n, m, middle = rng.choice([2, 2, 3, 4]), rng.choice([1, 2, 2, 3]), rng.choice(["Ad*A", "A*Ad", "Ad*A*Ad*A", "A*A*Ad*Ad", ""])
    state = rng.choice([0, 0, 0, 1, 2])
    if (n + m) % 2:
        m += 1
    d.use(h, x)

    def act(name, vector):
        out = {}
        for k, c in vector.items():
            if name == "A" and k:
                out[k - 1] = out.get(k - 1, 0) + c * h * k
            elif name == "Ad":
                out[k + 1] = out.get(k + 1, 0) + c
        return out

    def field(vector, power):
        for _ in range(power):
            a, b = act("A", vector), act("Ad", vector)
            vector = {k: sp.expand(x * u * a.get(k, 0) + v * b.get(k, 0)) for k in a.keys() | b.keys()}
        return vector

    vector = {0: sp.Integer(1)}
    for name in ["Ad"] * state:
        vector = act(name, vector)
    vector = field(vector, m)
    for name in reversed(middle.split("*") if middle else []):
        vector = act(name, vector)
    vector = field(vector, n)
    for name in ["A"] * state:
        vector = act(name, vector)
    d.value = sp.expand(vector.get(0, 0))
    if d.value == 0:
        return False
    X = f"({times(u, f'{x}*A')} {'+' if v > 0 else '-'} {times(abs(v), 'Ad')})"
    parts = [f"A^{state}"] * bool(state) + [f"{X}^{n}"] + [middle] * bool(middle) + [f"{X}^{m}"] + [f"Ad^{state}"] * bool(state)
    d.declared += ["Functions A,Ad;"]
    d.add("noncommuting algebra", f"Local {d.name} = {'*'.join(parts)};\nrepeat id A*Ad = Ad*A + {h};\n.sort\nid Ad = 0;\nid A = 0;",
          f"The operators A and Ad do not commute: A*Ad - Ad*A = {h}. A gives zero on the vacuum, and so does Ad on the vacuum to its left. "
          f"Find {d.name}, the vacuum expectation value of " + "*".join(parts) + ". Bring every product into the order with all Ad to the left of all A, then keep what has no operator left.")
    if rng.random() < 0.6:
        w = rng.randint(2, 5)
        old, new = d.rename()
        d.use(d.z)
        d.others[old], d.value = d.value, sp.expand(d.z * d.value.subs(h, 1) * w - d.z ** 2)
        d.add("several expressions", f"Skip {old};\nLocal {new} = {w}*{d.z}*{old} - {d.z}^2;\nid {h} = 1;", f"Keep {old}. In units with {h} = 1 let {new} = {w}*{d.z}*{old} - {d.z}^2.")


def shuffle(d):
    """The product of two iterated integrals, written as a sum over shuffled words."""
    rng, letters = d.rng, [str(d.x), str(d.y), str(d.z)]
    used = letters[:rng.choice([2, 2, 3])]
    one, two = [[rng.choice(used) for _ in range(n)] for n in rng.choice([(2, 2), (3, 1), (3, 2), (2, 1), (4, 1), (3, 3)])]
    Hw = sp.Function("Hw")
    words, size = {}, len(one) + len(two)
    for places in itertools.combinations(range(size), len(one)):
        a, b = iter(one), iter(two)
        word = tuple(next(a) if k in places else next(b) for k in range(size))
        words[word] = words.get(word, 0) + 1
    c, power = rng.choice([1, 2, 3, -2]), sp.Symbol(str(d.w))
    d.use(*map(sp.Symbol, used), power)
    d.declared += ["Symbols x1,x2;", "CFunctions Hw,out,left,right;"]
    product = f"Hw({','.join(one)})*Hw({','.join(two)})"
    d.add("argument-field wildcards", f"Local {d.name} = {times(c, product)};\nid,once Hw(?a)*Hw(?b) = out*left(?a)*right(?b);\n"
          "repeat;\n  id out(?c)*left(x1?,?a)*right(x2?,?b) = out(?c,x1)*left(?a)*right(x2,?b) + out(?c,x2)*left(x1,?a)*right(?b);\nendrepeat;\nid out(?c)*left(?a)*right(?b) = Hw(?c,?a,?b);",
          f"A function Hw(...) carries a word of letters as its arguments, and the product of two of them is the sum over all ways to shuffle the two words together, each word keeping its own order. "
                   f"Write {d.name} = {'' if c == 1 else f'{c} times '}the product of Hw({','.join(one)}) and Hw({','.join(two)}) as a sum of single Hw.")
    kind = rng.choice(["first", "last", "count", "pair"])
    letter = rng.choice(used)
    if kind == "first":
        words = {w: n for w, n in words.items() if w[0] != letter}
        d.add("conditions on terms", f"id Hw({letter},?a) = 0;", f"Drop every Hw whose word begins with {letter}.")
    elif kind == "last":
        words = {w: n for w, n in words.items() if w[-1] != letter}
        d.add("conditions on terms", f"id Hw(?a,{letter}) = 0;", f"Drop every Hw whose word ends with {letter}.")
    value = {w: sp.Integer(c * n) for w, n in words.items()}
    if kind == "count":
        value = {w: v * power ** w.count(letter) for w, v in value.items()}
        d.declared.append("CFunctions done;")
        d.add("argument-field wildcards", f"Multiply done;\nrepeat;\n  id Hw({letter},?a)*done(?b) = {power}*Hw(?a)*done(?b,{letter});\n  id Hw(x1?!{{{letter}}},?a)*done(?b) = Hw(?a)*done(?b,x1);\nendrepeat;\nid Hw*done(?a) = Hw(?a);",
              f"Give every Hw a factor {power} for each letter {letter} in its word.")
    elif kind == "pair":
        value2 = {}
        for w, v in value.items():
            key = w[1:] + w[:1]
            value2[key] = value2.get(key, 0) + v
        value = value2
        d.add("argument-field wildcards", "id Hw(x1?,?a) = Hw(?a,x1);", "In every word move the first letter to the end.")
    if rng.random() < 0.5:
        first = rng.choice(used)
        value2 = {}
        for w, v in value.items():
            key, factor = (w[1:], power + 1) if w[0] == first else (w, 1)
            value2[key] = sp.expand(value2.get(key, 0) + v * factor)
        value = value2
        d.add("argument-field wildcards", f"id Hw({first},?a) = ({power}+1)*Hw(?a);", f"Then, once per word, replace a leading letter {first} by the factor {power}+1 and shorten the word.")
    d.value = sp.expand(sum(v * Hw(*map(sp.Symbol, w)) for w, v in value.items()))
    if d.value == 0:
        return False


def reduction(d):
    """Integrals with two propagator powers, reduced to master integrals by a recurrence."""
    rng, m, s = d.rng, d.x, d.y
    a, b, c, e = rng.randint(1, 3), rng.choice([1, 2, -1]), rng.randint(1, 4), rng.choice([1, 2, 3])
    M1, M2 = sp.symbols("M1 M2")

    def value(n1, n2):
        if n1 <= 0:
            return 0 if n2 <= 0 else M2 * m ** (n2 - 1)
        if n2 <= 0:
            return 0
        if n1 > 1:
            return sp.expand((n1 + a * n2) * value(n1 - 1, n2) + b * m * n2 * value(n1 - 2, n2 + 1))
        return M1 if n2 == 1 else sp.expand((c * n2 - e) * s * value(1, n2 - 1) + value(0, n2))

    starts = rng.sample([(2, 1), (3, 1), (2, 2), (1, 3), (3, 2), (1, 2), (4, 1)], rng.choice([2, 2, 3]))
    weights = [rng.choice([1, 2, 3, -1, -2]) for _ in starts]
    d.use(m, s)
    d.declared += ["Symbols n1,n2,M1,M2;", "CFunctions Int;"]
    start = " ".join(f"{signed(w)}*Int({p},{q})" for w, (p, q) in zip(weights, starts)).removeprefix("+ ")
    cancel = rng.random() < 0.5
    body, words = start, start
    d.value = sum(w * value(p, q) for w, (p, q) in zip(weights, starts))
    if cancel:
        z = rng.randint(1, 3)
        body, words = f"(num1 + {z})*({start})", f"(num1 + {z})*({start}), where a factor num1 lowers the first argument of an Int by 1"
        d.declared[-2] = "Symbols n1,n2,M1,M2,num1;"
        d.value = sum(w * (value(p - 1, q) + z * value(p, q)) for w, (p, q) in zip(weights, starts))
    d.value = sp.expand(d.value)
    d.add("recursion with repeat", f"Local {d.name} = {body};\n" + ("id num1*Int(n1?,n2?) = Int(n1-1,n2);\n.sort\n" if cancel else "") +
          f"repeat;\n  id Int(n1?{{>1}},n2?pos_) = (n1 {signed(a)}*n2)*Int(n1-1,n2) {signed(b)}*{m}*n2*Int(n1-2,n2+1);\n  id Int(1,n2?{{>1}}) = ({c}*n2-{e})*{s}*Int(1,n2-1) + Int(0,n2);\n  id Int(n1?,n2?neg0_) = 0;\nendrepeat;\n.sort\n"
          f"id Int(1,1) = M1;\nid Int(0,n2?pos_) = M2*{m}^(n2-1);",
          f"Integrals Int(n1,n2) depend on two propagator powers. They obey these rules. For n1 > 1 and n2 > 0: Int(n1,n2) = (n1 {signed(a)}*n2)*Int(n1-1,n2) {signed(b)}*{m}*n2*Int(n1-2,n2+1). "
          f"For n2 > 1: Int(1,n2) = ({c}*n2-{e})*{s}*Int(1,n2-1) + Int(0,n2). An integral with n2 <= 0 is zero. The master integrals are Int(1,1) = M1 and Int(0,n2) = M2*{m}^(n2-1) for n2 > 0. "
          f"Reduce {d.name} = {words} to M1 and M2.")
    if rng.random() < 0.5:
        d.bracket = "M1,M2"
        d.features.append("bracketed output")
    else:
        old, new = d.rename()
        w = rng.choice(["M1", "M2"])
        d.others[old], d.value = d.value, sp.expand(d.value.coeff(sp.Symbol(w)))
        if d.value == 0:
            return False
        d.add("coefficients", f"Bracket {w};\n.sort\nLocal {new} = {old}[{w}];", f"Keep {old}, and let {new} be the coefficient of {w} in it.")


def pair_sum(vectors):
    """The sum over all pairings of the vectors of the products of their dot products."""
    if not vectors:
        return sp.Integer(1)
    first, rest = vectors[0], vectors[1:]
    return sum(dot(first, rest[k]) * pair_sum(rest[:k] + rest[k + 1:]) for k in range(len(rest)))


def loop_numerator(d):
    """A one-loop numerator: shift the loop momentum, average over its directions, integrate over the Feynman parameter."""
    rng, x = d.rng, d.x
    factors = rng.choice([["p", "p"], ["p", "q"], ["q", "q"], ["p", "p", "q"], ["p", "q", "q", "q"], ["p", "p", "q", "q"], ["p", "q", "q"]])
    c, a, dim = rng.randint(1, 5), rng.choice([1, 1, 2, -1]), 4
    kk = dot("k", "k")
    total = 0
    for pick in itertools.product((0, 1), repeat=len(factors)):  # 1: the factor takes k, 0: it takes the shift
        ks, shifts = [f for f, t in zip(factors, pick) if t], [f for f, t in zip(factors, pick) if not t]
        if len(ks) % 2:
            continue
        average = {0: 1, 2: sp.Rational(1, dim), 4: sp.Rational(1, dim * (dim + 2))}[len(ks)]
        total += kk ** (len(ks) // 2) * average * pair_sum(ks) * sp.prod([a * x * dot("p", f) for f in shifts])
    total = sp.expand(c * total)
    final = sp.expand(sum(co * sp.Rational(1, n + 1) for (n,), co in sp.Poly(total, x).terms()))
    mass = d.y
    d.use(x, mass)
    final = sp.expand(final.subs(dot("p", "p"), mass ** 2))
    d.value = final
    d.declared += ["Vectors p,q,k;", "Indices m1,m2,m3,m4;", "Tensors tens;", "Symbols n;"]
    expression = "*".join(f"k.{f}" for f in factors)
    d.add("tensor reduction", f"Local {d.name} = {times(c, expression)};\nid k = k {'+' if a > 0 else '-'} {times(abs(a), f'{x}*p')};\n.sort\nToTensor k,tens;\n"
          "id tens(m1?,m2?,m3?,m4?) = k.k^2/24*(d_(m1,m2)*d_(m3,m4)+d_(m1,m3)*d_(m2,m4)+d_(m1,m4)*d_(m2,m3));\nid tens(m1?,m2?) = k.k/4*d_(m1,m2);\nid tens(m1?) = 0;\nid tens(m1?,m2?,m3?) = 0;\n.sort\n"
          f"id {x}^n? = 1/(n+1);\nid p.p = {mass}^2;",
          f"A one-loop numerator in 4 dimensions is {times(c, expression)}, with loop momentum k and external momenta p and q. First shift k to k {'+' if a > 0 else '-'} {times(abs(a), f'{x}*p')}. "
          f"Then average over the directions of k: odd powers of k vanish, k(mu)*k(nu) becomes k.k/4 times the metric, and four k become k.k^2/24 times the sum of the three products of two metrics. "
          f"Integrate over the Feynman parameter {x} from 0 to 1, and put p.p = {mass}^2. Call the result {d.name}.")
    if rng.random() < 0.5 and final.has(kk):
        top = max(m[0] for m in sp.Poly(final, kk).monoms())
        t = d.z
        d.use(t)
        values = {k: rng.randint(2, 9) for k in range(1, top + 1)}
        d.value = sp.expand(sum(co * (values[k] * t ** k if k else 1) for (k,), co in sp.Poly(final, kk).terms()))
        d.add("replacement rules", "\n".join(f"id k.k^{k} = {values[k]}*{t}^{k};" for k in sorted(values, reverse=True)),
              "Last, replace " + " and ".join(f"k.k^{k} by {values[k]}*{t}^{k}" if k > 1 else f"k.k by {values[k]}*{t}" for k in sorted(values, reverse=True)) + ", each power by its own rule.")


def scattering(d):
    """A squared amplitude of two fermion lines in the variables s, t and the masses, with momentum conservation."""
    rng, s, t, m = d.rng, *sp.symbols("s t m")
    massless = rng.random() < 0.4
    order = rng.choice([(["p", "mu", "k", "nu"], ["q", "mu", "l", "nu"]), (["p", "mu", "q", "nu"], ["k", "mu", "l", "nu"]), (["p", "mu", "l", "nu"], ["q", "nu", "k", "mu"])])
    heavy = {} if massless else {"p": m, "k": m} if order[0][2] == "k" else {order[0][0]: m, order[0][2]: -m}
    square = {v: sp.Integer(0) + heavy.get(v, 0) ** 2 for v in ("p", "q", "k", "l")}
    u = sp.expand(sum(square.values()) - s - t)
    pairs = {("p", "q"): (s - square["p"] - square["q"]) / 2, ("k", "l"): (s - square["k"] - square["l"]) / 2, ("p", "k"): (square["p"] + square["k"] - t) / 2,
             ("q", "l"): (square["q"] + square["l"] - t) / 2, ("p", "l"): (square["p"] + square["l"] - u) / 2, ("q", "k"): (square["q"] + square["k"] - u) / 2}
    lines = [[v if v in ("mu", "nu") or not heavy.get(v) else (v, heavy[v]) for v in line] for line in order]
    rules = {dot(a, b): sp.expand(v) for (a, b), v in pairs.items()} | {dot(v, v): mm for v, mm in square.items()}
    value = sp.expand(trace_value(*lines).subs(rules, simultaneous=True))
    average = rng.choice([1, 4, 8])
    d.value = sp.expand(value / average)
    slot = lambda n, v: f"g_({n},{v})" if isinstance(v, str) else f"(g_({n},{v[0]}) {'-' if v[1] == -m else '+'} m*gi_({n}))"
    say = lambda v: f"g({v})" if v in ("mu", "nu") else f"{v}slash" if isinstance(v, str) else f"({v[0]}slash {'-' if v[1] == -m else '+'} m)"
    d.declared += ["Vectors p,q,k,l;", "Indices mu,nu;", "Symbols s,t,u,m;"]
    with_u = {k: text(v) for k, v in pairs.items()}
    for pair in (("p", "l"), ("q", "k")):
        with_u[pair] = text(sp.expand((square[pair[0]] + square[pair[1]] - sp.Symbol("u")) / 2))
    d.add("squared amplitude", f"Local {d.name} = {'' if average == 1 else f'1/{average}*'}" + "\n  *".join("*".join(slot(n, v) for v in line) for n, line in enumerate(lines, 1)) + ";\ntrace4,1;\ntrace4,2;\n.sort\n" +
          "\n".join(f"id {v}.{v} = {text(mm)};" for v, mm in square.items()) + "\n" + "\n".join(f"id {a}.{b} = {v};" for (a, b), v in with_u.items()) + f"\n.sort\nid u = {text(u)};",
          f"Two particles scatter, p + q -> k + l. " + ("All four are massless. " if massless else f"{' and '.join(heavy)} have mass m, the others are massless. ") +
          f"The squared amplitude summed over spins is {'' if average == 1 else f'1/{average} of '}the product of Tr[{'*'.join(map(say, lines[0]))}] and Tr[{'*'.join(map(say, lines[1]))}] in 4 dimensions, summed over mu and nu. "
          f"Here pslash is the contraction of a momentum with a gamma matrix, and the trace of the unit matrix is 4. With s = (p+q)^2, t = (p-k)^2 and u = (p-l)^2, write {d.name} in s, t{'' if massless else ', m'} only.")
    if rng.random() < 0.5:
        old, new = d.rename()
        kind = rng.choice(["forward", "equal"])
        d.others[old] = d.value
        d.value = sp.expand(d.value.subs(t, 0 if kind == "forward" else -s / 2))
        if d.value == 0:
            return False
        d.add("several expressions", f"Skip {old};\nLocal {new} = {old};\nid t = {'0' if kind == 'forward' else '-s/2'};", f"Keep {old}, and let {new} be its value at t = {'0' if kind == 'forward' else '-s/2'}.")


def running_coupling(d):
    """A perturbative series rewritten in the coupling at another scale and cut at a stated order."""
    rng, a, L, b0 = d.rng, d.x, d.y, d.z
    n = rng.choice([3, 4, 4, 5])
    r = [rng.choice([1, 2, 3, 5, -1, -2, -4]) for _ in range(n)]
    b1 = rng.choice([0, 1, 2, 3])
    cut = lambda value: sp.expand(sum(c * a ** k for (k,), c in sp.Poly(sp.expand(value), a).terms() if k <= n))
    inverse, factor = sp.Integer(0), b0 * L * a + b1 * L * a ** 2
    power = sp.Integer(1)
    for _ in range(n + 1):
        inverse, power = cut(inverse + power), cut(power * factor)
    shifted = cut(a * inverse)
    value, power = sp.Integer(0), sp.Integer(1)
    for c in r:
        power = cut(power * shifted)
        value += c * power
    d.limits[str(a)] = n
    d.use(a, L, b0)
    d.value = sp.expand(value)
    d.declared += ["Symbols A0;"]
    series = " ".join(f"{signed(c)}*A0^{k}".replace("A0^1", "A0") for k, c in enumerate(r, 1)).removeprefix("+ ")
    extra = f" + {times(b1, f'{L}*{a}^2')}" if b1 else ""
    d.add("cut power series", f"Local {d.name} = {series};\nid A0 = {a}*(1\n#do j = 1,{n}\n  + ({b0}*{L}*{a}{extra})^`j'\n#enddo\n  );",
          f"An observable has the series {series} in the coupling A0. The coupling at another scale is A0 = {a}/(1 - {b0}*{L}*{a}{(' - ' + times(b1, f'{L}*{a}^2')) if b1 else ''}). Rewrite the observable as a series in {a} up to and including {a}^{n}, and call it {d.name}.")
    kind = rng.choice(["slope", "leading", "coefficient"])
    old, new = d.rename()
    d.others[old] = d.value
    if kind == "slope":
        d.value = sp.expand(sp.diff(d.value, L))
        d.add("derivative", f"Skip {old};\nLocal {new} = {old};\nid {L}^n? = n*{L}^(n-1);", f"Keep {old}, and let {new} be its derivative with respect to {L}.")
        d.use(sp.Symbol("n"))
    elif kind == "leading":
        d.value = sp.expand(sum(c * a ** i * L ** j for (i, j), c in sp.Poly(d.value, a, L).terms() if i - j == 1))
        d.add("conditions on terms", f"Skip {old};\nLocal {new} = {old};\nif (count({a},1,{L},-1) != 1) Discard;", f"Keep {old}, and let {new} hold only its leading logarithms: the terms whose power of {a} is one more than their power of {L}.")
    else:
        k = rng.randint(2, n)
        d.value = sp.expand(d.value.coeff(a, k))
        d.add("coefficients", f"Bracket {a};\n.sort\nLocal {new} = {old}[{a}^{k}];", f"Keep {old}, and let {new} be the coefficient of {a}^{k} in it.")


def antisymmetric(d):
    """Products of Levi-Civita tensors with momentum conservation and on-shell rules. Python uses Gram determinants."""
    rng = d.rng
    gram = lambda rows, columns: sp.Matrix(len(rows), len(rows), lambda i, j: dot(rows[i], columns[j])).det()
    shared = rng.choice([1, 1, 2])
    size = 4 - shared
    rows, columns = [rng.sample(["p", "q", "k", "l"], size) for _ in range(2)]
    indices = ["mu", "nu"][:shared]
    c, a, b = rng.randint(1, 4), rng.choice([1, 2, -1]), rng.choice([1, 1, -1, 2])
    value = c * math.factorial(shared) * gram(rows, columns)
    m1, m2 = rng.choice([(d.x, d.y), (d.x ** 2, d.y ** 2), (sp.Integer(0), d.x ** 2), (d.x ** 2, d.x ** 2)])
    d.use(d.x, d.y)

    def put(value):
        """l = a*p + b*q in every dot product, then p.p, q.q and k.k."""
        new = {dot("l", "l"): a * a * dot("p", "p") + 2 * a * b * dot("p", "q") + b * b * dot("q", "q")} | {dot(v, "l"): a * dot(v, "p") + b * dot(v, "q") for v in "pqk"}
        return sp.expand(sp.expand(value).subs(new, simultaneous=True).subs({dot("p", "p"): m1, dot("q", "q"): m2, dot("k", "k"): 0}, simultaneous=True))

    add, w = rng.choice([("k.l*p.q", dot("k", "l") * dot("p", "q")), ("k.p*l.q", dot("k", "p") * dot("l", "q")), ("l.l*p.q", dot("l", "l") * dot("p", "q"))]), rng.choice([1, 2, 3, -1, -2])
    d.value = put(value + w * add[1])
    if d.value == 0 or put(value) == 0:
        return False
    d.declared += ["Vectors p,q,k,l;", "Indices mu,nu;"]
    tensor = lambda v: f"e_({','.join(v + indices)})"
    d.add("Levi-Civita tensor", f"Local {d.name} = {times(c, tensor(rows))}*{tensor(columns)} {signed(w)}*{add[0]};\ncontract;\n.sort\nid l = {times(a, 'p')} {'+' if b > 0 else '-'} {times(abs(b), 'q')};\n.sort\nid p.p = {text(m1)};\nid q.q = {text(m2)};\nid k.k = 0;",
          f"In 4 dimensions let {d.name} = {times(c, tensor(rows).replace('e_', 'e'))}*{tensor(columns).replace('e_', 'e')} {signed(w)}*{add[0]}, where e is the totally antisymmetric tensor, a vector in a slot is contracted with it and repeated indices are summed. "
          f"The product of two e is the determinant of metrics, with a plus sign. Momentum conservation gives l = {times(a, 'p')} {'+' if b > 0 else '-'} {times(abs(b), 'q')}, and p.p = {text(m1)}, q.q = {text(m2)}, k.k = 0. Write the result in the dot products that are left.")


def rotation(d):
    """exp(x*A) B exp(-x*A) to a stated order, with the commutators of angular momentum. Python uses the matrix of the commutator."""
    rng, x, y = d.rng, d.x, d.y
    Jp, Jm, Jz = basis = sp.symbols("Jp Jm Jz")
    order = rng.choice([2, 3, 3, 4])
    bracket = {(2, 0): {0: 1}, (2, 1): {1: -1}, (0, 1): {2: 2}}
    one = rng.choice([[y, 0, 0], [0, 0, 1], [1, 1, 0], [1, y, 0], [0, 1, 1], [y, 0, 1]])
    two = rng.choice([v for v in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, y], [0, 1, 2], [1, -1, 0]) if v != one])

    def commutator(a, b):
        out = [0, 0, 0]
        for (i, j), result in bracket.items():
            for k, v in result.items():
                out[k] += v * (a[i] * b[j] - a[j] * b[i])
        return [sp.expand(v) for v in out]

    total, part = [sp.Integer(v) if isinstance(v, int) else v for v in two], two
    for n in range(1, order + 1):
        part = commutator(one, part)
        total = [t + x ** n * p / sp.factorial(n) for t, p in zip(total, part)]
    d.value = sp.expand(sum(t * b for t, b in zip(total, basis)))
    if not any(p != 0 for p in commutator(one, commutator(one, two))):
        return False
    d.use(x, y)
    say = lambda v: " + ".join(str(b) if c == 1 else f"{c}*{b}" for c, b in zip(v, basis) if c != 0).replace("+ -1*", "- ").replace("+ -", "- ")
    d.declared += ["Functions Jp,Jm,Jz;"]
    d.add("noncommuting algebra", f"Local C0 = {say(two)};\n.sort\n#do i = 1,{order}\n  Local C`i' = ({say(one)})*C{{`i'-1}} - C{{`i'-1}}*({say(one)});\n  repeat;\n    id Jz*Jp = Jp*Jz + Jp;\n    id Jz*Jm = Jm*Jz - Jm;\n    id Jm*Jp = Jp*Jm - 2*Jz;\n  endrepeat;\n  .sort\n#enddo\n"
          f"Local {d.name} = C0\n#do i = 1,{order}\n  + {x}^`i'*invfac_(`i')*C`i'\n#enddo\n  ;",
          f"The angular momentum operators obey [Jz,Jp] = Jp, [Jz,Jm] = -Jm and [Jp,Jm] = 2*Jz. Let A = {say(one)} and B = {say(two)}. Expand exp({x}*A)*B*exp(-{x}*A) up to and including order {order} in {x}, "
          f"that is the sum over n of {x}^n/n! times the n-fold commutator of A with B. Call the result {d.name} and write it linear in Jp, Jm and Jz.")
    if rng.random() < 0.5:
        d.bracket = "Jp,Jm,Jz"
        d.features.append("bracketed output")


def cumulants(d):
    """Connected parts from a generating function: the logarithm of a series, then one coefficient."""
    rng, t = d.rng, d.x
    n = rng.choice([3, 4, 4, 5])
    names = sp.symbols(f"m1:{n + 1}")
    centred = rng.random() < 0.4
    moments = [0 if centred and k == 0 else m for k, m in enumerate(names)]
    cut = lambda value: sp.expand(sum(c * t ** k for (k,), c in sp.Poly(sp.expand(value), t).terms() if k <= n)) if value != 0 else value
    kappa = []  # kappa_k = m_k - sum of binomials, which never forms the logarithm
    for k in range(1, n + 1):
        kappa.append(sp.expand(moments[k - 1] - sum(math.comb(k - 1, j - 1) * kappa[j - 1] * moments[k - j - 1] for j in range(1, k))))
    d.limits[str(t)] = n
    d.use(t)
    d.declared += [f"Symbols {','.join(map(str, names))};"]
    d.value = kappa[-1]
    z = " ".join(f"+ {m}*{t}^{k}*invfac_({k})" for k, m in enumerate(moments, 1) if m != 0).removeprefix("+ ")
    d.add("cut power series", f"Local Z1 = {z};\n.sort\nLocal W1 =\n#do i = 1,{n}\n  - (-1)^`i'/`i'*Z1^`i'\n#enddo\n  ;\nBracket {t};\n.sort\nLocal {d.name} = fac_({n})*W1[{t}^{n}];",
          f"A generating function is Z = 1 + the sum over k from 1 to {n} of m(k)*{t}^k/k!" + (", with m(1) = 0" if centred else "") + f", where the moments are called {', '.join(str(m) for m in moments if m != 0)}. "
          f"Find the connected part of order {n}: take the logarithm of Z as a series in {t}, and let {d.name} be {n}! times the coefficient of {t}^{n}.")
    if rng.random() < 0.6:
        old, new = d.rename()
        s = d.y
        d.use(s)
        values = {m: rng.choice([s, s ** 2, 1, 2, 2 * s, s + 1]) for m in names}
        d.others[old], d.value = d.value, sp.expand(d.value.subs(values, simultaneous=True))
        if not d.value.has(s):
            return False
        used = [m for m in moments if m != 0]
        d.add("replacement rules", f"Skip {old};\nLocal {new} = {old};\n" + "\n".join(f"id {m} = {text(values[m])};" for m in used), f"Keep {old}, and let {new} be its value for " + ", ".join(f"{m} = {text(values[m])}" for m in used) + ".")


NEVER_TRAINED = [rotation, cumulants, *RESERVED]  # only in the reserved set: a model that learned our shapes by heart gains nothing on these


FAMILIES = [colour, oscillator, shuffle, reduction, loop_numerator, scattering, running_coupling, antisymmetric, *TRAINED, *NEVER_TRAINED]


def draft(rng, _level, families):
    d = Draft(rng)
    family = rng.choice(families)
    if family(d) is False:
        return None
    d.features.insert(0, family.__name__.replace("_", " "))
    if "Skip" in d.code[-1]:
        d.code[-1] += "\n.sort"  # a skipped expression cannot be printed in the same module
    program, statement = assemble(d, False)
    return d, program, statement


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--per-shape", type=int, default=1)
    parser.add_argument("--not-like", type=Path, nargs="*", default=[])
    parser.add_argument("--never-trained", action="store_true", help="only the families that are kept out of training")
    parser.add_argument("--only", nargs="*", help="names of families")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    taken = [json.loads(line) for path in args.not_like for line in path.read_text().splitlines()]
    families = NEVER_TRAINED if args.never_trained else [f for f in FAMILIES if f not in NEVER_TRAINED]
    families = [f for f in families if not args.only or f.__name__ in args.only]
    runner = FormRunner(FORM, 1)
    kept, reasons = build(args.count, args.seed, runner, prefix="composed", per_shape=args.per_shape, taken=taken,
                          make=lambda rng, level: draft(rng, level, families))
    runner.close()
    args.out.write_text("".join(json.dumps(t | {"set": "composed, family not trained" if args.never_trained else "composed"}) + "\n" for t in kept))
    print(len(kept), "tasks; left out:", dict(reasons.most_common()))


if __name__ == "__main__":
    main()
