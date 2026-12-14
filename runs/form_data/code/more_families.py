"""More families for composed_programs.py: traces with boson spin sums, gamma5 and D dimensions, nested sums, contractions of fields, partial fractions,
cross products. They were chosen from topics of the FORM manual and from the thin rows of programs/coverage.md, not from the harder public tasks.
Python again uses another method than the FORM program wherever one exists."""
import itertools, re

import sympy as sp
from build_programs import dot, pairings, signed, summed, text, times, trace_value


def follow(d, choices):
    """One last step, chosen at random: each choice is (sympy change, FORM rules, words, feature) for a second expression."""
    change, rules, words, feature = d.rng.choice(choices)
    old, new = d.rename()
    d.others[old], d.value = d.value, sp.expand(change(d.value))
    d.add(feature, f"Skip {old};\nLocal {new} = {old};\n{rules}", f"Keep {old}, and let {new} {words}")
    return d.value != 0


def boson_decay(d):
    """Spin sum of a heavy boson that couples to two fermions: a trace contracted with the sum over polarisations."""
    rng, M, m1, m2 = d.rng, *sp.symbols("M m1 m2")
    masses = rng.choice([(m1, m2), (m1, m1), (m1, 0), (0, 0), (0, m2)])
    decay = rng.random() < 0.6  # boson -> p q, otherwise p -> q boson
    a, b, c = rng.choice([1, 1, 2, 3]), rng.choice([1, 1, 2, 0, -1]), rng.choice([1, 2, 3, 4])
    second = -masses[1] if decay else masses[1]
    line = lambda i, j: [("p", masses[0]), i, ("q", second), j]
    other = 1 if decay else -1
    pp, qq = masses[0] ** 2, masses[1] ** 2
    pq = (M ** 2 - pp - qq) / 2 * other
    value = -a * trace_value(line("mu", "mu")) + b * trace_value(line("k", "k")) / M ** 2
    value = sp.expand(value).subs({dot("p", "k"): dot("p", "p") + other * dot("p", "q"), dot("q", "k"): dot("p", "q") + other * dot("q", "q"),
                                   dot("k", "k"): M ** 2}, simultaneous=True)
    g = d.x
    d.use(g)
    d.value = sp.expand(sp.Rational(1, c) * g ** 2 * sp.expand(value).subs({dot("p", "p"): pp, dot("q", "q"): qq, dot("p", "q"): pq}, simultaneous=True))
    if d.value == 0:
        return False
    slot = lambda v, m: f"g_(1,{v})" if m == 0 else f"(g_(1,{v}) {'-' if str(m).startswith('-') else '+'} {str(m).lstrip('-')}*gi_(1))"
    say = lambda v, m: f"{v}slash" if m == 0 else f"({v}slash {'-' if str(m).startswith('-') else '+'} {str(m).lstrip('-')})"
    spins = f"-{times(a, 'd_(mu,nu)')}" + (f" {'+' if b > 0 else '-'} {times(abs(b), 'k(mu)*k(nu)/M^2')}" if b else "")
    d.declared += ["Vectors p,q,k;", "Indices mu,nu;", "Symbols M,m1,m2;"]
    front = f"{g}^2" if c == 1 else f"1/{c}*{g}^2"
    d.add("gamma trace", f"Local {d.name} = {front}*({spins})\n  *{slot('p', masses[0])}*g_(1,mu)*{slot('q', second)}*g_(1,nu);\ntrace4,1;\n.sort\nid k.k = M^2;\nid k = p {'+' if decay else '-'} q;\n.sort\n"
          f"id p.p = {text(sp.sympify(pp))};\nid q.q = {text(sp.sympify(qq))};\nid p.q = {text(sp.expand(pq))};",
          ("A boson with momentum k and mass M decays into two fermions with momenta p and q, so k = p + q. " if decay else "A fermion with momentum p turns into one with momentum q and emits a boson with momentum k = p - q and mass M. ") +
          f"The masses are given by p.p = {text(sp.sympify(pp))}, q.q = {text(sp.sympify(qq))} and k.k = M^2. In 4 dimensions compute {d.name} = {front} times ({spins.replace('d_', 'g')}) times "
          f"Tr[{say('p', masses[0])}*gamma(mu)*{say('q', second)}*gamma(nu)], summed over mu and nu, where g(mu,nu) is the metric, pslash is p contracted with a gamma matrix and the trace of the unit matrix is 4. Write it with {g}, M and the fermion masses only.")
    used = sorted((s for s in d.value.free_symbols if str(s) in ("m1", "m2")), key=str)
    if rng.random() < 0.6 and used:
        m = rng.choice(used)
        return follow(d, [(lambda v: v.subs(m, 0), f"id {m} = 0;", f"be its value for {m} = 0.", "several expressions"),
                          (lambda v: v.subs(m, M / 2), f"id {m} = M/2;", f"be its value for {m} = M/2.", "several expressions"),
                          (lambda v: sum(t for t in sp.Add.make_args(v) if sp.degree(sp.expand(t * M ** 4), m) <= 2), f"if (count({m},1) > 2) Discard;", f"keep only its terms with at most two powers of {m}.", "conditions on terms")])


def weak_currents(d):
    """Two fermion lines with vector and axial couplings, so that the products of two Levi-Civita tensors matter."""
    rng, s, t = d.rng, *sp.symbols("s t")
    gv, ga = sp.symbols("gv ga")
    couplings = [rng.choice([(1, 1), (1, -1), (gv, ga), (gv, -ga), (2, 1), (1, ga), (gv, 1)]) for _ in range(2)]
    swapped = rng.random() < 0.4
    one, two = ["p", "mu", "q", "nu"], ["k", "nu", "l", "mu"] if swapped else ["k", "mu", "l", "nu"]
    (v1, a1), (v2, a2) = couplings
    even = trace_value(one, two) * (v1 ** 2 + a1 ** 2) * (v2 ** 2 + a2 ** 2)
    gram = 2 * (dot("p", "k") * dot("q", "l") - dot("p", "l") * dot("q", "k")) * (-1 if swapped else 1)
    value = sp.expand(even + 16 * gram * 2 * v1 * a1 * 2 * v2 * a2)
    u = -s - t
    rules = {("p", "k"): s / 2, ("q", "l"): s / 2, ("p", "q"): -t / 2, ("k", "l"): -t / 2, ("p", "l"): -u / 2, ("q", "k"): -u / 2}
    c = rng.choice([1, 2, 4, 8])
    G, z = [v for v in (d.x, d.y, d.z, d.w) if str(v) not in "st"][:2]
    d.use(G)
    d.value = sp.expand(G ** 2 * value.subs({dot(*k): v for k, v in rules.items()}, simultaneous=True) / c)
    if d.value == 0:
        return False
    vertex = lambda n, v, a: f"({times(v, f'gi_({n})')} {'-' if str(a).startswith('-') else '+'} {times(sp.Abs(a) if sp.sympify(a).is_number else sp.Symbol(str(a).lstrip('-')), f'g5_({n})')})"
    say = lambda v, a: f"({v} {'-' if str(a).startswith('-') else '+'} {'' if str(a).lstrip('-') == '1' else str(a).lstrip('-') + '*'}gamma5)"
    part = lambda n, line, v, a: f"g_({n},{line[0]},{line[1]})*{vertex(n, v, a)}*g_({n},{line[2]},{line[3]})*{vertex(n, v, a)}"
    words = lambda line, v, a: f"Tr[{line[0]}slash*gamma({line[1]})*{say(v, a)}*{line[2]}slash*gamma({line[3]})*{say(v, a)}]"
    front = f"{G}^2" if c == 1 else f"1/{c}*{G}^2"
    d.declared += ["Vectors p,q,k,l;", "Indices mu,nu;", "Symbols s,t,gv,ga;"]
    d.add("gamma5 and Levi-Civita", f"Local {d.name} = {front}*{part(1, one, v1, a1)}\n  *{part(2, two, v2, a2)};\ntrace4,1;\ntrace4,2;\ncontract;\n.sort\n" + "\n".join(f"id {a}.{b} = {text(sp.expand(r))};" for (a, b), r in rules.items()),
          f"Four massless fermions scatter through a contact interaction, p + k -> q + l. In 4 dimensions compute {d.name} = {front} times {words(one, v1, a1)} times {words(two, v2, a2)}, summed over mu and nu. "
          "The trace of the unit matrix is 4, gamma5 anticommutes with every gamma matrix, its square is 1, and Tr[gamma5*a*b*c*d] = 4*e(a,b,c,d) with the totally antisymmetric tensor e. The product of two e is the determinant of metrics with a plus sign. "
          f"Use s = (p+k)^2 and t = (p-q)^2, with all masses zero, and write the result in {G}, s, t" + (" and the couplings." if d.value.has(gv) or d.value.has(ga) else "."))
    if rng.random() < 0.6:
        d.use(z)
        return follow(d, [(lambda v: v.subs(t, 0), "id t = 0;", "be its value in the forward direction t = 0.", "several expressions"),
                          (lambda v: v.subs(t, -s * z), f"id t = -s*{z};", f"be the same with t = -s*{z}.", "replacement rules"),
                          (lambda v: sp.integrate(sp.expand(v.subs(t, -s * z)), (z, 0, 1)), f"id t = -s*{z};\nid {z}^n? = 1/(n+1);", f"be its integral over {z} from 0 to 1, where t = -s*{z}.", "integration rule")])


def dimensional_trace(d):
    """A trace in D dimensions, then D = 4 - 2*ep, a pole in ep and the expansion."""
    rng, D, ep = d.rng, *sp.symbols("D ep")
    vectors = ["p", "q"] if rng.random() < 0.7 else ["p", "q", "k"]
    indices = ["mu", "nu"][:rng.choice([1, 1, 2, 2])]
    slots = [v for v in indices for _ in range(2)] + [rng.choice(vectors) for _ in range(rng.choice([2, 4] if len(indices) == 2 else [2, 4, 4]))]
    for _ in range(50):
        rng.shuffle(slots)
        if not any(a == b for a, b in zip(slots, slots[1:] + slots[:1])):
            break
    else:
        return False
    value = sp.expand(4 * sum(sign * summed(pairs, D) for sign, pairs in pairings(slots)))
    on_shell = {("p", "p"): rng.choice([0, d.x, d.x ** 2]), ("q", "q"): rng.choice([0, d.x, d.y]), ("k", "k"): 0}
    squares = {k: sp.sympify(v) for k, v in on_shell.items() if k[0] in slots}
    a, b, c = rng.choice([1, 2, -1, 3]), rng.choice([1, 2, -2, 5]), rng.choice([0, 1, 3, -1])
    last = rng.choice([0, 0, 1])
    d.use(d.x, d.y)
    full = sp.expand(value.subs({dot(*k): v for k, v in squares.items()}, simultaneous=True).subs(D, 4 - 2 * ep) * (a / ep + b + c * ep))
    d.value = sp.expand(sum(full.coeff(ep, k) * ep ** k for k in range(-1, last + 1)))
    if d.value == 0:
        return False
    pole = f"{a}/ep {signed(b)}" + (f" {signed(c)}*ep" if c else "")
    d.declared += ["Symbols D,ep;", "Dimension D;", f"Vectors {','.join(vectors)};", "Indices mu,nu;"]
    say = "*".join(f"gamma({v})" if v in indices else f"{v}slash" for v in slots)
    d.add("gamma trace in D dimensions", f"Local {d.name} = g_(1,{','.join(slots)});\ntracen,1;\n.sort\n" + "\n".join(f"id {a_}.{b_} = {text(v)};" for (a_, b_), v in squares.items()) +
          f"\nid D = 4 - 2*ep;\nMultiply {pole};\nif (count(ep,1) > {last}) Discard;",
          f"In D dimensions take the trace Tr[{say}], summed over {' and '.join(indices)}, where the trace of the unit matrix is 4 and the metric has the trace D. " + (f"Put {', '.join(f'{a_}.{b_} = {text(v)}' for (a_, b_), v in squares.items())}. " if squares else "") +
          f"Then set D = 4 - 2*ep and multiply by the loop factor {pole}. Let {d.name} be the result up to and including ep^{last}, with the poles.")
    if rng.random() < 0.5 and d.value.coeff(ep, -1) != 0:
        old, new = d.rename()
        d.others[old], d.value = d.value, sp.expand(d.value.coeff(ep, -1))
        d.add("coefficients", f"Bracket ep;\n.sort\nLocal {new} = {old}[ep^-1];", f"Keep {old}, and let {new} be the coefficient of 1/ep in it.")


def harmonic_sums(d):
    """Products of nested harmonic sums as a linear combination, with the terms where two sums meet. Python places the letters by choosing positions."""
    rng = d.rng
    words = [[rng.choice([1, 1, 2, 2, 3]) for _ in range(n)] for n in rng.choice([(1, 1), (2, 1), (2, 2), (3, 1), (1, 1, 1), (2, 1, 1), (3, 2)])]

    def product(one, two):
        out = {}
        for size in range(max(len(one), len(two)), len(one) + len(two) + 1):
            for places in itertools.combinations(range(size), len(one)):
                for places2 in itertools.combinations(range(size), len(two)):
                    if len({*places, *places2}) == size:
                        word = [0] * size
                        for at, letter in [*zip(places, one), *zip(places2, two)]:
                            word[at] += letter
                        out[tuple(word)] = out.get(tuple(word), 0) + (-1) ** (len(one) + len(two) - size)
        return out

    total = {tuple(words[0]): 1}
    for other in words[1:]:
        new = {}
        for word, c in total.items():
            for w, n in product(word, other).items():
                new[w] = new.get(w, 0) + c * n
        total = new
    Sn, c, x = sp.Function("Sn"), rng.choice([1, 1, 2, 3, -2]), d.x
    d.use(x)
    d.declared += ["Symbols n1,n2;", "CFunctions Sn,out,left,right;"]
    d.value = sp.expand(c * x * sum(n * Sn(*w) for w, n in total.items()))
    text_of = "*".join(f"Sn({','.join(map(str, w))})" for w in words)
    rule = ("id,once Sn(?a)*Sn(?b) = out*left(?a)*right(?b);\nrepeat;\n  id out(?c)*left(n1?,?a)*right(n2?,?b) = out(?c,n1)*left(?a)*right(n2,?b)\n    + out(?c,n2)*left(n1,?a)*right(?b) - out(?c,n1+n2)*left(?a)*right(?b);\n"
            "endrepeat;\nid out(?c)*left(?a)*right(?b) = Sn(?c,?a,?b);")
    if len(words) > 2:
        rule = f"#do i = 1,{len(words) - 1}\n{rule}\n.sort\n#enddo"
    d.add("nested sums", f"Local {d.name} = {times(c, x)}*{text_of};\n{rule}",
          "The harmonic sum Sn(a,b,...) with the upper limit N is the sum over i from 1 to N of 1/i^a times Sn(b,...) with the upper limit i, and Sn without arguments is 1. All sums here have the same upper limit N. "
          "A product of two sums is a linear combination of single sums: from the first letters a and b of the two words comes the sum that starts with a, plus the one that starts with b, minus the one that starts with a+b. "
          f"Write {d.name} = {times(c, x)}*{text_of} as a linear combination of single Sn.")
    if rng.random() < 0.6:
        N = rng.choice([2, 3, 4])

        def nested(word, top):
            return sum(sp.Rational(1, i ** word[0]) * nested(word[1:], i) for i in range(1, top + 1)) if word else sp.Integer(1)
        old, new = d.rename()
        d.others[old], d.value = d.value, c * x * sp.prod([nested(w, N) for w in words])  # the product itself, so this also checks the linear combination
        d.declared += ["CFunctions Sv;", "Symbols n3;"]
        d.add("recursion with functions", f"Skip {old};\nLocal {new} = {old};\nid Sn(?a) = Sv({N},?a);\nrepeat;\n  id Sv(n1?pos_,n2?,?a) = Sv(n1-1,n2,?a) + n1^-n2*Sv(n1,?a);\n  id Sv(0,n2?,?a) = 0;\nendrepeat;\nid Sv(n1?) = 1;",
              f"Keep {old}, and let {new} be its value for N = {N}.")


def wick(d):
    """Contractions of fields at several points. Python counts them for every way to join the points."""
    rng = d.rng
    powers = rng.choice([(1, 1, 4), (2, 2), (2, 4), (1, 1, 2, 2), (1, 3, 2), (2, 2, 2), (3, 3), (4, 4), (1, 1, 3, 3), (1, 1, 1, 3), (1, 1, 2), (3, 1, 2)])
    points = [f"x{i}" for i in range(1, len(powers) + 1)]
    Dp, r = sp.Function("Dp"), d.x
    drop = rng.choice(["value", "zero", "keep"])
    pairs = list(itertools.combinations_with_replacement(range(len(powers)), 2))

    def ways(left, at):
        """Every choice of how many lines join each pair of points, as {pair: lines}."""
        if at == len(pairs):
            if not any(left):
                yield {}
            return
        i, j = pairs[at]
        for n in range((left[i] // 2 if i == j else min(left[i], left[j])) + 1):
            rest = list(left)
            rest[i] -= n
            rest[j] -= n
            for more in ways(rest, at + 1):
                yield {pairs[at]: n} | more

    total = 0
    for lines in ways(list(powers), 0):
        count = sp.prod([sp.factorial(p) for p in powers]) / sp.prod([sp.factorial(n) * (2 ** n if i == j else 1) for (i, j), n in lines.items()])
        loop = {"value": r, "zero": sp.Integer(0)}
        total += count * sp.prod([(loop[drop] if i == j and drop != "keep" else Dp(*(sp.Symbol(points[k]) for k in (i, j)))) ** n for (i, j), n in lines.items() if n])
    g, vertices = d.y, [p for p in powers if p > 2]
    factor = g ** len(vertices) / sp.prod([sp.factorial(p) for p in vertices]) if vertices else g
    d.value = sp.expand(total * factor)
    if d.value == 0:
        return False
    d.use(g, r)
    d.declared += [f"Symbols {','.join(points)},y1,y2;", "CFunctions ph,one,two;", "CFunction Dp(symmetric);"]
    fields = ",".join(p for p, n in zip(points, powers) for _ in range(n))
    says = "*".join(f"ph({p})" + (f"^{n}" if n > 1 else "") for p, n in zip(points, powers))
    end = {"value": f"\nid Dp(y1?,y1?) = {r};", "zero": "\nid Dp(y1?,y1?) = 0;", "keep": ""}[drop]
    front = text(factor)
    d.add("contractions of fields", f"Local {d.name} = {front}*ph({fields});\nrepeat;\n  id ph(y1?,?a) = distrib_(1,1,one,ph,?a)*two(y1);\n  id one(y1?)*two(y2?) = Dp(y1,y2);\nendrepeat;\nid ph = 1;{end}",
          f"For a free scalar field ph, the expectation value of a product of fields is the sum over all ways to join them in pairs, and a pair of fields at points a and b gives the symmetric propagator Dp(a,b). Compute {d.name} = {front} times the expectation value of {says}. " +
          {"value": f"Write {r} for a propagator that begins and ends at the same point.", "zero": "Propagators that begin and end at the same point are zero.", "keep": "Keep propagators that begin and end at the same point, such as Dp(x1,x1)."}[drop])
    if rng.random() < 0.4:
        a, b = sp.symbols("x1 x2")
        w = d.z
        d.use(w)
        return follow(d, [(lambda v: v.subs(Dp(a, b), w), f"id Dp(x1,x2) = {w};", f"be the same with Dp(x1,x2) = {w}.", "replacement rules"), (lambda v: v.subs(Dp(a, b), 0), "id Dp(x1,x2) = 0;", "hold only the terms without Dp(x1,x2).", "conditions on terms")])


def fermion_contractions(d):
    """Contractions of fermion fields, with a sign for every exchange. Python uses a determinant."""
    rng, Sf = d.rng, sp.Function("Sf")
    size = rng.choice([2, 3, 3, 4])
    points = [f"x{i}" for i in range(1, size + 1)]
    kind = rng.choice(["density", "density", "two sets", "shifted"])
    ends = {"density": points, "two sets": [f"z{i}" for i in range(1, size + 1)], "shifted": points[1:] + points[:1]}[kind]
    symmetric = kind != "two sets" and rng.random() < 0.7
    rho, c = d.x, rng.choice([1, 2, 3, -1])

    def line(a, b):
        if a == b:
            return rho
        return Sf(*map(sp.Symbol, sorted((a, b)) if symmetric else (a, b)))
    d.use(rho)
    d.value = sp.expand(c * rho * sp.Matrix(size, size, lambda i, j: line(points[i], ends[j])).det(method="berkowitz"))
    d.declared += [f"Symbols {','.join(dict.fromkeys(points + ends))},y1,y2;", "CFunctions ps,pb,one,two;", "CFunction Sf(symmetric);" if symmetric else "CFunction Sf;"]
    d.add("antisymmetric contractions", f"Local {d.name} = {times(c, rho)}*ps({','.join(points)})*pb({','.join(ends)});\nrepeat;\n  id ps(y1?,?a)*pb(?b) = two(y1)*ps(?a)*distrib_(-1,1,one,pb,?b);\n  id two(y1?)*one(y2?) = Sf(y1,y2);\nendrepeat;\nid ps*pb = 1;" +
          (f"\nid Sf(y1?,y1?) = {rho};" if kind != "two sets" else ""),
          f"Fermion fields at the points {', '.join(points)} are contracted with conjugate fields at the points {', '.join(ends)}, in this order. The result is the sum over all permutations P of the sign of P times the product over i of Sf(a(i),b(P(i))), where a and b are the two lists of points. "
          f"Let {d.name} be {times(c, rho)} times this sum." + (" The function Sf is symmetric in its two arguments." if symmetric else "") + (f" Write {rho} for Sf at two equal points." if kind != "two sets" else ""))
    if rng.random() < 0.6:
        a, b = points[0], ends[-1] if ends[-1] != points[0] else ends[0]
        if a == b:
            return None
        y = d.y
        d.use(y)
        f = line(a, b)
        shown = str(f).replace(" ", "")
        return follow(d, [(lambda v: v.subs(f, y), f"id {shown} = {y};", f"be the same with {shown} = {y}.", "replacement rules"), (lambda v: v.subs(f, 0), f"id {shown} = 0;", f"hold only the terms without {shown}.", "conditions on terms")])


def partial_fractions(d):
    """A rational function of one variable as single fractions, then an integral or a derivative. Python uses sympy's apart on the whole function."""
    rng, x = d.rng, d.x
    dn, y = sp.Function("dn"), d.y
    poles = sorted(rng.sample(range(1, 7), rng.choice([2, 3, 3, 4])))
    powers = [rng.choice([1, 1, 2]) for _ in poles]
    if sum(powers) > 5:
        return False
    top = rng.choice([0, 1, 2, sum(powers)])
    a, b = rng.choice([1, 2, 3]), rng.choice([0, 1, -1, 2])
    numerator = x ** top * (a * y + b * x)
    fraction = numerator / sp.prod([(x + p) ** n for p, n in zip(poles, powers)])

    def split(value):
        out = 0
        for term in sp.Add.make_args(sp.apart(sp.together(value), x)):
            above, below = sp.fraction(sp.together(term))
            number, factors = sp.factor_list(below, x)
            if not factors:
                out += term
                continue
            (base, n), = factors
            out += above / number / base.coeff(x, 1) ** n * dn(sp.solve(base, x)[0] * -1) ** n
        return sp.expand(out)
    d.value = sp.expand(sum(split(fraction.subs(y, 0) if part == 0 else (fraction.diff(y))) * (1 if part == 0 else y) for part in (0, 1)))
    d.use(x, y)
    d.declared += ["CFunctions dn;", "Symbols n1;"]
    shown = f"{f'{x}^{top}*' if top > 1 else f'{x}*' if top else ''}({text(sp.expand(a * y + b * x))})"
    bottom = "*".join(f"dn({p})" + (f"^{n}" if n > 1 else "") for p, n in zip(poles, powers))
    low, high = poles[0], poles[-1]
    d.add("partial fractions", f"Local {d.name} = {shown}*{bottom};\nrepeat id {x}*dn(n1?) = 1 - n1*dn(n1);\n.sort\n#do i = {low},{high - 1}\n  #do k = {{`i'+1}},{high}\n    repeat id dn(`i')*dn(`k') = (dn(`i') - dn(`k'))/{{`k'-`i'}};\n  #enddo\n#enddo",
          f"The function dn(a) stands for 1/({x} + a). Split {d.name} = {shown}*{bottom} into partial fractions in {x}, so that no term has two different dn or a product of {x} and a dn.")
    if rng.random() < 0.6:
        polynomial = any(not any(term.has(dn(p)) for p in poles) for term in sp.Add.make_args(d.value))
        lg, kinds = sp.Function("lg"), ["integral"] if polynomial else ["derivative", "integral"]
        if rng.choice(kinds) == "derivative":
            old, new = d.rename()
            d.others[old], d.value = d.value, sp.expand(sum(sp.diff(d.value, dn(p)) * -dn(p) ** 2 for p in poles))
            d.declared[-2] = "CFunctions dn,new;"
            d.add("derivative", f"Skip {old};\nLocal {new} = {old};\nid dn(n1?)^2 = -2*new(n1)^3;\nid dn(n1?) = -new(n1)^2;\nid new(n1?) = dn(n1);", f"Keep {old}, and let {new} be its derivative with respect to {x}, written with dn again.")
        else:
            old, new = d.rename()
            d.others[old] = before = d.value
            total = 0
            for term in sp.Add.make_args(before):
                found = [p for p in poles if term.has(dn(p))]
                if found:
                    p = found[0]
                    n = sp.degree(term.subs(dn(p), sp.Symbol("w_")), sp.Symbol("w_"))
                    total += term / dn(p) ** n * ((lg(p + 1) - (lg(p) if p > 1 else 0)) if n == 1 else sp.Rational(1, p) - sp.Rational(1, p + 1))
                else:
                    total += sp.integrate(term, (x, 0, 1))
            d.value = sp.expand(total)
            d.declared += ["CFunctions lg;"]
            d.add("integration rule", f"Skip {old};\nLocal {new} = {old};\nid dn(n1?)^2 = inv(n1) - inv(n1+1);\nid dn(n1?) = lg(n1+1) - lg(n1);\nid inv(n1?) = 1/n1;\nid lg(1) = 0;\nid {x}^n? = 1/(n+1);",
                  f"Keep {old}, and let {new} be its integral over {x} from 0 to 1, where lg(a) is the logarithm of a and lg(1) = 0. Do not combine the logarithms.")
            d.declared[-1] = "CFunctions lg,inv;"


def next_index(factors):
    """One more than the highest number of an index i1, i2, ... in the factors."""
    return 1 + max(int(n) for n in re.findall(r"\bi(\d+)\b", " ".join(factors)))


def cross_products(d):
    """Nested cross products of vectors in 3 dimensions. Python uses a x (b x c) = b (a.c) - c (a.b)."""
    rng = d.rng
    lengths = rng.choice([(1, 1), (1, 1), (2, 2), (2, 0), (3, 1), (4, 0), (2, 2)])
    chains = [[rng.choice("pqkl") for _ in range(n + 1)] for n in lengths]
    for chain in chains:
        if len(chain) > 1 and chain[-1] == chain[-2]:  # the cross product of a vector with itself
            chain[-1] = rng.choice([v for v in "pqkl" if v != chain[-1]])

    def value(chain):
        """('vector', {name: factor}) or ('cross', [(factor, a, b)]) of chain[0] x (chain[1] x (...))."""
        kind, what = "vector", {chain[-1]: sp.Integer(1)}
        for v in reversed(chain[:-1]):
            if kind == "vector":
                kind, what = "cross", [(f, v, name) for name, f in what.items()]
            else:
                new = {}
                for f, a, b in what:
                    new[a] = new.get(a, 0) + f * dot(v, b)
                    new[b] = new.get(b, 0) - f * dot(v, a)
                kind, what = "vector", new
        return kind, what
    (kind, one), (_, two) = map(value, chains)
    if kind == "vector":
        total = sum(f * g * dot(a, b) for a, f in one.items() for b, g in two.items())
    else:
        total = sum(f * g * (dot(a, c) * dot(b, e) - dot(a, e) * dot(b, c)) for f, a, b in one for g, c, e in two)
    c, x = rng.choice([1, 2, 3, -2]), d.x
    d.use(x)
    if sp.expand(total) == 0:
        return False
    used = sorted({v for chain in chains for v in chain}, key="pqkl".index)
    given = {}
    for a, b in itertools.combinations_with_replacement(used, 2):
        if rng.random() < 0.3:
            given[a, b] = rng.choice([sp.Integer(0), sp.Integer(1), x, x ** 2]) if a == b else rng.choice([sp.Integer(0), x])
    d.value = sp.expand(c * x * total.subs({dot(*k): v for k, v in given.items()}, simultaneous=True))
    if d.value == 0:
        return False
    fresh = iter(f"i{n}" for n in range(1, 10))
    first = next(fresh)

    def tensors(chain):
        out, at = [], first
        if len(chain) == 1:
            return [f"{chain[0]}({at})"]
        for k, v in enumerate(chain[:-1]):
            last = k == len(chain) - 2
            then = chain[-1] if last else next(fresh)
            out.append(f"e_({at},{v},{then})")
            at = then
        return out
    factors = tensors(chains[0]) + tensors(chains[1])
    say = lambda chain: " cross ".join([chain[0], *([say(chain[1:]) if len(chain) == 2 else f"({say(chain[1:])})"] if len(chain) > 1 else [])])
    d.declared += ["Dimension 3;", f"Vectors {','.join(used)};", f"Indices {','.join(f'i{n}' for n in range(1, next_index(factors)))};"]
    rules = "\n".join(f"id {a}.{b} = {text(v)};" for (a, b), v in given.items())
    d.add("Levi-Civita tensor in 3 dimensions", f"Local {d.name} = {times(c, x)}*{'*'.join(factors)};\n" + "\n.sort\n".join(["contract;"] * (sum(lengths) // 2)) + (f"\n.sort\n{rules}" if rules else ""),
          f"In 3 dimensions compute {d.name} = {times(c, x)} times the scalar product of {say(chains[0])} and {say(chains[1])}, where cross is the cross product of two vectors." +
          (f" Put {', '.join(f'{a}.{b} = {text(v)}' for (a, b), v in given.items())}." if given else "") + " Write the result in the scalar products of the vectors that are left.")


def gluon_vertices(d):
    """Two three-gluon vertices joined on all lines, with a metric or a momentum on each line. Python joins the pairs of indices."""
    rng = d.rng
    size = rng.choice([4, "D", "D"])
    ends = [rng.choice(["metric", "metric", "momentum"]) for _ in range(3)]
    if ends.count("momentum") == 3:
        return False
    momenta = ["p", "q", "k"]
    left, right = ["mu", "nu", "ro"], ["al", "be", "si"]

    def vertex(i):
        (a, b, c) = i
        return [(1, [(a, b), ("p", c)]), (-1, [(a, b), ("q", c)]), (1, [(b, c), ("q", a)]), (-1, [(b, c), ("k", a)]), (1, [(c, a), ("k", b)]), (-1, [(c, a), ("p", b)])]
    total, symbol = 0, sp.Symbol("D") if size == "D" else 4
    join = [pair for end, v, a, b in zip(ends, momenta, left, right) for pair in ([(a, b)] if end == "metric" else [(v, a), (v, b)])]
    for (s1, one), (s2, two) in itertools.product(vertex(left), vertex(right)):
        total += s1 * s2 * summed(one + two + join, symbol)
    total = sp.expand(total).subs({dot("p", "k"): -dot("p", "p") - dot("p", "q"), dot("q", "k"): -dot("q", "q") - dot("p", "q"), dot("k", "k"): dot("p", "p") + 2 * dot("p", "q") + dot("q", "q")}, simultaneous=True)
    g = d.x
    squares = rng.choice([{}, {("p", "p"): sp.Integer(0)}, {("p", "p"): d.y, ("q", "q"): d.y}, {("p", "p"): sp.Integer(0), ("q", "q"): d.y}])
    d.use(g, d.y)
    factor = rng.choice([1, 1, 2])
    d.value = sp.expand(factor * g ** 2 * sp.expand(total).subs({dot(*k): v for k, v in squares.items()}, simultaneous=True))
    if d.value == 0:
        return False
    d.declared += (["Symbols D;", "Dimension D;"] if size == "D" else []) + ["Vectors p,q,k,p1,p2,p3;", "Indices mu,nu,ro,al,be,si,m1,m2,m3;", "CFunctions V3;"]
    lines = "*".join(f"d_({a},{b})" if end == "metric" else f"{v}({a})*{v}({b})" for end, v, a, b in zip(ends, momenta, left, right))
    rules = "\n".join(f"id {a}.{b} = {text(v)};" for (a, b), v in squares.items())
    body = "d_({0},{1})*({3}({2}) - {4}({2})) + d_({1},{2})*({4}({0}) - {5}({0})) + d_({2},{0})*({5}({1}) - {3}({1}))"
    rule = f"id V3(p1?,m1?,p2?,m2?,p3?,m3?) = {body.format('m1', 'm2', 'm3', 'p1', 'p2', 'p3')};"
    head = f"Local {d.name} = {times(factor, f'{g}^2')}*V3(p,mu,q,nu,k,ro)*V3(p,al,q,be,k,si)\n  *{lines};"
    code = f"#procedure vertices\n  {rule}\n#endprocedure\n{head}\n#call vertices" if rng.random() < 0.4 else f"{head}\n{rule}"
    d.add("tensor vertices", f"{code}\n.sort\nid k = -p - q;" + (f"\n.sort\n{rules}" if rules else ""),
          f"The three-gluon vertex with incoming momenta p, q, k and indices mu, nu, ro is V(mu,nu,ro) = g(mu,nu)*(p-q)(ro) + g(nu,ro)*(q-k)(mu) + g(ro,mu)*(k-p)(nu), where g is the metric in {size} dimensions and p + q + k = 0. "
          f"Multiply V(mu,nu,ro) by V(al,be,si), by {times(factor, f'{g}^2')}, and for each line by a factor that joins its two indices: " + ", ".join(f"g({a},{b})" if end == "metric" else f"{v}({a})*{v}({b})" for end, v, a, b in zip(ends, momenta, left, right)) +
          f". Sum over all indices and write the result {d.name} without k." + (f" Put {', '.join(f'{a}.{b} = {text(v)}' for (a, b), v in squares.items())}." if squares else ""))
    if size == "D" and rng.random() < 0.5 and d.value.has(sp.Symbol("D")):
        return follow(d, [(lambda v: v.subs(sp.Symbol("D"), 4), "id D = 4;", "be its value in 4 dimensions.", "several expressions"), (lambda v: v.coeff(sp.Symbol("D"), 1), "if (count(D,1) != 1) Discard;\nid D = 1;", "be the coefficient of D in it.", "coefficients")])


def polynomial_basis(d):
    """A polynomial expanded in orthogonal polynomials, which are built by their recurrence. Python integrates sympy's own polynomials."""
    rng, x, t, u = d.rng, d.x, d.y, d.z
    kind = rng.choice(["Legendre", "Hermite", "Laguerre"])
    top, power = rng.choice([2, 3, 3, 4]), rng.choice([2, 3, 4])
    a = rng.choice([1, 1, 2, -1])
    make, recurrence, start, norm, rule, says = {
        "Legendre": (sp.legendre, f"((2*`i'-1)*{x}*P{{`i'-1}} - (`i'-1)*P{{`i'-2}})/`i'", str(x), lambda n: sp.Rational(2 * n + 1, 2), f"id {x}^n? = (1 + sign_(n))/(n+1);",
                     f"the Legendre polynomials, with n*P(n) = (2*n-1)*{x}*P(n-1) - (n-1)*P(n-2) and P(1) = {x}. The coefficient c(n) is (2*n+1)/2 times the integral of P(n)*f over {x} from -1 to 1"),
        "Hermite": (lambda n, v: sp.expand(sp.hermite(n, v / sp.sqrt(2)) / sp.sqrt(2) ** n), f"{x}*P{{`i'-1}} - (`i'-1)*P{{`i'-2}}", str(x), lambda n: 1 / sp.factorial(n), f"repeat id {x}^n?{{>1}} = (n-1)*{x}^(n-2);\nid {x} = 0;",
                    f"the Hermite polynomials, with P(n) = {x}*P(n-1) - (n-1)*P(n-2) and P(1) = {x}. The coefficient c(n) is 1/n! times the mean of P(n)*f, where {x} has a normal distribution with mean 0 and variance 1"),
        "Laguerre": (sp.laguerre, f"((2*`i'-1-{x})*P{{`i'-1}} - (`i'-1)*P{{`i'-2}})/`i'", f"1 - {x}", lambda n: sp.Integer(1), f"id {x}^n? = fac_(n);",
                     f"the Laguerre polynomials, with n*P(n) = (2*n-1-{x})*P(n-1) - (n-1)*P(n-2) and P(1) = 1 - {x}. The coefficient c(n) is the integral of P(n)*f*exp(-{x}) over {x} from 0 to infinity"),
    }[kind]
    f = sp.expand((x + a * t) ** power)
    moment = {"Legendre": lambda m: sp.Rational(1 + (-1) ** m, m + 1), "Hermite": lambda m: sp.Integer(0) if m % 2 else sp.factorial2(m - 1) if m else sp.Integer(1), "Laguerre": sp.factorial}[kind]
    d.value = sp.expand(sum(u ** n * norm(n) * sum(c * moment(m) for (m,), c in sp.Poly(sp.expand(make(n, x) * f), x).terms()) for n in range(top + 1)))
    d.use(x, t, u)
    factor = {"Legendre": "(2*`i'+1)/2*", "Hermite": "invfac_(`i')*", "Laguerre": ""}[kind]
    d.add("orthogonal polynomials", f"Local P0 = 1;\nLocal P1 = {start};\n.sort\n#do i = 2,{top}\n  Local P`i' = {recurrence};\n  .sort\n#enddo\nSkip;\nLocal {d.name} = ({x} {'+' if a > 0 else '-'} {times(abs(a), t)})^{power}*(\n#do i = 0,{top}\n  + {u}^`i'*{factor}P`i'\n#enddo\n  );\n{rule}",
          f"Expand f = ({x} {'+' if a > 0 else '-'} {times(abs(a), t)})^{power} in orthogonal polynomials P(n), with P(0) = 1. They are {says}. Let {d.name} be the sum over n from 0 to {top} of {u}^n*c(n).")
    if rng.random() < 0.5:
        n = rng.randint(1, min(top, power))
        old, new = d.rename()
        d.others[old], d.value = d.value, sp.expand(d.value.coeff(u, n))
        if d.value == 0:
            return False
        d.add("coefficients", f"Bracket {u};\n.sort\nLocal {new} = {old}[{u}^{n}];", f"Keep {old}, and let {new} be the coefficient of {u}^{n} in it.")


TRAINED = [boson_decay, weak_currents, dimensional_trace, harmonic_sums, wick, fermion_contractions, partial_fractions, cross_products]
RESERVED = [gluon_vertices, polynomial_basis]  # never trained on
