# Copy of slots.py with the tutorial slots (10 Dec). slots.py stays as frozen by runs/form_data/heldout/manifest.json.
"""The 100 slots: which FORM features, setting and size each candidate task must have. Fixed by a seed before any answer exists.

Features come from the chapters of the FORM manual. How often each one is used follows the untrained model's scores per feature.
"""
import random, re
from pathlib import Path

FORM_TEST = Path(__file__).resolve().parents[2] / "form_test"
SECTION_CHARACTERS = 2000
# name: (what the task must need, manual sections to show, weight). Weight 3: the untrained model is weak here even with the long guide.
FEATURES = {
    "dollar variables": ("dollar variables that collect a value from the terms of one module and are used in a later module", ["6"], 3),
    "preprocessor loops": ("a #do loop whose text depends on the loop variable, possibly nested or with preprocessor arithmetic", ["3.2", "3.20", "3.48"], 3),
    "tables": ("a table with Fill statements, possibly recursive, sparse, with two indices or with an extra argument", ["7.146", "7.59"], 3),
    "coefficients and brackets": ("grouping by powers with Bracket, taking the content of one bracket into a new expression, or Collect", ["7.11", "7.20", "7.82"], 3),
    "nested arguments": ("patterns or replacements inside arguments of functions that are themselves nested", ["7.9", "7.137"], 2),
    "symmetry": ("symmetric, antisymmetric or cyclic functions or tensors whose arguments have to be brought to a standard order", ["7.145", "7.4", "7.29"], 2),
    "gamma traces": ("traces of gamma matrices, in 4 or in n dimensions", ["7.158", "7.159", "7.24"], 2),
    "dimensions and contraction": ("contracted indices with a stated dimension, which may be a symbol", ["7.34", "7.76", "7.24"], 2),
    "several expressions": ("several expressions over several modules, where some are skipped, hidden, dropped or built from others", ["7.69", "7.38", "7.135"], 2),
    "wildcards and sets": ("wildcards restricted by sets, repeated wildcards or argument-field wildcards", ["7.132", "7.74", "7.112"], 2),
    "conditions on terms": ("if, while, count or match statements that treat some terms differently", ["7.73", "7.166"], 2),
    "procedures": ("a preprocessor procedure with parameters that is called more than once", ["3.45", "3.10"], 2),
    "argument list tools": ("tools for lists of arguments: ChainIn, ChainOut, Transform, distrib_, partitions_ or perm_", ["7.15", "7.160", "8.53"], 1),
    "rational functions": ("PolyRatFun, or div_, rem_ and gcd_ on polynomials", ["7.114", "8.31", "8.13"], 1),
    "noncommuting algebra": ("noncommuting functions that are brought into a standard order with a commutation rule", ["2.5", "7.21"], 1),
    "cut power series": ("power series that are cut at a stated power, with a symbol that has a power limit", ["2.2", "7.144"], 1),
    "finite sums": ("finite sums with sum_, the Sum statement, binom_, fac_ or invfac_", ["7.142", "8.68", "8.3"], 1),
    "vectors": ("vectors, dot products and replacing vector components or momenta", ["2.3", "7.156", "7.157"], 1),
}
SETTINGS = ["orthogonal polynomials from a recurrence", "a generating function", "ladder operators", "the numerator of a scattering amplitude",
            "Mandelstam variables and on-shell conditions", "counting set partitions", "power sums and elementary symmetric polynomials",
            "moments and cumulants of a distribution", "composition of two power series", "finite differences of a polynomial",
            "derivatives and integrals of polynomials", "a reduction of loop integrals by a recurrence in the powers of propagators",
            "a Lie algebra with stated commutators", "a small determinant or trace of a matrix with symbolic entries", "harmonic sums",
            "a continued fraction", "a change of variables in a polynomial", "a polynomial invariant of a graph", "words over a small alphabet",
            "angular averages of vector components", "a two-variable recurrence such as a triangle of numbers", "perturbation theory to a stated order",
            "products of Levi-Civita and metric tensors", "no setting: plain abstract names", "no setting: plain abstract names"]
SIZES = [("short", 1, 60), ("combined", 2, 25), ("multi-step", 3, 15)]

# Tutorial-style training tasks (FORM lane, 10 December; plan/lanes/form.md "Bigger idea" 05:25). The public tutorial tasks need statements our
# training tasks almost never use (counted on the references in aggregate: autodeclare, Tensor, Discard, while/goto 0% of 11,974 training tasks).
# Each slot pairs one of these with one feature from FEATURES. No public task text and no tutorial document is shown to the writer; WRITE still
# forbids well-known manual or tutorial exercises, and write_tasks.py drops overlaps with the public tasks.
TUTORIAL_FEATURES = {
    "repeat until stable": ("a repeat ... endrepeat block that applies id statements until no term changes, such as a recursion or a reduction to a standard form", ["7.128", "7.49"], 3),
    "discarding terms": ("Discard, or if with discard, that removes terms by a condition such as a power, a count or a match", ["7.35", "7.73"], 2),
    "automatic declarations": ("AutoDeclare for families of symbols, functions or indices whose names are made by the program", ["7.10"], 1),
    "tensors": ("Tensors or CTensors with indices, totensor or tovector, and contractions of them", ["7.148", "7.156", "7.157"], 2),
    "loops on terms": ("while, or label and goto, that repeat statements on a term until it changes no more", ["7.166", "7.68", "7.83"], 1),
    "noncommuting products": ("noncommuting Functions multiplied in order with Multiply left or right, and brought to a standard order", ["7.94", "2.5"], 2),
}
ALL_FEATURES = FEATURES | TUTORIAL_FEATURES


def slots(count=100, seed=20261208):
    """`count` slots in a shuffled order. Every feature is used about in proportion to its weight."""
    rng, rows, used = random.Random(seed), [], dict.fromkeys(FEATURES, 0)
    for size, how_many, number in SIZES:
        for _ in range(number):
            chosen = []
            for _ in range(how_many):
                name = min((f for f in FEATURES if f not in chosen), key=lambda f: (used[f] / FEATURES[f][2], rng.random()))
                used[name] += 1
                chosen.append(name)
            taken = [(sorted(r["features"]), r["setting"]) for r in rows]
            rows.append({"size": size, "features": chosen, "setting": rng.choice([s for s in SETTINGS if (sorted(chosen), s) not in taken] or SETTINGS), "names_the_tool": rng.random() < 0.5})
    rng.shuffle(rows)
    return [{"slot": i, **row} for i, row in enumerate(rows[:count])]


def manual_sections():
    """Section number -> text of chapters 2, 3, 7 and 8 of the manual."""
    text = (FORM_TEST / "tools/manual/manual.txt").read_text().replace("\f", "\n").replace("\u2018", "`").replace("\u2019", "'")
    heads = list(re.finditer(r"(?m)^ ?([2378]\.\d+) {2,}(\S[^\n]{0,60})$", text))
    sections = {h.group(1): text[h.start():(heads[i + 1].start() if i + 1 < len(heads) else h.start() + SECTION_CHARACTERS)][:SECTION_CHARACTERS]
                for i, h in enumerate(heads)}
    dollar = text.index("    How is a variable used?")
    return sections | {"6": "6  The dollar variables\n" + text[dollar:dollar + 3 * SECTION_CHARACTERS]}


SECTIONS = manual_sections()


def tutorial_slots(count, seed):
    """`count` tutorial-style slots: one TUTORIAL_FEATURES feature and one FEATURES feature each, both in proportion to their weights, size "tutorial"."""
    rng, rows = random.Random(seed), []
    first, used_first, used_second = TUTORIAL_FEATURES, dict.fromkeys(TUTORIAL_FEATURES, 0), dict.fromkeys(FEATURES, 0)
    for n in range(count):
        a = min(first, key=lambda f: (used_first[f] / first[f][2], rng.random()))
        b = min(FEATURES, key=lambda f: (used_second[f] / FEATURES[f][2], rng.random()))
        used_first[a] += 1; used_second[b] += 1
        rows.append({"slot": n, "size": "tutorial", "features": [a, b], "setting": rng.choice(SETTINGS), "names_the_tool": rng.random() < 0.5})
    return rows


def reference_text(slot):
    """The long guide and the manual sections for the slot's features. The writer and the solver both read it."""
    numbers = dict.fromkeys(n for f in slot["features"] for n in ALL_FEATURES[f][1])
    parts = [re.sub(r"\n\s*\n+", "\n", SECTIONS[n]).strip() for n in numbers if n in SECTIONS]
    return ((FORM_TEST / "guides/long_guide.md").read_text() + "\n\n---\n\n# Sections of the FORM manual\n\n" + "\n\n".join(parts))


if __name__ == "__main__":
    missing = sorted({n for _, ns, _ in ALL_FEATURES.values() for n in ns} - SECTIONS.keys())
    print("manual sections not found:", missing)
    for name, (_, numbers, _) in FEATURES.items():
        print(name, "|", [SECTIONS[n].split("\n")[0].split(None, 1)[1] for n in numbers if n in SECTIONS])
    rows = slots()
    print(len(rows), {f: sum(f in r["features"] for r in rows) for f in FEATURES})
    lengths = [len(reference_text(r)) for r in rows]
    print("characters of reference text:", min(lengths), sum(lengths) // len(lengths), max(lengths))
