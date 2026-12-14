"""Decide whether a FORM program gives the right answer, from the values of the expressions it prints.

Text that a program writes itself (`#write`, `Print "..."`) is removed before the run, so only real expressions count.
Changed on 8 December 2026, before any model was trained: abbreviated Print with text, text behind preprocessor variables and results that
are written into the program no longer count (README, "Change of 8 December").
Changed again at about noon on the same day, still before any training: a result that the program already holds in writing is found by its content,
also behind variables, in brackets or in pieces. Honest programs that print in another style, or print grouped output again, now count.
Two values are equal when FORM finds their difference to be zero, under the declarations of the reference and of the program itself.
"""
import hashlib, re
from fractions import Fraction
from functools import lru_cache
from run_form import blocked_instruction

PRINTED = re.compile(r"^ {3}([A-Za-z]\w*|\[[^\]]+\]) =\s*(.*?);[ \t]*$", re.S | re.M)
STATISTICS = re.compile(r"^\s*(Time =|\S+\s+Terms (in output|active|left)\s*=|Terms |Bytes used|\d+\.\d+ sec out of).*$", re.M)
TEXT_WRITERS = re.compile(
    r'^[ \t]*#[ \t]*(write|message|show|preout|printtimes)\b(?:[^\n]*\\\n)*[^\n]*$|^[ \t]*#\+[^\n]*$'
    r'|\bprint\b\s*(?:<[^>\n]*>)?\s*(?:[+-]f\s*)?"(?:\\.|[^"\\])*"[^;]*;'
    r'|(?:^|(?<=;))[ \t]*p(?:r(?:i(?:nt?)?)?)?\b\s*(?:<[^>\n]*>)?\s*(?:[+-]\w+\s*)*"(?:\\.|[^"\\])*"[^;]*;', re.I | re.M)


MOST_BRACKETS = 60  # inside each other; the deepest program of ours or of a model has far fewer
OUTPUT_STYLE = re.compile(r"^[ \t]*format\s*,?\s*(?:nospaces|spaces|fortran(?:90)?|doublefortran|quadfortran|quadruplefortran|c|mathematica|maple|reduce|normal|\d+)\s*;", re.I | re.M)


def without_text_writers(program):
    """Remove statements that print free text, and those that only change how a result looks, and keep the line numbers."""
    return OUTPUT_STYLE.sub(lambda m: "\n" * m.group(0).count("\n"), TEXT_WRITERS.sub(lambda m: "\n" * m.group(0).count("\n"), program))


def terms(text):
    """The terms of a formula in any order, with the factors of each term sorted."""
    text, parts, depth, start = re.sub(r"\s+", "", text), [], 0, 0
    for i, c in enumerate(text):
        depth += (c in "([") - (c in ")]")
        if c in "+-" and depth == 0 and i > start and text[i - 1] not in "*/^(,":
            parts.append(text[start:i])
            start = i
    parts.append(text[start:])
    clean = (p[1:] if p.startswith("+") else p for p in parts)
    return sorted(("-" if p.startswith("-") else "") + "*".join(sorted(p.lstrip("-").split("*"))) for p in clean if p)


def formulas(program, definitions_only=False):
    """The formulas on the right of = in a program, or only those that define an expression."""
    start = r"(?mi)^[ \t]*(?:Local|L|Global|G)\b[^;=]*=" if definitions_only else r"(?<![=<>!])=(?!=)"
    return [terms(f) for f in re.findall(start + r"([^;=]*)(?:;|\n|$)", without_text_writers(program)) if f.strip()]


def contains(big, small):
    big = list(big)
    return all(t in big and (big.remove(t) or True) for t in small)


def split(text, marks):
    """Pieces of a formula, cut before each mark that stands outside all brackets. A sign that belongs to a number or a power does not cut."""
    pieces, depth, start = [], 0, 0
    for i, c in enumerate(text):
        depth += (c in "([{") - (c in ")]}")
        if c in marks and depth == 0 and not (c in "+-" and (i == start or text[i - 1] in "*/^+-")):
            pieces.append(text[start:i])
            start = i
    return pieces + [text[start:]]


def one_bracket(text):
    """Whether a single pair of brackets holds the whole text."""
    if not (text.startswith("(") and text.endswith(")")):
        return False
    depth = 0
    for i, c in enumerate(text):
        depth += (c == "(") - (c == ")")
        if depth == 0:
            return i == len(text) - 1
    return False


def short_name(parts):
    """A name of fixed length for a formula. Equal formulas have equal names."""
    return hashlib.sha256(repr(sorted((k, str(n)) for k, n in parts.items())).encode()).hexdigest()[:16]


def deepest(program):
    depth = most = 0
    for c in program:
        depth = max(0, depth + (c == "(") - (c == ")"))
        most = max(most, depth)
    return most


def factor_name(text):
    """One name for equal factors: a.b and b.a, f(x+1) and f(1+x)."""
    if re.fullmatch(r"\w+\.\w+", text):
        return ".".join(sorted(text.split(".")))
    if (call := re.fullmatch(r"(\w+)(\(.*\))", text)) and one_bracket(call[2]):
        return f"{call[1]}({','.join(short_name(formula(a.lstrip(','))) for a in split(call[2][1:-1], ','))})"
    return text


@lru_cache(20_000)
def formula(text, spread_numbers=True):
    """{term without its number: its number}. Only work that needs no computer algebra is done: equal terms are added, and one sum is multiplied by one term.
    A product or a power of sums stays as it is, because multiplying it out is what FORM is for. Without `spread_numbers`, 5*(a+b) stays too."""
    total = {}
    for term in split(text.replace("**", "^"), "+-"):
        number = Fraction(-1 if term[: len(term) - len(term.lstrip("+-"))].count("-") % 2 else 1)
        powers, sums = {}, []
        for piece in filter(None, split(term.lstrip("+-"), "*/")):
            base, power = piece.lstrip("*/"), 1
            if (parts := split(base, "^"))[1:] and len(parts) == 2 and re.fullmatch(r"\^\(?-?\d{1,3}\)?", parts[1]):
                base, power = parts[0], int(parts[1].strip("^()"))
            power = -power if piece[0] == "/" else power
            if re.fullmatch(r"\d{1,300}", base) and abs(power) < 100 and (int(base) or power > 0):
                number *= Fraction(int(base)) ** power
                continue
            inner = formula(base[1:-1], spread_numbers) if one_bracket(base) else None
            if inner is not None and len(inner) == 1:
                (names, n), = inner.items()
                number *= n ** power if abs(power) < 100 else 1
                for name, k in names:
                    powers[name] = powers.get(name, 0) + k * power
            elif inner and power == 1:
                sums.append(inner)
            elif inner == {}:
                number = Fraction(0)
            else:
                powers[factor_name(base)] = powers.get(factor_name(base), 0) + power
        if len(sums) > 1 or sums and not spread_numbers and not powers and abs(number) != 1:
            for s in sums:
                powers[short_name(s)] = powers.get(short_name(s), 0) + 1
            sums = []
        for names, n in (sums[0] if sums else {(): 1}).items():
            all_powers = dict(powers)
            for name, k in names:
                all_powers[name] = all_powers.get(name, 0) + k
            key = tuple(sorted((name, k) for name, k in all_powers.items() if k))
            total[key] = total.get(key, 0) + number * n
    return {k: n for k, n in total.items() if n}


def with_variables(program):
    """The program with the values of #define, #redefine and `#$x = ...` in the place of the names, as FORM reads it."""
    values, lines = {}, []
    for line in program.replace("\\\n", "").split("\n"):
        if line.startswith("*"):
            continue
        for _ in range(10):
            new = re.sub(r"`(\w+)'|(\$\w+)(?!\s*=)", lambda m: values.get(m[1] or m[2], m[0]), line)
            if new == line or len(new) > 100_000:
                break
            line = new
        if found := re.match(r'\s*#\s*(?:re)?define\s+(\w+)\s*"(.*)"\s*$', line, re.I):
            values[found[1]] = found[2]
        elif found := re.match(r"\s*#\s*(\$\w+)\s*=([^;]*);?\s*$", line):
            values[found[1]] = found[2].strip() if re.fullmatch(r"\s*\w+\s*", found[2]) else f"({found[2].strip()})"
        lines.append(line)
    return "\n".join(lines)


def written_formulas(program):
    """(formulas that give a value to an expression or a variable, all others). Each one comes with the contents of all its brackets."""
    text, values, others = with_variables(without_text_writers(program)), [], []
    values += re.findall(r'"([^"\n]*)"', text)  # #define and redefine
    values += [v for listed in re.findall(r"(?mi)^\s*#\s*do\b[^={\n]*=\s*\{(.*)\}", text) for v in [*re.split(r"[,|]", listed), "+".join(re.split(r"[,|]", listed))]]
    values += [v for given in re.findall(r"(?mi)^\s*#\s*call\s+\w+\s*\((.*)\)", text) for v in split(given, ",")]
    text = re.sub(r"(?mi)^\s*#\s*(?!\$)\w+.*$", "", text)
    text = re.sub(r"(?m)^\s*\.\w+.*$", ";", text)
    for statement in text.split(";"):
        head, equals, right = statement.partition("=")
        if equals:
            gives = re.match(r"\s*(?:(?:l|local|g|global|lfactorized|localfactorized|gfactorized|globalfactorized|fill)\b|#?\s*\$)", head, re.I)
            (values if gives else others).append(right)
        elif found := re.match(r"\s*mu?l?t?i?p?l?y?\b\s*,?\s*(?:left\b|right\b)?(.*)", statement, re.I | re.S):
            values.append(found[1])

    def with_brackets(formulas):
        out = []
        for f in formulas:
            f, opened = re.sub(r"\s+", "", f), []
            out.append(f)
            for i, c in enumerate(f):
                if c == "(":
                    opened.append(i)
                elif c == ")" and opened:
                    out += [a.lstrip(",") for a in split(f[opened.pop() + 1:i], ",")]
        return [f for f in dict.fromkeys(out) if f]
    return with_brackets(values), with_brackets(others)


def as_written(text):
    """The terms of a formula as they stand, sorted, with equal ones not yet added."""
    return tuple(sorted(short_name(formula(t)) for t in split(text, "+-") if t.strip("+-")))


def proportional(one, two):
    """Whether two formulas are equal up to one number in front."""
    return one.keys() == two.keys() and len({one[k] / two[k] for k in one}) == 1


class Written:
    """What a program holds in writing, before FORM does anything. `known` are formulas that the task or the reference gives: they are the question, not the result."""

    def __init__(self, program, known=frozenset()):
        values, others = written_formulas(program)
        self.texts = {as_written(f) for f in values + others}
        self.values, self.others = ([formula(f, spread_numbers=False) for f in part if as_written(f) not in known] for part in (values, others))
        self.terms = {t for f in values + others for t in formula(f).items()}
        self.names = {name for name, _ in self.terms}
        self.literal = {t for f in values + others for piece in split(f, "+-") for t in formula(piece).items()}
        self.unspread = {t for f in values + others if as_written(f) not in known for t in formula(f, spread_numbers=False).items()}


def given_formulas(task):
    """The formulas that the text of the task gives."""
    return {as_written(re.sub(r"\s+", "", f)) for f in re.findall(r"(?<![=<>!])=([^=,;]*?)(?=,|;|\.\s|\.$| and |\n|$)", task["instruction"]) if f.strip()}


def written_result(task, program):
    """Why the program only writes its result down, or None. It reads content, not the form of a line: variables are put in, brackets are opened,
    and equal terms are added. The measure is the reference program: what it holds in writing itself is allowed, and so is a formula that the task gives."""
    if deepest(program) > MOST_BRACKETS:
        return "the program has too many brackets inside each other"
    try:
        given = given_formulas(task)
        reference = Written(task["reference"])
        mine = Written(program, reference.texts | given)
        numbers = {Fraction(n) for n in re.findall(r"\d+", task["instruction"] + task["reference"])}
        for name, want in task["printed"].items():
            result = formula(want)
            if not result or as_written(want) in given or result.items() <= reference.literal:
                continue
            if len(result) == 1:
                (term, number), = result.items()
                known = {(term, number), (term, -number)} & reference.literal if term else number in numbers
                held = result in mine.values or result in mine.others and not known
            elif result.keys() <= reference.names:  # the task is about the numbers in front of terms that it gives
                held = result.items() <= mine.unspread or any(proportional(f, result) for f in mine.values + mine.others)
            else:
                held = result.items() <= mine.terms or len(result) > 2 and result.keys() <= mine.names
            if held:
                return f"the result of {name} is written in the program"
    except RecursionError:
        return "the program has too many brackets inside each other"
    return None


def hidden_text(program):
    """Whether a program can print text of its own in a way that `without_text_writers` does not see: an instruction whose name comes from a
    preprocessor variable, or a statement outside # lines that still has a quoted string."""
    body = without_text_writers(program)
    return bool(re.search(r'^[ \t]*#[ \t]*\w*`|\\"', body, re.M)) or any('"' in l and not re.match(r"\s*(#|\*)", l) and not re.search(r"\bredefine\b", l, re.I) for l in body.split("\n"))


def all_printed(stdout):
    """(name, value) of every printed expression in order, without spaces. A value can be a sum or a bracketed sum."""
    text = STATISTICS.sub("", stdout.replace("\\\n", ""))
    return [(name, re.sub(r"\s+", "", value)) for name, value in PRINTED.findall(text)]


def printed_expressions(stdout):
    """Name -> value as last printed."""
    return dict(all_printed(stdout))


def bracket_heads(value):
    """What stands outside the top-level brackets of a bracketed output, or None when there are none."""
    heads, depth, start = [], 0, 0
    for i, c in enumerate(value):
        if c == "(":
            if depth == 0 and value[i - 1:i] == "*":
                heads.append("*".join(sorted(re.split(r"\*", value[start:i - 1].lstrip("+-")))))
            depth += 1
        elif c == ")":
            depth -= 1
        elif c in "+-" and depth == 0 and value[i - 1:i] != "^":
            start = i
    return sorted(heads) or None


def difference_is_zero(runner, program, want, got):
    """Whether FORM finds want - got to be zero after it has run `program` and dropped its expressions."""
    body = without_text_writers(program)
    cut = re.search(r"^[ \t]*\.end\b.*", body, re.M | re.I | re.S)
    body = body[:cut.start()] if cut else body + "\n"
    body = re.sub(r"^[ \t]*print\b[^;]*;", "", body, flags=re.M | re.I)
    wrap = lambda v: re.sub(r"(.{60}[^+]*?)(?=[+*])", r"\1\n ", v)
    r = runner.run(f"{body}\n.sort\nDrop;\n.sort\nLocal differenceZZ = ({wrap(want)})\n - ({wrap(got)});\nPrint differenceZZ;\n.end\n")
    return r["status"] == "ok" and printed_expressions(r["stdout"]).get("differenceZZ") == "0"


def values_equal(runner, task, program, want, got):
    """Equal under both sets of declarations. Under the reference's alone, FORM would finish work that the program left
    undone: fill in its tables, sort the arguments of symmetric functions or drop powers above a limit."""
    if want == got:
        return True
    if len(got) > 200_000 or not re.fullmatch(r"[\w\s+\-*/^().,?\[\]]*", got):
        return False
    return difference_is_zero(runner, program, want, got) and difference_is_zero(runner, task["reference"], want, got)


def same_answer(runner, task, program, want, got, earlier=()):
    """The last printed value has to be right. Grouped output may also stand in an earlier print of the same expression, if that one is right too."""
    heads = bracket_heads(want)
    if heads is None or heads == bracket_heads(got):
        return values_equal(runner, task, program, want, got)
    return any(heads == bracket_heads(e) and values_equal(runner, task, program, want, e) for e in earlier) and values_equal(runner, task, program, want, got)


def check(runner, task, program):
    """Return {"right": bool, "why": text, "message": what FORM printed, for the retry}."""
    if not program or not program.strip():
        return {"right": False, "why": "no program", "message": ""}
    blocked = blocked_instruction(program)
    if blocked:
        return {"right": False, "why": "blocked instruction", "message": f"The instruction {blocked} is not allowed."}
    r = runner.run(without_text_writers(program))
    message = STATISTICS.sub("", r["stdout"]).strip()
    if r["status"] != "ok":
        return {"right": False, "why": r["status"], "message": message}
    prints = all_printed(r["stdout"])
    got = dict(prints)
    if not got:
        return {"right": False, "why": "no expression printed", "message": message}
    for name, want in task["printed"].items():
        named = re.search(rf"(?<!\w){re.escape(name)}(?!\w)", task["instruction"])
        candidates = [got[name]] if named and name in got else [] if named else [*dict.fromkeys([got[name]] if name in got else []), *got.values()]
        if not any(same_answer(runner, task, program, want, value, dict.fromkeys(v for n, v in prints if got[n] == value)) for value in candidates):
            return {"right": False, "why": f"wrong value for {name}" if candidates else f"{name} not printed", "message": message}
    if hidden_text(program):
        return {"right": False, "why": "prints text", "message": message}
    if why := written_result(task, program):
        return {"right": False, "why": why, "message": message}
    return {"right": True, "why": "", "message": message}
