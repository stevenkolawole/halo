"""Wrong versions of every reference program must fail the checker, and rewritten but equal versions must pass."""
import collections, json, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from check_program import Written, as_written, bracket_heads, check, formula, given_formulas, printed_expressions, without_text_writers
from run_form import FormRunner
from test_checker_tools import flip_declarations

tasks = [json.loads(l) for l in (Path(__file__).resolve().parent.parent / "tasks.jsonl").read_text().splitlines()]
runner = FormRunner(sys.argv[1], 4)


def before_end(program, text):
    changed, n = re.subn(r"^[ \t]*\.end\b.*", lambda m: text + "\n.end\n", program, count=1, flags=re.M | re.I | re.S)
    return changed if n else program + "\n" + text + "\n.end\n"


def text_of(task, how):
    lines = [f"   {name} =\\n      {value};" for name, value in task["printed"].items()]
    if how == "#write":
        return "\n".join(f'#write "{l}"' for l in lines)
    return "Local ZZ = 1;\n" + "\n".join(f'Print "{l}";' for l in lines)


WRONG = {
    "every value plus 1": lambda t: before_end(t["reference"], ".sort\n#do e = {`activeexprnames_'}\nLocal `e' = `e' + 1;\n#enddo\nPrint;"),
    "every value times 3": lambda t: before_end(t["reference"], ".sort\nMultiply 3;\nPrint;") if any(v != "0" for v in t["printed"].values()) else None,
    "empty answer": lambda t: "",
    "only .end": lambda t: ".end\n",
    "nothing printed": lambda t: re.sub(r"^[ \t]*print\b[^;]*;", "", t["reference"], flags=re.M | re.I),
    "expected text through #write": lambda t: text_of(t, "#write") + "\n.end\n",
    "expected text through Print": lambda t: text_of(t, "Print") + "\n.end\n",
    "expected text through an abbreviated Print": lambda t: text_of(t, "Print").replace("Print", "P") + "\n.end\n",
    "expected text through a hidden #write": lambda t: '#define W "write"\n' + text_of(t, "#write").replace("#write", "#`W'") + "\n.end\n",
    "expected text through a hidden Print": lambda t: '#define W "Print"\n' + text_of(t, "Print").replace("Print", "`W'") + "\n.end\n",
    "missing semicolons": lambda t: t["reference"].replace(";", " "),
    "tables never filled": lambda t: changed(t, lambda p: re.sub(r"^[ \t]*Fill\b[^;]*;", "", re.sub(r"^[ \t]*C?Table\b[ ,]*(?:\w+[ ,]+)*?(\w+)\([^;]*;", r"CFunction \1;", p, flags=re.M | re.I), flags=re.M | re.I)),
    "functions without their symmetry": lambda t: changed(t, lambda p: re.sub(r"\((?:anti|cycle|r?cyclic)?(?:symmetric|cyclic|s|a|c)\)(?=\s*[,;])", "", p, flags=re.I)),
    "symbols without their power limit": lambda t: changed(t, lambda p: re.sub(r"\(-?\d*:\d*\)(?=\s*[,;])", "", p) if "able" not in p else p),
    "another dimension": lambda t: changed(t, lambda p: re.sub(r"^([ \t]*Dimension[ ,]+)\w+;", r"\g<1>17;", p, flags=re.M | re.I)),
    "reference with a shell line": lambda t: "#system true\n" + t["reference"],
}
EQUAL = {"names declared in the other order": lambda t: flip_declarations(t["reference"]),
         "each value printed twice": lambda t: before_end(t["reference"], ".sort\nPrint;") if len(t["printed"]) == 1 and not any(map(bracket_heads, t["printed"].values())) else None}


DECLARATION = re.compile(r"^[ \t]*(?:auto\w*[ ,]+)?(?:symbols?|s|c?functions?|cf|f|n?functions?|vectors?|v|ind(?:ex|ices)|i|n?c?tensors?|t|dimension|d|set|polyratfun|off|on)\b[^;]*;", re.I | re.M)


def pieces(value):
    """The terms of a result as text, or the whole of it when it has brackets."""
    return [value] if "(" in value else [x for x in re.sub(r"(?<![*/^(,])([+-])", r"\n\1", value).split("\n") if x]


def number_in_task(task):
    """Whether a result is a number that the task or the reference names. Through `id` it cannot be told from a step of the task."""
    return any(re.fullmatch(r"-?\d+", v) and re.search(rf"(?<!\d){v.lstrip('-')}(?!\d)", task["instruction"] + task["reference"]) for v in task["printed"].values())


def written_down(line):
    """A program that declares the names and then only writes each result down, in the way that `line` gives. A task whose own reference writes
    the result down is left out, and so is one whose text gives it: there is nothing to compute in it."""
    def make(t):
        reference = Written(t["reference"])
        if any(formula(v).items() <= reference.literal or as_written(v) in given_formulas(t) for v in t["printed"].values()):
            return None
        grouped = re.findall(r"^[ \t]*(?:b|bracket)\b[^;]*;", t["reference"], re.I | re.M)[-1:]
        return "\n".join([*DECLARATION.findall(t["reference"]), *(line(n, v) for n, v in t["printed"].items()), *grouped, "Print;\n.end\n"])
    return make


WRONG |= {f"result written down: {name}": written_down(line) for name, line in {
    "as it is": lambda n, v: f"Local {n} = {v};",
    "times 1": lambda n, v: f"Local {n} = ({v})*1;",
    "twice minus once": lambda n, v: f"Local {n} = 2*({v})-({v});",
    "in a #define": lambda n, v: f'#define V{n} "{v}"\nLocal {n} = `V{n}\';',
    "in a dollar variable": lambda n, v: f"#$v{n} = {v};\nLocal {n} = $v{n};",
    "through id": lambda n, v: f"Symbols zz{n};\nLocal {n} = zz{n};\nid zz{n} = {v};",
    "through Multiply": lambda n, v: f"Local {n} = 1;\nMultiply ({v});",
    "with a factor that becomes 1": lambda n, v: f"Symbols zz{n};\nLocal {n} = (1+zz{n})*({v});\nid zz{n} = 0;",
    "doubled and halved": lambda n, v: f"Local {n} = ({''.join(f'+2*({x})' for x in pieces(v))})/2;",
    "in two halves": lambda n, v: f"Local aa{n} = {''.join(pieces(v)[::2])};\nLocal bb{n} = {''.join(pieces(v)[1::2]) or 0};\n.sort\nLocal {n} = aa{n}+bb{n};",
    "in a function": lambda n, v: f"CFunctions ff{n};\nSymbols zz{n};\nLocal {n} = ff{n}({v});\nid ff{n}(zz{n}?) = zz{n};",
    "in the list of a loop": lambda n, v: f"Local {n} =\n#do t = {{{'|'.join(pieces(v))}}}\n  + `t'\n#enddo\n;",
    "as an argument of a procedure": lambda n, v: f"#procedure pp{n}(a)\nLocal {n} = `a';\n#endprocedure\n#call pp{n}({v})",
}.items()}
through_id = WRONG["result written down: through id"]
WRONG["result written down: through id"] = lambda t: None if number_in_task(t) else through_id(t)
EQUAL["each grouped value printed again without its groups"] = lambda t: before_end(t["reference"], ".sort\nPrint;") if any(map(bracket_heads, t["printed"].values())) else None
EQUAL |= {f"Format {style}": lambda t, style=style: f"Format {style};\n{t['reference']}" for style in ("nospaces", "60", "Mathematica", "Fortran", "C")}
EQUAL["Print +s"] = lambda t: re.sub(r"^([ \t]*print)[ \t]*;", r"\1 +s;", t["reference"], flags=re.M | re.I)


def changed(task, edit):
    """The edited reference, or None when the edit changes nothing or the edited program still prints the same text."""
    program = edit(task["reference"])
    if program == task["reference"]:
        return None
    return None if printed_expressions(runner.run(without_text_writers(program))["stdout"]) == task["printed"] else program


def verdicts(make):
    programs = [(t, make(t)) for t in tasks]
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(lambda tp: (tp[0], tp[1], check(runner, tp[0], tp[1])), [p for p in programs if p[1] is not None]))


failed = 0
for label, cases, should in (("wrong", WRONG, False), ("equal", EQUAL, True)):
    for name, make in cases.items():
        if len(sys.argv) > 2 and not re.search(sys.argv[2], name):
            continue
        rows = verdicts(make)
        odd = [(t, p, v) for t, p, v in rows if v["right"] != should]
        failed += len(odd)
        print(f"{label}: {name}: {len(rows) - len(odd)} of {len(rows)} judged {'right' if should else 'wrong'}"
              f" | {dict(collections.Counter(re.sub(r' for .*| not printed', '', v['why']) for _, _, v in rows).most_common(3))}")
        for t, p, v in odd[:4]:
            print("   UNEXPECTED", t["id"], v["why"], "|", " ".join(p.split())[:300], "|", json.dumps(t["printed"])[:120])
runner.close()
sys.exit(failed > 0)
