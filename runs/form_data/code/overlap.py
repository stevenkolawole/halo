"""Compare new tasks with the 727 public test tasks, with the book "FORM for Pedestrians" (the source of the 41 tutorial tasks) and with each other.

A task is an exact match when its statement is the same apart from spaces and case. It is a near match when any of these holds:
the statement is the same after numbers and short names are replaced; at least half of the runs of 3 words are shared;
all results are the same and one of them is longer than 12 characters; at least 70% of the program's own statements are shared, of 4 or more;
the program is the same after names and numbers are replaced. For the book only the last two tests apply, the first with 3 statements or more.
`overlap.py <text of the book>` makes book_fingerprints.json, which holds hashes and no text of the book.
"""
import hashlib, json, re, sys
from pathlib import Path
from slots import FORM_TEST

WORDS_SHARED, PROGRAM_SHARED = 0.5, 0.7
BOOK = Path(__file__).resolve().parent / "book_fingerprints.json"
KEYWORDS = set("symbol symbols s index indices i vector vectors v function functions f cfunction cfunctions cf tensor tensors local l global g id idnew also repeat endrepeat if else elseif endif while endwhile "
               "print bracket b antibracket multiply discard argument endargument trace4 tracen contract table ctable fill sum skip drop hide unhide collect do enddo define redefine procedure "
               "endprocedure call sort end store count match once only multi many dimension set symmetrize antisymmetrize splitarg chainin chainout replace ntable off on statistics format".split())
PLAIN = re.compile(r"(auto)?(declare)?(symbols?|s|indices|index|i|vectors?|v|c?functions?|cf|f|tensors?|dimension)\b.*|print.*|\.sort.*|\.end.*|#enddo|#endif|#else|endif|repeat|endrepeat|"
                   r"endargument|argument\w*|trace[4n],1|contract|#endprocedure|bracket\w*|b\w", re.I)


def squeeze(text):
    return re.sub(r"\s+", "", text).lower()


def template(text):
    """The statement with numbers and names of at most 2 characters replaced, so a copy with other numbers or names looks the same."""
    text = re.sub(r"\d+", "0", text.lower())
    text = re.sub(r"\b(?!(?:is|of|in|to|by|as|if|on|or|an|at|be|it|do|no|we)\b)[a-z]\w?\b", "v", text)
    return re.sub(r"[\s`*$]+", "", text)


def runs(text, n=3):
    words = re.findall(r"\w+|[^\w\s]", text.lower())
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def statements(program):
    """The program's own statements without spaces. Declarations and statements such as Print, which every program has, are left out."""
    body = re.sub(r"(?m)^\*.*$", "", program)
    pieces = (p.strip() for p in re.split(r";", re.sub(r"(?m)^([ \t]*[#.][^\n;]*);?[ \t]*$", r";\1;", body)))
    return {squeeze(p) for p in pieces if len(squeeze(p)) > 3 and not PLAIN.fullmatch(" ".join(p.split()))}


def skeleton(program):
    """The whole program with names numbered by first use and numbers replaced, so a copy with other names or numbers looks the same."""
    names = {}
    body = re.sub(r"(?m)^\*.*$", "", program).lower()
    body = re.sub(r"\b\d+\b", "0", body)
    return re.sub(r"\s+", "", re.sub(r"\b[a-z]\w*\b", lambda m: m[0] if m[0] in KEYWORDS or m[0].endswith("_") else names.setdefault(m[0], f"n{len(names)}"), body))


def short_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def make_book_fingerprints(text):
    """Hashes of the statements and of the whole programs in the indented blocks of the book."""
    text = text.replace("\f", "\n").replace("\u2018", "`").replace("\u2019", "'")
    lines = [l for l in text.splitlines() if re.match(r"\s{2,}\S", l)]
    found = set().union(*(statements(l) for l in lines), statements("\n".join(l for l in lines if re.search(r";\s*$|^\s*[#.]", l))))
    programs = {skeleton(m.group(0)) for m in re.finditer(r"(?m)(?:^ {2,}\S[^\n]*\n)+?^ {2,}\.end", text)}
    BOOK.write_text(json.dumps({"statements": sorted(map(short_hash, found)), "programs": sorted(map(short_hash, programs))}))


def book_match(program):
    """None, or ("near", reason, "book")."""
    own, known = statements(program), json.loads(BOOK.read_text())
    if short_hash(skeleton(program.split(".end")[0] + ".end")) in known["programs"]:
        return "near", "same program with other names or numbers", "book"
    part = len({short_hash(s) for s in own} & set(known["statements"])) / max(1, len(own))
    return ("near", f"{part:.0%} of its statements are in the book", "book") if len(own) >= 3 and part >= PROGRAM_SHARED else None


def share(a, b):
    return len(a & b) / max(1, len(a | b))


def describe(task):
    return {"id": task["id"], "exact": squeeze(task["instruction"]), "template": template(task["instruction"]), "runs": runs(task["instruction"]),
            "values": sorted(task["printed"].values()), "statements": statements(task["reference"]), "skeleton": skeleton(task["reference"])}


def compare(a, b):
    """None, or (exact | near, reason)."""
    if a["exact"] == b["exact"]:
        return "exact", "same statement"
    if a["template"] == b["template"]:
        return "near", "same statement with other numbers or names"
    if share(a["runs"], b["runs"]) >= WORDS_SHARED:
        return "near", f"{share(a['runs'], b['runs']):.0%} of the runs of 3 words are shared"
    if a["values"] == b["values"] and max(map(len, a["values"]), default=0) > 12:
        return "near", "same results"
    if min(len(a["statements"]), len(b["statements"])) >= 4 and share(a["statements"], b["statements"]) >= PROGRAM_SHARED:
        return "near", "same program"
    if a["skeleton"] == b["skeleton"] and len(a["statements"]) >= 3:
        return "near", "same program with other names or numbers"
    return None


def public_tasks():
    return [describe(json.loads(line)) for line in (FORM_TEST / "tasks.jsonl").read_text().splitlines()]


def matches(task, others):
    """Every match of one task with a list of described tasks, exact ones first."""
    mine = describe(task)
    found = [(*hit, other["id"]) for other in others if other["id"] != task["id"] and (hit := compare(mine, other))]
    return sorted(found)


def closest(task, others):
    mine = runs(task["instruction"])
    return max((round(share(mine, other["runs"]), 3) for other in others), default=0.0)


if __name__ == "__main__":
    make_book_fingerprints(Path(sys.argv[1]).read_text())
    tasks = [json.loads(line) for line in (FORM_TEST / "tasks.jsonl").read_text().splitlines()]
    for group in ("short", "tutorial", "multi_step"):
        of = [t for t in tasks if t["set"] == group]
        print(group, sum(book_match(t["reference"]) is not None for t in of), "of", len(of), "match the book")
    for path in ("short_guide.md", "long_guide.md"):
        blocks = re.findall(r"```form\n(.*?)```", (FORM_TEST / "guides" / path).read_text(), re.S)
        print(path, [b for b in map(book_match, blocks) if b], "of", len(blocks), "examples match the book")
    rows = public_tasks()
    near = [(a["id"], b["id"]) for i, a in enumerate(rows) for b in rows[:i] if compare(a, b)]
    print("pairs inside the public test that this check calls exact or near:", len(near), "of", len(rows) * (len(rows) - 1) // 2)
