"""Compare which FORM tools the programs use: the public test (counts only) against our tasks. Usage: feature_coverage.py tasks.jsonl [more.jsonl]"""
import json, re, sys
from pathlib import Path

TOOLS = {
    "none of the tools below": None,
    "id": r"(?mi)^\s*(repeat\s+)?id(entify)?\b", "repeat": r"(?i)\brepeat\b", "several modules (.sort)": r"(?m)^\s*\.sort",
    "dollar variable set before a module (#$)": r"(?m)^\s*#\$", "dollar variable set while a module runs": r"(?m)^\s*(if\s*\(.*\)\s*)?\$\w+\s*=",
    "#do loop": r"(?mi)^\s*#do\b", "nested #do loops": r"(?mis)^\s*#do\b((?!#enddo).)*#do\b", "#if": r"(?mi)^\s*#if", "procedure": r"(?mi)^\s*#procedure",
    "Table and Fill": r"(?mi)^\s*fill\b", "wildcard (x?)": r"\w\?", "argument-field wildcard (?a)": r"[(,]\?\w", "function inside a function in a pattern": r"(?mi)id\w*\b[^=;]*\w\([^=;()]*\w\([^=;]*=",
    "set in a wildcard": r"\?!?\{|\?(pos|neg|even|odd|int|symbol|number)0?_", "if with count or match": r"(?i)\bif\s*\(.*(count|match)", "Discard": r"(?i)\bdiscard\b", "Multiply": r"(?mi)^\s*multiply",
    "Argument environment": r"(?mi)^\s*argument\b", "Bracket": r"(?mi)^\s*(b|bracket)\b", "content of a bracket F[x]": r"\w\[\w", "power limit on a symbol": r"(?mi)^\s*s\w*\s[^;]*\w\(-?\d*:",
    "vectors": r"(?mi)^\s*v(ectors?)?\b", "indices": r"(?mi)^\s*i(nd(ex|ices))?\b", "Dimension": r"(?mi)^\s*dimension\b", "gamma trace": r"(?i)\btrace[4n]", "Levi-Civita e_": r"\be_\(",
    "symmetric or antisymmetric function": r"(?i)\((anti|cycle)?symmetric", "Functions (noncommuting)": r"(?mi)^\s*(f|functions?)\s",
}


def share(tasks, tool):
    if TOOLS[tool] is None:
        return sum(not any(re.search(p, t["reference"]) for p in TOOLS.values() if p) for t in tasks) / len(tasks)
    return sum(bool(re.search(TOOLS[tool], t["reference"])) for t in tasks) / len(tasks)


def main(paths):
    read = lambda path: [json.loads(line) for line in Path(path).read_text().splitlines()]
    public = read(Path(__file__).resolve().parents[2] / "form_test/tasks.jsonl")
    groups = {"664 short": [t for t in public if t["set"] == "short"], "63 harder": [t for t in public if t["set"] != "short"], **{f"{len(read(p))} ours ({Path(p).stem})": read(p) for p in paths}}
    print("| Tool | " + " | ".join(groups) + " |\n|---|" + "---|" * len(groups))
    for tool in TOOLS:
        print(f"| {tool} | " + " | ".join(f"{share(g, tool):.0%}" for g in groups.values()) + " |")


if __name__ == "__main__":
    main(sys.argv[1:])
