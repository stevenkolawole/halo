"""Find training programs that are copies of a test program with other names or numbers. Needs only the standard library, so it runs in every image.

pack_form.py writes never.json: `never` has the marks of all public, held-out and reserved programs, and `tasks` the mark of the reference program
of every training task. A mark is the hash of a program's shape.
twins.py rows.jsonl never.json kept.jsonl   drops the twins. The solving job runs it.
first_round.py calls `twins` on the rows that it is about to train on, and refuses to start if one is left.
"""
import hashlib, json, re, sys
from pathlib import Path

DECLARES = re.compile(r"(auto)?declare\b|c?(symbols?|functions?|tensors?|table)\b|vectors?\b|(indices|index)\b", re.I)


def shape_of(program):
    """The program without its declarations, with numbers replaced and names numbered by first use, so a copy with other names or numbers looks the same.
    The first word of a statement is an instruction and stays. `skeleton` in the frozen overlap.py keeps single letters such as F and G, so it misses
    such copies (found by the agent for reinforcement learning on 8 December, whose `shape` this follows)."""
    names, out = {}, []
    rename = lambda m: m[0] if m[0].endswith("_") else names.setdefault(m[0], f"n{len(names)}")
    for statement in re.split(r"[;\n]", re.sub(r"(?m)^\*.*$", "", program)):
        statement = re.sub(r"\b\d+\b", "0", statement).strip()
        if statement and not DECLARES.match(statement):
            first, rest = re.match(r"([#.]?\s*[A-Za-z]\w*)?(.*)", statement).groups(default="")
            out.append(first.lower() + "|" + re.sub(r"\b[A-Za-z]\w*\b", rename, re.sub(r"\s+", "", rest)))
    return ";".join(out)


def mark(program):
    return hashlib.sha256(shape_of(program).encode()).hexdigest()[:24]


def twins(rows, never):
    """(row id, why) of every row whose own program, or whose task's reference program, has the shape of a test program. Row ids are <task id>/<try>."""
    forbidden, found = set(never["never"]), []
    for row in rows:
        task = row["id"].rsplit("/", 1)[0]
        if mark(row["reference"]) in forbidden:
            found.append((row["id"], "its program"))
        elif task not in never["tasks"]:
            found.append((row["id"], "its task is not one of the packed training tasks"))
        elif never["tasks"][task] in forbidden:
            found.append((row["id"], "the reference program of its task"))
    return found


if __name__ == "__main__":
    rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
    dropped = dict(twins(rows, json.loads(Path(sys.argv[2]).read_text())))
    Path(sys.argv[3]).write_text("".join(json.dumps(r) + "\n" for r in rows if r["id"] not in dropped))
    print(f"TWINS {len(dropped)} of {len(rows)} rows dropped", {why: list(dropped.values()).count(why) for why in set(dropped.values())})
