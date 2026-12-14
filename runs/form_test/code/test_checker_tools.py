"""Edits that keep a program's meaning, for the tests of the checkers."""
import re


def flip_declarations(program):
    """Reverse the names in each plain declaration: other order of terms and factors, same values."""
    def flip(m):
        names = [n.strip() for n in m.group(2).split(",")]
        return m.group(1) + " " + ", ".join(reversed(names)) + ";" if all(re.fullmatch(r"\w+", n) for n in names) else m.group(0)
    return re.sub(r"^[ \t]*(Symbols?|S|Vectors?|V|Index|Indices|I)[ \t]+([^;.]*);", flip, program, flags=re.M | re.I)
