"""Build the two guides from their templates: run each example and paste what FORM prints after it. Stop if an example fails."""
import re, sys
from pathlib import Path
from run_form import FormRunner

folder = Path(__file__).resolve().parent.parent / "guides"
run = FormRunner(sys.argv[1], 1)


def fill(text):
    def one(match):
        r = run.run("#-\nOff Statistics;\n" + match.group(1))
        if r["status"] != "ok":
            sys.exit(f"{r['status']}:\n{match.group(1)}\n{r['stdout']}")
        out = "\n".join(l.rstrip() for l in r["stdout"].splitlines() if l.strip() and not re.search(r"sec out of|^ *#-", l))
        return f"```form\n{match.group(1)}```\nprints\n```text\n{out}\n```"
    return re.sub(r"```form\n(.*?)```\n\{\{output\}\}", one, text, flags=re.S)


short = fill((folder / "short_template.md").read_text())
long = short + fill((folder / "long_extra.md").read_text())
assert "{{output}}" not in long
for name, text in (("short_guide.md", short), ("long_guide.md", long)):
    (folder / name).write_text(text)
    print(name, len(text), "characters")
run.close()
