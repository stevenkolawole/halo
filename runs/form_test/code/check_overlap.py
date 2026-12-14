"""Compare the guides with the test: program lines, whole results and runs of 8 words that appear in both."""
import json, re
from pathlib import Path

folder = Path(__file__).resolve().parent.parent
rows = []
for path in sorted((folder / "form_bench").glob("*.jsonl")):
    for line in path.read_text().splitlines():
        row = json.loads(line)
        rows.append((row["instruction"], row.get("reference_code") or row["code"]))
tasks = [json.loads(l) for l in (folder / "tasks.jsonl").read_text().splitlines()]
squeeze = lambda s: re.sub(r"\s+", "", s).lower()
statements = lambda code: {squeeze(s) for s in re.split(r";|\n", code) if len(squeeze(s)) > 3}
TRIVIAL = re.compile(r"(symbols?|s|indices|index|vectors?|c?functions?|cf)[a-z0-9,]{1,12}$|print|\.sort|\.end|#enddo|#endif|#else|endif|repeat|endrepeat|endargument|argument[a-z]?$|"
                     r"trace[4n],1$|bracketx$|contract$|#endprocedure|dropcoef")
test_statements = set().union(*(statements(code) for _, code in rows))
values = {v: t["id"] for t in tasks for v in t["printed"].values() if len(v) > 5}
words = lambda s: re.findall(r"\w+|[^\w\s]", s.lower())
runs = lambda s, n=8: {tuple(words(s)[i:i + n]) for i in range(len(words(s)) - n + 1)}
test_runs = set().union(*(runs(a) | runs(b) for a, b in rows))
for name in ("short_guide.md", "long_guide.md"):
    text = (folder / "guides" / name).read_text()
    code = "\n".join(re.findall(r"```form\n(.*?)```", text, re.S) + re.findall(r"`([^`\n]+)`", text))
    results = [squeeze(v) for block in re.findall(r"```text\n(.*?)```", text, re.S) for v in re.findall(r"=\s*(.*?);", block, re.S)]
    shared = sorted(s for s in statements(code) & test_statements if not TRIVIAL.match(s))
    print(name, "| shared statements:", shared, "| shared results:", [(v, values[v]) for v in results if v in values],
          "| shared runs of 8 words:", [" ".join(r) for r in runs(text) & test_runs][:20])
