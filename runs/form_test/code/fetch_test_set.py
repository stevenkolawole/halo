"""Download FORM-bench at one fixed revision into runs/form_test/form_bench/ and record its revision, licence and hashes."""
import hashlib, json, urllib.request
from pathlib import Path

REPO = "rakab/FORM-bench"
KEEP = ("benchmarks/v3/test.jsonl", "benchmarks/tutorial/tutorial_test_v2.jsonl", "benchmarks/v3c/test_open_v2.jsonl")
folder = Path(__file__).resolve().parent.parent / "form_bench"
folder.mkdir(exist_ok=True)


def get(url):
    return urllib.request.urlopen(url, timeout=120).read()


info = json.loads(get(f"https://huggingface.co/api/datasets/{REPO}"))
revision = info["sha"]
paths = [s["rfilename"] for s in info["siblings"]]
record = {"source": f"https://huggingface.co/datasets/{REPO}", "revision": revision, "licence": info["cardData"].get("license"),
          "last_modified": info["lastModified"], "files": {}}
for path in paths:
    if path in KEEP or "adjudication" in path or path == "README.md":
        data = get(f"https://huggingface.co/datasets/{REPO}/resolve/{revision}/{path}")
        (folder / path.replace("/", "__")).write_bytes(data)
        record["files"][path] = hashlib.sha256(data).hexdigest()
(folder / "SOURCE.json").write_text(json.dumps(record, indent=1) + "\n")
print(json.dumps(record, indent=1))
