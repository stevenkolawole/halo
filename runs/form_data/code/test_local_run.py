"""Rewording, solving and row building against a made-up model on this machine: every kind of reply, a hard kill, a pause and a restart."""
import collections, json, signal, subprocess, sys, time
from pathlib import Path

import made_up_model

HERE, TASKS = Path(__file__).resolve().parent, 24


def test_the_whole_line(tmp_path):
    url, built = ["--server", made_up_model.start()], made_up_model.known[:TASKS]
    (tmp_path / "tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in built))
    run = lambda *a: subprocess.run([sys.executable, *map(str, a)], cwd=HERE, capture_output=True, text=True, check=True).stdout

    print(run("describe_tasks.py", "--tasks", tmp_path / "tasks.jsonl", "--out", tmp_path / "words", "--model", "DeepSeek-V4-Flash", *url))
    described = [json.loads(l) for l in (tmp_path / "words/described.jsonl").read_text().splitlines()]
    assert len(described) == TASKS and 0 < sum(t["reworded"] for t in described) < TASKS
    assert all(t["instruction"] == t["built_instruction"] for t in described if not t["reworded"])

    solve = ["ask_tasks.py", "--tasks", tmp_path / "words/described.jsonl", "--guide", "long", "--tries", 8, "--concurrency", 8, "--out", tmp_path / "solved", *url]
    first = subprocess.Popen([sys.executable, *map(str, solve)], cwd=HERE, stdout=subprocess.DEVNULL)
    replies = tmp_path / "solved/replies.jsonl"
    while not replies.exists() or len(replies.read_text().splitlines()) < 40:
        time.sleep(0.1)
    first.send_signal(signal.SIGKILL)
    first.wait()
    (tmp_path / "pause").touch()
    asked = [*map(str, solve), "--pause", str(tmp_path / "pause")]
    before = len(replies.read_text().splitlines())
    assert subprocess.run([sys.executable, *asked], cwd=HERE, stdout=subprocess.DEVNULL).returncode == 75
    (tmp_path / "pause").unlink()
    late = subprocess.Popen([sys.executable, *asked], cwd=HERE, stdout=subprocess.DEVNULL)
    while len(replies.read_text().splitlines()) < before + 20:
        time.sleep(0.05)
    (tmp_path / "pause").touch()
    assert late.wait(60) == 75 and not (tmp_path / "solved/tries.jsonl").exists()
    (tmp_path / "pause").unlink()
    print(run(*asked))
    saved = [json.loads(l) for l in replies.read_text().splitlines()]
    assert len({tuple(r["key"]) for r in saved}) == len(saved)
    tries = [json.loads(l) for l in (tmp_path / "solved/tries.jsonl").read_text().splitlines()]
    report = json.loads((tmp_path / "solved/report.json").read_text())
    starts = [r for r in tries if r["attempt"] == 0]
    assert len(starts) == 8 * TASKS
    one, two = report["all"]["one attempt"], report["all"]["with FORM's message and a second attempt"]
    assert abs(one - sum(r["right"] for r in starts) / len(starts)) < 1e-9 and two > one
    retried = {(r["id"], r["try"]) for r in tries if r["attempt"] == 1}
    assert not any(r["why"].startswith("wrong value") and (r["id"], r["try"]) in retried for r in starts)

    print(run("training_rows.py", "--tasks", tmp_path / "words/described.jsonl", "--tries", tmp_path / "solved/tries.jsonl", "--out", tmp_path / "rows.jsonl"))
    rows = [json.loads(l) for l in (tmp_path / "rows.jsonl").read_text().splitlines()]
    kinds = collections.Counter(r["kind"] for r in rows)
    assert kinds["first"] and kinds["repair"]
    for row in rows:
        assert [m["role"] for m in row["messages"]] == (["user", "assistant"] if row["kind"] == "first" else ["user", "assistant", "user", "assistant"])
        assert row["messages"][-1]["thinking"] and "guide to FORM" not in json.dumps(row["messages"][:-1])
