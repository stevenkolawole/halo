"""resolve_tasks.py against a made-up Nebius on this machine: right, repaired, cut-off and wrong replies, a second start that asks nothing again, and a low limit."""
import collections, json, subprocess, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from nebius import PRICES, SERVER

HERE = Path(__file__).resolve().parent
old = {r["task"]["instruction"]: r for r in map(json.loads, (HERE.parent / "out/results.jsonl").read_text().splitlines()) if r["check1"] and not r["check2"]}
asked = collections.Counter()


class Server(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.send({"data": [{"id": m, "pricing": {"prompt": str(a), "completion": str(b)}} for m, (a, b) in PRICES.items()]})

    def do_POST(self):
        assert self.headers["Authorization"] == "Bearer made-up-key"
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        asked["requests"] += 1
        task = old[body["messages"][1]["content"].split("\n\nTask: ", 1)[1]]
        assert task["task"]["reference"] not in body["messages"][0]["content"]
        kind, program, finish = task["slot"] % 4, task["task"]["reference"], "stop"
        if kind == 1 and len(body["messages"]) < 6 and len(body["messages"]) < 4:
            program = program.replace(";", "", 1)
        if kind == 2:
            program, finish = "", "length"
        if kind == 3 and "Flash" in body["model"]:
            program = program.replace("Print", "Multiply 3;\nPrint", 1)
        self.send({"model": body["model"], "choices": [{"message": {"content": f"```form\n{program}\n```" if program else "", "reasoning_content": ""}, "finish_reason": finish}],
                   "usage": {"prompt_tokens": 7000, "completion_tokens": 9000}})


def test_resolve(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    command = [sys.executable, HERE / "resolve_tasks.py", "--server", f"http://127.0.0.1:{server.server_port}", "--out"]
    run = lambda *more: subprocess.run([*command, *map(str, more)], stdout=subprocess.PIPE, text=True, check=True).stdout
    text = run(tmp_path / "full")
    print(text)
    results = {r["slot"]: r for r in map(json.loads, (tmp_path / "full/results.jsonl").read_text().splitlines())}
    assert len(results) == len(old) == 28 and "RULE GO" in text
    assert all(r["right"] == (slot % 4 != 2) for slot, r in results.items()), text
    count = asked["requests"]
    assert "RULE GO" in run(tmp_path / "full") and asked["requests"] == count
    low = run(tmp_path / "low", "--max-dollars", 0.05)
    assert "SPENDING LIMIT" in low and "NOT DECIDED" in low
    assert SERVER.startswith("https")
