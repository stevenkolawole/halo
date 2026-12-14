"""A stand-in for a vLLM server, for the rehearsals only. It answers with right, refused, wrong, written-in and cut-off programs."""
import collections, json, re, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

KINDS = ["right", "refused, then right", "wrong value", "result written in", "refused twice", "cut off", "speaks of the guide", "server error, then right"]
read = lambda name: [json.loads(l) for l in (Path(__file__).resolve().parent.parent / "programs" / name).read_text().splitlines()]
composed = read("reserved_composed.jsonl")
known, inventions = read("built.jsonl") + read("reserved_built.jsonl") + composed + read("reserved_new_families.jsonl"), read("train_11.jsonl")[:400]
by_text, calls = {t["instruction"]: t for t in known + inventions}, collections.Counter()


class Model(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send(self, body, status=200):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.send({})

    def do_POST(self):
        time.sleep(0.05)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        messages, key = body["messages"], json.dumps([body["messages"], body["seed"]])
        calls[key] += 1
        user = [m for m in messages if m["role"] == "user"]
        finish, reasoning = "stop", "I think about modules."
        if user[0]["content"].startswith("Say this exercise"):
            statement = user[0]["content"].split("Exercise:\n", 1)[1].split("\n\nReply with")[0]
            number = known.index(by_text[statement])
            text = {0: "In other words. " + statement, 1: re.sub(r"\d{1,}", "some", statement)}.get(number % 4, "Reworded: " + statement)
            by_text[text] = by_text[statement]
        elif user[0]["content"].startswith("Invent one"):
            task = inventions[int(body["seed"]) % len(inventions)]
            broken = body["seed"] % 5 == 0 and len(user) == 1
            text = f"<task>\n{task['instruction']}\n</task>\n<program>\n{task['reference'].replace(';', '', 1 if broken else 0)}\n</program>"
        elif "\n\nTask: " not in user[0]["content"]:
            text = "A general answer."
        else:
            task = by_text[user[0]["content"].split("\n\nTask: ", 1)[1].split("\n\nA FORM program that does this task", 1)[0]]  # a teacher's hint (gteach) does not change the task
            kind, program = KINDS[body["seed"] % len(KINDS)], task["reference"]
            repair = len(user) > 1
            if repair:
                assert "FORM did not accept" in user[1]["content"]
                kind = "right" if body["seed"] % 2 else "refused twice"
            if kind.startswith("server error") and calls[key] == 1:
                return self.send({"error": "made up"}, 500)
            if kind.startswith("refused"):
                program = program.replace(";", "", 1)
            if kind == "wrong value":
                program = re.sub(r"(?m)^Print", "Multiply 7;\nPrint", program)
            if kind == "result written in":
                names = {n for v in task["printed"].values() for n in re.findall(r"\b[a-z]\w*\b", v)}
                program = f"Symbols {','.join(sorted(names) or ['x'])};\n" + "".join(f"Local {k} = {v};\n" for k, v in task["printed"].items()) + "Print;\n.end\n"
            if kind == "speaks of the guide":
                reasoning = "The guide says that a module ends with .sort."
            text = f"```form\n{program}```"
            if kind == "cut off":
                text, finish = "", "length"
        self.send({"choices": [{"message": {"content": text, "reasoning": reasoning}, "finish_reason": finish}], "usage": {"completion_tokens": 100}})


def start():
    """The address of a running stand-in."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}"
