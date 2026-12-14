"""A stand-in for the model server, for the laptop test: made-up answers of eight kinds, chosen by the task and the draw."""
import asyncio, json, sys, zlib
from pathlib import Path
from aiohttp import web

tasks = {t["instruction"]: t for l in (Path(__file__).resolve().parent.parent / "tasks.jsonl").read_text().splitlines() for t in [json.loads(l)]}
KINDS = ("right", "right", "right", "broken then right", "broken twice", "endless loop", "cut off", "wrong value", "no block", "shell", "server error")
mode, count = sys.argv[2] if len(sys.argv) > 2 else "mixed", {}
failures = {}


async def chat(request):
    body = await request.json()
    if "provider" in body:  # the hosted path
        assert request.headers["Authorization"] == "Bearer made-up-key" and body["provider"]["allow_fallbacks"] is False and body["reasoning"] == {"effort": "medium"}
    messages = body["messages"]
    user = next(m["content"] for m in messages if m["role"] == "user")
    task = tasks[user.split("Task: ", 1)[1]]
    retry = messages[-1]["content"].startswith("FORM did not accept")
    kind = KINDS[zlib.crc32(f"{task['id']}{body['seed']}".encode()) % len(KINDS)] if mode == "mixed" and not retry else "right"
    if mode == "mixed" and sum(count.values()) < 28:
        kind = "right"
    if mode == "garbage":
        kind = "no block"
    if retry and mode == "mixed" and zlib.crc32(task["id"].encode()) % 3 == 0:
        kind = "broken twice"
    count[kind] = count.get(kind, 0) + 1
    await asyncio.sleep(0.05 + (body["seed"] % 100) / 100)
    failures[(task["id"], body["seed"])] = failures.get((task["id"], body["seed"]), 0) + 1
    if kind == "server error" and failures[(task["id"], body["seed"])] <= 4:  # more than the 3 tries of one round
        return web.json_response({"error": "made up"}, status=500)
    program = {"endless loop": "#do i = 1,1\n#redefine i \"0\"\n#enddo\n.end\n", "shell": "#system id\n" + task["reference"],
               "wrong value": "Symbols x;\nLocal F = x;\nPrint;\n.end\n"}.get(kind, task["reference"])
    if kind.startswith("broken"):
        program = task["reference"].replace(";", "", 1)
    text = {"no block": "I cannot do this.", "cut off": None}.get(kind, f"Here it is.\n```form\n{program}\n```")
    return web.json_response({"choices": [{"message": {"role": "assistant", "content": text, "reasoning": "made up"},
                              "finish_reason": "length" if kind == "cut off" else "stop"}], "usage": {"completion_tokens": 3000, "prompt_tokens": 5400, "cost": 0.0006}, "id": "gen-x", "model": "openai/gpt-oss-20b",
                              "provider": "Other" if mode == "switch" and sum(count.values()) > 40 else "Parasail", "seen": sorted(body)})


async def health(request):
    return web.json_response({})


async def show_count(request):
    return web.json_response(count)


app = web.Application(client_max_size=2**26)
app.router.add_post("/v1/chat/completions", chat)
app.router.add_get("/health", health)
app.router.add_get("/count", show_count)
web.run_app(app, host="127.0.0.1", port=int(sys.argv[1]), print=None)
