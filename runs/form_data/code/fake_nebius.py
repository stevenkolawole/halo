"""A stand-in for Nebius with made-up replies, for the rehearsal only. Usage: fake_nebius.py <port> [mixed | garbage]"""
import asyncio, collections, hashlib, json, random, re, sys
from aiohttp import web
from nebius import PRICES
from slots import FORM_TEST

mode = sys.argv[2]
KINDS = ["good", "good", "good", "twin", "broken then good", "good", "cheap solver wrong", "always broken", "both solvers wrong", "good", "exact public copy", "renamed public copy",
         "too simple", "written in", "cut off", "no format", "busy", "server error", "good", "good", "lost connection", "solver error then good", "good", "good", "unnamed"]
public = [json.loads(l) for l in (FORM_TEST / "tasks.jsonl").read_text().splitlines()]
public = [t for t in public if t["set"] == "short" and len(t["printed"]) == 1 and len(next(iter(t["printed"].values()))) > 12 and not re.search(r"[A-Za-z]", re.sub(r"\b[a-zA-Z]\b", "", next(iter(t["printed"].values()))))
          and next(iter(t["printed"])) in re.findall(r"\w+", t["instruction"])][:40]
made, kind_of, answered, calls = {}, {}, collections.Counter(), collections.Counter()


def new_task(n, kind):
    if "public copy" in kind:
        t = public[n % len(public)]
        statement = t["instruction"]
        return (re.sub(r"\d+", lambda m: str(int(m.group()) + 1), statement) if kind[0] == "r" else statement), t["reference"]
    n -= kind == "twin"  # the task of the slot before, again
    rng = random.Random(n)
    filler = " ".join("".join(rng.choices("abcdefghijklmnop", k=6)) for _ in range(40))
    statement = f"{filler}. Give F{n}, the power {n % 3 + 3} of x+{n + 2}*y, with y^2 = {n + 5}*z."
    return statement, f"Symbols x,y,z;\nLocal F{n} = (x+{n + 2}*y)^{n % 3 + 3};\nid y^2 = {n + 5}*z;\nPrint;\n.end"


async def chat(request):
    assert request.headers["Authorization"] == "Bearer made-up-key"
    body = await request.json()
    key, messages = hashlib.sha256(json.dumps([body["model"], body["messages"]]).encode()).hexdigest(), body["messages"]
    calls[key] += 1
    await asyncio.sleep(0.15)
    writes, retry, finish = messages[1]["content"].startswith("Invent"), len(messages) > 2, "stop"
    if mode == "garbage":
        text = "I cannot help with that."
    elif writes:
        first = hashlib.sha256(json.dumps(messages[:2]).encode()).hexdigest()
        n, kind = kind_of.setdefault(first, (len(kind_of), KINDS[len(kind_of) % len(KINDS)]))
        if (kind == "busy" and calls[key] <= 2) or (kind == "server error" and calls[key] <= 2):
            return web.json_response({"error": "made up"}, status=429 if kind == "busy" else 500)
        if kind == "lost connection" and calls[key] == 1:
            request.transport.close()
            return web.Response()
        statement, program = new_task(n, kind)
        made[statement] = (program, kind)
        if kind == "always broken" or (kind == "broken then good" and not retry):
            program = program.replace(";", "", 1)
        if kind == "too simple":
            program = f"Symbol x;\nLocal F{n} = x-x;\nPrint;\n.end"
        if kind == "written in":
            program = f"Symbols x,y,z;\nLocal F{n} = x^3+7*x*y+z^2;\nPrint;\n.end"
        if kind == "unnamed" and not retry:
            program = program.replace(f"F{n}", "Other")
        text = f"Some words.\n<task>\n{statement}\n</task>\n<program>\n{program}\n</program>"
        if kind == "no format":
            text = "Here is a nice exercise."
        if kind == "cut off":
            text, finish = "<task>\nstart", "length"
    else:
        program, kind = made[messages[1]["content"].split("\n\nTask: ", 1)[1]]
        cheap = "Flash" in body["model"]
        if kind == "both solvers wrong" or (kind == "cheap solver wrong" and cheap):
            program = program.replace("x+", "2*x+", 1)
        if kind == "solver error then good" and not retry:
            program = program.replace(";", "", 1)
        text = f"```form\n{program}\n```"
    answered[key] += 1
    return web.json_response({"id": "made-up", "model": body["model"], "choices": [{"message": {"role": "assistant", "content": text, "reasoning_content": "made up"}, "finish_reason": finish}],
                              "usage": {"prompt_tokens": 7000, "completion_tokens": 4000, "total_tokens": 11000}})


async def models(request):
    return web.json_response({"data": [{"id": m, "pricing": {"prompt": str(a), "completion": str(b), "request": "0"}} for m, (a, b) in PRICES.items()]})


async def seen(request):
    return web.json_response({"answered": sum(answered.values()), "different": len(answered), "kinds": collections.Counter(k for _, k in kind_of.values())})


app = web.Application(client_max_size=2**26)
app.router.add_post("/v1/chat/completions", chat)
app.router.add_get("/v1/models", models)
app.router.add_get("/seen", seen)
web.run_app(app, host="127.0.0.1", port=int(sys.argv[1]), print=None)
