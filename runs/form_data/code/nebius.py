"""Ask models on Nebius Token Factory, and never let the total pass the spending limit.

Every request writes its worst possible cost to the ledger before it is sent, and its real cost afterwards. A request without
a second line counts in full, so a crash or a kill cannot hide spending. All runs share one ledger.
"""
import asyncio, json, os, time, uuid
from pathlib import Path
from urllib.parse import urlparse

import aiohttp

SERVER = "https://api.tokenfactory.nebius.com"
KEY_FILE, KEY_NAME = Path.home() / ".config/halo_contest/keys.env", "NEBIUS_API_KEY"
# Dollars per token, input and output, from Nebius's own model list (GET /v1/models?verbose=true) on 8 December 2026. Cached input is cheaper there; it is counted at full price here.
PRICES = {"deepseek-ai/DeepSeek-V4.1-Flash-1017": (0.30e-6, 1.20e-6), "zai-org/GLM-5.3-Flash": (0.15e-6, 0.50e-6), "zai-org/GLM-5.4": (1.40e-6, 4.40e-6)}


class Stopped(Exception):
    """A reason to end the whole run: the spending limit, a refused key or request, another model or a changed price."""


def read_key():
    for line in KEY_FILE.read_text().splitlines():
        name, _, value = line.strip().removeprefix("export ").partition("=")
        if name == KEY_NAME and value:
            return value.strip().strip("'\"")
    raise SystemExit(f"{KEY_NAME} is not in {KEY_FILE}")


def spent_in(ledger):
    """The total of a ledger: the real cost of every finished request and the worst cost of every other one."""
    costs = {}
    for line in ledger.read_text().splitlines() if ledger.exists() else []:
        row = json.loads(line)
        costs[row["request"]] = row["dollars"]
    return sum(costs.values())


class Nebius:
    def __init__(self, session, server, ledger, limit):
        local = urlparse(server).hostname == "127.0.0.1"
        if not local and server != SERVER:
            raise SystemExit(f"the key is only sent to {SERVER}")
        self.session, self.server, self.ledger, self.limit = session, server, ledger, limit
        self.key = "made-up-key" if local else read_key()
        self.spent, self.reserved, self.stopped, self.changed = spent_in(ledger), 0.0, None, asyncio.Condition()
        self.file = open(ledger, "a")

    def safe(self, text):
        return str(text).replace(self.key, "***")

    def stop(self, reason):
        self.stopped = self.stopped or reason
        raise Stopped(reason)

    def write(self, request, dollars, **more):
        self.file.write(json.dumps({"request": request, "dollars": dollars, **more}) + "\n")
        self.file.flush()
        os.fsync(self.file.fileno())

    async def check_prices(self):
        """Refuse to start when a model is gone or costs more than the price in this file."""
        async with self.session.get(f"{self.server}/v1/models?verbose=true", headers=self.headers()) as reply:
            listed = {m["id"]: m.get("pricing") or {} for m in (await reply.json()).get("data", [])}
        for model, (prompt, completion) in PRICES.items():
            now = listed.get(model)
            if not now or float(now["prompt"]) > prompt * 1.0001 or float(now["completion"]) > completion * 1.0001 or float(now.get("request") or 0):
                self.stop(f"PRICE CHANGED for {model}: {now}")

    def headers(self):
        return {"Authorization": f"Bearer {self.key}"}

    async def set_aside(self, worst):
        """Wait until running requests leave room for `worst`. Stop when nothing runs and it still does not fit."""
        async with self.changed:
            while not self.stopped and self.spent + self.reserved + worst > self.limit:
                if self.reserved < 1e-12:
                    self.stop(f"SPENDING LIMIT: ${self.spent:.3f} spent, the next request could cost ${worst:.3f}, limit ${self.limit:.2f}")
                await self.changed.wait()
            if self.stopped:
                raise Stopped(self.stopped)
            self.reserved += worst

    async def settle(self, request, worst, dollars, **more):
        self.write(request, dollars, **more)
        async with self.changed:
            self.reserved -= worst
            self.spent += dollars
            self.changed.notify_all()

    async def ask(self, model, messages, max_tokens, temperature, save):
        """Call `save` with one reply and return what it returns. It runs before the cost is settled, so a paid reply is never lost."""
        prompt_price, completion_price = PRICES[model]
        size = sum(len(m["content"].encode()) for m in messages)  # a token is at least one byte
        worst = (size + 500) * prompt_price + max_tokens * completion_price
        body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        problem = ""
        for attempt in range(5):
            await self.set_aside(worst)
            request, dollars, more, problem, started = uuid.uuid4().hex, worst, {"model": model}, "", time.monotonic()
            self.write(request, worst, model=model, state="sent")
            try:
                async with self.session.post(f"{self.server}/v1/chat/completions", json=body, headers=self.headers(), allow_redirects=False) as reply:
                    status, text = reply.status, await reply.text()
                try:
                    answer = json.loads(text)
                except ValueError:
                    answer = {}
                usage, choices = answer.get("usage"), answer.get("choices") or []
                if usage:
                    dollars = usage["prompt_tokens"] * prompt_price + usage["completion_tokens"] * completion_price
                    more |= {"prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"], "state": "answered"}
                elif status in (400, 401, 402, 403, 404, 408, 422, 429, 502, 503):
                    dollars = 0.0
                if status in (400, 401, 402, 403, 404, 422):
                    self.stop(self.safe(f"status {status} for {model}: {text[:300]}"))
                if status == 200 and choices and usage:
                    if answer.get("model") != model:
                        self.stop(f"WRONG MODEL: asked {model}, got {answer.get('model')}")
                    message = choices[0]["message"]
                    return save({"text": message.get("content") or "", "reasoning": message.get("reasoning_content") or message.get("reasoning") or "",
                                 "finish": choices[0].get("finish_reason"), "usage": usage, "dollars": dollars, "model": model})
                problem = self.safe(f"status {status}: {text[:200]}")
            except aiohttp.ClientConnectorError as error:
                dollars, problem = 0.0, type(error).__name__
            except (aiohttp.ClientError, asyncio.TimeoutError) as error:
                problem = type(error).__name__
            finally:
                if problem:
                    more |= {"problem": problem, "seconds": round(time.monotonic() - started, 1)}
                await self.settle(request, worst, dollars, **more)
            await asyncio.sleep(min(2 ** attempt, 20) if self.server == SERVER else 0.05)
        raise RuntimeError(problem)
