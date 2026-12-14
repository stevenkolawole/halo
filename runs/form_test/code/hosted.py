"""Send requests to one pinned provider behind OpenRouter, and stop before the spending limit is reached.

The key is read from OPENROUTER_API_KEY only. It is sent to the address in --server, never printed and never saved.
"""
import asyncio, json, os
from urllib.parse import urlparse

import aiohttp

ENDPOINT, PROVIDER = "parasail/fp4", "Parasail"
INPUT_PRICE, OUTPUT_PRICE = 0.03e-6, 0.15e-6  # dollars per token, from OpenRouter's public list on 7 December 2026
ROUTING = {"only": [ENDPOINT], "order": [ENDPOINT], "allow_fallbacks": False, "require_parameters": True, "quantizations": ["fp4"],
           "max_price": {"prompt": 0.03, "completion": 0.15}}
KEY_NAME = "OPENROUTER_API_KEY"


class StopHosted(Exception):
    """A reason to end the whole run: the spending limit, another provider, or a refused key."""


class Hosted:
    def __init__(self, server, max_dollars, spent, record_charge):
        address = urlparse(server)
        local = address.hostname in ("127.0.0.1", "localhost")
        if not local and (address.scheme, address.hostname) != ("https", "openrouter.ai"):
            raise SystemExit("the key is only sent to https://openrouter.ai, or to this laptop in a test")
        self.key = os.environ.get(KEY_NAME, "")
        if not self.key:
            raise SystemExit(f"set {KEY_NAME} in the environment first")
        self.url, self.limit, self.spent, self.reserved = f"{server}/v1/chat/completions", max_dollars, spent, 0.0
        self.record_charge, self.stopped = record_charge, None

    def stop(self, reason):
        self.stopped = self.stopped or reason
        raise StopHosted(reason)

    def safe(self, text):
        return str(text).replace(self.key, "***")

    async def ask(self, session, request):
        """One reply, with its provider and its cost. Every try first sets its worst possible cost aside."""
        request = {k: v for k, v in request.items() if k != "reasoning_effort"} | {"reasoning": {"effort": request["reasoning_effort"]}, "provider": ROUTING}
        characters = sum(len(m["content"]) for m in request["messages"])
        worst = (characters + 500) * INPUT_PRICE + request["max_tokens"] * OUTPUT_PRICE  # a token is at least one character
        problem = ""
        for attempt in range(5):
            if self.stopped:
                raise StopHosted(self.stopped)
            if self.spent + self.reserved + worst > self.limit:
                self.stop(f"SPENDING LIMIT: ${self.spent:.3f} spent, ${self.reserved:.3f} set aside for running requests, limit ${self.limit:.2f}")
            self.reserved += worst
            charge = worst  # a request that may have run without telling us its cost counts in full
            try:
                async with session.post(self.url, json=request, headers={"Authorization": f"Bearer {self.key}"}, allow_redirects=False) as reply:
                    status, text = reply.status, await reply.text()
                try:
                    body = json.loads(text)
                except ValueError:
                    body = {}
                if status in (400, 401, 402, 403, 404):
                    charge = 0.0
                    self.stop(self.safe(f"status {status}: {text[:300]}"))
                choices = body.get("choices") or []
                if status == 200 and choices and body.get("usage"):
                    charge = self.cost(body["usage"])
                    if body.get("provider") != PROVIDER or "gpt-oss-20b" not in str(body.get("model")):
                        self.stop(f"WRONG PROVIDER OR MODEL: {body.get('provider')} {body.get('model')}")
                    if choices[0].get("finish_reason") in ("stop", "length"):
                        return body, charge
                elif status in (408, 429, 502, 503):
                    charge = 0.0
                problem = self.safe(f"status {status}: {text[:200]}")
            except (aiohttp.ClientError, asyncio.TimeoutError) as error:
                problem = type(error).__name__
                if isinstance(error, aiohttp.ClientConnectorError):
                    charge = 0.0
            finally:
                self.reserved -= worst
                self.spent += charge
                self.record_charge(charge)
            await asyncio.sleep(min(2 ** attempt, 20))
        raise RuntimeError(problem)

    @staticmethod
    def cost(usage):
        """The larger of the cost that OpenRouter reports and the list price without any discount."""
        return max(float(usage.get("cost") or 0), usage["prompt_tokens"] * INPUT_PRICE + usage["completion_tokens"] * OUTPUT_PRICE)
