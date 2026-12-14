"""A vLLM server on our own cards, and replies that are saved as they arrive. Nothing here can reach another machine or cost money."""
import asyncio, hashlib, json, os, statistics, subprocess, threading, time, urllib.request
from pathlib import Path

import aiohttp

# Halo's vLLM image turns vLLM's own gpt-oss parser off and brings this one. Plain vLLM has it built in.
PLUGIN = "/opt/gpt_oss_reasoning_parser.py"
GPT_OSS_PARSER = [*(["--reasoning-parser-plugin", PLUGIN] if os.path.exists(PLUGIN) else []), "--reasoning-parser", "openai_gptoss"]
# What each model needs: the flags of its server and the fixed part of its requests.
MODELS = {
    "gpt-oss-20b": {"path": "openai/gpt-oss-20b", "cards": 1, "flags": GPT_OSS_PARSER,
                    # Token 12606 opens the name of the built-in tool channel, whose calls the server drops from the reply.
                    "request": {"temperature": 1.0, "reasoning_effort": "medium", "max_tokens": 12288, "logit_bias": {"12606": -100}}},
    "gpt-oss-120b": {"path": "openai/gpt-oss-120b", "cards": 1, "flags": GPT_OSS_PARSER,
                     "request": {"temperature": 1.0, "reasoning_effort": "medium", "max_tokens": 12288, "logit_bias": {"12606": -100}}},
    "muse-glimmer-30b": {"path": None, "cards": 1, "flags": ["--reasoning-parser", "muse_glimmer", "--tool-call-parser", "muse_glimmer"],
                         "request": {"temperature": 1.0, "max_tokens": 16384}},
    # Ministral 3 8B Instruct (ft-mistral): no reasoning (the Reasoning-2512 release is another repo), so no reasoning parser and no tool parser
    # (no task here has tools; vLLM's is "mistral"). Served through config.json, as a Halo export of a trained arm is (it ships config.json alone):
    # --config-format, --load-format and --tokenizer-mode hf, so base and trained arms take the same route and Halo's hub jinja template.
    # That route applies no llama-4 query scale, so the window stays at the scale's start, 16,384 (Halo agent-docs rollout-servers.md,
    # "Dense mistral3 towers"). Temperature 0.15, Mistral's usual advice for its instruct models.
    "ministral-3-8b": {"path": "mistralai/Ministral-3-8B-Instruct-2512-BF16", "cards": 1, "max_len": 16384,
                       "flags": ["--config-format", "hf", "--load-format", "hf", "--tokenizer-mode", "hf", "--language-model-only"],
                       "request": {"temperature": 0.15, "max_tokens": 12288}},
    # Gemma 4 12B (ft-gemma): thinking on (the hub template defaults it off; Halo's RL template turns it on), parsed by vLLM's gemma4 parser into
    # reasoning_content; text model only (GPU.md). Sampling as the model card: temperature 1.0, top_p 0.95, top_k 64.
    "gemma-4-12b": {"path": "google/gemma-4-12B-it", "cards": 1, "flags": ["--reasoning-parser", "gemma4", "--language-model-only"],
                    "request": {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "max_tokens": 16384, "chat_template_kwargs": {"enable_thinking": True}}},
    # FORM copy: Gemma's cap is 16,384, Glimmer's cap (gpt-oss is scored at 12,288): 44 of 102 Gemma MiniZinc replies hit 12,288 (mfixgem_base).
    # The MiniZinc copy keeps 12,288 for mfixgem_base and takes 16,384 through mzn_eval.py's 16k jobs.
    "DeepSeek-V4-Flash": {"path": "deepseek-ai/DeepSeek-V4-Flash", "cards": 2, "parallel": ["--data-parallel-size", "2", "--enable-expert-parallel"], "flags": [],
                          "request": {"temperature": 1.0, "max_tokens": 4096}},
}


PAUSED, DRAIN_SECONDS = 75, 480  # the queue gives 15 minutes


class Paused(Exception):
    """The queue asked for the cards. Running requests may end, and no new one starts."""


async def finish(model, jobs, every=60, tell=None):
    """Run all coroutines. After a request to pause, the running ones get DRAIN_SECONDS and the rest is cancelled; saved replies stay."""
    jobs, since = [asyncio.ensure_future(j) for j in jobs], None
    while jobs:
        done, pending = await asyncio.wait(jobs, timeout=min(every, 5) if model.pausing() else every)
        for job in done:
            if not isinstance(job.exception(), Paused | None):
                raise job.exception()
        jobs = list(pending)
        if tell:
            tell()
        if model.pausing():
            since = since or time.monotonic()
            if time.monotonic() - since > DRAIN_SECONDS:
                for job in jobs:
                    job.cancel()
                await asyncio.gather(*jobs, return_exceptions=True)
                return


def leave_if_paused(model):
    if model.was_paused:
        print("PAUSED, the same command goes on from the saved replies", flush=True)
        raise SystemExit(PAUSED)


class LocalModel:
    """Starts the server on the cards in $CUDA_VISIBLE_DEVICES, or uses one that runs already (`server`, only on this machine)."""

    def __init__(self, name, out, path=None, cards=None, server=None, concurrency=256, length=32768, pause=None):
        self.name, self.settings, self.out, self.process = name, MODELS[name], Path(out), None
        if effort := os.environ.get("FORM_EFFORT"):  # low for the short tries of form_solve_low
            self.settings = self.settings | {"request": self.settings["request"] | {"reasoning_effort": effort}}
        if temperature := os.environ.get("FORM_TEMPERATURE"):  # sharpened sampling, the same as scaling the unembedding by 1/T in the weights (orchestrator ruling, 10 Dec)
            self.settings = self.settings | {"request": self.settings["request"] | {"temperature": float(temperature)}}
        if bias := os.environ.get("FORM_END_BIAS"):  # bet 83: extra logit on <|end|> (200007, ends the analysis channel), for gscore_<model>_endb<x>
            request = self.settings["request"]
            self.settings = self.settings | {"request": request | {"logit_bias": request.get("logit_bias", {}) | {"200007": float(bias)}}}
        if tokens := os.environ.get("FORM_MAX_TOKENS"):  # 11 Dec: DeepSeek-V4-Flash as a FORM solver needs more than its 4,096 judging cap
            self.settings = self.settings | {"request": self.settings["request"] | {"max_tokens": int(tokens)}}
        if tensor := int(os.environ.get("FORM_TENSOR_PARALLEL", "0")):  # gpt-oss-120b on A100 40 GB cards (sk-p4d) needs 2 or 4
            self.settings = self.settings | {"cards": tensor, "parallel": ["--tensor-parallel-size", str(tensor)]}
        self.path = path or self.settings["path"]
        if not self.path:
            raise SystemExit(f"give --path for {name}")
        if server and not server.startswith("http://127.0.0.1:"):
            raise SystemExit("only a server on this machine")
        self.server, self.concurrency = server or "http://127.0.0.1:8000", concurrency
        length = min(length, self.settings.get("max_len", length))  # ministral-3-8b: the llama-4 query scale's start
        self.out.mkdir(parents=True, exist_ok=True)
        self.pause, self.was_paused = Path(pause or "/out/pause"), False
        self.saved, self.tokens, self.watts = {}, 0, []
        path = self.out / "replies.jsonl"
        for line in path.read_text().splitlines() if path.exists() else []:
            row = json.loads(line)
            self.saved[tuple(row["key"])] = row
        self.file = path.open("a")
        if not server:
            copies = (cards or self.settings["cards"]) // self.settings["cards"]  # with FORM_TENSOR_PARALLEL one copy over its cards
            parallel = self.settings.get("parallel") or (["--data-parallel-size", str(copies)] if copies > 1 else [])
            small = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits", "-i", "0"], capture_output=True, text=True).stdout.split()[0] or 0) < 50000
            # A100 40 GB (sk-p4d, 10 Dec): at 0.92 and 1,024 sequences the sampler's warm-up (1,024 x 201k vocabulary x 4 B = 786 MiB) ran out of memory; the client still sends 1,024
            command = ["vllm", "serve", self.path, "--served-model-name", name, "--host", "127.0.0.1", "--port", "8000", "--max-model-len", str(length), "--max-num-seqs", str(min(concurrency, 256) if small else concurrency),
                       "--gpu-memory-utilization", "0.86" if small else "0.92", "--enable-prefix-caching", *parallel, *self.settings["flags"]]
            environment = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}  # GPU.md: vLLM workers die on uk-p5 with it
            environment["VLLM_ENGINE_READY_TIMEOUT_S"] = "2700"  # DeepSeek-V4-Flash loads and compiles its kernels for more than vLLM's 600 s
            self.log = (self.out / "server.log").open("a")
            self.process = subprocess.Popen(command, stdout=self.log, stderr=subprocess.STDOUT, env=environment, start_new_session=True)

    def wait(self, minutes=45):
        end = time.monotonic() + 60 * minutes
        while time.monotonic() < end:
            if self.process and self.process.poll() is not None:
                break
            if self.pausing():
                leave_if_paused(self)
            try:
                urllib.request.urlopen(f"{self.server}/health", timeout=5)
                if self.process:
                    threading.Thread(target=self.read_power, daemon=True).start()
                return
            except OSError:
                time.sleep(2)
        raise SystemExit(f"SERVER FAILED, see {self.out}/server.log")

    def pausing(self):
        self.was_paused = self.was_paused or self.pause.exists()
        return self.was_paused

    def read_power(self):
        query = ["nvidia-smi", "--query-gpu=power.draw,power.limit", "--format=csv,noheader,nounits"]
        if cards := os.environ.get("CUDA_VISIBLE_DEVICES"):
            query += ["-i", cards]
        while self.process and self.process.poll() is None:
            lines = subprocess.run(query, capture_output=True, text=True).stdout.splitlines()
            self.watts += [tuple(map(float, l.split(","))) for l in lines if l.count(",") == 1]
            time.sleep(5)

    def close(self):
        if self.process:
            try:
                os.killpg(self.process.pid, 15)
                self.process.wait(60)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, 9)

    async def ask(self, session, key, messages, follow_up=False, **more):
        """A saved reply, or a new one. A saved reply to another prompt ends the run, because the code has changed.
        With follow_up, the prompt holds what FORM printed for an earlier reply. FORM 5.0.2 does not always print the same errors for the same broken
        program (measured 9 December: 12 of 40 runs of one program of built_11_4355 ended at another line), so after a pause the rebuilt prompt can
        differ. Then the saved reply answered another message: it is asked again, and the new row replaces it, because the last row of a key wins."""
        body = self.settings["request"] | more | {"model": self.name, "messages": messages}
        prompt = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]
        if key in self.saved:
            if self.saved[key]["prompt"] == prompt:
                return self.saved[key]
            if not follow_up:
                raise SystemExit(f"PROMPT CHANGED for {key}: use another --out")
            print(f"ASKED AGAIN {key}: FORM printed another message for the earlier reply than before the pause", flush=True)
        if self.pausing():
            raise Paused
        body["seed"] = int(hashlib.sha256(repr(key).encode()).hexdigest()[:8], 16) % 2**31
        for attempt in range(5):
            try:
                async with session.post(f"{self.server}/v1/chat/completions", json=body) as reply:
                    answer = await reply.json(content_type=None)
                    if reply.status == 200:
                        break
                    problem = f"status {reply.status}: {str(answer)[:300]}"
                    if reply.status == 400:
                        raise RuntimeError(problem)
            except (aiohttp.ClientError, asyncio.TimeoutError, json.JSONDecodeError) as error:
                problem = repr(error)
            await asyncio.sleep(2 ** attempt)
        else:
            raise RuntimeError(f"no reply for {key}: {problem}")
        message, choice = answer["choices"][0]["message"], answer["choices"][0]
        reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
        if "--reasoning-parser-plugin" in self.settings["flags"]:
            reasoning = reasoning.removeprefix("analysis")  # the plugin leaves the channel's name in front
        text = message.get("content") or ""
        if not reasoning and "</think>" in text:  # no parser for this model: its thinking comes first in the content
            reasoning, text = text.split("</think>", 1)
        row = {"key": list(key), "prompt": prompt, "text": text, "reasoning": reasoning,
               "finish": choice["finish_reason"], "tokens": answer["usage"]["completion_tokens"], "at": round(time.time())}
        self.file.write(json.dumps(row) + "\n")
        self.file.flush()
        self.saved[key] = row
        self.tokens += row["tokens"]
        return row

    def speed(self, seconds):
        return {"new tokens": self.tokens, "seconds": round(seconds), "tokens per second": round(self.tokens / max(seconds, 1)),
                "watts per card": round(statistics.mean(w for w, _ in self.watts)) if self.watts else None, "limit": self.watts[0][1] if self.watts else None}


def session():
    return aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600), connector=aiohttp.TCPConnector(limit=0))


def read_tasks(path, part=None, first=None):
    """The tasks of a file. Part (i, n) is every n-th one from i on."""
    tasks = [json.loads(line) for line in Path(path).read_text().splitlines()]
    return tasks[int(part[0])::int(part[1])][:first] if part else tasks[:first]


def add_arguments(parser):
    parser.add_argument("--model", choices=MODELS, default="gpt-oss-20b")
    parser.add_argument("--path", help="the weights, when they are not the released ones")
    parser.add_argument("--cards", type=int, help="cards this job has; more than the model needs gives more copies")
    parser.add_argument("--server", help="a server that runs already on this machine")
    parser.add_argument("--pause", type=Path, default=Path("/out/pause"), help="when this file appears, save and leave with code 75")
    parser.add_argument("--concurrency", type=int, default=256)
    parser.add_argument("--out", type=Path, required=True)
