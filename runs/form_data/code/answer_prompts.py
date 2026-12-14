"""gpt-oss-20b answers general prompts once each. The answers become replay rows, so that training on FORM does not take other abilities away.
A row is kept when the answer ended by itself, has reasoning and is at most 5,500 tokens long. Nothing judges whether it is right."""
import argparse, asyncio, json, time
from pathlib import Path

from local_model import LocalModel, add_arguments, finish, leave_if_paused, read_tasks, session

LONGEST = 5500


async def answer(args, model, prompts):
    free, rows = asyncio.Semaphore(args.concurrency), {}

    async def one(http, prompt):
        async with free:
            messages = [{"role": "user", "content": prompt["prompt"]}]
            reply = await model.ask(http, (prompt["id"],), messages)
            if reply["finish"] == "stop" and reply["reasoning"].strip() and reply["text"].strip() and reply["tokens"] <= LONGEST:
                rows[prompt["id"]] = {"id": prompt["id"], "kind": "replay", "tokens": reply["tokens"], "messages": [*messages, {"role": "assistant", "thinking": reply["reasoning"], "content": reply["text"]}]}
    async with session() as http:
        await finish(model, [one(http, p) for p in prompts])
    return [rows[p["id"]] for p in prompts if p["id"] in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    parser.add_argument("--prompts", type=Path, required=True)
    args = parser.parse_args()
    prompts = read_tasks(args.prompts)
    model = LocalModel(args.model, args.out, args.path, args.cards, args.server, args.concurrency, pause=args.pause)
    try:
        model.wait()
        started = time.monotonic()
        rows = asyncio.run(answer(args, model, prompts))
    finally:
        model.close()
    leave_if_paused(model)
    (args.out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (args.out / "report.json").write_text(json.dumps({"prompts": len(prompts), "rows": len(rows), "speed": model.speed(time.monotonic() - started)}))
    print(f"RESULT {len(rows)} of {len(prompts)} answers kept, {model.speed(time.monotonic() - started)}")


if __name__ == "__main__":
    main()
