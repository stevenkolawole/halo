"""A pause can change a repair prompt, because FORM does not always print the same errors for the same broken program. Such a saved reply is asked again; a changed first prompt still stops."""
import asyncio, json

import pytest

import made_up_model
from local_model import LocalModel, session


def test_changed_follow_up_is_asked_again(tmp_path):
    server = made_up_model.start()
    (tmp_path / "replies.jsonl").write_text(json.dumps({"key": ["t", 0, 1], "prompt": "0" * 16, "text": "old", "reasoning": "r", "finish": "stop", "tokens": 1, "at": 0}) + "\n"
                                            + json.dumps({"key": ["t", 0, 0], "prompt": "0" * 16, "text": "old", "reasoning": "r", "finish": "stop", "tokens": 1, "at": 0}) + "\n")
    messages = [{"role": "user", "content": "Write a FORM program."}]

    async def ask(model, key, follow_up):
        async with session() as http:
            return await model.ask(http, key, messages, follow_up=follow_up)
    model = LocalModel("gpt-oss-20b", tmp_path, server=server, pause=tmp_path / "pause")
    new = asyncio.run(ask(model, ("t", 0, 1), True))
    assert new["text"] != "old" and new["prompt"] != "0" * 16
    with pytest.raises(SystemExit, match="PROMPT CHANGED"):
        asyncio.run(ask(model, ("t", 0, 0), False))
    model.file.close()
    again = LocalModel("gpt-oss-20b", tmp_path, server=server, pause=tmp_path / "pause")
    assert again.saved[("t", 0, 1)]["prompt"] == new["prompt"]
    assert asyncio.run(ask(again, ("t", 0, 1), True)) == again.saved[("t", 0, 1)]
