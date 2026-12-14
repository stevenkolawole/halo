"""The raw-text bake's tokenizer read from the model's files equals the loaded Hugging Face tokenizer."""

import json

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import AutoTokenizer

from halo.model_loading.raw_tokenizer import RawTokenizer

_TEXTS = ["", "Plain text.", "  leading and\n\ntrailing\t ", "日本語 ü 😀", "x<|end|>y <|end|>", "a" * 500]


def _write_model(directory, tokenizer_class="PreTrainedTokenizerFast"):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(
        vocab_size=400, special_tokens=["<|end|>", "<|pad|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    tokenizer.train_from_iterator(["plain text with some words", "leading and trailing", "x y"] * 20, trainer)
    tokenizer.save(str(directory / "tokenizer.json"))
    (directory / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": tokenizer_class, "eos_token": "<|end|>", "pad_token": "<|pad|>"})
    )


def test_the_shim_gives_the_loaded_tokenizers_ids_length_and_eos(tmp_path):
    _write_model(tmp_path)
    loaded = AutoTokenizer.from_pretrained(str(tmp_path))
    shim = RawTokenizer.for_directory(str(tmp_path), lambda: loaded)
    assert shim is not None
    assert len(shim) == len(loaded)
    assert shim.eos_token_id == loaded.eos_token_id
    for text in _TEXTS:
        assert list(shim(text, add_special_tokens=False)["input_ids"]) == list(
            loaded(text, add_special_tokens=False)["input_ids"]
        )
    assert shim.full() is loaded


def test_an_unverified_class_or_remote_code_is_not_shimmed(tmp_path):
    _write_model(tmp_path, tokenizer_class="SomethingElse")
    assert RawTokenizer.for_directory(str(tmp_path), lambda: None) is None
    _write_model(tmp_path)
    assert RawTokenizer.for_directory(str(tmp_path), lambda: None, trust_remote_code=True) is None
    assert RawTokenizer.for_directory(str(tmp_path), lambda: None) is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
