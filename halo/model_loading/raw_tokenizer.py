"""The tokenizer of a raw-text bake, read from the model's own files without building the Hugging Face object.

The text path needs the ``tokenizers`` backend, the end-of-text id, the vocabulary size and a way to encode the
equivalence probes. For a tokenizer class in ``VERIFIED_CLASSES`` all four come from tokenizer.json and
tokenizer_config.json, not ``AutoTokenizer.from_pretrained`` (0.9 to 5.4 s). Any other attribute loads the full one."""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any

import tokenizers

# Classes whose ``__call__(add_special_tokens=False)`` gave the backend's ids on 3,000 FineWeb-Edu texts and the probe
# texts (gpt-oss-20b, Gemma 4 26B-A4B, Mistral Small 4; the vocabulary size and the end-of-text id matched too).
VERIFIED_CLASSES = frozenset({"PreTrainedTokenizerFast", "TokenizersBackend", "GemmaTokenizer"})


# tokenizer.json files (sha256 of their bytes, checked at run time) for which gigatoken's ids were checked equal to the
# Hugging Face tokenizer's: batch digests of the 100,000-document FineWeb-Edu bake equal to the Hugging Face path's
# through compare.py (halo:hopper-1.3.1, 10 December 2026), the end-of-text id and the vocabulary size equal. For these
# the tokenizers backend is not loaded and the equivalence probes are skipped. No outputs are stored.
VERIFIED_FILES = {
    "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3": "openai/gpt-oss-20b",
    "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f": "google/gemma-4-26B-A4B-it",
    "2ba5b3330fd84d5376fcca797cfb3b42eee6241ce23e3271e6fb2a115a8751bd": "mistralai/Mistral-Small-4-119B-2603",
}


def _token_text(value: Any) -> str | None:
    value = value.get("content") if isinstance(value, dict) else value
    return value if isinstance(value, str) and value else None


def _read_json(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as source:
            data = json.load(source)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


class RawTokenizer:
    """``backend_tokenizer``, ``eos_token_id``, ``len`` and ``__call__`` from the files; the rest from the full
    tokenizer, loaded on first use by ``load_full``."""

    def __init__(self, directory: str, backend: tokenizers.Tokenizer | None, eos_token: str, load_full):
        self._directory = directory
        self._eos_token = eos_token
        self._load_full = load_full
        self._full = None
        self.name_or_path = directory
        # A verified file has no backend loaded: the encoder's own vocabulary size and the id it gives the
        # end-of-text token stand in (``bind_encoder``), and ``verified`` tells the caller to skip the probes.
        self.verified = backend is None
        self._vocab_size = None
        if backend is None:
            self.backend_tokenizer = object()
            self.eos_token_id = None
            self.all_special_tokens = []
        else:
            self.backend_tokenizer = backend
            self.eos_token_id = backend.token_to_id(eos_token)
            self.all_special_tokens = [
                token.content for _, token in sorted(backend.get_added_tokens_decoder().items()) if token.special
            ]

    def bind_encoder(self, encoder) -> bool:
        """For a verified file: the vocabulary size and the end-of-text id from ``encoder``; False if the token is not
        one id."""
        ids = [int(i) for i in encoder.encode_batch([self._eos_token], parallel=False)[0]]
        if len(ids) != 1:
            return False
        self.eos_token_id, self._vocab_size = ids[0], int(encoder.vocab_size)
        return True

    @classmethod
    def for_directory(cls, directory: str, load_full, trust_remote_code: bool = False) -> RawTokenizer | None:
        """The shim for the model in ``directory``, or None where its class is not verified or its files disagree."""
        if trust_remote_code:
            return None
        settings = _read_json(os.path.join(directory, "tokenizer_config.json"))
        if settings is None or settings.get("tokenizer_class") not in VERIFIED_CLASSES:
            return None
        eos = _token_text(settings.get("eos_token"))
        mapped = os.path.join(directory, "special_tokens_map.json")
        if os.path.isfile(mapped):
            other = _read_json(mapped)
            if other is None or (other.get("eos_token") is not None and _token_text(other.get("eos_token")) != eos):
                return None
        if eos is None or not os.path.isfile(os.path.join(directory, "tokenizer.json")):
            return None
        try:
            with open(os.path.join(directory, "tokenizer.json"), "rb") as source:
                digest = hashlib.sha256(source.read()).hexdigest()
            backend = (
                None
                if digest in VERIFIED_FILES
                else tokenizers.Tokenizer.from_file(os.path.join(directory, "tokenizer.json"))
            )
        except Exception:
            return None
        shim = cls(directory, backend, eos, load_full)
        if backend is None:
            return shim
        return shim if shim.eos_token_id is not None else None

    def full(self):
        if self._full is None:
            self._full = self._load_full()
        return self._full

    def __len__(self) -> int:
        if self.verified:
            return self._vocab_size if self._vocab_size is not None else len(self.full())
        return self.backend_tokenizer.get_vocab_size(with_added_tokens=True)

    def __call__(self, text, add_special_tokens: bool = True, **kwargs):
        if self.verified or kwargs or add_special_tokens or not isinstance(text, str):
            return self.full()(text, add_special_tokens=add_special_tokens, **kwargs)
        return {"input_ids": self.backend_tokenizer.encode(text, add_special_tokens=False).ids}

    def __getattr__(self, name: str):
        if name.startswith("_") or name == "verified":
            raise AttributeError(name)
        return getattr(self.full(), name)

    def __setattr__(self, name: str, value) -> None:
        if name in (
            "_directory",
            "backend_tokenizer",
            "_eos_token",
            "_load_full",
            "_full",
            "name_or_path",
            "eos_token_id",
            "all_special_tokens",
            "verified",
            "_vocab_size",
        ):
            object.__setattr__(self, name, value)
        else:
            setattr(self.full(), name, value)
