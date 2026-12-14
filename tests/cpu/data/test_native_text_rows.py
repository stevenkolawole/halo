"""A packed raw-text bake without the per-row map gives the map's rows: the native rows equal the text row map
followed by the rejected-row filter, and the in-memory BFD pack equals TRL's pack of each batch."""

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset

from halo.data.pipeline import coordinated_map
from halo.data.pipeline.coordinated_map import _pack_batches, _pack_bfd_rows
from halo.data.pipeline.coordinated_map import coordinated_map as run_map
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed import native_text_rows as native_module
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.native_text_rows import native_packed_rows, native_text_rows
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer

TEXTS = [
    "The quick brown fox.",
    "",
    None,
    " ",
    "Ünïcodé — “quotes” 🚀 and <|im_end|> inside the text",
    "def f(x):\n\treturn x * 2\n\n\n   ",
    "word " * 900,
]


def _ragged_table(lengths: np.ndarray, seed: int) -> pa.Table:
    offsets = np.zeros(len(lengths) + 1, dtype=np.int32)
    np.cumsum(lengths, out=offsets[1:])
    values = np.random.default_rng(seed).integers(0, 50_000, int(offsets[-1]))
    labels = np.random.default_rng(seed + 1).integers(-100, 50_000, int(offsets[-1]))
    return pa.table(
        {
            "input_ids": pa.ListArray.from_arrays(pa.array(offsets), pa.array(values)),
            "labels": pa.ListArray.from_arrays(pa.array(offsets), pa.array(labels)),
        }
    )


@pytest.mark.cpu
@pytest.mark.parametrize("seq_length", [16, 100, 4096])
@pytest.mark.parametrize("seed", range(4))
def test_bfd_rows_match_trl_pack_of_each_batch(seq_length: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    rows = int(rng.integers(1, 3_500))
    lengths = rng.integers(0, 3 * seq_length, rows)
    lengths[rng.random(rows) < 0.1] = 0  # empty rows, which the pack drops
    lengths[0] = 1
    table = _ragged_table(lengths, seed)
    starts = pa.table({"batch_start": list(range(0, rows, coordinated_map._PACK_BATCH_ROWS))})
    expected = _pack_batches(starts, Dataset(table).with_format("arrow"), seq_length, "bfd")
    assert _pack_bfd_rows(table, seq_length, threads=3).equals(expected)


@pytest.mark.cpu
def test_native_rows_match_the_map_and_filter() -> None:
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    config = PreprocessingConfig(
        model_name_or_path=QWEN3_0_6B, mode="text", pack_sequences=True, max_length=64, num_proc=1
    )
    dataset = Dataset.from_dict({"text": TEXTS})
    native = native_text_rows(dataset, tokenizer, config, "train")
    assert native is not None, "the native path did not apply to a packed text bake"
    process = build_text_row_processor(tokenizer, max_length=64, append_eos=True, truncate=False)
    mapped = run_map(dataset, process, desc="tokenizing", num_proc=1, remove_columns=["text"]).filter(is_valid_example)
    assert native["input_ids"] == mapped["input_ids"]


@pytest.mark.cpu
@pytest.mark.parametrize("append_eos", [True, False])
@pytest.mark.parametrize("max_length", [8, 64])
def test_native_packed_rows_match_the_pack_of_the_native_rows(tmp_path, append_eos: bool, max_length: int) -> None:
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    tokenizer.save_pretrained(tmp_path)
    config = PreprocessingConfig(
        model_name_or_path=str(tmp_path),
        mode="text",
        pack_sequences=True,
        max_length=max_length,
        append_eos=append_eos,
        num_proc=3,
    )
    texts = [*TEXTS, *(f"row {index} " * (index % 37) for index in range(2_500))]
    dataset = Dataset.from_dict({"text": texts})
    expected = coordinated_map.coordinated_pack(
        native_text_rows(dataset, tokenizer, config, "train"), seq_length=max_length, num_proc=3
    )
    packed = native_packed_rows(dataset, tokenizer, config, "train")
    assert packed is not None, "the fused path did not apply to a packed bfd text bake"
    assert packed.data.table.equals(expected.data.table)


@pytest.mark.cpu
def test_encoder_from_tokenizer_json_is_used_when_it_matches(tmp_path, monkeypatch) -> None:
    gigatoken = pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    tokenizer.save_pretrained(tmp_path)
    config = PreprocessingConfig(model_name_or_path=str(tmp_path), mode="text", pack_sequences=True, max_length=64)

    def refuse(_tokenizer):
        raise AssertionError("the encoder was built from the loaded tokenizer, not from tokenizer.json")

    monkeypatch.setattr(
        gigatoken, "Tokenizer", type("Tokenizer", (), {"__new__": refuse, "from_json": gigatoken.Tokenizer.from_json})
    )
    assert native_module._encoder_matching(tokenizer, config) is not None


@pytest.mark.cpu
def test_native_rows_refuse_an_unpacked_bake() -> None:
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    config = PreprocessingConfig(model_name_or_path=QWEN3_0_6B, mode="text", pack_sequences=False, max_length=64)
    assert native_text_rows(Dataset.from_dict({"text": TEXTS}), tokenizer, config, "train") is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
