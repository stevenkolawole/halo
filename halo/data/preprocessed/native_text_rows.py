"""Raw-text rows without the per-row map: one gigatoken call over the text column's Arrow buffers, the EOS and the
rejected-row filter applied on numpy arrays, and the rows kept in memory. Used only where it gives the map's rows:
a packed text-mode bake in a run of one process, a fast tokenizer whose gigatoken encoder matches ``__call__`` on Halo's
equivalence probes, and a string column. Anything else returns None and the caller maps as before."""

from __future__ import annotations

import functools
import logging
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset
from datasets.fingerprint import generate_random_fingerprint

from halo.data.pipeline.coordinated_map import build_packed_table, resolve_bfd_layout
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.env import env_flag
from halo.model_loading.raw_tokenizer import RawTokenizer
from halo.model_loading.tokenizer_backend import equivalence_probes
from halo.runtime.ranks import launcher_global_world_size

try:
    import awkward as ak
    import gigatoken
except ImportError:
    ak = gigatoken = None

logger = logging.getLogger(__name__)

# HALO_NATIVE_TEXT_ROWS=0 keeps the map.
_SWITCH = "HALO_NATIVE_TEXT_ROWS"
_PACK_BLOCK_ROWS = 1000

# Encoders built ahead of the bake (warm_native_encoder), by the id of the tokenizer they were checked against.
warmed_encoders: dict[int, tuple[object, object]] = {}


def _applies(tokenizer, config: PreprocessingConfig) -> bool:
    """The bake and tokenizer this path covers, before any data: a packed text bake in one process, fast tokenizer."""
    return (
        env_flag(_SWITCH, default=True)
        and gigatoken is not None
        and config.mode == "text"
        and config.pack_sequences
        and not config.train_on_completions_only
        and config.tokenizer_backend in ("hf", "gigatoken")
        and launcher_global_world_size() == 1
        and getattr(tokenizer, "backend_tokenizer", None) is not None
    )


def raw_tokenizer_for(config: PreprocessingConfig, load_full) -> RawTokenizer | None:
    """The tokenizer for a bake that only the native text path needs (``_applies`` without a tokenizer): read from the
    model's files in place of the Hugging Face load, or None where the bake or the tokenizer is not covered."""
    if not (
        env_flag(_SWITCH, default=True)
        and env_flag("HALO_RAW_TOKENIZER", default=True)
        and gigatoken is not None
        and config.mode == "text"
        and config.pack_sequences
        and config.packing_strategy == "bfd"
        and config.append_eos
        and not config.is_vlm
        and not config.train_on_completions_only
        and config.tokenizer_backend in ("hf", "gigatoken")
        and launcher_global_world_size() == 1
        and not (config.pad_token or config.eos_token or config.bos_token or config.chat_template)
    ):
        return None
    return RawTokenizer.for_directory(
        config.model_name_or_path, lambda: load_full(config), trust_remote_code=config.trust_remote_code
    )


def _is_text_column(dataset: Dataset, field: str) -> bool:
    if dataset._indices is not None or field not in dataset.column_names:
        return False
    kind = dataset.data.schema.field(field).type
    return pa.types.is_string(kind) or pa.types.is_large_string(kind)


def _gives_tokenizer_ids(encoder, tokenizer, probes: list[str]) -> bool:
    got = encoder.encode_batch(probes, parallel=False)
    for text, ids in zip(probes, got, strict=True):
        if list(tokenizer(text, add_special_tokens=False)["input_ids"]) != [int(i) for i in ids]:
            logger.info(f"gigatoken differs from the tokenizer on {text[:40]!r}")
            return False
    return True


def _encoder_matching(tokenizer, config: PreprocessingConfig):
    """gigatoken's encoder for ``tokenizer``, or None when it is not built or gives other ids than ``__call__`` on any
    probe (special-token strings in the text included). The model's tokenizer.json is parsed first, as it skips
    serializing the loaded tokenizer; the loaded tokenizer is the fallback when that encoder fails a probe."""
    tokenizer_json = os.path.join(config.model_name_or_path, "tokenizer.json")
    if isinstance(tokenizer, RawTokenizer) and tokenizer.verified:
        # A file whose hash is in ``VERIFIED_FILES``: no tokenizer to probe against.
        try:
            with open(tokenizer_json, "rb") as source:
                encoder = gigatoken.Tokenizer.from_json(source.read())
        except Exception as exc:
            logger.info(f"Native text rows off: gigatoken cannot build this tokenizer ({exc})")
            return None
        return encoder if tokenizer.bind_encoder(encoder) else None
    try:
        # The bake's texts are raw, never rendered through the chat template.
        probes = equivalence_probes(tokenizer, rendered_chat=False)
        if os.path.isfile(tokenizer_json):
            with open(tokenizer_json, "rb") as source:
                encoder = gigatoken.Tokenizer.from_json(source.read())
            if _gives_tokenizer_ids(encoder, tokenizer, probes):
                return encoder
        encoder = gigatoken.Tokenizer(tokenizer)
        if _gives_tokenizer_ids(encoder, tokenizer, probes):
            return encoder
    except Exception as exc:  # an unsupported tokenizer keeps the map
        logger.info(f"Native text rows off: gigatoken cannot build this tokenizer ({exc})")
        return None
    logger.info("Native text rows off: gigatoken does not give the tokenizer's ids")
    return None


def warm_native_encoder(tokenizer, config: PreprocessingConfig) -> None:
    """Build and check ``tokenizer``'s encoder now, while the input loads beside it, if the bake can use it."""
    if _applies(tokenizer, config):
        warmed_encoders[id(tokenizer)] = (tokenizer, _encoder_matching(tokenizer, config))


def _list_column(offsets: np.ndarray, values: np.ndarray) -> pa.Array:
    kind = pa.ListArray if offsets[-1] < 2**31 else pa.LargeListArray
    width = np.int32 if kind is pa.ListArray else np.int64
    return kind.from_arrays(pa.array(offsets.astype(width, copy=False)), pa.array(values))


def _row_chunks(rows: int, chunk: int = 4096) -> list[tuple[int, int]]:
    return [(start, min(start + chunk, rows)) for start in range(0, rows, chunk)]


def _place_ids(values, offsets, starts, ids, eos: int, bounds: tuple[int, int]) -> None:
    """Rows ``bounds`` of ``values``: each row's ids, then ``eos``. numpy releases the GIL, so chunks run on threads."""
    first, last = bounds
    out = values[offsets[first] : offsets[last]]
    ends = offsets[first + 1 : last + 1] - offsets[first] - 1
    slots = np.ones(out.size, dtype=bool)
    slots[ends] = False
    out[ends] = eos
    out[slots] = ids[starts[first] : starts[last]]


def _encoded_rows(dataset: Dataset, tokenizer, config: PreprocessingConfig):
    """``(starts, ids)`` of the non-empty texts of ``dataset``, encoded in one call, or None where this path does not
    apply. A null or empty text is the map's rejection."""
    if not _applies(tokenizer, config) or not _is_text_column(dataset, config.text_field):
        return None
    warmed, encoder = warmed_encoders.pop(id(tokenizer), (None, None))
    if warmed is not tokenizer:
        encoder = _encoder_matching(tokenizer, config)
    if encoder is None:
        return None
    texts = dataset.data.column(config.text_field).combine_chunks()
    # The map's rejection: a null or empty text. Texts with neither are encoded as they are, without a filtered copy.
    if texts.null_count or not len(texts) or pc.min(pc.binary_length(texts)).as_py() == 0:
        kept = pc.fill_null(pc.greater(pc.binary_length(texts), 0), False)
        texts = pc.filter(texts, kept)
    encoded = encoder.encode_batch(ak.from_arrow(texts.cast(pa.large_string())))
    return np.asarray(encoded.layout.offsets.data, dtype=np.int64), np.asarray(encoded.layout.content.data)


def _report_rows(dataset: Dataset, rows: int, split_name: str) -> None:
    report_rejected_rows(len(dataset), rows, f"tokenization of '{split_name}' (native text rows)")
    if len(dataset) and not rows:
        raise ValueError(
            f"Every example in the '{split_name}' split was dropped during tokenization ({len(dataset)} → 0). "
            "The usual cause is a wrong text_field."
        )


def native_text_rows(dataset: Dataset, tokenizer, config: PreprocessingConfig, split_name: str) -> Dataset | None:
    """The ``input_ids`` of the text row map followed by the rejected-row filter, for a packed bake (packing drops
    ``attention_mask``), or None where this path does not apply."""
    encoded = _encoded_rows(dataset, tokenizer, config)
    if encoded is None:
        return None
    starts, ids = encoded
    eos = tokenizer.eos_token_id if config.append_eos else None
    lengths = np.diff(starts) + (eos is not None)
    # The filter's rejection: a row left without ids.
    lengths = lengths[lengths > 0] if eos is None else lengths
    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    values = np.empty(int(offsets[-1]), dtype=np.int64)
    if eos is None:
        values[:] = ids
    else:
        with ThreadPoolExecutor(config.num_proc or 1) as pool:
            list(pool.map(functools.partial(_place_ids, values, offsets, starts, ids, eos), _row_chunks(len(lengths))))
    # A fingerprint of its own: datasets would otherwise hash every row to name the table.
    rows = Dataset(pa.table({"input_ids": _list_column(offsets, values)}), fingerprint=generate_random_fingerprint())
    _report_rows(dataset, len(rows), split_name)
    return rows


def _copy_packed_ids(out, ids, id_starts, id_counts, documents, ends, eos, first: int) -> None:
    """Packed documents from ``first`` on, a block of ``_PACK_BLOCK_ROWS``: each one's kept ids, then ``eos`` where the
    document keeps it, end to end into ``out`` (numpy's concatenate releases the GIL, so blocks run on threads)."""
    last = min(first + _PACK_BLOCK_ROWS, len(documents))
    tail = np.array([] if eos is None else [eos], dtype=out.dtype)
    parts = []
    for start, count, kept in zip(id_starts[first:last], id_counts[first:last], documents[first:last], strict=True):
        parts.append(ids[start : start + min(count, kept)])
        if kept > count:
            parts.append(tail)
    np.concatenate(parts, out=out[ends[first - 1] if first else 0 : ends[last - 1]], casting="unsafe")


def native_packed_rows(dataset: Dataset, tokenizer, config: PreprocessingConfig, split_name: str) -> Dataset | None:
    """The packed rows ``coordinated_pack`` gives under ``bfd`` for ``native_text_rows``' rows, with each id copied
    once from the encoder's output into its packed place; None where either path does not apply."""
    if config.packing_strategy != "bfd":
        return None
    encoded = _encoded_rows(dataset, tokenizer, config)
    if encoded is None:
        return None
    starts, ids = encoded
    eos = tokenizer.eos_token_id if config.append_eos else None
    counts = np.diff(starts)
    lengths = counts + (eos is not None)
    _report_rows(dataset, int(np.count_nonzero(lengths)), split_name)
    if not len(dataset):
        raise ValueError(f"Cannot pack the {split_name} split: it has no rows.")
    order, documents, bounds, offsets = resolve_bfd_layout(lengths, config.max_length)
    values = np.empty(int(offsets[-1]), dtype=np.int64)
    ends = np.cumsum(documents, dtype=np.int64).tolist()
    copy = functools.partial(
        _copy_packed_ids,
        values,
        ids,
        starts[order].tolist(),
        counts[order].tolist(),
        documents.tolist(),
        ends,
        eos,
    )
    with ThreadPoolExecutor(config.num_proc or 1) as pool:
        list(pool.map(copy, range(0, len(documents), _PACK_BLOCK_ROWS)))
    # The list type the unpacked rows would have had, which the pack keeps.
    kind = pa.ListArray if int(lengths.sum()) < 2**31 else pa.LargeListArray
    width = np.int32 if kind is pa.ListArray else np.int64
    input_ids = kind.from_arrays(pa.array(offsets.astype(width)), pa.array(values))
    table = build_packed_table({"input_ids": input_ids}, documents, bounds)
    # A fingerprint of its own: datasets would otherwise hash every row to name the table.
    return Dataset(table, fingerprint=generate_random_fingerprint())
