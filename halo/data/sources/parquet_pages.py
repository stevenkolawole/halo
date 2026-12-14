"""Page headers of one Parquet column chunk, read from the file's bytes with a minimal Thrift compact-protocol reader."""

from __future__ import annotations


def _varint(buf, pos: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = int(buf[pos])
        pos += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, pos
        shift += 7


def _zigzag(value: int) -> int:
    return (value >> 1) ^ -(value & 1)


def _skip(buf, pos: int, kind: int) -> int:
    if kind in (1, 2):  # a boolean is carried by the field type
        return pos
    if kind == 3:
        return pos + 1
    if kind in (4, 5, 6):
        return _varint(buf, pos)[1]
    if kind == 7:
        return pos + 8
    if kind == 8:
        size, pos = _varint(buf, pos)
        return pos + size
    if kind in (9, 10):
        head = int(buf[pos])
        pos += 1
        count, element = head >> 4, head & 0x0F
        if count == 15:
            count, pos = _varint(buf, pos)
        for _ in range(count):
            pos = _skip(buf, pos, element)
        return pos
    if kind == 12:
        return _read_struct(buf, pos, {})[1]
    raise ValueError(f"unsupported Thrift type {kind}")


def _read_struct(buf, pos: int, wanted: dict[int, str]) -> tuple[dict, int]:
    """The integer fields named in ``wanted`` (id -> name) and sub-structs named 'struct:<name>' of the struct at ``pos``."""
    out, field = {}, 0
    while True:
        head = int(buf[pos])
        pos += 1
        if head == 0:
            return out, pos
        kind, delta = head & 0x0F, head >> 4
        if delta:
            field += delta
        else:
            raw, pos = _varint(buf, pos)
            field = _zigzag(raw)
        name = wanted.get(field)
        if name is not None and name.startswith("struct:") and kind == 12:
            out[name[7:]], pos = _read_struct(buf, pos, _INNER[name[7:]])
        elif name is not None and kind in (4, 5, 6):
            raw, pos = _varint(buf, pos)
            out[name] = _zigzag(raw)
        else:
            pos = _skip(buf, pos, kind)


_INNER = {
    "data": {1: "num_values", 2: "encoding", 3: "def_encoding", 4: "rep_encoding"},
    "dictionary": {1: "num_values", 2: "encoding"},
}
_PAGE = {
    1: "type",
    2: "uncompressed",
    3: "compressed",
    5: "struct:data",
    7: "struct:dictionary",
}


def page_headers(buf, start: int, end: int) -> list[dict]:
    """Each page of the chunk ``buf[start:end]``: type (0 data, 2 dictionary), sizes, ``body`` offset and the page's
    own header fields. Data page version 2 (type 3) is returned as is, for the caller to decline."""
    pages, pos = [], start
    while pos < end:
        header, body = _read_struct(buf, pos, _PAGE)
        header["body"] = body
        pages.append(header)
        pos = body + header["compressed"]
    return pages


# ---- Decoding the pages of large string columns side by side --------------------------------------------------------

import struct  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

_PLAIN, _PLAIN_DICTIONARY, _RLE, _RLE_DICTIONARY = 0, 2, 3, 8
_MIN_COLUMN_BYTES = 8 << 20


class _Unsupported(Exception):
    """A page this decoder does not read; the caller falls back to pyarrow."""


def _hybrid(buf, pos: int, end: int, width: int, count: int) -> np.ndarray:
    """``count`` values of an RLE / bit-packed hybrid run sequence of bit ``width`` in ``buf[pos:end]``."""
    out, have = [], 0
    while have < count:
        if pos >= end:
            raise _Unsupported("hybrid data ends early")
        head, pos = _varint(buf, pos)
        if head & 1:
            groups = head >> 1
            size = groups * width
            bits = np.unpackbits(np.frombuffer(buf, np.uint8, size, pos), bitorder="little")
            pos += size
            values = bits[: groups * 8 * width].reshape(-1, width) if width else np.zeros((groups * 8, 0), np.uint8)
            weights = 1 << np.arange(width, dtype=np.int64)
            out.append(values.astype(np.int64) @ weights if width else np.zeros(groups * 8, np.int64))
            have += groups * 8
        else:
            run = head >> 1
            nbytes = (width + 7) // 8
            value = int.from_bytes(bytes(buf[pos : pos + nbytes]), "little")
            pos += nbytes
            out.append(np.full(run, value, dtype=np.int64))
            have += run
    return np.concatenate(out)[:count]


def _plain_values(page, count: int) -> tuple[np.ndarray, np.ndarray]:
    """``(starts, lengths)`` of ``count`` PLAIN byte arrays (a 4-byte length, then the bytes) in ``page``."""
    starts, lengths, pos = np.empty(count, np.int64), np.empty(count, np.int64), 0
    view = memoryview(page)
    unpack = struct.Struct("<I").unpack_from
    for index in range(count):
        size = unpack(view, pos)[0]
        starts[index], lengths[index] = pos + 4, size
        pos += 4 + size
    return starts, lengths


def _column_pages(data: np.ndarray, chunk, codec: pa.Codec, optional: bool):
    """Decoded pages of one column chunk: a list of ``(page_bytes, starts, lengths)`` per data page (dictionary values
    resolved), decompressed on the calling thread; raises ``_Unsupported`` for anything but v1 data pages that are
    PLAIN or dictionary-encoded, with no nulls."""
    first = chunk.dictionary_page_offset or chunk.data_page_offset
    pages = page_headers(data, first, first + chunk.total_compressed_size)
    dictionary = None
    result = {}
    for head in pages:
        if head["type"] == 0 and head["data"]["encoding"] == _PLAIN:
            continue  # decoded side by side by the caller
        raw = data[head["body"] : head["body"] + head["compressed"]]
        body = raw if codec is None else np.frombuffer(codec.decompress(raw, head["uncompressed"]), np.uint8)
        if head["type"] == 2:
            if head["dictionary"]["encoding"] not in (_PLAIN, _PLAIN_DICTIONARY):
                raise _Unsupported("dictionary encoding")
            count = head["dictionary"]["num_values"]
            dictionary = (body, *_plain_values(body, count))
            continue
        if head["type"] != 0:
            raise _Unsupported("data page v2")
        info = head["data"]
        pos, count = 0, info["num_values"]
        if optional:
            size = int.from_bytes(bytes(body[:4]), "little")
            if not _hybrid(body, 4, 4 + size, 1, count).all():
                raise _Unsupported("nulls")
            pos = 4 + size
        if info["encoding"] in (_PLAIN_DICTIONARY, _RLE_DICTIONARY) and dictionary is not None:
            width = int(body[pos])
            ids = _hybrid(body, pos + 1, len(body), width, count)
            result[head["body"]] = (dictionary[0], dictionary[1][ids], dictionary[2][ids])
        else:
            raise _Unsupported("data encoding")
    return result


def _decode_string_chunk(path: str, chunk, codec_name: str, optional: bool, threads: int, issued=None) -> pa.Array:
    """One string column chunk as an Arrow array; the compressed pages are decoded on ``threads`` threads (the codec
    and the copies release the GIL)."""
    codec = None if codec_name == "UNCOMPRESSED" else pa.Codec(codec_name.lower())
    data = np.memmap(path, dtype=np.uint8, mode="r")
    first = chunk.dictionary_page_offset or chunk.data_page_offset
    pages = page_headers(data, first, first + chunk.total_compressed_size)
    jobs = [(i, h) for i, h in enumerate(pages)]
    # Dictionary-encoded data pages need the dictionary page: decode those serially, the PLAIN pages side by side.
    plain = [h for h in pages if h["type"] == 0 and h["data"]["encoding"] == _PLAIN]
    others = [h for h in pages if h not in plain]
    del jobs

    counter = [0]
    pending = len(plain)

    def work(head):
        raw = data[head["body"] : head["body"] + head["compressed"]]
        if issued is not None:
            counter[0] += 1  # under the GIL
            if counter[0] == pending:
                issued.set()
        body = raw if codec is None else np.frombuffer(codec.decompress(raw, head["uncompressed"]), np.uint8)
        pos, count = 0, head["data"]["num_values"]
        if optional:
            size = int.from_bytes(bytes(body[:4]), "little")
            if not _hybrid(body, 4, 4 + size, 1, count).all():
                raise _Unsupported("nulls")
            pos = 4 + size
        starts, lengths = _plain_values(body[pos:], count)
        return body, starts + pos, lengths

    if any(h["type"] == 3 for h in pages):
        raise _Unsupported("data page v2")
    with ThreadPoolExecutor(threads) as pool:
        plain_parts = dict(zip(map(id, plain), pool.map(work, plain), strict=True))
    # The dictionary and the pages it serves, in file order, on this thread.
    serial = {}
    if others:
        by_offset = _column_pages(data, chunk, codec, optional)
        for head in others:
            if head["type"] == 0:
                serial[id(head)] = by_offset[head["body"]]
    parts = []
    for head in pages:
        if head["type"] == 2:
            continue
        parts.append(plain_parts[id(head)] if id(head) in plain_parts else serial[id(head)])
    lengths = np.concatenate([p[2] for p in parts])
    offsets = np.zeros(len(lengths) + 1, np.int64)
    np.cumsum(lengths, out=offsets[1:])
    if offsets[-1] >= 2**31:
        raise _Unsupported("column over 2 GiB")
    values = np.empty(int(offsets[-1]), np.uint8)
    bounds = np.cumsum([0] + [len(p[2]) for p in parts])

    def copy(index):
        body, starts, sizes = parts[index]
        out = values[offsets[bounds[index]] : offsets[bounds[index + 1]]]
        np.concatenate([body[s : s + n] for s, n in zip(starts.tolist(), sizes.tolist(), strict=True)], out=out)

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(copy, range(len(parts))))
    return pa.Array.from_buffers(
        pa.string(), len(lengths), [None, pa.py_buffer(offsets.astype(np.int32)), pa.py_buffer(values)]
    )


def read_parquet_pages(path: str, threads: int, issued=None) -> pa.Table | None:
    """``pq.read_table(path)`` where the file is one row group per chunk of snappy / zstd / uncompressed pages whose big
    string columns this decoder reads, those columns' pages side by side; None where it declines (the caller reads the
    file with pyarrow)."""
    try:
        file = pq.ParquetFile(path)
        schema = file.schema_arrow
        meta = file.metadata
        columns = {}
        for index in range(meta.num_columns):
            descriptor = file.schema.column(index)
            sizes = [meta.row_group(g).column(index).total_compressed_size for g in range(meta.num_row_groups)]
            if (
                sum(sizes) >= _MIN_COLUMN_BYTES
                and descriptor.physical_type == "BYTE_ARRAY"
                and pa.types.is_string(schema.field(index).type)
                and descriptor.max_repetition_level == 0
                and descriptor.max_definition_level <= 1
                and "." not in descriptor.path
            ):
                columns[index] = descriptor.max_definition_level == 1
        if not columns:
            return None
        arrays: dict[int, pa.ChunkedArray] = {}
        for index, optional in columns.items():
            chunks = []
            for group in range(meta.num_row_groups):
                chunk = meta.row_group(group).column(index)
                chunks.append(_decode_string_chunk(path, chunk, chunk.compression, optional, threads, issued))
            arrays[index] = pa.chunked_array(chunks, type=pa.string())
        rest = [i for i in range(meta.num_columns) if i not in arrays]
        loaded = file.read(columns=[schema.names[i] for i in rest]) if rest else None
        ordered = [arrays[i] if i in arrays else loaded.column(schema.names[i]) for i in range(meta.num_columns)]
        return pa.Table.from_arrays(ordered, schema=schema)
    except (_Unsupported, OSError, ValueError, KeyError, IndexError, struct.error):
        return None
