"""Documents of a shared-prompt pair row split into chunks for a layer-pipelined forward (D4 in the project notes).

A chunk holds whole documents, so attention never splits a document. A rejected document reads its pair's prompt in
the chosen document; that document sits in the same chunk or an earlier one, whose keys at the same layer exist when
the chunk runs. Chunks are filled longest pair first, each document to the least-loaded chunk it may join."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Document:
    pair: int
    chosen: bool
    tokens: torch.Tensor  # indices into the flattened [chosen rows ⧺ rejected rows], ``width`` wide
    prefix_pair: int | None  # the pair whose chosen document holds this document's prompt
    prefix_length: int


def pair_documents(lengths: list[list[int]], width: int) -> list[Document]:
    """The documents of :func:`halo.data.collators.smpo.share_pair_prompts`, in its order."""
    docs = []
    for pair, (prompt, chosen, rejected) in enumerate(lengths):
        shared = max(prompt - 1, 0)
        start_c, start_r = pair * width, (len(lengths) + pair) * width
        docs.append(Document(pair, True, torch.arange(start_c, start_c + chosen), None, 0))
        docs.append(Document(pair, False, torch.arange(start_r + shared, start_r + rejected), pair, shared))
    return docs


def split_documents(lengths: list[list[int]], width: int, chunks: int) -> list[list[Document]]:
    docs = pair_documents(lengths, width)
    load = [0] * chunks
    placed: dict[int, int] = {}
    out: list[list[Document]] = [[] for _ in range(chunks)]
    for doc in sorted(docs, key=lambda d: (-len(d.tokens), d.pair, not d.chosen)):
        if doc.chosen or doc.pair in placed:
            allowed = range(placed.get(doc.pair, 0) if not doc.chosen else 0, chunks)
        else:  # a rejected document before its chosen one: place the chosen one first
            chosen = next(d for d in docs if d.pair == doc.pair and d.chosen)
            target = min(range(chunks), key=lambda c: (load[c], c))
            out[target].append(chosen)
            load[target] += len(chosen.tokens)
            placed[chosen.pair] = target
            allowed = range(target, chunks)
        if doc.chosen and doc.pair in placed:
            continue
        target = min(allowed, key=lambda c: (load[c], c))
        out[target].append(doc)
        load[target] += len(doc.tokens)
        if doc.chosen:
            placed[doc.pair] = target
    return out


def layout_through(chunked: list[list[Document]], upto: int):
    """Tokens, document lengths and prefixes (as :func:`build_prefix_attention_plan` takes them) of chunks ``0..upto``
    in order, and the slice of the returned tokens that belongs to chunk ``upto``."""
    docs = [doc for index in range(upto + 1) for doc in chunked[index]]
    starts, offset = [], 0
    for doc in docs:
        starts.append(offset)
        offset += len(doc.tokens)
    chosen_start = {doc.pair: start for doc, start in zip(docs, starts, strict=True) if doc.chosen}
    prefixes = [(0, 0) if doc.chosen else (chosen_start[doc.prefix_pair], doc.prefix_length) for doc in docs]
    own_start = offset - sum(len(doc.tokens) for doc in chunked[upto])
    return torch.cat([doc.tokens for doc in docs]), [len(doc.tokens) for doc in docs], prefixes, slice(own_start, offset)



@dataclass(frozen=True)
class Piece:
    tokens: torch.Tensor
    prefix_runs: tuple[tuple[int, int], ...]  # (start, length) in the token stream of all chunks
    prompt_run: tuple[int, int] | None  # the chosen prompt a rejected document reads, on its first piece only


def cut_documents(lengths: list[list[int]], width: int, chunks: int) -> list[list[Piece]]:
    """The documents of :func:`pair_documents` laid end to end, each chosen one before its rejected one, and cut into
    ``chunks`` runs of equal token count (the last takes the remainder). A document cut at a chunk boundary continues
    in the next chunk, whose piece reads the earlier pieces as its prefix, after the chosen prompt for a rejected one.
    A chunk's pieces only read keys of that chunk or earlier ones, which exist when a layer-pipelined forward runs it."""
    docs = pair_documents(lengths, width)
    total = sum(len(doc.tokens) for doc in docs)
    bounds = [total * index // chunks for index in range(1, chunks + 1)]
    out: list[list[Piece]] = [[] for _ in range(chunks)]
    chosen_start: dict[int, int] = {}
    position = chunk = 0
    for doc in docs:
        start = position
        if doc.chosen:
            chosen_start[doc.pair] = start
        prompt = None if doc.chosen or not doc.prefix_length else (chosen_start[doc.prefix_pair], doc.prefix_length)
        taken = 0
        while taken < len(doc.tokens):
            while position >= bounds[chunk]:
                chunk += 1
            size = min(len(doc.tokens) - taken, bounds[chunk] - position)
            runs = ((prompt,) if prompt else ()) + (((start, taken),) if taken else ())
            out[chunk].append(Piece(doc.tokens[taken : taken + size], runs, prompt if not taken else None))
            taken += size
            position += size
    return out


def build_pieces_plan(pieces: list[Piece], *, sliding_window: int | None) -> dict:
    """:func:`halo.models.attention.tree_plan.build_prefix_attention_plan` for pieces in stream order whose prefix is
    several runs. ``leaf_count`` counts a prompt once more per rejected document that reads it, never a document's own
    earlier piece."""
    import numpy as np

    from halo.models.attention.tree_plan import _behind_tail

    lengths = [len(piece.tokens) for piece in pieces]
    runs = [(sum(lengths[:i]), length) for i, length in enumerate(lengths)]
    leaf_count = torch.ones(sum(lengths), dtype=torch.int64)
    for piece in pieces:
        if piece.prompt_run is not None:
            start, length = piece.prompt_run
            leaf_count[start : start + length] += 1
    ancestors = [list(piece.prefix_runs) for piece in pieces]
    plan = {
        "cu_seqlens_q": torch.tensor([0, *np.cumsum(lengths)], dtype=torch.int32),
        "max_seqlen_q": max(lengths),
        "leaf_count": leaf_count,
        "full": _behind_tail(ancestors, runs, None),
    }
    if sliding_window is not None:
        plan["sliding"] = _behind_tail(ancestors, runs, sliding_window - 1)
    return plan


KV_STASH_KEY = "kv_stash"


def build_chunk_plan(chunked: list[list[Piece]], index: int, *, sliding_window: int | None, stash: dict) -> dict:
    """The attention plan of chunk ``index`` alone: its pieces as queries, keys gathered from the token stream of chunks
    ``0..index``. The tree wrapper reads those keys from ``stash``, which holds each layer's keys and values of the
    earlier chunks (one dict per forward, shared by all chunks), followed by this chunk's own."""
    import numpy as np

    from halo.models.attention.tree_plan import _behind_tail

    start = sum(len(piece.tokens) for chunk in chunked[:index] for piece in chunk)
    pieces = chunked[index]
    lengths = [len(piece.tokens) for piece in pieces]
    runs, position = [], start
    for length in lengths:
        runs.append((position, length))
        position += length
    ancestors = [list(piece.prefix_runs) for piece in pieces]
    plan = {
        "cu_seqlens_q": torch.tensor([0, *np.cumsum(lengths)], dtype=torch.int32),
        "max_seqlen_q": max(lengths),
        "full": _behind_tail(ancestors, runs, None),
        KV_STASH_KEY: stash,
    }
    if sliding_window is not None:
        plan["sliding"] = _behind_tail(ancestors, runs, sliding_window - 1)
    return plan
