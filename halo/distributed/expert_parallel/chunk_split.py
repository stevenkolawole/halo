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
