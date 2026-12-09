"""Every token lands in exactly one chunk, a rejected document never runs before its prompt, and attention of each
chunk through the prefix plan equals each document forwarded whole (float64, eager, sliding and full)."""

import pytest
import torch

from halo.distributed.expert_parallel.chunk_split import layout_through, split_documents
from halo.models.attention.tree import _gather_form
from halo.models.attention.tree_plan import build_prefix_attention_plan

H, D, W = 2, 8, 64
LENGTHS = [[20, 50, 40], [5, 30, 35], [9, 25, 18], [15, 22, 33]]


def _eager(module, q, k, v, mask, cu_seq_lens_q, cu_seq_lens_k, max_length_q, max_length_k, sliding_window=None, **_):
    outs = []
    for i in range(len(cu_seq_lens_q) - 1):
        qs = q[0, :, cu_seq_lens_q[i] : cu_seq_lens_q[i + 1]]
        ks = k[0, :, cu_seq_lens_k[i] : cu_seq_lens_k[i + 1]]
        vs = v[0, :, cu_seq_lens_k[i] : cu_seq_lens_k[i + 1]]
        lq, lk = qs.shape[1], ks.shape[1]
        qi, kj = torch.arange(lq)[:, None] + (lk - lq), torch.arange(lk)[None]
        ok = kj <= qi
        if sliding_window is not None:
            ok &= kj > qi - sliding_window
        scores = (qs @ ks.transpose(-1, -2)) / D**0.5
        outs.append(torch.softmax(scores.masked_fill(~ok, float("-inf")), -1) @ vs)
    return torch.cat(outs, 1).transpose(0, 1).unsqueeze(0), None


@pytest.mark.parametrize("chunks", (1, 2, 3, 4))
@pytest.mark.parametrize("window", (16, None))
def test_chunks_cover_every_token_and_attend_as_whole_documents(chunks, window):
    torch.manual_seed(0)
    pairs = len(LENGTHS)
    q, k, v = (torch.randn(2 * pairs, W, H, D, dtype=torch.float64) for _ in range(3))
    for p, (prompt, _, _) in enumerate(LENGTHS):
        for x in (q, k, v):
            x[pairs + p, :prompt] = x[p, :prompt]
    chunked = split_documents(LENGTHS, W, chunks)
    seen = torch.cat([d.tokens for c in chunked for d in c])
    assert sorted(seen.tolist()) == sorted(set(seen.tolist())) and len(seen) == sum(c + r - (p - 1) for p, c, r in LENGTHS)
    for index in range(chunks):
        tokens, lengths, prefixes, own = layout_through(chunked, index)
        plan = build_prefix_attention_plan(lengths, prefixes, sliding_window=window)
        flat = lambda x: x.reshape(1, -1, H, D)[:, tokens].transpose(1, 2)  # noqa: E731
        part = plan["sliding"] if window else plan["full"]
        out, _ = _gather_form(_eager, None, flat(q), flat(k), flat(v), plan, part, sliding_window=window)
        for t in range(own.start, own.stop):
            row, col = divmod(int(tokens[t]), W)
            n = LENGTHS[row][1] if row < pairs else LENGTHS[row - pairs][2]
            qs, ks, vs = (x[row, :n].transpose(0, 1).unsqueeze(0) for x in (q, k, v))
            ref, _ = _eager(None, qs, ks, vs, None, [0, n], [0, n], n, n, sliding_window=window)
            assert torch.allclose(out[0, t], ref[0, col], atol=1e-12, rtol=0)


@pytest.mark.parametrize("chunks", (1, 2, 3, 4, 5))
@pytest.mark.parametrize("window", (16, None))
def test_cut_documents_attend_as_whole_documents(chunks, window):
    from halo.distributed.expert_parallel.chunk_split import build_pieces_plan, cut_documents
    from halo.models.attention.tree_plan import build_prefix_attention_plan as whole_plan
    from halo.data.collators.smpo import share_pair_prompts

    torch.manual_seed(1)
    pairs = len(LENGTHS)
    q, k, v = (torch.randn(2 * pairs, W, H, D, dtype=torch.float64) for _ in range(3))
    for p, (prompt, _, _) in enumerate(LENGTHS):
        for x in (q, k, v):
            x[pairs + p, :prompt] = x[p, :prompt]
    chunked = cut_documents(LENGTHS, W, chunks)
    sizes = [sum(len(piece.tokens) for piece in chunk) for chunk in chunked]
    assert max(sizes) - min(sizes) <= 1
    pieces = [piece for chunk in chunked for piece in chunk]
    tokens = torch.cat([piece.tokens for piece in pieces])
    reference_tokens, reference_plan = share_pair_prompts(LENGTHS, W, sliding_window=window)
    assert torch.equal(tokens, reference_tokens)  # the stream is the shared-prompt row itself
    plan = build_pieces_plan(pieces, sliding_window=window)
    assert torch.equal(plan["leaf_count"], reference_plan["leaf_count"])
    flat = lambda x: x.reshape(1, -1, H, D)[:, tokens].transpose(1, 2)  # noqa: E731
    part = plan["sliding"] if window else plan["full"]
    out, _ = _gather_form(_eager, None, flat(q), flat(k), flat(v), plan, part, sliding_window=window)
    # Each chunk reads only keys up to its own end.
    end = 0
    for chunk in chunked:
        end += sum(len(piece.tokens) for piece in chunk)
        for piece in chunk:
            assert all(start + length <= end for start, length in piece.prefix_runs)
    for t in range(len(tokens)):
        row, col = divmod(int(tokens[t]), W)
        n = LENGTHS[row][1] if row < pairs else LENGTHS[row - pairs][2]
        qs, ks, vs = (x[row, :n].transpose(0, 1).unsqueeze(0) for x in (q, k, v))
        ref, _ = _eager(None, qs, ks, vs, None, [0, n], [0, n], n, n, sliding_window=window)
        assert torch.allclose(out[0, t], ref[0, col], atol=1e-12, rtol=0)


@pytest.mark.parametrize("chunks", (2, 3, 4))
@pytest.mark.parametrize("window", (16, None))
def test_chunk_calls_through_the_tree_wrapper_equal_one_call(chunks, window):
    """Each chunk attends alone, in order, with the earlier chunks' keys from the stash, as a layer-pipelined forward
    calls it; the outputs joined equal one call over the whole shared-prompt row."""
    from halo.data.collators.smpo import share_pair_prompts
    from halo.distributed.expert_parallel.chunk_split import build_chunk_plan, cut_documents
    from halo.models.attention.tree import TreeAttentionRegistry

    torch.manual_seed(2)
    pairs = len(LENGTHS)
    q, k, v = (torch.randn(2 * pairs, W, H, D, dtype=torch.float64) for _ in range(3))
    tokens, whole = share_pair_prompts(LENGTHS, W, sliding_window=window)
    flat = lambda x: x.reshape(1, -1, H, D)[:, tokens].transpose(1, 2)  # noqa: E731
    wrapped = TreeAttentionRegistry({}).wrap_flash_interface(_eager)
    module = object()
    reference, _ = wrapped(module, flat(q), flat(k), flat(v), None, sliding_window=window, tree_attention=whole)
    chunked = cut_documents(LENGTHS, W, chunks)
    stash, outs, start = {}, [], 0
    for index in range(chunks):
        size = sum(len(piece.tokens) for piece in chunked[index])
        plan = build_chunk_plan(chunked, index, sliding_window=window, stash=stash)
        part = slice(start, start + size)
        out, _ = wrapped(module, flat(q)[:, :, part], flat(k)[:, :, part], flat(v)[:, :, part], None,
                         sliding_window=window, tree_attention=plan)
        outs.append(out)
        start += size
    assert torch.allclose(torch.cat(outs, dim=1), reference, atol=1e-12, rtol=0)
