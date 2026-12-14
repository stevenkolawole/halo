"""Tree attention on wide heads (Gemma 4's 512-wide global layers): the query heads of each KV head folded into the rows
of one fp32-accumulating cuBLAS product, the online softmax and the backward's dS in one Triton pass per tile, each query
masked to its key interval ``[first, last]`` over the gathered keys, key tiles outside a query tile's span skipped.
Builds on mevlanayalcin/halo opt-gemma at 337de50e, its Gemma 4 wide attention kernel (causal documents)."""

import torch
import triton
import triton.language as tl

from halo.kernels.fp32_matmul import bmm_fp32


@triton.jit
def _fwd_tile(
    scores_ptr,
    m_ptr,
    l_ptr,
    alpha_ptr,
    p_ptr,
    first_ptr,
    last_ptr,
    R,
    q_start,
    k_start,
    sm_scale,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= R:
        return
    q = q_start + (row % BQ)
    lo = tl.load(first_ptr + q)
    hi = tl.load(last_ptr + q)
    offs = tl.arange(0, BLOCK_K)
    kmask = offs < BK
    kidx = k_start + offs
    s = tl.load(scores_ptr + row * BK + offs, mask=kmask, other=-1.0e30).to(tl.float32) * sm_scale
    s = tl.where(kmask & (kidx >= lo) & (kidx <= hi), s, -1.0e30)
    m_old = tl.load(m_ptr + row)
    l_old = tl.load(l_ptr + row)
    m_new = tl.maximum(m_old, tl.max(s, axis=0))
    valid = m_new > -1.0e20
    alpha = tl.where(valid, tl.exp(m_old - m_new), 1.0)
    p = tl.where(s > -1.0e20, tl.exp(s - m_new), 0.0)  # a row with no key yet has every s at -1e30
    tl.store(m_ptr + row, m_new)
    tl.store(l_ptr + row, l_old * alpha + tl.sum(p, axis=0))
    tl.store(alpha_ptr + row, alpha)
    tl.store(p_ptr + row * BK + offs, p.to(p_ptr.dtype.element_ty), mask=kmask)


@triton.jit
def _bwd_tile(
    scores_ptr,
    dp_ptr,
    lse_ptr,
    delta_ptr,
    p_ptr,
    ds_ptr,
    first_ptr,
    last_ptr,
    R,
    q_start,
    k_start,
    sm_scale,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= R:
        return
    q = q_start + (row % BQ)
    lo = tl.load(first_ptr + q)
    hi = tl.load(last_ptr + q)
    offs = tl.arange(0, BLOCK_K)
    kmask = offs < BK
    kidx = k_start + offs
    s = tl.load(scores_ptr + row * BK + offs, mask=kmask, other=-1.0e30).to(tl.float32) * sm_scale
    dp = tl.load(dp_ptr + row * BK + offs, mask=kmask, other=0.0).to(tl.float32)
    ok = kmask & (kidx >= lo) & (kidx <= hi)
    p = tl.where(ok, tl.exp(s - tl.load(lse_ptr + row)), 0.0)
    ds = tl.where(ok, p * (dp - tl.load(delta_ptr + row)) * sm_scale, 0.0)
    tl.store(p_ptr + row * BK + offs, p.to(p_ptr.dtype.element_ty), mask=kmask)
    tl.store(ds_ptr + row * BK + offs, ds.to(ds_ptr.dtype.element_ty), mask=kmask)


TILE = 1024  # one H200, kit-size and 6,000-token tree rows: 1,024 beat 2,048, 512 and 256 (runs/gemma_wide_folded)


def key_ranges(first, last, seq, bq=TILE):
    """Per query tile, the key span its queries reach, as host ints (one read back per row, shared by its layers)."""
    starts = list(range(0, seq, bq))
    lo = torch.stack([first[s : min(s + bq, seq)].min() for s in starts])
    hi = torch.stack([last[s : min(s + bq, seq)].max() for s in starts])
    return list(zip(starts, lo.tolist(), (hi + 1).tolist(), strict=False))


def every_key_tile(seq, keys, bq=TILE):
    """Per query tile, every key: the spans of a fixed-shape plan, read with no device sync and the same for every row of
    a token bucket, so the calls can be captured. Exact: a tile outside a query's bounds adds p = 0 at alpha = 1."""
    return [(start, 0, keys) for start in range(0, seq, bq)]


class _FoldedIntervalAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, first, last, sm_scale, bq, bk, ranges=None):
        batch, heads, seq, dim = q.shape
        kv_heads, kv_len = k.shape[1], k.shape[2]
        group, bh = heads // kv_heads, batch * kv_heads
        qf = q.contiguous().view(bh, group, seq, dim)
        kf, vf = k.contiguous().view(bh, kv_len, dim), v.contiguous().view(bh, kv_len, dim)
        out = torch.empty((bh, group, seq, dim), device=q.device, dtype=q.dtype)
        lse = torch.empty((bh, group, seq), device=q.device, dtype=torch.float32)
        ranges = ranges if ranges is not None else key_ranges(first, last, seq, bq)
        for q0, klo, khi in ranges:
            q1 = min(q0 + bq, seq)
            cur = q1 - q0
            qb = qf[:, :, q0:q1].reshape(bh, group * cur, dim)
            rows = bh * group * cur
            m = torch.full((rows,), -1.0e30, device=q.device)
            l_vec = torch.zeros(rows, device=q.device)
            alpha = torch.empty(rows, device=q.device)
            acc = torch.zeros((bh, group * cur, dim), device=q.device)
            for k0 in range(klo - klo % bk, khi, bk):
                k1 = min(k0 + bk, kv_len)
                scores = bmm_fp32(qb, kf[:, k0:k1].transpose(1, 2))
                p = torch.empty(scores.shape, device=q.device, dtype=q.dtype)
                _fwd_tile[(rows,)](
                    scores,
                    m,
                    l_vec,
                    alpha,
                    p,
                    first,
                    last,
                    rows,
                    q0,
                    k0,
                    sm_scale,
                    BQ=cur,
                    BK=k1 - k0,
                    BLOCK_K=max(16, triton.next_power_of_2(k1 - k0)),
                    num_warps=4,
                )
                acc.mul_(alpha.view(bh, group * cur, 1))
                bmm_fp32(p, vf[:, k0:k1], out=acc)
            acc.div_(l_vec.view(bh, group * cur, 1))
            out[:, :, q0:q1] = acc.to(q.dtype).view(bh, group, cur, dim)
            lse[:, :, q0:q1] = (m + torch.log(l_vec)).view(bh, group, cur)
        result = out.view(batch, heads, seq, dim)
        ctx.save_for_backward(q, k, v, result, lse, first, last)
        ctx.meta = (sm_scale, bq, bk, ranges)
        return result

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse, first, last = ctx.saved_tensors
        sm_scale, bq, bk, ranges = ctx.meta
        batch, heads, seq, dim = q.shape
        kv_heads, kv_len = k.shape[1], k.shape[2]
        group, bh = heads // kv_heads, batch * kv_heads
        qf = q.contiguous().view(bh, group, seq, dim)
        kf, vf = k.contiguous().view(bh, kv_len, dim), v.contiguous().view(bh, kv_len, dim)
        dof = dout.contiguous().view(bh, group, seq, dim)
        outf = out.contiguous().view(bh, group, seq, dim)
        dq = torch.empty_like(qf)
        dk = torch.zeros((bh, kv_len, dim), device=q.device)
        dv = torch.zeros((bh, kv_len, dim), device=q.device)
        for q0, klo, khi in ranges:
            q1 = min(q0 + bq, seq)
            cur = q1 - q0
            qb = qf[:, :, q0:q1].reshape(bh, group * cur, dim)
            dob = dof[:, :, q0:q1].reshape(bh, group * cur, dim)
            lse_b = lse[:, :, q0:q1].contiguous()
            delta = (outf[:, :, q0:q1].float() * dof[:, :, q0:q1].float()).sum(-1).contiguous()
            rows = bh * group * cur
            dq_acc = torch.zeros((bh, group * cur, dim), device=q.device)
            for k0 in range(klo - klo % bk, khi, bk):
                k1 = min(k0 + bk, kv_len)
                kb, vb = kf[:, k0:k1], vf[:, k0:k1]
                scores = bmm_fp32(qb, kb.transpose(1, 2))
                dp = bmm_fp32(dob, vb.transpose(1, 2))
                p = torch.empty(scores.shape, device=q.device, dtype=q.dtype)
                ds = torch.empty(scores.shape, device=q.device, dtype=q.dtype)
                _bwd_tile[(rows,)](
                    scores,
                    dp,
                    lse_b,
                    delta,
                    p,
                    ds,
                    first,
                    last,
                    rows,
                    q0,
                    k0,
                    sm_scale,
                    BQ=cur,
                    BK=k1 - k0,
                    BLOCK_K=max(16, triton.next_power_of_2(k1 - k0)),
                    num_warps=4,
                )
                bmm_fp32(p.transpose(1, 2), dob, out=dv[:, k0:k1])
                bmm_fp32(ds.transpose(1, 2), qb, out=dk[:, k0:k1])
                bmm_fp32(ds, kb, out=dq_acc)
            dq[:, :, q0:q1] = dq_acc.to(q.dtype).view(bh, group, cur, dim)
        return (
            dq.view(batch, heads, seq, dim),
            dk.to(k.dtype).view(batch, kv_heads, kv_len, dim),
            dv.to(v.dtype).view(batch, kv_heads, kv_len, dim),
            None,
            None,
            None,
            None,
            None,
            None,
        )


def folded_tree_attention(query, key, value, first, last, scale, ranges=None):
    """``[B, S, H, D]`` attention of ``[B, H, S, D]`` queries over ``[B, KV, K, D]`` gathered keys, each query on its
    keys ``first..last`` (int32 ``[S]``)."""
    with torch.autocast(query.device.type, enabled=False):
        out = _FoldedIntervalAttention.apply(query, key, value, first, last, float(scale), TILE, TILE, ranges)
    return out.transpose(1, 2).contiguous()
