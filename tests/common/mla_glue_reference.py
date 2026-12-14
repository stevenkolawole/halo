"""Upstream Mistral 4's MLA glue in eager ops against ``halo.kernels.mla_rope``: outputs and input gradients, returned
as findings. ``exact`` asks bit equality everywhere but the rotated key's gradient, a sum over heads whose order differs."""

import torch
from transformers.models.mistral4.modeling_mistral4 import apply_rotary_pos_emb_interleave

from halo.kernels.mla_rope import MLAKey, MLAQuery


def _eager(q, kv, rot, cos, sin, scale, nope):
    q_pass, q_rot = torch.split(q.transpose(1, 2), [nope, q.shape[-1] - nope], dim=-1)
    k_rot = rot.unsqueeze(1)
    q_rot, k_rot = apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin)
    query = torch.cat((q_pass, q_rot), dim=-1) * scale[:, None, :, None]
    kv_t = kv.transpose(1, 2)
    k_nope = kv_t[..., :nope]
    k_rot = k_rot.expand(-1, k_nope.shape[1], -1, -1)
    key = kv_t.new_empty(*kv_t.shape[:-1], nope + k_rot.shape[-1])
    key[..., :nope].copy_(k_nope)
    key[..., nope:].copy_(k_rot)
    return query, key


def mla_glue_findings(device: str, dtype: torch.dtype, exact: bool) -> list[str]:
    torch.manual_seed(0)
    batch, seq, heads, nope, half, v = 2, 5, 4, 64, 32, 128
    q = torch.randn(batch, seq, heads, nope + 2 * half, device=device).to(dtype)
    kv = torch.randn(batch, seq, heads, nope + v, device=device).to(dtype)
    rot = torch.randn(batch, seq, 2 * half, device=device).to(dtype)
    freqs = torch.rand(batch, seq, half, device=device) * 6
    cos, sin = (torch.cat((f, f), -1).to(dtype) for f in (freqs.cos(), freqs.sin()))
    scale = (1 + torch.rand(batch, seq, device=device)).to(dtype)
    gq = torch.randn(batch, heads, seq, nope + 2 * half, device=device).to(dtype)
    gk = torch.randn(batch, heads, seq, nope + 2 * half, device=device).to(dtype)

    sides = []
    for build in (
        lambda a, b, c: _eager(a, b, c, cos, sin, scale, nope),
        lambda a, b, c: (
            MLAQuery.apply(a, cos, sin, scale, nope).transpose(1, 2),
            MLAKey.apply(b, c, cos, sin, nope).transpose(1, 2),
        ),
    ):
        a, b, c = (t.clone().requires_grad_() for t in (q, kv, rot))
        query, key = build(a, b, c)
        torch.autograd.backward((query, key), (gq, gk))
        sides.append({"query": query.detach(), "key": key.detach(), "dq": a.grad, "dkv": b.grad, "drot": c.grad})
    findings = []
    for name in sides[0]:
        want, got = sides[0][name].float(), sides[1][name].float()
        if name == "drot" or not exact:
            tolerance = 1e-5 if dtype == torch.float32 else 2e-2
            if not torch.allclose(got, want, rtol=tolerance, atol=tolerance):
                findings.append(f"{dtype} {name}: max difference {(got - want).abs().max().item()}")
        elif not torch.equal(got, want):
            findings.append(
                f"{dtype} {name}: {(got != want).sum().item()} of {got.numel()} differ, max {(got - want).abs().max().item()}"
            )
    return findings
