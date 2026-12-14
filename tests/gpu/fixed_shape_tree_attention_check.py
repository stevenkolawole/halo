#!/usr/bin/env python
"""One GPU, bf16: Gemma 4's tree attention calls on a bucket's fixed-shape plan, captured once as a CUDA graph with
their backward and replayed on another row of the bucket (its plan refilled in place), give the plain plan's eager
output and gradients: the windowed calls on FlashAttention's varlen kernel and the 512-wide global calls on the folded
kernel (Hopper). Prints one JSON line of largest differences; exits 1 past the tolerance.
Usage: python tests/gpu/fixed_shape_tree_attention_check.py"""

import json
import sys
from types import SimpleNamespace

import torch

from halo.data.collators.smpo import share_pair_prompts
from halo.models.attention.sdpa_flex_sliding import _tree_attention

WIDTH, BUCKET = 1024, 4096
# (prompt, chosen, rejected) per pair; both rows gather keys that round to the same number of key tiles.
ROWS = ([[300, 700, 650], [200, 500, 900], [100, 400, 300]], [[350, 600, 800], [150, 900, 400], [120, 200, 500]])
CALLS = {"sliding": (1024, 8, 256), "global": (None, 4, 512)}  # window, query heads, head width; 2 KV heads


def _plan(lengths, fixed):
    forwarded = sum(chosen + rejected - max(prompt - 1, 0) for prompt, chosen, rejected in lengths)
    tokens, plan = share_pair_prompts(lengths, WIDTH, sliding_window=1024, pad=BUCKET - forwarded, fixed=fixed)
    return {name: _cuda(value) for name, value in plan.items()}


def _cuda(value):
    if isinstance(value, dict):
        return {name: _cuda(part) for name, part in value.items()}
    return value.cuda() if torch.is_tensor(value) else value


def _refill(static, fresh):
    for name, value in fresh.items():
        if isinstance(value, dict):
            _refill(static[name], value)
        elif torch.is_tensor(value):
            static[name].copy_(value)


def _inputs(heads, width, seed):
    torch.manual_seed(seed)
    shapes = ((1, heads, BUCKET, width), (1, 2, BUCKET, width), (1, 2, BUCKET, width))
    return [torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True) for shape in shapes]


def _run(call, plan, window, tensors, grad):
    out = (
        call(*tensors)
        if plan is None
        else _tree_attention(SimpleNamespace(is_causal=False), *tensors, plan, None, window)
    )
    return [out, *torch.autograd.grad(out, tensors, grad)]


def _gap(a, b):
    return max((x.float() - y.float()).abs().max().item() for x, y in zip(a, b, strict=True))


def main() -> int:
    fixed = (2 * len(ROWS[0]) + 1, 2 * BUCKET)  # as flatten_pairs sizes a bucketed plan
    report = {}
    for name, (window, heads, width) in CALLS.items():
        plans = [_plan(lengths, fixed) for lengths in ROWS]
        shapes = [{k: tuple(v.shape) for k, v in p.get("full", {}).items() if torch.is_tensor(v)} for p in plans]
        assert shapes[0] == shapes[1], f"{name}: the two rows' plans differ in shape: {shapes}"
        static = plans[0]
        graphed = torch.cuda.make_graphed_callables(
            lambda q, k, v: _tree_attention(SimpleNamespace(is_causal=False), q, k, v, static, None, window),
            tuple(_inputs(heads, width, 0)),
        )
        _refill(static, plans[1])
        tensors = _inputs(heads, width, 1)
        grad = torch.randn(1, BUCKET, heads, width, device="cuda", dtype=torch.bfloat16)
        plain = _run(None, _plan(ROWS[1], None), window, tensors, grad)
        eager_fixed = _run(None, _plan(ROWS[1], fixed), window, tensors, grad)
        replayed = _run(graphed, None, window, tensors, grad)
        report[name] = {"fixed_vs_plain": _gap(eager_fixed, plain), "replay_vs_plain": _gap(replayed, plain)}
    report["pass"] = all(v["replay_vs_plain"] <= 2e-2 for v in report.values())
    print(json.dumps(report))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
