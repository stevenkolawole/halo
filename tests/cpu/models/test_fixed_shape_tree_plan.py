"""A token bucket's attention plan has the same shapes on every row, and reading it gives the unbucketed plan's
attention and gradients: the precondition for capturing Gemma 4's attention calls inside the bucket's CUDA graphs."""

import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest
import torch

from halo.data.collators.smpo import share_pair_prompts
from halo.models.attention.sdpa_flex_sliding import _tree_attention
from halo.models.attention.tree_plan import GatherTokens

WIDTH, BUCKET = 16, 48
KEYS = 2 * BUCKET
FIXED = (2 * 2 + 1, KEYS)
LAYOUTS = ([[5, 9, 7], [4, 6, 8]], [[3, 12, 10], [6, 5, 5]], [[1, 14, 3]])  # (prompt, chosen, rejected) per pair


def _plan(lengths, fixed):
    forwarded = sum(chosen + rejected - max(prompt - 1, 0) for prompt, chosen, rejected in lengths)
    return share_pair_prompts(lengths, WIDTH, sliding_window=4, pad=BUCKET - forwarded, fixed=fixed)[1]


def _shapes(plan):
    out = {}
    for name, value in plan.items():
        if isinstance(value, dict):
            out |= {f"{name}.{k}": v for k, v in _shapes(value).items()}
        else:
            out[name] = tuple(value.shape) if torch.is_tensor(value) else value
    return out


def test_every_row_of_a_bucket_gets_one_plan_shape():
    """Every layout of a bucket, whatever its shared prompts, gets the same shapes and maxima: one capture serves all."""
    shapes = [_shapes(_plan(lengths, fixed=FIXED)) for lengths in LAYOUTS]
    assert all(shape["fixed_shape"] is True and shape["max_seqlen_q"] == BUCKET for shape in shapes)
    assert shapes[0] == shapes[1] == shapes[2]
    assert shapes[0]["full.k_index"] == shapes[0]["sliding.k_index"] == (KEYS,)
    plain = [_shapes(_plan(lengths, fixed=None)) for lengths in LAYOUTS[1:]]
    assert plain[0]["full.k_index"] != plain[1]["full.k_index"]


def test_a_row_gathering_more_keys_than_fixed_is_refused():
    with pytest.raises(ValueError, match="fixed holds"):
        _plan(LAYOUTS[0], fixed=(5, BUCKET))


@pytest.mark.parametrize("window", [None, 4])
@pytest.mark.parametrize("lengths", LAYOUTS)
def test_the_fixed_plan_gives_the_plain_plans_attention_and_gradients(lengths, window):
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 2, BUCKET, 8, dtype=torch.float64, requires_grad=True) for _ in range(3))
    grad = torch.randn(1, BUCKET, 2, 8, dtype=torch.float64)
    results = []
    for fixed in (None, FIXED):
        out = _tree_attention(SimpleNamespace(is_causal=False), q, k, v, _plan(lengths, fixed), None, window)
        results.append((out, *torch.autograd.grad(out, (q, k, v), grad)))
    for plain, bucketed in zip(*results, strict=True):
        torch.testing.assert_close(bucketed, plain, rtol=0, atol=1e-12)


def test_a_padding_keys_gradient_garbage_does_not_reach_the_token_it_points_at():
    """A varlen kernel may leave the keys no sequence holds unwritten; the gather drops their gradient."""
    states = torch.randn(1, 1, 4, 2, requires_grad=True)
    index, live = torch.tensor([1, 2, 0, 0]), torch.tensor([True, True, False, False])
    gathered = GatherTokens.apply(states, index, 2, live)
    garbage = torch.tensor([1.0, 1.0, float("nan"), 7.0]).view(1, 1, 4, 1).expand(1, 1, 4, 2)
    (grad,) = torch.autograd.grad(gathered, states, garbage)
    assert torch.equal(grad[0, 0, :, 0], torch.tensor([0.0, 1.0, 1.0, 0.0]))


def test_every_key_tile_gives_the_folded_kernels_bits_of_the_host_spans():
    """The folded 512-wide kernel walking every key tile, not the spans read back to the host, gives the same output and
    gradients bit for bit. Triton's interpreter runs the kernels on the CPU in a child process."""
    script = textwrap.dedent(
        """
        import torch
        from halo.kernels.wide_tree_attention import _FoldedIntervalAttention, every_key_tile, key_ranges
        torch.manual_seed(0)
        seq, keys, tile = 48, 80, 16
        q = torch.randn(1, 4, seq, 32, requires_grad=True)
        k, v = (torch.randn(1, 2, keys, 32, requires_grad=True) for _ in range(2))
        first = torch.tensor([0] * 20 + [30] * 28, dtype=torch.int32)
        last = torch.cat([torch.arange(20), torch.arange(40, 68)]).to(torch.int32)
        grad = torch.randn(1, 4, seq, 32)
        runs = []
        for ranges in (key_ranges(first, last, seq, tile), every_key_tile(seq, keys, tile)):
            out = _FoldedIntervalAttention.apply(q, k, v, first, last, 0.2, tile, tile, ranges)
            runs.append((out, *torch.autograd.grad(out, (q, k, v), grad)))
        assert all(torch.equal(a, b) for a, b in zip(*runs)), "not bitwise equal"
        print("equal")
        """
    )
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    done = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0 and "equal" in done.stdout, done.stderr[-2000:]


def _refill(static, fresh):
    for name, value in fresh.items():
        if isinstance(value, dict):
            _refill(static[name], value)
        elif torch.is_tensor(value):
            static[name].copy_(value)


@pytest.mark.parametrize("window", [None, 4])
def test_a_plan_refilled_in_place_reads_the_new_rows_bounds(window):
    """As a captured graph replays: the same plan tensors, refilled with the next row of the bucket, give that row's
    attention, not the bounds of the row the plan first held."""
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 2, BUCKET, 8, dtype=torch.float64) for _ in range(3))
    fixed = FIXED
    static = _plan(LAYOUTS[0], fixed)
    _tree_attention(SimpleNamespace(is_causal=False), q, k, v, static, None, window)
    _refill(static, _plan(LAYOUTS[1], fixed))
    refilled = _tree_attention(SimpleNamespace(is_causal=False), q, k, v, static, None, window)
    plain = _tree_attention(SimpleNamespace(is_causal=False), q, k, v, _plan(LAYOUTS[1], None), None, window)
    torch.testing.assert_close(refilled, plain, rtol=0, atol=1e-12)


def test_the_gpu_checks_rows_fit_one_plan_shape_at_twice_the_bucket():
    """tests/gpu/fixed_shape_tree_attention_check.py's rows (width 1,024, bucket 4,096): both gather under twice the
    bucket in keys and get one plan shape, the bound flatten_pairs sizes a bucketed plan by."""
    width, bucket = 1024, 4096
    rows = ([[300, 700, 650], [200, 500, 900], [100, 400, 300]], [[350, 600, 800], [150, 900, 400], [120, 200, 500]])
    shapes = []
    for lengths in rows:
        forwarded = sum(chosen + rejected - max(prompt - 1, 0) for prompt, chosen, rejected in lengths)
        plain = share_pair_prompts(lengths, width, sliding_window=1024, pad=bucket - forwarded)[1]
        assert plain["full"]["k_index"].numel() <= 2 * bucket
        fixed = share_pair_prompts(lengths, width, sliding_window=1024, pad=bucket - forwarded, fixed=(7, 2 * bucket))
        shapes.append(_shapes(fixed[1]))
    assert shapes[0] == shapes[1]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
