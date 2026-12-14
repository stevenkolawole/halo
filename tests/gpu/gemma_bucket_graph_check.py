#!/usr/bin/env python
"""One GPU, float32: Gemma 4's regions replayed as CUDA graphs at two token buckets (``LayerGraphRun``), whose
captures share each region's pool, train the step the eager regions train, under reentrant checkpointing, with the
dense MLP on its side stream, over steps of different document layouts that alternate between the buckets, with the
weights moved between steps as FSDP2's gathers move them. The regions reorder float32 sums against the plain layer, so
the gate is each run's distance to a float64 run of the plain layer: the graphs must stay within 1.5 times the plain
float32 layer's distance. A stand-in run (the regions without capture) splits capture from reordering. Prints one JSON
line. Usage: python tests/gpu/gemma_bucket_graph_check.py [config.json]."""

import json
import os
import sys
import traceback
import warnings

import torch
from transformers.models.gemma4 import modeling_gemma4
from transformers.models.gemma4.configuration_gemma4 import Gemma4Config, Gemma4TextConfig

from halo.models.compiled_layers import LayerGraphRun, configure_layer_graphs
from halo.models.families import gemma4

BUCKETS = (512, 1024)  # steps alternate between them, so the two buckets' captures share each region's pool
ROWS = ([300, 200], [600, 300], [17, 400, 90], [1000], [511], [128, 128, 128, 100])
SMALL = {
    "vocab_size": 1024,
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 6,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "global_head_dim": 128,
    "num_global_key_value_heads": 1,
    "attention_k_eq_v": True,
    "sliding_window": 128,
    "layer_types": ["sliding_attention", "sliding_attention", "full_attention"] * 2,
    "enable_moe_block": True,
    "num_experts": 8,
    "top_k_experts": 2,
    "moe_intermediate_size": 128,
    "hidden_size_per_layer_input": 0,
    "max_position_embeddings": 2048,
}


def _model(dtype=torch.float32):
    if len(sys.argv) > 1:
        with open(sys.argv[1]) as handle:
            raw = json.load(handle)
        config = Gemma4Config(**raw).text_config if "text_config" in raw else Gemma4TextConfig(**raw)
        config.num_hidden_layers = 6
        config.layer_types = config.layer_types[:6]
    else:
        config = Gemma4TextConfig(**SMALL)
    config._attn_implementation = "sdpa"
    if dtype == torch.float64:
        config._experts_implementation = "eager"  # the grouped product has no float64 kernel; the per-expert loop does
    torch.manual_seed(0)
    model = modeling_gemma4.Gemma4TextModel(config).cuda().to(dtype).train()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    return model


def _step(model, segments):
    generator = torch.Generator().manual_seed(sum(segments) + len(segments))
    bucket = min(b for b in BUCKETS if b >= sum(segments))
    pad = bucket - sum(segments)
    position_ids = torch.cat([*(torch.arange(n) for n in segments), torch.arange(pad)]).unsqueeze(0).cuda()
    ids = torch.randint(0, model.config.vocab_size, (1, bucket), generator=generator).cuda()
    model.zero_grad(set_to_none=True)
    out = model(input_ids=ids, position_ids=position_ids, use_cache=False).last_hidden_state
    loss = out[:, : sum(segments)].pow(2).mean()
    loss.backward()
    grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), out.detach().clone(), grads


def _move_weights(model):
    """New addresses for every weight, as a reshard and the next all-gather give FSDP2's unsharded parameters."""
    with torch.no_grad():
        for p in model.parameters():
            p.data = p.data.clone()


def _run(model, buckets: tuple[int, ...]):
    configure_layer_graphs(LayerGraphRun(buckets=buckets))
    torch.cuda.reset_peak_memory_stats()
    results, aliased, previous, previous_clone = [], False, {}, {}
    for segments in ROWS * 2:
        loss, out, grads = _step(model, segments)
        kept = {n: g.clone() for n, g in grads.items()}
        results.append((loss, out, kept))
        # A gradient the previous step left must not change when this step's backward replays.
        aliased |= any(not torch.equal(previous[n], previous_clone[n]) for n in previous)
        previous, previous_clone = grads, kept
        _move_weights(model)
    return results, aliased, torch.cuda.max_memory_allocated() / 2**30


def _distance(results, reference):
    """Largest relative gradient difference over every tensor and step, real-token output difference, loss difference."""
    grad = max(
        ((b[2][n].double() - a[2][n].double()).abs().max() / a[2][n].double().abs().max().clamp_min(1e-30)).item()
        for a, b in zip(reference, results, strict=True)
        for n in a[2]
    )
    reals = [sum(rows) for rows in ROWS * 2]
    out = max(
        (a[1][:, :real].double() - b[1][:, :real].double()).abs().max().item()
        for a, b, real in zip(reference, results, reals, strict=True)
    )
    loss = max(abs(a[0].double().item() - b[0].double().item()) for a, b in zip(reference, results, strict=True))
    return {"grad_rel": grad, "real_output": out, "loss": loss}


def _worst_tensors(results, reference, count=4):
    rel = {}
    for a, b in zip(reference, results, strict=True):
        for n in a[2]:
            diff = (b[2][n].double() - a[2][n].double()).abs().max() / a[2][n].double().abs().max().clamp_min(1e-30)
            rel[n] = max(rel.get(n, 0.0), diff.item())
    return dict(sorted(rel.items(), key=lambda item: -item[1])[:count])


def main():
    os.environ["HALO_GEMMA_ROUTER_TAIL"] = (
        "0"  # its Triton kernel has no float64 form; the router is outside the regions
    )
    gemma4.apply_gemma4_compiled_glue()
    model = _model()
    state = {n: p.detach().clone() for n, p in model.named_parameters()}

    def restore():
        with torch.no_grad():
            for n, p in model.named_parameters():
                p.copy_(state[n])

    eager, _, eager_peak = _run(model, ())
    restore()
    real_capture = gemma4._graph_region
    gemma4._graph_region = lambda run, samples, pool: run
    stand_in, _, _ = _run(model, BUCKETS)
    gemma4._graph_region = real_capture
    gemma4._graphs.clear()
    restore()
    gemma4.region_graph_stats.clear()
    graphed, aliased, graphed_peak = _run(model, BUCKETS)
    stats = dict(gemma4.region_graph_stats)
    # One more replayed step: it captures nothing, and every host sync it makes is listed (by the sync debug mode).
    captures = gemma4.region_graph_stats["captures"]
    sync_stacks: list[list[str]] = []

    def note(message, *_args, **_kwargs):
        if "synchronizing CUDA operation" in str(message):
            frames = traceback.extract_stack()[:-1]
            sync_stacks.append([f"{f.filename.split('/')[-1]}:{f.lineno} {f.name}" for f in frames[-12:]])

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = note
        torch.cuda.set_sync_debug_mode("warn")
        _step(model, ROWS[0])
        torch.cuda.set_sync_debug_mode(0)
    replay_captures = gemma4.region_graph_stats["captures"] - captures
    replay_syncs = [list(stack) for stack in {tuple(stack) for stack in sync_stacks}]
    reference = _model(torch.float64)
    with torch.no_grad():
        for n, p in reference.named_parameters():
            p.copy_(state[n].double())
    exact, _, _ = _run(reference, None)  # a float64 failure (a kernel with no float64 form) fails the check loudly
    eager_error, graphed_error = _distance(eager, exact), _distance(graphed, exact)
    same_keys = all(a[2].keys() == b[2].keys() for a, b in zip(eager, graphed, strict=True))
    eager_calls = sum(v for k, v in stats.items() if k.startswith("eager"))
    result = {
        "device": torch.cuda.get_device_name(),
        "buckets": BUCKETS,
        "steps": len(graphed),
        "graphed_vs_eager": _distance(graphed, eager),
        "graphed_vs_stand_in": _distance(graphed, stand_in),
        "eager_vs_float64": eager_error,
        "graphed_vs_float64": graphed_error,
        "worst_tensors_graphed_vs_eager": _worst_tensors(graphed, eager),
        "same_gradient_keys": same_keys,
        "stats": stats,
        "replay_step_captures": replay_captures,
        "replay_step_syncs": replay_syncs,
        "eager_fallbacks": eager_calls,
        "gradient_aliases_a_graph_buffer": aliased,
        "peak_gib": {"eager": round(eager_peak, 3), "graphed": round(graphed_peak, 3)},
    }
    result["pass"] = (
        all(graphed_error[k] <= 1.5 * eager_error[k] + 1e-9 for k in ("grad_rel", "real_output", "loss"))
        and same_keys
        and eager_calls == 0
        and replay_captures == 0
        and stats.get("replays", 0) > 0
        and not aliased
    )
    print(json.dumps(result))
    sys.exit(0 if result["pass"] else 1)


if __name__ == "__main__":
    main()
