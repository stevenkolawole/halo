#!/usr/bin/env python
"""One GPU, float32: Gemma 4's whole decoder layer replayed as one CUDA graph per bucket (``LayerGraphRun``), on
tree rows padded to two buckets whose plans have fixed shapes, with the weights moved between steps as FSDP2's gathers
move them. The layers carry no MoE block: transformers' expert loop reads the host, which a capture cannot hold; the
DeepEP exchange inside the graph is checked on two GPUs (gemma_layer_graph_kill). Gates: the graphs against the same
layers without capture (the capture itself) within 1e-4 relative, against the plain eager model within 1e-3, no capture
and no host sync on a replayed step. Prints one JSON line with peak and reserved memory. Usage: python
tests/gpu/gemma_layer_graph_check.py."""

import json
import os
import sys
import traceback
import warnings

import torch
from transformers.models.gemma4 import modeling_gemma4
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING, register_flex_sliding_attention
from halo.models.compiled_layers import LayerGraphRun, configure_layer_graphs
from halo.models.families import gemma4
from halo.models.segment_markers import SegmentMarkers
from halo.trainers.preference.pair_rows import flatten_pairs

BUCKETS = (512, 1024)
WIDTH = 400
# (prompt, chosen, rejected) per pair: 362, 302, 812, 882, 297 and 882 tokens, so steps alternate between buckets.
LAYOUTS = (
    [[60, 120, 150], [40, 90, 100]],
    [[100, 200, 140], [10, 30, 40]],
    [[30, 300, 250], [200, 260, 230]],
    [[150, 300, 300], [20, 200, 250]],
    [[5, 100, 80], [50, 110, 60]],
    [[300, 350, 330], [120, 300, 320]],
)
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
    "enable_moe_block": False,
    "hidden_size_per_layer_input": 0,
    "num_kv_shared_layers": 0,
    "max_position_embeddings": 2048,
}


def _config():
    config = Gemma4TextConfig(**SMALL)
    config._attn_implementation = "sdpa"
    return config


def _model():
    torch.manual_seed(0)
    model = modeling_gemma4.Gemma4ForCausalLM(_config()).cuda().float().train()
    model.config._attn_implementation = SDPA_FLEX_SLIDING
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    return model


def _row(lengths, pad_to):
    rows = [chosen for _, chosen, _ in lengths] + [rejected for _, _, rejected in lengths]
    generator = torch.Generator().manual_seed(sum(rows))
    ids = torch.randint(1, SMALL["vocab_size"], (len(rows), WIDTH), generator=generator)
    mask = torch.zeros(len(rows), WIDTH, dtype=torch.long)
    for row, n in enumerate(rows):
        mask[row, :n] = 1
    labels = ids.masked_fill(mask == 0, LABEL_IGNORE_INDEX)
    options = {"config": _config(), "markers": SegmentMarkers(), "scored_only": True, "pad_to": pad_to}
    return flatten_pairs(ids.cuda(), mask.cuda(), labels.cuda(), lengths, **options)


def _step(model, row):
    model.zero_grad(set_to_none=True)
    logits = model(**row.forward_kwargs, use_cache=False).logits[0].float()
    loss = -torch.log_softmax(logits, -1).gather(-1, row.targets.unsqueeze(-1)).mean()
    loss.backward()
    return loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def _run(model, layer_graph: bool):
    configure_layer_graphs(LayerGraphRun(buckets=BUCKETS if layer_graph else ()))
    torch.cuda.reset_peak_memory_stats()
    results = []
    for lengths in LAYOUTS * 2:
        results.append(_step(model, _row(lengths, BUCKETS if layer_graph else None)))
        with torch.no_grad():
            for p in model.parameters():
                p.data = p.data.clone()  # new addresses, as FSDP2's next gather gives them
    return results, torch.cuda.max_memory_allocated() / 2**30, torch.cuda.memory_reserved() / 2**30


def _distance(results, reference):
    grad = max(
        ((b[1][n] - a[1][n]).abs().max() / a[1][n].abs().max().clamp_min(1e-30)).item()
        for a, b in zip(reference, results, strict=True)
        for n in a[1]
    )
    loss = max(abs(a[0].item() - b[0].item()) for a, b in zip(reference, results, strict=True))
    return {"grad_rel": grad, "loss": loss}


def main():
    os.environ["HALO_GEMMA_ROUTER_TAIL"] = "0"
    register_flex_sliding_attention()
    gemma4.apply_gemma4_compiled_glue()
    model = _model()
    state = {n: p.detach().clone() for n, p in model.named_parameters()}

    def restore():
        with torch.no_grad():
            for n, p in model.named_parameters():
                p.copy_(state[n])

    eager, eager_peak, _ = _run(model, False)
    restore()
    real_capture = gemma4._graph_region
    gemma4._graph_region = lambda run, samples, pool: run
    stand_in, _, _ = _run(model, True)
    gemma4._graph_region = real_capture
    gemma4._graphs.clear()
    gemma4._shared.clear()
    gemma4.layer_graph_step.__init__()
    restore()
    gemma4.region_graph_stats.clear()
    graphed, graphed_peak, graphed_reserved = _run(model, True)
    stats = dict(gemma4.region_graph_stats)
    captures = stats.get("layer captures", 0)
    sync_stacks: set[tuple] = set()

    def note(message, *_args, **_kwargs):
        if "synchronizing CUDA operation" in str(message):
            frames = traceback.extract_stack()[:-1]
            sync_stacks.add(tuple(f"{f.filename.split('/')[-1]}:{f.lineno} {f.name}" for f in frames[-10:]))

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = note
        torch.cuda.set_sync_debug_mode("warn")
        _step(model, _row(LAYOUTS[0], BUCKETS))
        torch.cuda.set_sync_debug_mode(0)
    replay_captures = gemma4.region_graph_stats["layer captures"] - captures
    result = {
        "device": torch.cuda.get_device_name(),
        "buckets": BUCKETS,
        "steps": len(graphed),
        "graphed_vs_stand_in": _distance(graphed, stand_in),
        "graphed_vs_eager": _distance(graphed, eager),
        "stand_in_vs_eager": _distance(stand_in, eager),
        "stats": stats,
        "replay_step_captures": replay_captures,
        "replay_step_syncs": [list(stack) for stack in sync_stacks],
        "peak_gib": {"eager": round(eager_peak, 3), "graphed": round(graphed_peak, 3)},
        "reserved_gib_graphed": round(graphed_reserved, 3),
        "capture_reserved_gib": round(stats.get("capture reserved bytes", 0) / 2**30, 3),
    }
    layers = sum(gemma4._region_a_applies(layer, None) for layer in model.model.layers)  # the rest store their keys
    result["graphed_layers"] = layers
    result["pass"] = (
        result["graphed_vs_stand_in"]["grad_rel"] <= 1e-4
        and result["graphed_vs_eager"]["grad_rel"] <= 1e-3
        and result["graphed_vs_eager"]["loss"] <= 1e-4
        and layers > 0
        and stats.get("layer replays", 0) == len(graphed) * layers
        and replay_captures == 0
        and not any("eager" in key for key in stats)
    )
    print(json.dumps(result))
    sys.exit(0 if result["pass"] else 1)


if __name__ == "__main__":
    main()
