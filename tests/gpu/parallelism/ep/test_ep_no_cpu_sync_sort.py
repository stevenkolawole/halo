#!/usr/bin/env python
"""The expert compute on device receive counts (the Gemma 4 layer graphs' dispatch): equal to the host-count path, and what its uncompacted slots cost.

Under ``do_cpu_sync=False`` DeepEP V2 hands back a worst-case-sized receive whose padding rows and non-local slots
carry ``-1``, with the counts as a device tensor. The compute sorts the ``-1`` slots into a trailing zero-weight group
outside the products' offsets instead of compacting them. Part one checks output, token and weight gradients bitwise
against the host-count path. Part two times forward plus backward and reads peak memory of both paths at Gemma 4's
expert shape (hidden 2,816, 16 local experts, top 8), where about 7 of 8 slots of a received row are not local.
"""

import json
import sys

import torch
from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock

from halo.distributed.expert_parallel.deepep.backends import device_recv_counts
from halo.distributed.expert_parallel.families.qwen3 import EPQwen3MoELayer
from halo.distributed.expert_parallel.moe_layer import compute as expert_compute
from tests.common.ep_reference import dispatched_receive_counts, received_expert_ids
from tests.common.ep_stubs import stubbed_rank_ep_layer
from tests.common.grouped_gemm_layers import gemm_layer
from tests.common.models import TINY_QWEN3_MOE_CONFIG

# Gemma 4 26B-A4B's experts at ep8: 128 experts, top 8, 3,616 tokens per rank.
GEMMA_HIDDEN, GEMMA_INTER, GEMMA_EXPERTS, GEMMA_TOP_K, GEMMA_EP, GEMMA_TOKENS = 2816, 704, 128, 8, 8, 3616


def receive(experts_per_rank: int, top_k: int, ep_size: int, tokens: int, worst_rows: int, seed: int):
    """Local ids of a DeepEP receive (``-1`` where another rank owns the expert), padded with all ``-1`` rows."""
    real = received_expert_ids(tokens, top_k, experts_per_rank, ep_size, seed)
    pad = torch.full((max(worst_rows - real.shape[0], 0), top_k), -1, dtype=real.dtype)
    return torch.cat([real, pad]), real.shape[0]


def run_paths(layer, experts, seed, hidden, *, timed: bool, density_ep: int):
    # The stand-in layer is ep2; the factor scales the prefix to 2x a balanced rank at the receive's own ep size.
    prefix_factor = 2.0 * layer.ep_size / density_ep
    device = experts.device
    E = layer.experts_per_rank
    g = torch.Generator().manual_seed(seed + 1)
    tokens0 = torch.randn(experts.shape[0], hidden, generator=g).to(device, torch.bfloat16)
    weights0 = torch.rand(experts.shape[0], experts.shape[1], generator=g).to(device)
    grad_out = torch.randn(experts.shape[0], hidden, generator=g).to(device, torch.bfloat16)
    results, costs = [], []
    paths = (
        ("host counts, compacted by count", dispatched_receive_counts(layer, experts), None),
        ("device counts, every slot", device_recv_counts(experts, E), 0.0),
        ("device counts, prefix of 2x a balanced rank", device_recv_counts(experts, E), prefix_factor),
    )
    for name, counts, factor in paths:
        if factor is not None:
            expert_compute.DEVICE_COUNT_SLOT_FACTOR = factor

        def step():
            tokens = tokens0.clone().requires_grad_(True)
            weights = weights0.clone().requires_grad_(True)
            out = layer._compute_experts_grouped(tokens, experts, weights, torch.bfloat16, recv_counts=counts)
            torch.autograd.backward(out, grad_out)
            return out.detach(), tokens.grad, weights.grad

        results.append(step())
        if timed:
            for _ in range(3):
                step()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(20):
                step()
            end.record()
            torch.cuda.synchronize()
            costs.append(
                {
                    "path": name,
                    "ms_fwd_bwd": start.elapsed_time(end) / 20,
                    "peak_gib_above_inputs": (torch.cuda.max_memory_allocated() - base) / 2**30,
                }
            )
    return results, costs


def compare(tag, results):
    findings = []
    for variant, other in zip(("every slot", "prefix"), results[1:], strict=False):
        for name, a, b in zip(("output", "token grad", "weight grad"), results[0], other, strict=True):
            if not torch.isfinite(b).all():
                findings.append(f"{tag}, {variant}: {name} not finite under no-sync")
            elif not torch.equal(a, b):
                findings.append(
                    f"{tag}, {variant}: {name} differs, max abs {(a.float() - b.float()).abs().max().item():.3e}"
                )
    return findings


def gemma_layer(device):
    fields = {
        **TINY_QWEN3_MOE_CONFIG,
        "hidden_size": GEMMA_HIDDEN,
        "moe_intermediate_size": GEMMA_INTER,
        "num_experts": GEMMA_EXPERTS // GEMMA_EP * 2,
        "num_experts_per_tok": GEMMA_TOP_K,
    }
    torch.manual_seed(0)
    block = Qwen3MoeSparseMoeBlock(Qwen3MoeConfig(**fields))
    for p in block.parameters():
        torch.nn.init.normal_(p, std=0.02)
    return stubbed_rank_ep_layer(EPQwen3MoELayer, block.to(torch.bfloat16), 2, 2, 0, grouped=True).to(device)


def main() -> int:
    device = torch.device("cuda", 0)
    findings, report = [], {}
    gpt_oss = gemm_layer("gpt_oss", "ep2", "defaults", device)
    experts, _ = receive(gpt_oss.experts_per_rank, gpt_oss.top_k, 4, 512, 700, 0)
    experts = experts.to(device)
    tokens = torch.zeros(experts.shape[0], gpt_oss.hidden_dim, device=device, dtype=torch.bfloat16)
    try:
        gpt_oss._compute_experts_grouped(
            tokens,
            experts,
            torch.ones_like(experts, dtype=torch.float32),
            torch.bfloat16,
            recv_counts=device_recv_counts(experts, gpt_oss.experts_per_rank),
        )
        findings.append(
            "gpt_oss: the no-sync counts were accepted, but its expert biases cannot take the padding group"
        )
    except RuntimeError as error:
        if "device receive counts" not in str(error):
            raise
    for family in ("qwen3_moe", "qwen3_5_moe"):
        layer = gemm_layer(family, "ep2", "defaults", device)
        for seed in (0, 1, 2):
            experts, _ = receive(layer.experts_per_rank, layer.top_k, 4, 512, 700, seed)
            results, _ = run_paths(layer, experts.to(device), seed, layer.hidden_dim, timed=False, density_ep=4)
            findings += compare(f"{family} seed {seed}", results)

    layer = gemma_layer(device)
    for worst in (False, True):
        experts, real_rows = receive(
            layer.experts_per_rank,
            GEMMA_TOP_K,
            GEMMA_EP,
            GEMMA_TOKENS * GEMMA_EP,
            GEMMA_TOKENS * GEMMA_EP if worst else 0,
            7,
        )
        experts = experts.to(device)
        valid = int(((experts >= 0) & (experts < layer.experts_per_rank)).sum())
        results, costs = run_paths(layer, experts, 7, GEMMA_HIDDEN, timed=True, density_ep=GEMMA_EP)
        tag = "gemma worst-case rows" if worst else "gemma received rows only"
        findings += compare(tag, results)
        report[tag] = {
            "rows": experts.shape[0],
            "real_rows": real_rows,
            "slots": experts.numel(),
            "valid_slots": valid,
            "costs": costs,
        }
    print("COSTS", json.dumps(report, indent=1))
    for line in findings:
        print("FAIL", line)
    print("NO_CPU_SYNC_SORT", "pass" if not findings else f"fail ({len(findings)})")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
