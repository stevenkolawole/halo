#!/usr/bin/env python
"""Per-kernel GPU time of the expert compute's host-count and no-sync prefix paths at Gemma's shape, worst-case rows."""

import sys

import torch
from torch.profiler import ProfilerActivity, profile

from halo.distributed.expert_parallel.deepep.backends import device_recv_counts
from tests.common.ep_reference import dispatched_receive_counts
from tests.gpu.parallelism.ep.test_ep_no_cpu_sync_sort import (
    GEMMA_EP,
    GEMMA_HIDDEN,
    GEMMA_TOKENS,
    GEMMA_TOP_K,
    gemma_layer,
    receive,
)


def main() -> int:
    device = torch.device("cuda", 0)
    layer = gemma_layer(device)
    E = layer.experts_per_rank
    experts, _ = receive(E, GEMMA_TOP_K, GEMMA_EP, GEMMA_TOKENS * GEMMA_EP, GEMMA_TOKENS * GEMMA_EP, 7)
    experts = experts.to(device)
    g = torch.Generator().manual_seed(8)
    tokens0 = torch.randn(experts.shape[0], GEMMA_HIDDEN, generator=g).to(device, torch.bfloat16)
    weights0 = torch.rand(experts.shape, generator=g).to(device)
    grad_out = torch.randn(experts.shape[0], GEMMA_HIDDEN, generator=g).to(device, torch.bfloat16)
    for name, counts, factor in (
        ("host", dispatched_receive_counts(layer, experts), None),
        ("prefix", device_recv_counts(experts, E), 2.0 * layer.ep_size / GEMMA_EP),
    ):
        if factor is not None:
            layer.ep_config.receive_slot_factor = factor

        def step():
            tokens = tokens0.clone().requires_grad_(True)
            weights = weights0.clone().requires_grad_(True)
            out = layer._compute_experts_grouped(tokens, experts, weights, torch.bfloat16, recv_counts=counts)
            torch.autograd.backward(out, grad_out)

        for _ in range(3):
            step()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(5):
                step()
            torch.cuda.synchronize()
        total = 0.0
        rows = []
        for e in prof.key_averages():
            ms = e.device_time_total / 1000 / 5
            if ms > 0 and e.device_type.name == "CUDA":
                rows.append((ms, e.count // 5, e.key[:110]))
                total += ms
        print(f"=== {name}: {total:.3f} ms GPU per step")
        for ms, n, key in sorted(rows, reverse=True)[:25]:
            print(f"  {ms:7.3f} ms  x{n:<3d} {key}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
