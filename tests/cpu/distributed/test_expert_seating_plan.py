#!/usr/bin/env python
"""Expert seating plans: every expert sits once, every rank holds equally many, and the swaps after the greedy seating
never leave the busiest rank heavier than the greedy seating alone."""

import random

import pytest

from halo.distributed.expert_parallel.moe_layer.expert_seats import busiest_load, plan_seating


def _greedy(load: list[int], ranks: int) -> list[int]:
    seats = len(load) // ranks
    held: list[list[int]] = [[] for _ in range(ranks)]
    total = [0] * ranks
    for expert in sorted(range(len(load)), key=lambda e: (-load[e], e)):
        rank = min((r for r in range(ranks) if len(held[r]) < seats), key=lambda r: (total[r], r))
        held[rank].append(expert)
        total[rank] += load[expert]
    return [expert for experts in held for expert in sorted(experts)]


@pytest.mark.parametrize("ranks", [2, 4, 8])
def test_swaps_seat_every_expert_once_and_never_load_the_busiest_rank_more(ranks):
    draw = random.Random(ranks)
    for _ in range(500):
        load = [draw.randint(0, 1000) for _ in range(ranks * draw.choice([1, 2, 4, 8]))]
        plan = plan_seating(load, ranks)
        assert sorted(plan) == list(range(len(load)))
        assert busiest_load(load, plan, ranks) <= busiest_load(load, _greedy(load, ranks), ranks)


def test_a_swap_lowers_the_busiest_rank_the_greedy_seating_leaves_heavy():
    # Greedy seats 4 and 1 on one rank and the three 2s on the other, which ends at 7 when the seat-count limit fills
    # it with the last 1; swapping a 2 for that 1 gives 6 and 6.
    load = [1, 1, 2, 2, 2, 4]
    assert busiest_load(load, _greedy(load, 2), 2) == 7
    assert busiest_load(load, plan_seating(load, 2), 2) == 6


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
