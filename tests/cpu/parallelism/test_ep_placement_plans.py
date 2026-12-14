"""ep_placement_plans: only the first N plans of steps 1, 2, 4, ... are made, and counting stops after the last."""

from types import SimpleNamespace

import pytest

from halo.distributed.expert_parallel.moe_layer import expert_seats


def _placement(plans: int):
    placement = object.__new__(expert_seats.ExpertPlacement)
    placement._steps, placement._plan, placement.plans, made = 0, [], plans, []
    placement.layers = [SimpleNamespace(expert_seats=SimpleNamespace(counting=True))]
    placement._replan = lambda: made.append(placement._steps)
    placement._seat = lambda plan: None
    return placement, made


@pytest.mark.parametrize(("plans", "expected"), [(0, [1, 2, 4, 8, 16, 32]), (1, [1]), (3, [1, 2, 4])])
def test_only_the_first_plans_are_made(plans, expected):
    placement, made = _placement(plans)
    for _ in range(50):
        placement.after_step()
    assert made == expected
    assert placement.layers[0].expert_seats.counting == (plans == 0)


def test_counting_stops_after_the_last_plan_and_reseating_keeps_it_off():
    placement, _ = _placement(1)
    seats = expert_seats.ExpertSeats(4, "cpu")
    placement.layers = [SimpleNamespace(expert_seats=seats)]
    placement.after_step()
    seats.assign([1, 0, 2, 3])
    seats.record([1, 2, 3, 4])
    assert not seats.counting and seats.received is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
