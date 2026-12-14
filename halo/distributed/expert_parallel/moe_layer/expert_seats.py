"""Experts seated on ranks by counted load, so every rank of an EP group has about the same expert work. The run counts
its own first steps, then swaps expert rows and their optimizer state between ranks. Router picks keep their expert ids,
and the experts go home before anything is saved or loaded, so checkpoints hold the layout they always did."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

if TYPE_CHECKING:
    from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase

# A new plan must take this share off the busiest rank's load to be worth the swap.
_MIN_GAIN = 0.05


def busiest_load(load: Sequence[int], seating: Sequence[int], ranks: int) -> int:
    """The load of the busiest rank when seat ``s``, on rank ``s // (experts / ranks)``, holds expert ``seating[s]``."""
    seats = len(load) // ranks
    return max(sum(load[expert] for expert in seating[r * seats : (r + 1) * seats]) for r in range(ranks))


def plan_seating(load: Sequence[int], ranks: int) -> list[int]:
    """The expert on each seat, every rank holding equally many: the heaviest expert first onto the idlest rank, then
    swaps that lower the busiest rank. Pure, so every rank derives the same plan."""
    seats = len(load) // ranks
    held: list[list[int]] = [[] for _ in range(ranks)]
    total = [0] * ranks
    for expert in sorted(range(len(load)), key=lambda e: (-load[e], e)):
        rank = min((r for r in range(ranks) if len(held[r]) < seats), key=lambda r: (total[r], r))
        held[rank].append(expert)
        total[rank] += load[expert]
    # Then the swap of one expert of the busiest rank with a lighter one elsewhere that lowers that rank the most, while
    # any lowers it: each swap leaves the other rank under the old busiest load, so the loads fall and the loop ends.
    while True:
        busiest = max(range(ranks), key=lambda r: (total[r], -r))
        best = None
        for rank in range(ranks):
            for mine in held[busiest]:
                for theirs in held[rank]:
                    moved = load[mine] - load[theirs]
                    if moved > 0 and total[rank] + moved < total[busiest]:
                        after = max(total[busiest] - moved, total[rank] + moved)
                        if best is None or after < best[0]:
                            best = (after, rank, mine, theirs, moved)
        if best is None:
            break
        _, rank, mine, theirs, moved = best
        held[busiest][held[busiest].index(mine)], held[rank][held[rank].index(theirs)] = theirs, mine
        total[busiest] -= moved
        total[rank] += moved
    return [expert for experts in held for expert in sorted(experts)]


class ExpertSeats:
    """Which expert sits where in one MoE layer, and what this rank's seats have received since the last plan."""

    def __init__(self, num_experts: int, device: torch.device):
        self.home = list(range(num_experts))
        self.device = device
        self.counting = True
        self.assign(self.home)

    def assign(self, seating: Sequence[int]) -> None:
        self.seating = list(seating)
        seat_of = sorted(self.home, key=self.seating.__getitem__)
        self._seat_of = torch.tensor(seat_of, device=self.device)
        self.received: list[int] | None = None

    @property
    def at_home(self) -> bool:
        return self.seating == self.home

    def route(self, experts: torch.Tensor) -> torch.Tensor:
        """The seats of the router's picks, which is what the dispatch takes for expert ids."""
        return experts if self.at_home else self._seat_of[experts.long()].to(experts.dtype)

    def record(self, recv_counts: Sequence[int] | torch.Tensor) -> None:
        """Add one dispatch's receive counts: host ints from DeepEP, or a device tensor under ep_receive_counts_on_device,
        summed on the device and read once, between optimizer steps. Nothing is kept once no plan is left to read it."""
        if not self.counting:
            return
        if isinstance(recv_counts, torch.Tensor):
            received = self.received
            self.received = recv_counts.clone() if received is None else received + recv_counts  # pyright: ignore[reportAttributeAccessIssue, reportOperatorIssue]
            return
        self.received = [a + b for a, b in zip(self.received or [0] * len(recv_counts), recv_counts, strict=True)]


def _seats_of(layer: EPMoELayerBase) -> ExpertSeats:
    """The seats :class:`ExpertPlacement` gave ``layer`` at construction."""
    seats = layer.expert_seats
    if seats is None:
        raise RuntimeError(f"{type(layer).__name__} has no expert seats: ExpertPlacement seats every layer it holds.")
    return seats


class ExpertPlacement:
    """The seating of every MoE layer of a model on one EP group. Everything it moves, it moves between optimizer steps:
    a collective of another kind within a forward or backward would stall DeepEP's barrier."""

    def __init__(self, layers: Sequence[EPMoELayerBase], optimizer: torch.optim.Optimizer):
        config = layers[0].ep_config
        self.group, self.rank, self.ranks = config.dispatch_ep_group, config.dispatch_ep_rank, config.ep_size
        self.layers, self.optimizer = list(layers), optimizer
        for layer in self.layers:
            layer.expert_seats = ExpertSeats(layer.num_experts, layer.expert_named_params()[0][1].device)
        self._plan = [_seats_of(layer).home for layer in self.layers]
        self._steps = 0
        # One plan keeps the first seating: each later plan reads every layer's counts and moves expert rows and their
        # optimizer state, about 20 ms of Small 4's mean step on 8 B300s.
        self.plans = (
            type(layers[0]).EXPERT_PLACEMENT_PLANS if config.placement_plans is None else config.placement_plans
        )

    def before_step(self) -> None:
        """Give a moved layer's unused experts the zero gradient they have beside a used one. Without it a rank whose
        seats all stayed empty would skip the step, and its experts would come home with another step count."""
        for layer, seating in zip(self.layers, self._plan, strict=True):
            if seating != _seats_of(layer).home:
                for _, param in layer.expert_named_params():
                    if param.grad is None:
                        param.grad = torch.zeros_like(param)

    def after_step(self) -> None:
        """COLLECTIVE, after every optimizer step: plan after steps 1, 2, 4, ..., and reseat what a save sent home."""
        self._steps += 1
        if self._steps.bit_count() == 1 and self._plans_left():
            self._replan()
            if self.plans and self._steps.bit_length() >= self.plans:
                for layer in self.layers:
                    layer.expert_seats.counting = False  # pyright: ignore[reportOptionalMemberAccess]
        self._seat(self._plan)

    def _plans_left(self) -> bool:
        """Whether this step's plan is among the first ``plans``."""
        return not self.plans or self._steps.bit_length() <= self.plans

    def go_home(self) -> None:
        """COLLECTIVE. Every expert back on the rank a checkpoint expects it on, until the next optimizer step."""
        self._seat([_seats_of(layer).home for layer in self.layers])

    def _replan(self) -> None:
        mine = torch.zeros(len(self.layers), self.layers[0].num_experts + 1, dtype=torch.int64)
        for row, layer in zip(mine, self.layers, strict=True):
            seats, first = _seats_of(layer), self.rank * layer.experts_per_rank
            if seats.received is not None:
                row[seats.seating[first : first + layer.experts_per_rank]] = torch.as_tensor(seats.received).to(
                    row.device, row.dtype
                )
                seats.received = None
            # Rows can change ranks only where these agree: the optimizer keeps one count for all of a rank's experts.
            row[-1] = int(self.optimizer.state.get(layer.expert_named_params()[0][1], {}).get("step", 0))
        mine = mine.to(_seats_of(self.layers[0]).device)
        every = [torch.empty_like(mine) for _ in range(self.ranks)]
        dist.all_gather(every, mine, group=self.group)
        every = torch.stack(every).cpu()
        for index, load in enumerate(every[..., :-1].sum(0).tolist()):
            # A rank whose experts all went unused takes no step, which a seating among other experts cannot reproduce.
            seats = len(load) // self.ranks
            idle = any(not any(load[r * seats : (r + 1) * seats]) for r in range(self.ranks))
            if idle or len(set(every[:, index, -1].tolist())) > 1:
                continue
            plan = plan_seating(load, self.ranks)
            if busiest_load(load, plan, self.ranks) < busiest_load(load, self._plan[index], self.ranks) * (
                1 - _MIN_GAIN
            ):
                self._plan[index] = plan

    @torch.no_grad()
    def _seat(self, plan: Sequence[Sequence[int]]) -> None:
        for layer, seating in zip(self.layers, plan, strict=True):
            if _seats_of(layer).seating == seating:
                continue
            # An update deferred to the next forward (ep_defer_expert_updates) must land on the rows it was computed for.
            getattr(self.optimizer, "flush_deferred_updates", lambda: None)()
            for _, param in layer.expert_named_params():
                state = self.optimizer.state.get(param, {})
                per_row = [value for value in state.values() if torch.is_tensor(value) and value.shape == param.shape]
                for tensor in [param, *per_row]:
                    self._move_rows(tensor, _seats_of(layer).seating, seating)
            _seats_of(layer).assign(seating)

    def _move_rows(self, tensor: torch.Tensor, now: Sequence[int], then: Sequence[int]) -> None:
        """Rearrange the group's rows of ``tensor`` from seating ``now`` to ``then``, in place."""
        rows = tensor.shape[0]
        seat_now = {expert: seat for seat, expert in enumerate(now)}
        sources = [[seat_now[expert] for expert in then[r * rows : (r + 1) * rows]] for r in range(self.ranks)]
        send = [[seat % rows for seat in sources[r] if seat // rows == self.rank] for r in range(self.ranks)]
        take = [[row for row, seat in enumerate(sources[self.rank]) if seat // rows == r] for r in range(self.ranks)]
        sent = tensor[[row for peer in send for row in peer]]
        received = torch.empty_like(sent)
        dist.all_to_all_single(received, sent, [len(p) for p in take], [len(p) for p in send], group=self.group)
        tensor[[row for peer in take for row in peer]] = received


def find_placement_refusal(layers: Sequence[EPMoELayerBase]) -> str | None:
    """Why the experts of ``layers`` stay home, or None. Only what the tests cover is moved."""
    if not layers or layers[0].ep_size == 1:
        return "no expert is distributed"
    config = layers[0].ep_config
    if not config.expert_placement:
        return "ep_expert_placement is off"
    if config.expert_tp_size > 1 or config.sweep_reduces_across_replicas or config.spans_domains:
        return "it needs one EP group within one NVLink domain, without expert TP"
    if not all(layer.SUPPORTS_EXPERT_PLACEMENT for layer in layers):
        return f"not verified on {type(layers[0]).__name__}"
    if any(layer.has_expert_lora or layer._lowp is not None for layer in layers):
        return "not verified with expert LoRA or low-precision experts"
    params = [param for layer in layers for _, param in layer.expert_named_params()]
    if not all(param.requires_grad and not isinstance(param, DTensor) for param in params):
        return "the experts are frozen or sharded by FSDP"
    return None
