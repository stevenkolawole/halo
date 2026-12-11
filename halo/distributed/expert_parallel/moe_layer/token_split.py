"""Expert rows split across the EP group per forward: a busy rank's hottest experts send their last rows to copies on the
least loaded ranks, planned from that layer's own counts and the same on every rank. Exact: every row meets the weights
it always met, and each copy's gradient joins its owner's before the clip."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from halo.env import env_flag
from halo.models.gradient_checkpointing import active_recompute_scope, counts_toward_expert_load
from halo.runtime.ranks import is_global_main_process

if TYPE_CHECKING:
    from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase

logger = logging.getLogger(__name__)

TOKEN_SPLIT = env_flag("HALO_EP_TOKEN_SPLIT", False)
# Copies per layer and forward. Each costs one expert's weights out and its gradient back, so the busiest rank is
# trimmed only to within 1/20 over the mean.
MAX_COPIES = 8
_TARGET_OVER_MEAN = (21, 20)

# One copy: ``(expert, owner rank, helper rank, rows)``; the last ``rows`` of the expert's rows in global order move.
Copy = tuple[int, int, int, int]


def plan_token_split(every: Sequence[Sequence[int]], max_copies: int = MAX_COPIES) -> list[Copy]:
    """The copies for one layer from ``every[rank][expert]``, the rows each rank routed to each expert: while the
    busiest rank is over the target, its heaviest uncopied expert moves the rows the busiest is over the mean (at most
    what the least loaded rank is under) to that rank. Integers only, ties by id, so every rank plans alike."""
    ranks, experts = len(every), len(every[0])
    owned = experts // ranks
    load = [sum(column) for column in zip(*every, strict=True)]
    total = sum(load)
    held = [sum(load[r * owned : (r + 1) * owned]) for r in range(ranks)]
    over, under = _TARGET_OVER_MEAN
    copies: list[Copy] = []
    copied: set[int] = set()
    while len(copies) < max_copies:
        busiest = max(range(ranks), key=lambda r: (held[r], -r))
        if held[busiest] * ranks * under <= total * over:
            break
        candidates = [e for e in range(busiest * owned, (busiest + 1) * owned) if e not in copied and load[e]]
        if not candidates:
            break
        expert = min(candidates, key=lambda e: (-load[e], e))
        helper = min(range(ranks), key=lambda r: (held[r], r))
        rows = min((held[busiest] * ranks - total) // ranks, (total - held[helper] * ranks) // ranks, load[expert])
        if rows <= 0:
            break
        copies.append((expert, busiest, helper, rows))
        copied.add(expert)
        held[busiest] -= rows
        held[helper] += rows
    return copies


class ExpertTokenSplit:
    """One layer's split. Every rank has ``slots`` dispatch seats: its own experts, then one per copy it may hold.
    ``held`` maps each expert weight to the copies this rank holds in the current forward, as gradient leaves;
    ``pending`` keeps each training forward's copies until their gradients go home."""

    def __init__(self, layer: EPMoELayerBase):
        config = layer.ep_config
        if not layer._use_grouped_mm:
            raise ValueError(
                "HALO_EP_TOKEN_SPLIT needs the grouped expert path; the per-expert loop has no copy seats."
            )
        if layer.expert_tp_size > 1 or config.experts_fsdp_managed:
            raise ValueError(
                "HALO_EP_TOKEN_SPLIT supports neither expert tensor parallelism nor FSDP-managed experts: copy "
                "gradients are added to whole local expert rows."
            )
        self.group, self.rank, self.ranks = config.dispatch_ep_group, config.dispatch_ep_rank, config.ep_size
        self.owned = layer.experts_per_rank
        self.slots = self.owned + MAX_COPIES
        self.held: dict[str, torch.Tensor] = {}
        self.pending: list[tuple[list[Copy], dict[str, torch.Tensor]]] = []
        if is_global_main_process():  # the line a speed arm greps to prove the split is on
            logger.warning("Token split on: %d experts and %d copy seats per rank", self.owned, MAX_COPIES)

    def route(self, layer: EPMoELayerBase, experts: torch.Tensor) -> torch.Tensor:
        """COLLECTIVE over the EP group. The dispatch seats of ``experts`` (global ids, ``[T, top_k]``) with the moved
        rows on their copies' seats; fetches the copies this rank holds. A checkpoint recompute replays both."""
        if layer.expert_seats is not None or layer._expert_lora_attrs or layer._lowp is not None:
            raise ValueError("HALO_EP_TOKEN_SPLIT supports neither expert placement, expert LoRA nor lowp experts.")
        scope = active_recompute_scope()
        slot = scope.slot(layer, "token_split") if scope is not None else None
        if slot is not None and scope.is_recompute:
            self.held = slot["held"]
            return slot["seats"]
        flat = experts.flatten()
        # One-hot sums: CUDA's bincount refuses deterministic mode.
        mine = (flat[:, None] == torch.arange(layer.num_experts, device=flat.device)).sum(0, dtype=torch.int32)
        gathered = torch.empty(self.ranks * mine.numel(), dtype=torch.int32, device=mine.device)
        dist.all_gather_into_tensor(gathered, mine, group=self.group)
        # The one host read per layer: the weight exchange below takes its sizes on the host.
        every = gathered.view(self.ranks, -1).tolist()
        copies = plan_token_split(every)
        seats = (experts // self.owned) * self.slots + experts % self.owned
        filled = [0] * self.ranks
        for expert, _owner, helper, rows in copies:
            seat = helper * self.slots + self.owned + filled[helper]
            filled[helper] += 1
            earlier = sum(every[r][expert] for r in range(self.rank))
            keep = sum(row[expert] for row in every) - rows - earlier
            picked = flat == expert
            moved = picked & (picked.cumsum(0) > keep)
            seats = torch.where(moved.view_as(experts), seat, seats)
        self.held = self._fetch(layer, copies)
        if slot is not None:
            slot.update(seats=seats, held=self.held)
        if copies and layer.training and counts_toward_expert_load():
            self.pending.append((copies, self.held))
        return seats

    @torch.no_grad()
    def _fetch(self, layer: EPMoELayerBase, copies: list[Copy]) -> dict[str, torch.Tensor]:
        """COLLECTIVE when ``copies``: each owner sends its copied rows of every expert weight; the copies this rank
        holds come back as leaves, in the order of their seats."""
        if not copies:
            return {}
        params = layer._base_expert_named_params()
        outgoing: dict[int, list[torch.Tensor]] = {}
        incoming: dict[int, list[int]] = {}
        for index, (expert, owner, helper, _) in enumerate(copies):
            if owner == self.rank:
                row = expert - owner * self.owned
                outgoing.setdefault(helper, []).append(torch.cat([param[row].reshape(-1) for _, param in params]))
            if helper == self.rank:
                incoming.setdefault(owner, []).append(index)
        rows = dict(exchange_rows(outgoing, incoming, params, self.group, self.ranks))
        mine = [rows[index] for index, (_, _, helper, _) in enumerate(copies) if helper == self.rank]
        if not mine:
            return {}
        stacked, held, start = torch.stack(mine), {}, 0
        for name, param in params:
            width = param[0].numel()
            leaf = stacked[:, start : start + width].reshape(len(mine), *param.shape[1:]).clone()
            held[name] = leaf.requires_grad_(param.requires_grad)
            start += width
        return held

    def bank(self, name: str, weight: torch.Tensor) -> torch.Tensor:
        """``weight`` with the copies this rank holds appended after its own experts."""
        copies = self.held.get(name)
        return weight if copies is None else torch.cat([weight, copies.to(weight.dtype)])

    @property
    def held_count(self) -> int:
        return next(iter(self.held.values())).shape[0] if self.held else 0


def exchange_rows(
    outgoing: dict[int, list[torch.Tensor]],
    incoming: dict[int, list[object]],
    params: Sequence[tuple[str, torch.Tensor]],
    group,
    ranks: int,
):
    """COLLECTIVE over ``group``: ``outgoing[peer]`` holds flat rows of one expert's weights each, sent in order;
    ``incoming[peer]`` the tag of each row expected from that peer. Yields ``(tag, row)``."""
    dtypes = {param.dtype for _, param in params}
    if len(dtypes) != 1:
        raise ValueError(f"HALO_EP_TOKEN_SPLIT needs one dtype across expert weights, got {sorted(map(str, dtypes))}.")
    (dtype,), device = dtypes, params[0][1].device
    width = sum(param[0].numel() for _, param in params)
    sent = [
        torch.cat(outgoing[r]).to(dtype) if r in outgoing else torch.empty(0, dtype=dtype, device=device)
        for r in range(ranks)
    ]
    received = torch.empty(width * sum(len(tags) for tags in incoming.values()), dtype=dtype, device=device)
    sizes_in = [width * len(incoming.get(r, [])) for r in range(ranks)]
    dist.all_to_all_single(received, torch.cat(sent), sizes_in, [t.numel() for t in sent], group=group)
    rows = iter(received.view(-1, width))
    for r in range(ranks):
        for tag in incoming.get(r, []):
            yield tag, next(rows)


@torch.no_grad()
def fold_token_split_grads(layers: Sequence[EPMoELayerBase]) -> None:
    """COLLECTIVE over the EP group, before the clip and the expert divide: every pending copy's gradient is added to
    its owner's expert row, then dropped. A no-op once folded."""
    layers = [layer for layer in layers if getattr(layer, "token_split", None) is not None]
    if not any(layer.token_split.pending for layer in layers):
        return
    outgoing: dict[int, list[torch.Tensor]] = {}
    incoming: dict[int, list[tuple[EPMoELayerBase, int]]] = {}
    split = layers[0].token_split
    for layer in layers:
        params = layer._base_expert_named_params()
        for copies, held in layer.token_split.pending:
            seat = 0
            for expert, owner, helper, _ in copies:
                if helper == split.rank:
                    grads = [held[name].grad for name, _ in params]
                    flat = [
                        torch.zeros_like(held[name][seat]) if g is None else g[seat]
                        for (name, _), g in zip(params, grads, strict=True)
                    ]
                    outgoing.setdefault(owner, []).append(torch.cat([g.reshape(-1) for g in flat]))
                    seat += 1
                if owner == split.rank:
                    incoming.setdefault(helper, []).append((layer, expert - owner * split.owned))
        layer.token_split.pending = []
    params = layers[0]._base_expert_named_params()
    for (layer, row), grad in exchange_rows(outgoing, incoming, params, split.group, split.ranks):
        start = 0
        for _, param in layer._base_expert_named_params():
            width = param[0].numel()
            if param.grad is None:
                param.grad = torch.zeros_like(param)
            param.grad[row] += grad[start : start + width].view_as(param[row]).to(param.grad.dtype)
            start += width
