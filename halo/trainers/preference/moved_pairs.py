"""SMPO pairs forwarded on the rank with room. The ranks meet in every MoE layer, so the one with the longest pairs holds
up the rest. Only the forward moves: the owner gets each token's log-prob back and computes its own loss, since the
clip's percentile is over the owner's tokens and a moved pair would change it."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
import torch.nn.functional as F

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, next_token_targets
from halo.runtime.collectives import all_gather_cat

# A plan that takes a smaller share off the slowest rank's tokens is not worth its collectives.
MIN_SHARE_SAVED = 0.05


def plan_pairs(costs: list[int], ranks: int, *, equal_counts: bool = False) -> list[list[int]] | None:
    """Per rank, the pairs it forwards, numbered across ranks in rank order: longest first, each to the least loaded
    rank. ``None`` keeps every pair at home: too little to save, or a short batch, whose missing pairs cost 0.
    ``equal_counts`` gives every rank as many as it brought."""
    per_rank = len(costs) // ranks
    load, plan = [0] * ranks, [[] for _ in range(ranks)]
    for pair in sorted(range(len(costs)), key=lambda pair: -costs[pair]):
        open_ranks = [rank for rank in range(ranks) if not equal_counts or len(plan[rank]) < per_rank]
        rank = min(open_ranks, key=load.__getitem__)
        load[rank] += costs[pair]
        plan[rank].append(pair)
    slowest = max(sum(costs[start : start + per_rank]) for start in range(0, len(costs), per_rank))
    return None if 0 in costs or max(load) > (1 - MIN_SHARE_SAVED) * slowest else plan


class MovedPairs:
    """The rows this rank forwards under one step's plan, and the way back for their log-probs."""

    def __init__(self, input_ids: torch.Tensor, labels: torch.Tensor, lengths: list[list[int]], plan: list[list[int]]):
        """COLLECTIVE over the default group. ``input_ids`` and ``labels`` are this rank's ``concatenate_pairs`` rows,
        ``lengths`` every rank's pairs."""
        self.ranks, self.rank = len(plan), dist.get_rank()
        pairs, mine = labels.size(0) // 2, plan[self.rank]
        self.width = max(max(chosen, rejected) for _, chosen, rejected in lengths)
        rows = [
            F.pad(ids, (0, self.width - ids.size(1)), value=fill)
            for ids, fill in ((input_ids, 0), (labels, LABEL_IGNORE_INDEX))
        ]
        self._home_targets = next_token_targets(rows[1])
        chosen_rows = [pair // pairs * 2 * pairs + pair % pairs for pair in mine]
        self._rows = torch.tensor(chosen_rows + [row + pairs for row in chosen_rows], device=labels.device)
        everyone = all_gather_cat(torch.stack(rows, dim=1), 0, None, self.ranks)
        self.input_ids, self.labels = everyone[self._rows].unbind(dim=1)
        self.lengths = [lengths[pair] for pair in mine]

    def return_home(
        self, logits: torch.Tensor, logps: torch.Tensor, sequence: torch.Tensor, column: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """COLLECTIVE, in the backward too. Scores of the forwarded tokens in, those of this rank's own rows out: the
        mean logit per token (all the metrics read), log-probs, scored mask and row. Every rank joins with a graph, as
        the plan gives each one a pair."""
        means = logits.detach().mean(dim=-1, dtype=torch.float32)[0]
        scores = torch.stack([logps.float(), means])
        slots = scores.new_zeros(2, self.ranks * self._home_targets.numel())
        # Every slot has one writer, so the sum is a copy; its backward hands the writer the owner's gradient.
        slots = dist_nn.all_reduce(slots.index_copy(1, self._rows[sequence] * self.width + column, scores))
        logps, means = slots.view(2, self.ranks, -1)[:, self.rank]
        mask = self._home_targets.flatten() != LABEL_IGNORE_INDEX
        row = torch.arange(mask.numel(), device=mask.device) // self.width
        return means[None, :, None], logps, mask, row


def move_pairs(
    input_ids: torch.Tensor, labels: torch.Tensor, lengths: torch.Tensor, batch_size: int
) -> tuple[list[list[int]], MovedPairs | None]:
    """COLLECTIVE over the default group. This rank's ``(prompt, chosen row, rejected row)`` lengths on the host, and
    the pairs it forwards instead where moving pays. One host read, which the attention plan needs anyway."""
    ranks, pairs = dist.get_world_size(), lengths.size(0)
    everyone = all_gather_cat(F.pad(lengths, (0, 0, 0, batch_size - pairs)), 0, None, ranks).tolist()
    start = dist.get_rank() * batch_size
    costs = [chosen + rejected - max(prompt - 1, 0) for prompt, chosen, rejected in everyone]
    plan = plan_pairs(costs, ranks)
    return everyone[start : start + pairs], MovedPairs(input_ids, labels, everyone, plan) if plan is not None else None
