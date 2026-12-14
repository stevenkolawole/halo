"""The tree-attention plan of a tree-packed row: its nodes, recovered from two per-token layout columns, the index
tensors giving every token its own root-to-leaf path, and the gather that reads them. Nodes are depth-first, so ancestors
precede a node."""

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise
from typing import Literal, get_args

import numpy as np
import torch

TREE_ATTENTION_KEY = "tree_attention"

FullAttentionForm = Literal["split", "gather"]
FULL_ATTENTION_FORMS = get_args(FullAttentionForm)

# The gather form repeats a prefix once per node below it, so a wide tree gathers fan-out x prefix keys, and a GQA
# backward expands its key and value gradients to every query head.
GATHER_KEYS_PER_CALL = 1 << 19


class GatherTokens(torch.autograd.Function):
    """``index_select`` whose backward sums a token's copies in fp32. Accumulated in bf16 by the stock backward, a
    shared token's gradient is percents off at a fan-out of fifteen. ``live``, a bool per gathered key, drops the
    gradient of the padding keys of a fixed-shape plan: a varlen kernel need not write the keys no sequence holds."""

    @staticmethod
    def forward(ctx, states, index, dim, live=None):
        ctx.save_for_backward(index, live)
        ctx.dim, ctx.shape, ctx.dtype = dim, states.shape, states.dtype
        return states.index_select(dim, index)

    @staticmethod
    def backward(ctx, grad):
        index, live = ctx.saved_tensors
        if live is not None:
            view = [1] * grad.dim()
            view[ctx.dim] = live.numel()
            grad = torch.where(live.view(view), grad, 0)
        summed = torch.zeros(ctx.shape, dtype=torch.float32, device=grad.device)
        # A call's worth at a time, as the gathered gradient can be many times the row.
        for start in range(0, index.numel(), GATHER_KEYS_PER_CALL):
            piece = index[start : start + GATHER_KEYS_PER_CALL]
            summed.index_add_(ctx.dim, piece, grad.narrow(ctx.dim, start, piece.numel()).float())
        return summed.to(ctx.dtype), None, None, None


def resolve_node_depths(parents: Iterable[int]) -> list[int]:
    depths: list[int] = []
    for parent in parents:
        depths.append(0 if parent == -1 else depths[parent] + 1)
    return depths


@dataclass(frozen=True)
class NodeTable:
    starts: np.ndarray
    lengths: np.ndarray
    parents: np.ndarray

    @property
    def has_branches(self) -> bool:
        return bool((self.parents >= 0).any())


def build_node_table(position_ids: torch.Tensor, depth: torch.Tensor) -> NodeTable:
    """A node starts where the depth changes or the position does not continue. A child must continue its parent's last
    position, so a row truncated, split or reordered below tree level raises instead of attending across trees."""
    position_ids, depth = position_ids.flatten().numpy(), depth.flatten().numpy()
    boundary = np.ones(len(position_ids), dtype=bool)
    boundary[1:] = (depth[1:] != depth[:-1]) | (position_ids[1:] != position_ids[:-1] + 1)
    starts = np.flatnonzero(boundary)
    lengths = np.diff(np.append(starts, len(position_ids)))
    node_depth = depth[starts]
    parents = np.full(len(starts), -1, dtype=np.int64)
    expected_start = np.zeros(len(starts), dtype=position_ids.dtype)
    intact = node_depth[0] == 0
    for level in range(1, int(node_depth.max(initial=0)) + 1):
        above, here = np.flatnonzero(node_depth == level - 1), np.flatnonzero(node_depth == level)
        rank = np.searchsorted(above, here)
        if not rank.all():  # a node with no earlier node one level up
            intact = False
            break
        parents[here] = above[rank - 1]
        expected_start[here] = position_ids[starts[parents[here]] + lengths[parents[here]] - 1] + 1
    if not intact or (position_ids[starts] != expected_start).any():
        raise ValueError(
            "the row is not a depth-first tree layout: a node does not continue its parent's last "
            "position, or a root does not start at position 0. Tree rows must reach the collator "
            "whole (packing_strategy 'bfd', no truncation or splitting below a tree)."
        )
    return NodeTable(starts, lengths, parents)


def _expand(runs: list[tuple[int, int]]) -> np.ndarray:
    if not runs:
        return np.empty(0, dtype=np.int64)
    starts, lengths = np.asarray(runs, dtype=np.int64).T
    return np.repeat(starts - (np.cumsum(lengths) - lengths), lengths) + np.arange(lengths.sum())


def _varlen(sequences: list[list[tuple[int, int]]], side: str = "k") -> dict[str, torch.Tensor | int]:
    """Gather index and cumulative lengths, named for the side of the kernel call they feed (``q`` or ``k``)."""
    lengths = [sum(length for _, length in runs) for runs in sequences]
    return {
        f"{side}_index": torch.from_numpy(_expand([run for runs in sequences for run in runs])),
        f"cu_seqlens_{side}": torch.tensor([0, *np.cumsum(lengths)], dtype=torch.int32),
        f"max_seqlen_{side}": max(lengths),
    }


def _tail(runs: list[tuple[int, int]], budget: int) -> list[tuple[int, int]]:
    kept: list[tuple[int, int]] = []
    for start, length in reversed(runs):
        if budget <= 0:
            break
        take = min(length, budget)
        kept.append((start + length - take, take))
        budget -= take
    return kept[::-1]


def _behind_tail(
    ancestors: list[list[tuple[int, int]]], runs: list[tuple[int, int]], budget: int | None
) -> dict[str, torch.Tensor | int]:
    """One gathered sequence per node: the last ``budget`` tokens above it on its path (all for ``None``), then it."""
    return _varlen(
        [
            [*(above if budget is None else _tail(above, budget)), run]
            for above, run in zip(ancestors, runs, strict=True)
        ]
    )


def prefix_tree_tokens(tree: NodeTable) -> tuple[torch.Tensor, NodeTable]:
    """The token indices a tree row of ``tree``'s runs forwards, its nodes laid end to end, and its node table with
    offsets in that row."""
    tokens = torch.from_numpy(_expand(list(zip(tree.starts.tolist(), tree.lengths.tolist(), strict=True))))
    starts = np.concatenate([[0], np.cumsum(tree.lengths)[:-1]]).astype(np.int64)
    return tokens, NodeTable(starts, tree.lengths, tree.parents)


def build_prompt_resume_plan(
    lengths: list[int],
    keys: list[tuple[int, int] | None],
    conv_inputs: list[tuple[int, int] | None],
    *,
    recorded_keys: int,
    recorded_conv_inputs: int,
    sliding_window: int | None,
    conv_kernel: int | None,
) -> dict:
    """The plan of a row of continuations ``lengths`` long, each running after a prompt another forward recorded.
    Continuation ``i`` reads the run ``keys[i]`` of the ``recorded_keys`` recorded keys, which its layers place before
    the row's own, and the run ``conv_inputs[i]`` of the ``recorded_conv_inputs`` recorded conv inputs; ``None`` reads
    no prompt. ``cu_seqlens_host`` bounds the continuations for the delta rule, which starts each from its prompt's
    state."""
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64).tolist()
    bounds = (0, *np.cumsum(lengths).tolist())

    def behind(recorded: list[tuple[int, int] | None], count: int, budget: int | None) -> dict:
        runs = [(count + start, length) for start, length in zip(starts, lengths, strict=True)]
        return _behind_tail([[] if run is None else [run] for run in recorded], runs, budget)

    plan: dict = {
        "cu_seqlens_q": torch.tensor(bounds, dtype=torch.int32),
        "max_seqlen_q": max(lengths),
        "full": behind(keys, recorded_keys, None),
        "cu_seqlens_host": bounds,
    }
    if sliding_window is not None:
        plan["sliding"] = behind(keys, recorded_keys, sliding_window - 1)
    if conv_kernel is not None:
        runs = [(recorded_conv_inputs + start, length) for start, length in zip(starts, lengths, strict=True)]
        plan["conv"] = _conv_part([[] if run is None else [run] for run in conv_inputs], runs, conv_kernel)
    return plan


def _conv_part(ancestors: list[list[tuple[int, int]]], runs: list[tuple[int, int]], conv_kernel: int) -> dict:
    """Each node's last ``conv_kernel - 1`` path tokens and its own, one conv document each, and where its own sit."""
    behind = _behind_tail(ancestors, runs, conv_kernel - 1)
    bounds = behind["cu_seqlens_k"].long()
    return {
        "index": behind["k_index"],
        "seq_idx": torch.arange(len(runs), dtype=torch.int32).repeat_interleave(bounds.diff())[None],
        "own": torch.from_numpy(
            _expand([(end - length, length) for end, (_, length) in zip(bounds[1:].tolist(), runs, strict=True)])
        ),
    }


def _padded_runs(runs: list[tuple[int, int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Row positions of each run, one run per line padded with its first position, and which entries are real."""
    width = max(length for _, length in runs)
    steps = torch.arange(width)
    lengths = torch.tensor([length for _, length in runs])
    starts = torch.tensor([start for start, _ in runs])
    real = steps[None] < lengths[:, None]
    return torch.where(real, starts[:, None] + steps[None], starts[:, None]), real


def _prefix_state_part(lengths: list[int], prefixes: list[tuple[int, int]]) -> dict:
    """For a Mamba-2 scan: each sequence its own document (``seq_idx``), and for those that continue a prefix the
    prefix's positions and their own (padded, with masks), so a scan state can be carried from one into the other."""
    runs = [(sum(lengths[:i]), length) for i, length in enumerate(lengths)]
    continued = [i for i, (_, length) in enumerate(prefixes) if length > 0]
    part: dict = {
        "seq_idx": torch.arange(len(lengths), dtype=torch.int32).repeat_interleave(torch.tensor(lengths))[None]
    }
    if continued:
        part["prefix"], part["prefix_real"] = _padded_runs([prefixes[i] for i in continued])
        part["own"], part["own_real"] = _padded_runs([runs[i] for i in continued])
    return part


def build_prefix_attention_plan(
    lengths: list[int],
    prefixes: list[tuple[int, int]],
    *,
    sliding_window: int | None,
    conv_kernel: int | None = None,
    fixed: tuple[int, int] | None = None,
) -> dict:
    """For a row of sequences ``lengths`` long, where sequence ``i`` continues the earlier tokens ``prefixes[i]`` names
    as ``(start, length)``. One attention call per layer, as on a row of separate sequences. ``leaf_count`` as in
    :func:`build_tree_attention_plan`. With ``conv_kernel``, a Mamba-2 family's ``conv`` and ``prefix_state`` parts.
    ``fixed``, as ``(sequences, keys)``, gives every row of a token bucket one set of tensor shapes and maxima, so a
    CUDA graph captured on one row replays on any other: empty sequences fill the count, each part's gather index is
    padded with key 0 to ``keys`` (no query's bounds reach a padding key, and ``k_live`` drops its gradient), and the
    maxima are the row length and ``keys``. Its ``fixed_shape`` entry tells the attention to walk every key tile instead
    of spans read back to the host."""
    if fixed is not None:
        if conv_kernel is not None:
            raise ValueError(
                "build_prefix_attention_plan: fixed shapes have no conv_kernel parts; pass one or the other"
            )
        sequences, keys = fixed
        if sequences < len(lengths):
            raise ValueError(
                f"build_prefix_attention_plan: fixed holds {sequences} sequences, the row has {len(lengths)}"
            )
        lengths = [*lengths, *[0] * (sequences - len(lengths))]
        prefixes = [*prefixes, *[(0, 0)] * (sequences - len(prefixes))]
    runs = [(sum(lengths[:i]), length) for i, length in enumerate(lengths)]
    ancestors = [[prefix] for prefix in prefixes]
    leaf_count = torch.ones(sum(lengths), dtype=torch.int64)
    for start, length in prefixes:
        leaf_count[start : start + length] += 1
    plan = {
        "cu_seqlens_q": torch.tensor([0, *np.cumsum(lengths)], dtype=torch.int32),
        "max_seqlen_q": max(lengths),
        "leaf_count": leaf_count,
        "full": _behind_tail(ancestors, runs, None),
    }
    if sliding_window is not None:
        plan["sliding"] = _behind_tail(ancestors, runs, sliding_window - 1)
    if conv_kernel is not None:
        plan["conv"] = _conv_part(ancestors, runs, conv_kernel)
        plan["prefix_state"] = _prefix_state_part(lengths, prefixes)
    if fixed is not None:
        plan["max_seqlen_q"], plan["fixed_shape"] = sum(lengths), True
        for name in ("full", "sliding"):
            if name in plan:
                plan[name] = _pad_keys(plan[name], keys)
    return plan


def _pad_keys(part: dict, keys: int) -> dict:
    index = part["k_index"]
    if index.numel() > keys:
        raise ValueError(f"build_prefix_attention_plan: the row gathers {index.numel()} keys, fixed holds {keys}")
    live = torch.arange(keys) < index.numel()
    padded = torch.cat([index, index.new_zeros(keys - index.numel())])
    return {**part, "k_index": padded, "k_live": live, "max_seqlen_k": keys}


def prefix_tree_tokens(tree: NodeTable) -> tuple[torch.Tensor, NodeTable]:
    """The token indices a tree row of ``tree``'s runs forwards, its nodes laid end to end, and its node table with
    offsets in that row."""
    tokens = torch.from_numpy(_expand(list(zip(tree.starts.tolist(), tree.lengths.tolist(), strict=True))))
    starts = np.concatenate([[0], np.cumsum(tree.lengths)[:-1]]).astype(np.int64)
    return tokens, NodeTable(starts, tree.lengths, tree.parents)


def build_prompt_resume_plan(
    lengths: list[int],
    keys: list[tuple[int, int] | None],
    conv_inputs: list[tuple[int, int] | None],
    *,
    recorded_keys: int,
    recorded_conv_inputs: int,
    sliding_window: int | None,
    conv_kernel: int | None,
) -> dict:
    """The plan of a row of continuations ``lengths`` long, each running after a prompt another forward recorded.
    Continuation ``i`` reads the run ``keys[i]`` of the ``recorded_keys`` recorded keys, which its layers place before
    the row's own, and the run ``conv_inputs[i]`` of the ``recorded_conv_inputs`` recorded conv inputs; ``None`` reads
    no prompt. ``cu_seqlens_host`` bounds the continuations for the delta rule, which starts each from its prompt's
    state."""
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64).tolist()
    bounds = (0, *np.cumsum(lengths).tolist())

    def behind(recorded: list[tuple[int, int] | None], count: int, budget: int | None) -> dict:
        runs = [(count + start, length) for start, length in zip(starts, lengths, strict=True)]
        return _behind_tail([[] if run is None else [run] for run in recorded], runs, budget)

    plan: dict = {
        "cu_seqlens_q": torch.tensor(bounds, dtype=torch.int32),
        "max_seqlen_q": max(lengths),
        "full": behind(keys, recorded_keys, None),
        "cu_seqlens_host": bounds,
    }
    if sliding_window is not None:
        plan["sliding"] = behind(keys, recorded_keys, sliding_window - 1)
    if conv_kernel is not None:
        conv = behind(conv_inputs, recorded_conv_inputs, conv_kernel - 1)
        edges = conv["cu_seqlens_k"].long()
        plan["conv"] = {
            "index": conv["k_index"],
            "seq_idx": torch.arange(len(lengths), dtype=torch.int32).repeat_interleave(edges.diff())[None],
            "own": torch.from_numpy(
                _expand([(end - length, length) for end, length in zip(edges[1:].tolist(), lengths, strict=True)])
            ),
        }
    return plan


def _with_call_chunks(part: dict, node_lengths: np.ndarray) -> dict:
    """Past :data:`GATHER_KEYS_PER_CALL`, adds the runs of whole nodes that each fit under ``chunks``."""
    key_bounds = part["cu_seqlens_k"].numpy().astype(np.int64)
    if key_bounds[-1] <= GATHER_KEYS_PER_CALL:
        return part
    query_bounds = np.concatenate([[0], np.cumsum(node_lengths)])
    cuts = [0]
    for node in range(1, len(node_lengths)):
        if key_bounds[node + 1] - key_bounds[cuts[-1]] > GATHER_KEYS_PER_CALL:
            cuts.append(node)
    cuts.append(len(node_lengths))
    chunks = []
    for first, last in pairwise(cuts):
        q_bounds, k_bounds = query_bounds[first : last + 1], key_bounds[first : last + 1]
        chunks.append(
            {
                "q_span": (int(q_bounds[0]), int(q_bounds[-1])),
                "k_span": (int(k_bounds[0]), int(k_bounds[-1])),
                "cu_seqlens_q": torch.from_numpy((q_bounds - q_bounds[0]).astype(np.int32)),
                "cu_seqlens_k": torch.from_numpy((k_bounds - k_bounds[0]).astype(np.int32)),
                "max_seqlen_q": int(np.diff(q_bounds).max()),
                "max_seqlen_k": int(np.diff(k_bounds).max()),
            }
        )
    return {**part, "chunks": chunks}


def _levels(runs: list[tuple[int, int]], parents: list[int]) -> tuple[list[dict], torch.Tensor, torch.Tensor]:
    """Per depth its varlen bounds (``cu_seqlens_host`` as python ints, which a batch transport leaves on the host) and
    each node's ``parent`` slot in the level above, plus the row's tokens in depth order and the permutation back."""
    depths = resolve_node_depths(parents)
    levels: list[dict] = []
    in_depth_order: list[tuple[int, int]] = []
    slots: dict[int, int] = {}
    for depth in range(max(depths) + 1):
        nodes = [node for node, node_depth in enumerate(depths) if node_depth == depth]
        in_depth_order += [runs[node] for node in nodes]
        bounds = (0, *np.cumsum([runs[node][1] for node in nodes]).tolist())
        level = {"cu_seqlens": torch.tensor(bounds, dtype=torch.int32), "cu_seqlens_host": bounds}
        if depth:
            level["parent"] = torch.tensor([slots[parents[node]] for node in nodes])
        levels.append(level)
        slots = {node: slot for slot, node in enumerate(nodes)}
    order = torch.from_numpy(_expand(in_depth_order))
    return levels, order, torch.argsort(order)


def _path_links(table: NodeTable, parents: list[int]) -> dict[str, torch.Tensor]:
    """A depth-first subtree is contiguous, so a key at ``e`` precedes a query at ``q`` on the query's path exactly
    when ``e <= q < subtree_end[e]``."""
    starts, lengths = table.starts.astype(np.int64), table.lengths.astype(np.int64)
    ends = starts + lengths
    subtree_end, path_start, tree_start = ends.copy(), np.zeros(len(starts), dtype=np.int64), starts.copy()
    for node in reversed(range(len(parents))):
        if parents[node] != -1:
            subtree_end[parents[node]] = max(subtree_end[parents[node]], subtree_end[node])
    for node, parent in enumerate(parents):
        if parent != -1:
            path_start[node] = path_start[parent] + lengths[parent]
            tree_start[node] = tree_start[parent]
    total = int(lengths.sum())
    predecessor = np.arange(total, dtype=np.int64) - 1
    predecessor[starts] = [-1 if parent == -1 else ends[parent] - 1 for parent in parents]
    within = np.arange(total, dtype=np.int64) - np.repeat(starts, lengths)
    return {
        "predecessor": torch.from_numpy(predecessor),
        "subtree_end": torch.from_numpy(np.repeat(subtree_end, lengths)),
        "position": torch.from_numpy(np.repeat(path_start, lengths) + within),
        "tree_start": torch.from_numpy(np.repeat(tree_start, lengths)),
    }


def build_tree_attention_plan(
    table: NodeTable,
    *,
    sliding_window: int | None,
    full_form: FullAttentionForm,
    conv_kernel: int | None = None,
    sparse_attention: bool = False,
) -> dict:
    """Always ``cu_seqlens_q``, ``max_seqlen_q`` and ``leaf_count``, per token the number of examples its node belongs
    to. Softmax attention, only where the row holds a branch: ``sliding`` and ``full``. A stateful linear-attention
    family, on every row: ``conv``, ``levels``, ``depth_order``, ``restore``. A sparse family, in place of the softmax
    parts: ``sparse``. Maxima are python ints, the bound the FA4 warm-up compiles its varlen kernels for."""
    runs = list(zip(table.starts.tolist(), table.lengths.tolist(), strict=True))
    parents = table.parents.tolist()
    ancestors: list[list[tuple[int, int]]] = []
    for parent in parents:
        ancestors.append([] if parent == -1 else [*ancestors[parent], runs[parent]])

    leaves = np.zeros(len(runs), dtype=np.int64)  # examples below each node; children come after their parent
    for node in reversed(range(len(runs))):
        leaves[node] = max(leaves[node], 1)
        if parents[node] != -1:
            leaves[parents[node]] += leaves[node]
    plan: dict = {
        "cu_seqlens_q": torch.tensor([0, *np.cumsum(table.lengths)], dtype=torch.int32),
        "max_seqlen_q": int(table.lengths.max()),
        "leaf_count": torch.from_numpy(np.repeat(leaves, table.lengths)),
    }
    if sparse_attention:
        plan["sparse"] = _path_links(table, parents)
    elif table.has_branches:
        if sliding_window is not None:
            plan["sliding"] = _with_call_chunks(_behind_tail(ancestors, runs, sliding_window - 1), table.lengths)
        if full_form == "gather":
            plan["full"] = _with_call_chunks(_behind_tail(ancestors, runs, None), table.lengths)
        else:
            children: dict[int, list[tuple[int, int]]] = {}
            for node, parent in enumerate(parents):
                if parent != -1:
                    children.setdefault(parent, []).append(runs[node])
            plan["full"] = {
                **_varlen(list(children.values()), side="q"),
                **_varlen([[*ancestors[parent], runs[parent]] for parent in children]),
            }
    if conv_kernel is not None:
        plan["conv"] = _conv_part(ancestors, runs, conv_kernel)
        plan["levels"], plan["depth_order"], plan["restore"] = _levels(runs, parents)
    return plan
