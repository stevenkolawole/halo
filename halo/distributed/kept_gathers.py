"""FSDP2 groups that keep their gathered weights at fixed addresses from step to step, so a CUDA graph captured over
them stays valid: no reshard after backward, and after each optimizer step the new shards are all-gathered into the
same storage in place of FSDP2's free and re-gather. Opt-in through ``HALO_KTO_FSDP_GRAPH_BUFFERS``; nothing here runs
otherwise. A replay skips FSDP2's per-module hooks, so the gradients a replay writes are reduced by the root's
post-backward callback, which runs ``post_backward`` for every group whose hooks did not fire.

Checked on a 2-rank gloo run of torch 2.11 (runs/dense_models/kto_fsdp_probe): losses and every sharded gradient bitwise
equal to plain FSDP2 over 3 steps, with the layers' hooks bypassed and the gradients written into attached buffers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup

from halo.distributed.fsdp import fsdp2_modules, fsdp2_param_groups


def keep_gathered(module: nn.Module) -> list[FSDPParamGroup]:
    """Stop every FSDP2 group under ``module`` from resharding after backward. Raises where a group reshards after
    forward (FULL_SHARD): its weights would be freed and gathered again inside every forward."""
    groups = fsdp2_param_groups(module)
    for group in groups:
        if group.post_forward_mesh_info is not None:
            raise ValueError(
                "Fixed gather buffers need FSDP2 to keep its weights gathered after forward (SHARD_GRAD_OP); "
                "this group reshards after forward."
            )
        for fsdp_param in group.fsdp_params:
            if len(fsdp_param.all_gather_outputs or [None]) > 1:
                raise ValueError("Fixed gather buffers need one all-gather output per parameter (no float8 weights).")
    for sub in fsdp2_modules(module):
        sub.set_reshard_after_backward(False, recurse=False)
    return groups


@torch.no_grad()
def regather_in_place(groups: list[FSDPParamGroup]) -> None:
    """COLLECTIVE: all-gather each gathered group's new shards into the storage it already holds, as FSDP2's own
    gather lays them out (the padded shards of every rank, cast to the group's compute dtype). Groups that are not
    gathered (before the first forward) are left to FSDP2's pre-forward."""
    for group in groups:
        if not group.is_unsharded:
            continue
        process_group = group._all_gather_process_group
        with dist._coalescing_manager(group=process_group, device=group.device):
            for fsdp_param in group.fsdp_params:
                shard = fsdp_param._sharded_param_data
                dtype = fsdp_param.param_dtype or shard.dtype
                dist.all_gather_into_tensor(fsdp_param.all_gather_outputs[0], shard.to(dtype), group=process_group)


@contextmanager
def reductions_held(groups: list[FSDPParamGroup]) -> Iterator[None]:
    """Hold every group's post-backward (its reduce-scatter, and the hand-off that clears the gathered gradients)
    while a pass is captured: a reduce inside the graph would repeat at every replay, beside the one the root's final
    callback runs for the replayed pass."""
    held = [(group, group.__dict__.get("post_backward")) for group in groups]
    for group, _ in held:
        group.post_backward = _held_post_backward
    try:
        yield
    finally:
        for group, own in held:
            if own is None:
                del group.post_backward
            else:
                group.post_backward = own


def _held_post_backward(*_args) -> None:
    return None


def gathered_trainable_parameters(groups: list[FSDPParamGroup]) -> list[torch.Tensor] | None:
    """The gathered weights that train, in a fixed order; ``None`` while any group is not gathered."""
    if not all(group.is_unsharded for group in groups):
        return None
    return [
        fsdp_param.unsharded_param
        for group in groups
        for fsdp_param in group.fsdp_params
        if fsdp_param.sharded_param.requires_grad
    ]


def gathered_addresses(groups: list[FSDPParamGroup]) -> tuple[int, ...] | None:
    """The storage address of every gathered weight, ``None`` while any group is not gathered. A replay is valid only
    while these stay the same: a save or an evaluation reshards, and the next gather may land elsewhere."""
    if not all(group.is_unsharded for group in groups):
        return None
    return tuple(fsdp_param.unsharded_param.data_ptr() for group in groups for fsdp_param in group.fsdp_params)
