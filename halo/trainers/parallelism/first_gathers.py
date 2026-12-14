"""Start the all-gathers a step's forward waits on first while the host still prepares the batch."""

# FSDP2 gathers the root, the backbone, the first unit of decoder layers and the output layer only once the host reaches
# the model's forward, so the first layer waits for them: 5.3 ms of NCCL work per step on 8 H200s (gpt-oss-20b SMPO,
# ``runs/fixed_step_time/results/transfers_traced_1``) behind 11.3 ms of host work (moved pairs, flattening, input
# copies) during which the GPU is idle. Started at the top of ``training_step``, the same gathers read the same
# sharded weights (the optimizer step is done and nothing writes them before the forward), so the forward is bitwise
# unchanged; FSDP2's pre-forward waits on the pending gather as documented for ``FSDPModule.unshard(async_op=True)``.

import torch.nn as nn
from torch.distributed.fsdp import FSDPModule

from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import unwrap_framework_wrappers


def first_forward_groups(model: nn.Module) -> list[FSDPModule]:
    """One module per FSDP2 group the forward gathers before the first decoder layer's compute ends, in forward
    order (root, backbone, the first unit and any group nested in its first layer), then the output layer's own group,
    which ``gather_output_layer_early`` starts at the top of the forward. The same list on every rank, so the
    collectives keep one order."""
    model = unwrap_framework_wrappers(model)
    layers = decoder_layers(backbone_with_layers(model) or model)
    if not layers:
        return []  # without a layer list the walk would gather every group early
    first_layer = {id(module) for module in layers[0].modules()}
    groups: list[FSDPModule] = []
    seen: set[int] = set()

    def add(module: nn.Module) -> None:
        if not isinstance(module, FSDPModule):
            return
        state = module._get_fsdp_state()
        if state._fsdp_param_group is None or id(state) in seen:
            return
        seen.add(id(state))
        groups.append(module)

    entered = False
    for module in model.modules():
        inside = id(module) in first_layer
        if entered and not inside:
            break
        entered |= inside
        add(module)
    try:
        head = model.get_output_embeddings()
    except (AttributeError, NotImplementedError):
        head = None
    if head is not None:
        add(head)
    return groups


def start_first_gathers(model: nn.Module, groups: list[FSDPModule]) -> int:
    """COLLECTIVE (NCCL, asynchronous). Returns the number started. Skipped before FSDP2's lazy init (the first
    forward builds the streams) and for a group already gathered or gathering, as in a later microbatch of a window."""
    if not groups or groups[0]._get_fsdp_state()._is_root is None:
        return 0
    started = 0
    for module in groups:
        group = module._get_fsdp_state()._fsdp_param_group
        if group.is_unsharded or group._all_gather_result is not None:
            continue
        module.unshard(async_op=True)
        started += 1
    return started
