"""What the FSDP2 wrap saves on the wire, set by :class:`TransferSavings` (``ParallelismConfig.transfer_savings``): the
input embedding fetched by rows and the output layer gathered early. Both train the same step up to the order in which
ranks' gradients are summed."""

from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor, Shard

from halo.models.mtp.head import find_mtp_head
from halo.runtime.dtensor import to_local


@dataclass(frozen=True)
class TransferSavings:
    """What :func:`halo.distributed.fsdp.apply_fsdp2_per_layer` saves on the wire; each applies only where its
    conditions hold.

    ``embedding_rows`` (``None`` applies it where it holds, ``True`` raises where it does not, ``False`` turns it off):
    a step embeds a few hundred distinct ids, and FSDP2 gathers and reduces the whole embedding matrix for them. Each
    rank keeps its dim-0 chunk of the matrix, FSDP2's own shard and DTensor placement, outside the shard groups. A
    forward fetches the rows any rank embeds, and the backward returns their gradients to the ranks that own them; the
    owner's gradient covers every row of its chunk, zero where no rank embedded one, so the optimizer steps the chunk as
    it steps FSDP2's shard.

    ``early_output_layer``: the output layer shares the root's shard group, gathered before the forward and reduced
    after the whole backward. As a group of its own (an untied ``nn.Linear`` only) it is gathered while the layers below
    it run, and reduced when the backward leaves it."""

    embedding_rows: bool | None = None
    early_output_layer: bool = True


# Every saving where it holds, none forced: what a wrap without a config takes.
DEFAULT_TRANSFER_SAVINGS = TransferSavings()


def _embeddings(model: nn.Module, getter: str) -> nn.Module | None:
    """The model's input or output embedding, ``None`` for a model without the getter (a sentence encoder)."""
    get = getattr(model, getter, None)
    return get() if callable(get) else None


def _refuse(asked: bool | None, name: str, reason: str) -> None:
    """Raise where the saving was asked for with ``True``; unset, it is left out where it does not hold."""
    if asked:
        raise ValueError(f"{name}=true {reason}")


class _EmbeddingRows:
    """One rank's side of an embedding whose rows live on the ranks of ``group`` in dim-0 chunks."""

    def __init__(self, embedding: nn.Embedding, dp_mesh: DeviceMesh, compute_dtype: torch.dtype | None):
        self.embedding, self.mesh, self.compute_dtype = embedding, dp_mesh, compute_dtype
        self.group, self.ranks = dp_mesh.get_group(), dp_mesh.size()
        self.chunk_rows = embedding.weight.shape[0] // self.ranks
        self.first_row = dp_mesh.get_local_rank() * self.chunk_rows
        chunk = embedding.weight.detach()[self.first_row : self.first_row + self.chunk_rows].clone()
        # The DTensor FSDP2 would hold: the optimizer, the clip and the savers read a shard by its placement.
        embedding.weight = nn.Parameter(self._as_shard(chunk), requires_grad=embedding.weight.requires_grad)

    def _as_shard(self, chunk: torch.Tensor) -> DTensor:
        return DTensor.from_local(chunk, self.mesh, (Shard(0),), run_check=False)

    def _ids_of_every_rank(self, ids: torch.Tensor) -> torch.Tensor:
        """COLLECTIVE. The sorted distinct ids any rank embeds in this forward, the same tensor on every rank."""
        mine = torch.unique(ids)
        counts = [torch.zeros(1, dtype=torch.int64, device=ids.device) for _ in range(self.ranks)]
        dist.all_gather(counts, torch.tensor([mine.numel()], dtype=torch.int64, device=ids.device), group=self.group)
        most = int(torch.cat(counts).max())
        padded = torch.full((most,), -1, dtype=torch.int64, device=ids.device)
        padded[: mine.numel()] = mine
        gathered = [torch.empty_like(padded) for _ in range(self.ranks)]
        dist.all_gather(gathered, padded, group=self.group)
        every = torch.unique(torch.cat(gathered))
        return every[every >= 0]

    def _owned(self, every: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Positions in ``every`` of the ids this rank owns, and their rows in its chunk."""
        local = every - self.first_row
        positions = torch.nonzero((local >= 0) & (local < self.chunk_rows)).squeeze(1)
        return positions, local[positions]

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """COLLECTIVE, and again in the backward: every rank embeds in the same forwards."""
        weight = to_local(self.embedding.weight)
        every = self._ids_of_every_rank(input_ids.reshape(-1))
        positions, rows = self._owned(every)
        # Each row comes from the one rank that owns it and zeros from the others, so the sum is exact.
        table = torch.zeros(every.numel(), weight.shape[1], dtype=weight.dtype, device=weight.device)
        table[positions] = weight.detach()[rows]
        dist.all_reduce(table, group=self.group)
        # FSDP2 would hand the forward its weight in the policy's param dtype; the rows are fetched outside it.
        if self.compute_dtype is not None:
            table = table.to(self.compute_dtype)
        if self.embedding.weight.requires_grad and torch.is_grad_enabled():
            table.requires_grad_(True)
            table.register_hook(lambda grad: self._return_gradients(grad, every, positions, rows))
        return nn.functional.embedding(torch.searchsorted(every, input_ids), table)

    def _return_gradients(
        self, grad: torch.Tensor, every: torch.Tensor, positions: torch.Tensor, rows: torch.Tensor
    ) -> None:
        """COLLECTIVE. The mean over ranks of the fetched rows' gradients, as FSDP2 reduces a shard group, added to this
        rank's chunk. The padding row takes none, as in ``nn.Embedding``."""
        weight = self.embedding.weight
        total = grad.detach().to(weight.dtype).clone()
        dist.all_reduce(total, group=self.group)
        if self.embedding.padding_idx is not None:
            total[every == self.embedding.padding_idx] = 0
        if weight.grad is None:
            weight.grad = self._as_shard(torch.zeros_like(to_local(weight)))
        to_local(weight.grad).index_add_(0, rows, total[positions] / self.ranks)


def keep_embedding_rows_on_their_owners(
    model: nn.Module, dp_mesh: DeviceMesh, savings: TransferSavings, compute_dtype: torch.dtype | None = None
) -> nn.Parameter | None:
    """Where ``savings`` asks for it, turn the input embedding into one fetched by rows, and return its parameter for
    FSDP2 to leave out, its rows read in ``compute_dtype`` (the policy's param dtype) as FSDP2 would cast them;
    ``None`` where the saving does not hold (a tied or adapted embedding, one a tensor-parallel plan placed, or a mesh
    that also replicates), which raises when it was asked for by ``embedding_rows=True``."""
    if savings.embedding_rows is False:
        return None
    embedding = _embeddings(model, "get_input_embeddings")
    head = _embeddings(model, "get_output_embeddings")
    if embedding is None or type(embedding) is not nn.Embedding or embedding.max_norm is not None:
        reason = f"needs a plain nn.Embedding as the input embedding, got {embedding}."
    elif not embedding.weight.requires_grad:
        reason = "covers a trained embedding; a frozen one takes the frozen-parameter layout."
    elif head is not None and getattr(head, "weight", None) is embedding.weight:
        reason = "does not cover an embedding tied to the output layer."
    elif isinstance(embedding.weight, DTensor):
        reason = "does not cover an embedding a tensor-parallel plan already placed."
    elif dp_mesh.ndim != 1:
        reason = f"needs a one-dimensional data-parallel mesh, got {dp_mesh.ndim}."
    elif embedding.weight.shape[0] % dp_mesh.size():
        reason = (
            f"needs the vocabulary ({embedding.weight.shape[0]}) to divide evenly over the {dp_mesh.size()} "
            "data-parallel ranks, as FSDP2 pads a ragged last shard."
        )
    else:
        reason = None
    if reason is not None:
        _refuse(savings.embedding_rows, "fsdp_embedding_rows", reason)
        return None
    assert embedding is not None, "reason is None only past the embedding is None check"
    rows = _EmbeddingRows(embedding, dp_mesh, compute_dtype)
    module = embedding  # an instance patch: only this embedding fetches by rows
    module.forward = rows.forward
    return embedding.weight


def output_layer_for_its_own_group(model: nn.Module, savings: TransferSavings) -> nn.Module | None:
    """The output layer to shard apart from the root, or ``None`` with the saving off, where the model has no output
    layer of its own, where it shares a parameter with the input embedding, where it is not a plain ``nn.Linear`` (an adapted
    head stays in the root group), or where the model carries an MTP head."""
    if not savings.early_output_layer:
        return None
    # An MTP head's scope-detached term reads the weight outside the layer's call, in the backbone's forward and in a
    # checkpointed recompute during backward; only the root group holds it gathered across both.
    if find_mtp_head(model) is not None:
        return None
    head = _embeddings(model, "get_output_embeddings")
    embedding = _embeddings(model, "get_input_embeddings")
    if head is None or head is model or type(head) is not nn.Linear:
        return None
    # Compared by identity: reading ``weight`` on a PEFT token wrapper merges its deltas into the base weight.
    if embedding is not None and {id(p) for p in head.parameters()} & {id(p) for p in embedding.parameters()}:
        return None
    return head


def gather_output_layer_early(model: nn.Module, head: nn.Module) -> None:
    """Start the output layer's gather when the model's forward begins. FSDP2 waits for it where the layer runs, so the
    layers below do not wait."""
    assert isinstance(head, FSDPModule), "the output layer must be a shard group of its own first"

    def start(_module: nn.Module, _args: tuple, _kwargs: dict) -> None:
        group = head._get_fsdp_state()._fsdp_param_group
        if group is not None and not group.is_unsharded:
            head.unshard(async_op=True)

    model.register_forward_pre_hook(start, with_kwargs=True)
