"""Two savings on what FSDP2 moves between data-parallel ranks at every step, on by default where the model allows them.
Both train the same step up to the order in which ranks' gradients are summed. Unset, each applies where its conditions
hold; ``=1`` raises where they do not; ``=0`` turns it off.

``HALO_FSDP_EMBEDDING_ROWS``: a step embeds a few hundred distinct ids, and FSDP2 gathers and reduces the whole
embedding matrix for them. Each rank keeps its dim-0 chunk of the matrix, FSDP2's own shard and DTensor placement,
outside the shard groups. A forward fetches the rows any rank embeds, and the backward returns their gradients to the
ranks that own them; the owner's gradient covers every row of its chunk, zero where no rank embedded one, so the
optimizer steps the chunk as it steps FSDP2's shard.

``HALO_FSDP_EARLY_OUTPUT_LAYER``: the output layer shares the root's shard group, gathered before the forward and
reduced after the whole backward. As a group of its own it is gathered while the layers below it run, and reduced when
the backward leaves it.

``HALO_FSDP_REPLICATE_DENSE`` (off by default): every rank holds the whole of each parameter FSDP2 would shard, so no
gather runs and each group's gradient is averaged by one all-reduce as the backward leaves it. ``1`` keeps the input
embedding on its rows where ``HALO_FSDP_EMBEDDING_ROWS`` holds; ``embedding`` replicates the embedding too."""

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor, Shard

from halo.env import env_flag, env_str
from halo.runtime.dtensor import to_local

EMBEDDING_ROWS_ENV = "HALO_FSDP_EMBEDDING_ROWS"
EARLY_OUTPUT_LAYER_ENV = "HALO_FSDP_EARLY_OUTPUT_LAYER"
REPLICATE_DENSE_ENV = "HALO_FSDP_REPLICATE_DENSE"


def resolve_replicate_dense() -> str | None:
    """``None`` (shard), ``"rows"`` (replicate, the embedding still on its rows) or ``"embedding"`` (replicate it too)."""
    value = (env_str(REPLICATE_DENSE_ENV) or "0").strip().lower()
    if value in ("0", "false", "off"):
        return None
    if value in ("1", "true", "on"):
        return "rows"
    if value == "embedding":
        return "embedding"
    raise ValueError(f"{REPLICATE_DENSE_ENV}={value!r}: expected 0, 1 or embedding.")


def embedding_rows_enabled() -> bool:
    if resolve_replicate_dense() == "embedding":
        if env_flag(EMBEDDING_ROWS_ENV, default=False):
            raise ValueError(
                f"{EMBEDDING_ROWS_ENV}=1 cannot hold while {REPLICATE_DENSE_ENV}=embedding replicates it."
            )
        return False
    return env_flag(EMBEDDING_ROWS_ENV, default=True)


def early_output_layer_enabled() -> bool:
    return env_flag(EARLY_OUTPUT_LAYER_ENV, default=True)


def _refuse(name: str, reason: str) -> None:
    """Raise where the switch was asked for by name; unset, the saving is left out where it does not hold."""
    if env_str(name):
        raise ValueError(f"{name}=1 {reason}")


class _EmbeddingRows:
    """One rank's side of an embedding whose rows live on the ranks of ``group`` in dim-0 chunks."""

    def __init__(self, embedding: nn.Embedding, dp_mesh: DeviceMesh):
        self.embedding, self.mesh = embedding, dp_mesh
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


def keep_embedding_rows_on_their_owners(model: nn.Module, dp_mesh: DeviceMesh) -> nn.Parameter | None:
    """With the switch on, turn the input embedding into one fetched by rows, and return its parameter for FSDP2 to
    leave out; ``None`` where the saving does not hold (a tied or adapted embedding, or a mesh that also replicates),
    which raises when the switch was set by name."""
    if not embedding_rows_enabled():
        return None
    embedding = model.get_input_embeddings()
    head = model.get_output_embeddings()
    if type(embedding) is not nn.Embedding or embedding.max_norm is not None:
        reason = f"needs a plain nn.Embedding as the input embedding, got {embedding}."
    elif head is not None and getattr(head, "weight", None) is embedding.weight:
        reason = "does not cover an embedding tied to the output layer."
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
        _refuse(EMBEDDING_ROWS_ENV, reason)
        return None
    rows = _EmbeddingRows(embedding, dp_mesh)
    embedding.forward = rows.forward
    return embedding.weight


def output_layer_for_its_own_group(model: nn.Module) -> nn.Module | None:
    """The output layer to shard apart from the root, or ``None`` with the switch off or where it shares its weight."""
    if not early_output_layer_enabled():
        return None
    head = model.get_output_embeddings()
    embedding = model.get_input_embeddings()
    if head is None or head is model:
        _refuse(EARLY_OUTPUT_LAYER_ENV, "needs a model with an output layer of its own.")
        return None
    if embedding is not None and getattr(head, "weight", None) is embedding.weight:
        _refuse(EARLY_OUTPUT_LAYER_ENV, "does not cover an output layer tied to the embedding.")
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
