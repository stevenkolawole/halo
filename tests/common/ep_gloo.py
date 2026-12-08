"""DeepEP's dispatch and combine over gloo, for CPU tests whose experts are spread over real processes."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.distributed as dist

from halo.distributed.expert_parallel.deepep import dispatcher as dispatcher_module
from halo.distributed.expert_parallel.deepep.backends import DeepEPBackend
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers


class GlooBackend(DeepEPBackend):
    """As DeepEP: a token is sent once to each rank holding one of its experts, with that rank's local ids and -1 for the
    rest, and the combine sums what the ranks return per token."""

    def ensure(self, num_tokens: int, num_topk: int, *, deterministic: bool) -> None:
        pass

    def _exchange(self, rows: list[torch.Tensor], recv_sizes: list[int]) -> torch.Tensor:
        sent = torch.cat(rows)
        received = sent.new_empty((sum(recv_sizes), *sent.shape[1:]))
        dist.all_to_all_single(received, sent, recv_sizes, [len(r) for r in rows], group=self._d.dispatch_group)
        return received

    def dispatch_forward(self, x, topk_idx, topk_weights):
        ranks = self._d.ep_size
        per_rank = self._d.num_experts // ranks
        assert topk_idx.min() >= 0 and topk_idx.max() < self._d.num_experts
        goes_to = topk_idx // per_rank
        rows = [torch.where((goes_to == rank).any(1))[0] for rank in range(ranks)]
        sizes = torch.zeros(ranks, dtype=torch.int64)
        dist.all_to_all_single(sizes, torch.tensor([len(r) for r in rows]), group=self._d.dispatch_group)
        handle = SimpleNamespace(rows=rows, recv_sizes=sizes.tolist(), tokens=len(x))
        local = [torch.where(goes_to[r] == rank, topk_idx[r] % per_rank, -1) for rank, r in enumerate(rows)]
        recv_idx = self._exchange(local, handle.recv_sizes)
        recv_weights = self._exchange([topk_weights[r] for r in rows], handle.recv_sizes)
        counts = tuple(torch.bincount(recv_idx[recv_idx >= 0], minlength=per_rank).tolist())
        handle.here = recv_idx >= 0
        return self._exchange([x[r] for r in rows], handle.recv_sizes), recv_idx, recv_weights, handle, counts

    def _sum_home(self, received: torch.Tensor, handle) -> list[torch.Tensor]:
        home_sizes = [len(r) for r in handle.rows]
        return list(self._exchange(list(received.split(handle.recv_sizes)), home_sizes).split(home_sizes))

    def combine_forward(self, x, topk_weights, handle):
        out = x.new_zeros((handle.tokens, *x.shape[1:]))
        for rows, part in zip(handle.rows, self._sum_home(x, handle), strict=True):
            out.index_add_(0, rows, part)
        return out

    def dispatch_backward(self, grad_recv_x, grad_recv_topk_weights, handle):
        grad_weights = None
        if grad_recv_topk_weights is not None:
            grad_weights = self.combine_forward(grad_recv_topk_weights * handle.here, None, handle)
        return self.combine_forward(grad_recv_x, None, handle), grad_weights

    def combine_backward(self, grad_combined_x, handle):
        return self._exchange([grad_combined_x[r] for r in handle.rows], handle.recv_sizes)


def use_gloo_dispatch() -> None:
    """EP layers this process builds from here on dispatch over gloo. For a spawned rank, which exits with the patch."""
    dispatcher_module.deep_ep_available = lambda: True
    dispatcher_module.deep_ep = lambda: SimpleNamespace(topk_idx_t=torch.int64)
    dispatcher_module.build_ep_backend = lambda dispatcher, _name: GlooBackend(dispatcher)


def by_expert_id(model: torch.nn.Module, read) -> dict[str, torch.Tensor]:
    """COLLECTIVE. ``read`` of every parameter, an expert parameter's whole and in the order of the expert ids."""
    out = {name: read(param).clone() for name, param in model.named_parameters()}
    for path, layer in named_ep_layers(model):
        for attr, param in layer.expert_named_params():
            rows = [torch.empty_like(param) for _ in range(dist.get_world_size())]
            dist.all_gather(rows, read(param).contiguous())
            whole = torch.cat(rows).detach()
            seats = layer.expert_seats
            out[f"{path}.{attr}"] = whole if seats is None else whole[torch.tensor(seats.seating).argsort()]
    return out
