#!/usr/bin/env python
"""HALO_SMPO_GRAD_INTO_BUFFERS: a captured policy backward that hands its pool gradients to the parameters gives the
weights the zero-then-add buffers give, bitwise, after AdamW steps of replays and of an eager pass between them. CUDA
graphs are stood in for on CPU: a capture runs its body eagerly, and a replay recomputes it and writes every output
and gradient into the tensors the capture made, as the graph's kernels would."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch

from halo.trainers.preference import policy_graphs
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

_ROWS = 3
_LENGTH = 9


class _FakeGraph:
    phase = None

    def __init__(self):
        self.replay_body = None

    def replay(self):
        self.replay_body()


@contextmanager
def _fake_graph(graph, **_):
    _FakeGraph.phase = graph
    try:
        yield
    finally:
        _FakeGraph.phase = None


def _install_fake_cuda_graphs(monkeypatch) -> None:
    stream = SimpleNamespace(wait_stream=lambda other: None)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph", _fake_graph)


class _EmulatedPairs(policy_graphs.CapturedTrainingForwards):
    """The real capture, then replays that recompute the pass and write into the captured tensors in place."""

    def __init__(self, decoder):
        self.recorded = None
        super().__init__(decoder, self._recording_forward, [])
        self._decoder_forward = decoder.forward

    def _recording_forward(self, **kwargs):
        if _FakeGraph.phase is not None:
            self.recorded = kwargs
        return self._decoder_forward(**kwargs)

    def _capture(self, key, kwargs):
        pair = super()._capture(key, kwargs)
        trained = [parameter for parameter in self._decoder.parameters() if parameter.requires_grad]
        recorded, state = self.recorded, {}

        def forward():
            with torch.enable_grad():  # a replay runs inside an autograd Function's forward
                state["hidden"] = self._decoder_forward(**recorded).last_hidden_state
            pair.hidden.copy_(state["hidden"].detach())

        def backward():
            held = [parameter.grad for parameter in trained]
            for parameter in trained:
                parameter.grad = None
            pair.embeddings.grad = None
            embeddings_grad = torch.autograd.grad(
                state["hidden"], [pair.embeddings, *trained], pair.grad, allow_unused=True
            )
            gradients = dict(zip(map(id, trained), embeddings_grad[1:], strict=True))
            for parameter, before in zip(trained, held, strict=True):
                parameter.grad = before
                written = gradients[id(parameter)]
                if written is None:
                    continue
                stolen = {id(p): g for p, g in pair.gradients}.get(id(parameter))
                if stolen is not None:
                    stolen.copy_(written)  # the backward graph rewrites its pool tensor
                else:
                    parameter.grad.add_(written)  # the backward graph adds into the attached buffer
            pair.embeddings.grad = embeddings_grad[0]

        pair.forward_graph.replay_body, pair.backward_graph.replay_body = forward, backward
        return pair


def _train(monkeypatch, pool_gradients: bool) -> tuple[list[torch.Tensor], list[str]]:
    """Three steps: a capture and its replay, an eager pass the warm-up missed, a replay; AdamW after each."""
    _install_fake_cuda_graphs(monkeypatch)
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"]).double().train()
    decoder = model.get_decoder()
    forwards = _EmulatedPairs(decoder)
    forwards.pool_gradients, forwards.capturing = pool_gradients, True
    buffers = policy_graphs.GradientBuffers([p for p in decoder.parameters() if p.requires_grad])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    generator = torch.Generator().manual_seed(1)
    held = []
    for length in (_LENGTH, _LENGTH + 1, _LENGTH):
        forwards.capturing = length == _LENGTH
        buffers.attach(forwards.owned)
        ids = torch.randint(0, model.config.vocab_size, (_ROWS, length), generator=generator)
        embeddings = decoder.get_input_embeddings()(ids)
        hidden = forwards(inputs_embeds=embeddings, use_cache=False).last_hidden_state
        # The final norm's weight also reaches the loss outside the graph, as a tied weight would.
        (model.lm_head(hidden).logsumexp(-1).sum() + decoder.norm.weight.square().sum()).backward()
        held.append(sorted(name for name, p in decoder.named_parameters() if p.grad is not None))
        optimizer.step()
        model.zero_grad(set_to_none=True)
        forwards.clear_pending()
    assert forwards.trained_graph_count == 1 and forwards.replays == 2 and forwards.eager_calls == 1
    assert bool(forwards.owned) == pool_gradients
    return [parameter.detach().clone() for parameter in model.parameters()], held


def test_pool_gradients_train_the_weights_the_zeroed_buffers_train_bitwise(monkeypatch):
    added, added_held = _train(monkeypatch, pool_gradients=False)
    handed, handed_held = _train(monkeypatch, pool_gradients=True)
    assert added_held == handed_held and all(added_held)
    assert all(torch.equal(a, b) for a, b in zip(added, handed, strict=True))


def test_a_replay_refuses_gradients_left_from_the_last_replay(monkeypatch):
    _install_fake_cuda_graphs(monkeypatch)
    model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"]).double().train()
    decoder = model.get_decoder()
    forwards = _EmulatedPairs(decoder)
    forwards.pool_gradients, forwards.capturing = True, True
    ids = torch.randint(0, model.config.vocab_size, (_ROWS, _LENGTH))
    for _ in range(2):  # no zero_grad between them, as gradient accumulation would run
        hidden = forwards(inputs_embeds=decoder.get_input_embeddings()(ids), use_cache=False).last_hidden_state
        with pytest.raises(RuntimeError, match="HALO_SMPO_GRAD_INTO_BUFFERS") if _ else nullcontext():
            hidden.sum().backward()
        forwards.clear_pending()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
