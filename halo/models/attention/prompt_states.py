"""A prompt forked across two forwards: what a forward records at the end of each row's prompt (every full-attention
layer's keys and values over the prompt, every gated-delta layer's conv inputs before the prompt's end and its scan's
state there), and the plan of a later forward that runs each continuation from that record, as if its prompt ran in
front of it. Both forwards carry their plan under the tree-attention key, whose sequence-mixer wrappers read it."""

from collections.abc import Callable

import numpy as np
import torch

from halo.models.attention.tree_plan import build_prompt_resume_plan

# The plan key holding the :class:`PromptStates` a forward records into or resumes from.
PROMPT_STATES_KEY = "prompt_states"
_RECORDED_SCAN_ARGS = (
    "initial_state",
    "output_final_state",
    "cu_seqlens",
    "cu_seqlens_cpu",
    "chunk_indices",
    "seq_idx",
)


def _runs_index(runs: list[tuple[int, int]]) -> torch.Tensor:
    return torch.from_numpy(
        np.concatenate([np.arange(start, start + length) for start, length in runs] or [np.empty(0)]).astype(np.int64)
    )


class PromptStates:
    """Prompt ``r`` holds the ``cores[r]`` tokens of a recorded row starting at ``row_starts[r]``. Recorded detached,
    only while :attr:`recording` is set, so a checkpointed layer's recompute in the backward records nothing. Gated-delta
    layers are told apart by call order, the same in the recording forward and in the resuming one."""

    def __init__(self, cores: list[int], row_starts: list[int], *, conv_kernel: int | None, device: torch.device):
        self.cores = cores
        self.key_starts = np.concatenate([[0], np.cumsum(cores)[:-1]]).astype(np.int64).tolist()
        self.recorded_keys = int(sum(cores))
        self.conv_kernel = conv_kernel
        tails = [min(core, conv_kernel - 1) if conv_kernel else 0 for core in cores]
        self.tail_starts = np.concatenate([[0], np.cumsum(tails)[:-1]]).astype(np.int64).tolist()
        self.tails = tails
        self.recorded_conv_inputs = int(sum(tails))
        # A prompt of no tokens before its last has no state; its continuations start from zeros.
        self.scanned = [prompt for prompt, core in enumerate(cores) if core]
        bounds = (0, *np.cumsum([cores[prompt] for prompt in self.scanned]).tolist())
        self._key_index = _runs_index(list(zip(row_starts, cores, strict=True))).to(device, non_blocking=True)
        self._tail_index = _runs_index(
            [(start + core - tail, tail) for start, core, tail in zip(row_starts, cores, tails, strict=True)]
        ).to(device, non_blocking=True)
        self._scan_bounds = torch.tensor(bounds, dtype=torch.int32).to(device, non_blocking=True)
        self._scan_bounds_host = torch.tensor(bounds)
        self.recording = False
        self.keys: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.conv_inputs: list[torch.Tensor] = []
        self.scan_states: list[torch.Tensor | None] = []

    def capture_plan(self) -> dict:
        return {PROMPT_STATES_KEY: self}

    def record_keys(self, layer: int, key: torch.Tensor, value: torch.Tensor) -> None:
        """``[batch, heads, tokens, dim]`` as the attention interface takes them."""
        self.keys[layer] = tuple(states.detach().index_select(2, self._key_index) for states in (key, value))

    def record_conv_inputs(self, hidden_states: torch.Tensor) -> None:
        """``[batch, channels, tokens]`` as the causal conv takes them."""
        self.conv_inputs.append(hidden_states.detach().index_select(2, self._tail_index))

    def record_scan_state(self, scan: Callable, query, key, value, g, beta, kwargs: dict) -> None:
        """The scan run again, without a graph, over the prompts alone: a flattened document returns its state only at
        its end, and the prompt ends inside it."""
        if not self.scanned:
            self.scan_states.append(None)
            return
        kept = {name: arg for name, arg in kwargs.items() if name not in _RECORDED_SCAN_ARGS}
        with torch.no_grad():
            query, key, value, g, beta = (
                states.detach().index_select(1, self._key_index) for states in (query, key, value, g, beta)
            )
            _, state = scan(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=True,
                cu_seqlens=self._scan_bounds,
                cu_seqlens_cpu=self._scan_bounds_host,
                **kept,
            )
        self.scan_states.append(state)

    def verify_recorded(self, attention_layers: int, gated_delta_layers: int) -> None:
        """Raises unless every layer recorded once: a forward replayed from a graph, or one split per document, runs no
        wrapper."""
        if len(self.keys) != attention_layers or len(self.conv_inputs) != gated_delta_layers:
            raise RuntimeError(
                f"The prompt fork recorded {len(self.keys)} of {attention_layers} attention layers and "
                f"{len(self.conv_inputs)} of {gated_delta_layers} gated-delta layers: the recording forward did not run "
                f"every layer through the tree-attention wrappers."
            )
        if len(self.scan_states) != gated_delta_layers:
            raise RuntimeError("The prompt fork recorded a conv input without its scan state.")

    def resume_plan(self, prompts: list[int], lengths: list[int], *, sliding_window: int | None) -> dict:
        """Continuation ``i``, ``lengths[i]`` tokens, runs after prompt ``prompts[i]`` (``-1``: none, from position 0)."""
        reads = [prompt >= 0 for prompt in prompts]
        plan = build_prompt_resume_plan(
            lengths,
            [(self.key_starts[p], self.cores[p]) if read else None for p, read in zip(prompts, reads, strict=True)],
            [(self.tail_starts[p], self.tails[p]) if read else None for p, read in zip(prompts, reads, strict=True)],
            recorded_keys=self.recorded_keys,
            recorded_conv_inputs=self.recorded_conv_inputs,
            sliding_window=sliding_window,
            conv_kernel=self.conv_kernel,
        )
        slot = {prompt: index for index, prompt in enumerate(self.scanned)}
        starting = [(row, slot[p]) for row, p in enumerate(prompts) if p >= 0 and p in slot]
        plan["state_rows"] = torch.tensor([row for row, _ in starting], dtype=torch.int64)
        plan["state_slots"] = torch.tensor([index for _, index in starting], dtype=torch.int64)
        plan["layer"] = {"conv": 0, "scan": 0}
        return {PROMPT_STATES_KEY: self, **plan}

    def next_conv_inputs(self, plan: dict) -> torch.Tensor:
        layer = plan["layer"]["conv"]
        plan["layer"]["conv"] += 1
        return self.conv_inputs[layer]

    def next_initial_state(self, plan: dict, rows: int) -> torch.Tensor | None:
        """One state per continuation, zero for one without a prompt."""
        layer = plan["layer"]["scan"]
        plan["layer"]["scan"] += 1
        recorded = self.scan_states[layer]
        if recorded is None:
            return None
        initial = recorded.new_zeros(rows, *recorded.shape[1:])
        return initial.index_copy(0, plan["state_rows"], recorded.index_select(0, plan["state_slots"]))
