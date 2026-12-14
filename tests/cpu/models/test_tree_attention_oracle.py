#!/usr/bin/env python
"""A tree forward equals the per-example forward, through the oracle and through the flash seam, on every family tree
attention admits. ``tests/gpu/kernels/test_fa4_tree_attention.py`` pins the CUDA kernels."""

from dataclasses import replace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import modeling_flash_attention_utils as flash_utils

from halo.data.tree_layout import DEPTH_COLUMN, POSITION_COLUMN
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models import segment_markers
from halo.models.attention import tree as tree_attention
from halo.models.attention import tree_plan
from halo.models.attention.selection import uses_fa4_dedicated_head_dim
from halo.models.attention.tree import (
    TREE_FAMILIES,
    TreeAttentionRegistry,
    TreeFamily,
    _GatherTokens,
    _L2Norm,
    _MergeAncestors,
    _on_device,
    _tree_recurrence,
    install_tree_attention,
    reject_prompt_state_plans,
    resolve_tree_full_form,
    resolve_tree_plan_options,
)
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY, build_node_table, build_tree_attention_plan
from halo.models.families.zaya import patch_zaya_packed_document_isolation
from halo.models.introspection.config_access import text_config
from tests.common.tiny_models import (
    TINY_DENSE_ATTENTION_FAMILIES,
    TINY_DENSE_FAMILY,
    TINY_FAMILY_ROSTER,
    TINY_GEMMA_FAMILY,
    TINY_LLAMA4_FAMILY,
    TINY_MINISTRAL3_VLM_FAMILY,
    TINY_MOE_FAMILIES,
    TINY_MUSE_GLIMMER_FAMILY,
    TINY_QWEN3_VL_FAMILY,
    TINY_QWEN35_DENSE_FAMILY,
    TINY_SLIDING_DENSE_FAMILIES,
    TINY_UNWRAPPED_MOE_FAMILY,
    tiny_family_model,
)
from tests.common.trees import (
    additive_mask,
    checkpointing_gaps,
    concat_columns,
    example_rows,
    randomize_sinks,
    reference_varlen,
    tree_attention_masks,
    tree_columns,
)

WINDOW = 6
VOCAB = 1024


def _zaya_as_loaded(overrides: dict):
    """The loader's patch hands Zaya's flash interface the ``position_ids`` its model forward drops."""
    patch_zaya_packed_document_isolation()
    return TINY_MOE_FAMILIES["zaya"].build(overrides)


# GPT-OSS gets a window that crosses node boundaries; the Qwen3.5 pair one period of its layer pattern (three
# GatedDeltaNet layers, one attention layer).
FAMILIES = {
    "cohere2": (TINY_SLIDING_DENSE_FAMILIES["cohere2"], {"sliding_window": WINDOW, "vocab_size": VOCAB}),
    "cohere2_moe": (TINY_MOE_FAMILIES["cohere2_moe"], {"sliding_window": WINDOW}),
    "glm4_moe_lite": (TINY_MOE_FAMILIES["glm4_moe_lite"], {}),
    "laguna": (TINY_MOE_FAMILIES["laguna"], {"sliding_window": WINDOW}),
    "lfm2_moe": (TINY_MOE_FAMILIES["lfm2_moe"], {}),
    "llama": (TINY_DENSE_ATTENTION_FAMILIES["llama"], {}),
    "mistral": (TINY_DENSE_ATTENTION_FAMILIES["mistral"], {"sliding_window": WINDOW}),
    "mistral4": (TINY_MOE_FAMILIES["mistral4"], {"vocab_size": VOCAB}),
    "ministral3": (TINY_MINISTRAL3_VLM_FAMILY, {}),
    "mixtral": (TINY_UNWRAPPED_MOE_FAMILY, {"sliding_window": WINDOW}),
    "nemotron_h": (TINY_FAMILY_ROSTER["nemotron_h"], {"vocab_size": VOCAB}),
    "muse_glimmer_text": (TINY_MUSE_GLIMMER_FAMILY, {"sliding_window": WINDOW}),
    "muse_spark_text": (TINY_MOE_FAMILIES["muse_spark"], {"sliding_window": WINDOW}),
    "olmo3": (TINY_SLIDING_DENSE_FAMILIES["olmo3"], {"sliding_window": WINDOW, "vocab_size": VOCAB}),
    "qwen2": (TINY_DENSE_ATTENTION_FAMILIES["qwen2"], {}),
    "gpt_oss": (TINY_MOE_FAMILIES["gpt_oss"], {"sliding_window": WINDOW, "num_hidden_layers": 4}),
    "qwen3": (TINY_DENSE_FAMILY, {"num_hidden_layers": 3}),
    "qwen3_moe": (TINY_MOE_FAMILIES["qwen3_moe"], {"num_hidden_layers": 3}),
    "qwen3_5_text": (TINY_QWEN35_DENSE_FAMILY, {"num_hidden_layers": 4}),
    "qwen3_5_moe_text": (TINY_MOE_FAMILIES["qwen3_5_moe_text"], {"num_hidden_layers": 4}),
    "gemma": (TINY_GEMMA_FAMILY, {}),
    "gemma2": (TINY_DENSE_ATTENTION_FAMILIES["gemma2"], {"sliding_window": WINDOW}),
    "gemma3_text": (TINY_DENSE_ATTENTION_FAMILIES["gemma3_text"], {"sliding_window": WINDOW}),
    "gemma4_text": (
        TINY_FAMILY_ROSTER["gemma4_text"],
        {
            "sliding_window": WINDOW,
            "vocab_size": VOCAB,
            "num_hidden_layers": 4,
            "layer_types": ["sliding_attention", "full_attention"] * 2,
        },
    ),
    "llama4_text": (TINY_LLAMA4_FAMILY, {"vocab_size": VOCAB, "no_rope_layers": [1, 0]}),
    "qwen3_next": (TINY_MOE_FAMILIES["qwen3_next"], {"num_hidden_layers": 4}),
    "qwen3_vl_text": (TINY_QWEN3_VL_FAMILY, {}),
    "step3p5": (TINY_MOE_FAMILIES["step3p7"], {"sliding_window": WINDOW}),
    # Taps reaching 5 tokens back, past the 4-token middle node into the trunk.
    "zaya": (
        replace(TINY_MOE_FAMILIES["zaya"], build=_zaya_as_loaded),
        {"vocab_size": VOCAB, "cca_time0": 3, "cca_time1": 4},
    ),
}
# Every family under the split form with a reentrant checkpoint and the gather form with a non-reentrant one, and the
# gather form's no-grad first pass of a reentrant checkpoint once.
CHECKPOINTED_CELLS = [
    *(
        (model_type, form, use_reentrant)
        for model_type in sorted(FAMILIES)
        for form, use_reentrant in (("split", True), ("gather", False))
    ),
    ("qwen3", "gather", True),
]


def test_every_admitted_family_is_swept():
    """The key-selecting families are swept by test_tree_sparse_attention.py."""
    assert set(FAMILIES) == {name for name, family in TREE_FAMILIES.items() if family.sparse is None}


def _paths() -> tuple[list[list[int]], list[list[int]]]:
    """Branches shorter and longer than the window. The two-level branch opens on token 0, so it sorts first under the
    trunk and the depth-by-depth order of the row's tokens is not their row order."""
    generator = torch.Generator().manual_seed(0)

    def tokens(n: int) -> list[int]:
        return torch.randint(0, VOCAB, (n,), generator=generator).tolist()

    trunk, middle = tokens(11), [0, *tokens(4)[1:]]
    paths = [trunk + tokens(5), trunk + middle + tokens(3), trunk + middle + tokens(9), trunk + tokens(12)]
    answers = (2, 2, 3, 4)
    labels = [[LABEL_IGNORE_INDEX] * (len(path) - n) + path[-n:] for path, n in zip(paths, answers, strict=True)]
    return paths, labels


def _stateful_plan(columns) -> dict:
    table = build_node_table(columns[POSITION_COLUMN], columns[DEPTH_COLUMN])
    return build_tree_attention_plan(table, sliding_window=None, full_form="gather", conv_kernel=4)


@pytest.fixture(scope="module")
def tree():
    paths, labels = _paths()
    columns = tree_columns(paths, [[label != LABEL_IGNORE_INDEX for label in path_labels] for path_labels in labels])
    assert int(columns[DEPTH_COLUMN].max()) == 2
    # A depth order that is its own inverse would hide a recurrence that skips or misapplies the permutation back.
    order = _stateful_plan(columns)["depth_order"]
    assert not torch.equal(order[order], torch.arange(len(order)))
    return paths, labels, columns


@pytest.fixture(scope="module", params=sorted(FAMILIES))
def model(request):
    torch.manual_seed(0)
    family, overrides = FAMILIES[request.param]
    model = tiny_family_model(family, overrides=overrides).eval()
    assert text_config(model.config).model_type == request.param
    randomize_sinks(model)
    return model


def _window(model) -> int | None:
    return getattr(text_config(model.config), "sliding_window", None)


def _windows_every_layer(model) -> bool:
    """Mistral and Mixtral read one window off the config, for all their layers."""
    return _window(model) is not None and getattr(text_config(model.config), "layer_types", None) is None


def _oracle_masks(model, columns) -> dict[str, torch.Tensor] | torch.Tensor:
    full, sliding = tree_attention_masks(columns[POSITION_COLUMN], columns[DEPTH_COLUMN], _window(model))
    if sliding is None:
        return additive_mask(full)
    if _windows_every_layer(model):
        return additive_mask(sliding)
    return {"full_attention": additive_mask(full), "sliding_attention": additive_mask(sliding)}


def _loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cross_entropy(logits[:-1], labels[1:], ignore_index=LABEL_IGNORE_INDEX, reduction="sum")


def _tree_forward(model, columns, **kwargs) -> torch.Tensor:
    return model(
        input_ids=columns["input_ids"][None], position_ids=columns[POSITION_COLUMN][None], use_cache=False, **kwargs
    ).logits[0]


def _plan(model, columns, form: str) -> dict:
    table = build_node_table(columns[POSITION_COLUMN], columns[DEPTH_COLUMN])
    return {
        TREE_ATTENTION_KEY: build_tree_attention_plan(table, full_form=form, **resolve_tree_plan_options(model.config))
    }


def _install_reference_flash_kernel(monkeypatch, calls: list[dict]) -> None:
    """The path's kwargs processor is built on importing ``flash_attn.cute``, which an image may ship unimportable
    (FA2's source tree does on Hopper)."""
    pytest.importorskip("flash_attn.cute")
    flash_utils.lazy_import_flash_attention("flash_attention_4")
    monkeypatch.setattr(flash_utils, "_flash_varlen_fn", reference_varlen(calls))
    varlen = reference_varlen([])

    def dense(query, key, value, *, softmax_scale, causal, **kwargs):
        """A family whose attention drops ``position_ids`` (Llama 4) reaches the stock path as one dense sequence."""
        batch, length = query.shape[:2]
        assert batch == 1
        cu = torch.tensor([0, length], dtype=torch.int32)
        out = varlen(
            query[0],
            key[0],
            value[0],
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=length,
            max_seqlen_k=length,
            causal=causal,
            softmax_scale=softmax_scale,
            window_size=kwargs.get("window_size", (None, None)),
        )
        return out[0][None]

    monkeypatch.setattr(flash_utils, "_flash_fn", dense)


def _attention_layers(model) -> list[torch.nn.Module]:
    return [module for name, module in model.named_modules() if name.endswith("self_attn")]


def _reads_plan_outside_attention(family: TreeFamily) -> bool:
    return family.stateful is not None or family.projection_conv is not None


def _install(model, monkeypatch, form: str) -> TreeFamily:
    family = TREE_FAMILIES[text_config(model.config).model_type]
    replaced = ["ALL_ATTENTION_FUNCTIONS"]
    if family.stateful is not None:
        replaced += [name for name in (family.stateful.conv, family.stateful.recurrence) if name is not None]
    for name in replaced:
        monkeypatch.setattr(family.module, name, getattr(family.module, name))
    if family.projection_conv is not None:
        for layer in _attention_layers(model):
            for owner in (type(layer), type(getattr(layer, family.projection_conv.projection_attr))):
                monkeypatch.setattr(owner, "forward", owner.forward)
    # The segment-aware kernels are CUDA builds; on CPU the toolkit's own routes stand in for them.
    monkeypatch.setattr(segment_markers, "GDN_SEGMENT_AWARE_BACKENDS", ())
    monkeypatch.setattr(model.config, "_attn_implementation", "flash_attention_4")
    if form == "split" and uses_fa4_dedicated_head_dim(model.config):
        with pytest.raises(ValueError, match="head_dim-256 kernel"):
            install_tree_attention(model, form)
        pytest.skip("the split form is refused on FA4's head_dim-256 kernel; the gather cell covers this family")
    install_tree_attention(model, form)
    assert isinstance(family.module.ALL_ATTENTION_FUNCTIONS, TreeAttentionRegistry)
    return family


@pytest.fixture(scope="module")
def alone(model, tree) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """(row indices, logits) of every example of the tree run on its own by the stock forward."""
    _, _, columns = tree
    with torch.no_grad():
        return [
            (rows, model(input_ids=columns["input_ids"][rows][None], use_cache=False).logits[0])
            for rows in example_rows(build_node_table(columns[POSITION_COLUMN], columns[DEPTH_COLUMN]))
        ]


def _worst_gap(tree_logits: torch.Tensor, alone) -> float:
    return max((tree_logits[rows] - logits).abs().max().item() for rows, logits in alone)


def test_the_dense_tree_masks_reproduce_every_example_alone(model, tree, alone, monkeypatch):
    paths, labels, columns = tree
    backend = model.config._attn_implementation
    family = _install(model, monkeypatch, "gather")
    monkeypatch.setattr(model.config, "_attn_implementation", backend)
    # Attention takes the dense masks; only a family's linear-attention layers or projection convs read the plan.
    mixers = _plan(model, columns, "gather") if _reads_plan_outside_attention(family) else {}

    model.zero_grad()
    tree_logits = _tree_forward(model, columns, attention_mask=_oracle_masks(model, columns), **mixers)
    assert _worst_gap(tree_logits, alone) < 5e-5
    _loss(tree_logits, columns["labels"]).backward()
    tree_grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

    model.zero_grad()
    by_tokens = {tuple(path): path_labels for path, path_labels in zip(paths, labels, strict=True)}
    for rows, _ in alone:
        path = columns["input_ids"][rows].tolist()
        logits = model(input_ids=torch.tensor([path]), use_cache=False).logits[0]
        _loss(logits, torch.tensor(by_tokens[tuple(path)])).backward()
    scale = max(grad.abs().max().item() for grad in tree_grads.values())
    drift = max(
        (p.grad - tree_grads[name]).abs().max().item() for name, p in model.named_parameters() if p.grad is not None
    )
    assert drift < 1e-5 * scale

    # Without the masks the row is one causal sequence; with the masks alone a stateful family's convolution and
    # recurrence still run across it; with the window in row order a branch loses its trunk. Each must move the logits.
    assert (_tree_forward(model, columns, **mixers) - tree_logits).abs().max() > 1e-2
    if _reads_plan_outside_attention(family):
        masked_only = _tree_forward(model, columns, attention_mask=_oracle_masks(model, columns))
        assert (masked_only - tree_logits).abs().max() > 1e-2
    if _window(model) is None:
        return
    full, _ = tree_attention_masks(columns[POSITION_COLUMN], columns[DEPTH_COLUMN], WINDOW)
    order = torch.arange(len(full))
    windowed = additive_mask(full & (order[:, None] - order[None, :] < WINDOW))
    row_window = (
        windowed
        if _windows_every_layer(model)
        else {"full_attention": additive_mask(full), "sliding_attention": windowed}
    )
    assert (_tree_forward(model, columns, attention_mask=row_window) - tree_logits).abs().max() > 1e-2


@pytest.mark.parametrize("form", ["split", "gather"])
def test_the_kernel_plans_reproduce_every_example_alone_through_the_flash_path(model, tree, alone, form, monkeypatch):
    _, _, columns = tree
    window = _window(model)
    has_sinks = any(hasattr(layer, "sinks") for layer in model.modules())

    calls: list[dict] = []
    _install_reference_flash_kernel(monkeypatch, calls)
    _install(model, monkeypatch, form)

    table = build_node_table(columns[POSITION_COLUMN], columns[DEPTH_COLUMN])
    logits = _tree_forward(model, columns, **_plan(model, columns, form))
    assert _worst_gap(logits, alone) < 5e-5

    tokens, nodes = len(columns["input_ids"]), len(table.starts)
    sliding = [call for call in calls if call["window"][0] is not None]
    assert bool(sliding) == (window is not None)
    # The window never reaches past its own length, so the sliding gather is bounded per node.
    assert all(call["keys"] <= tokens + (WINDOW - 1) * nodes for call in sliding)
    assert all(isinstance(length, int) for call in calls for length in call["max_seqlen"])
    full = [call for call in calls if call["window"][0] is None]
    assert bool(full) != _windows_every_layer(model)
    if form == "split" and full:
        # Per layer: the stock packed call (with the family's sink), then the sink-less rectangular ancestor pass.
        assert [(call["causal"], call["sink"], call["queries"]) for call in full[:2]] == [
            (True, has_sinks, tokens),
            (False, False, tokens - int(table.lengths[table.parents == -1].sum())),
        ]
    else:
        assert all(call["causal"] and call["sink"] == has_sinks and call["keys"] > tokens for call in full)

    # A row without its plan runs as one causal sequence through the same path.
    assert _worst_gap(_tree_forward(model, columns), alone) > 1e-2


def test_a_gather_over_the_call_budget_gives_the_one_call_logits_and_gradients(model, tree, monkeypatch):
    _, _, columns = tree
    calls: list[dict] = []
    _install_reference_flash_kernel(monkeypatch, calls)
    _install(model, monkeypatch, "gather")

    def run() -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        calls.clear()
        model.zero_grad()
        logits = _tree_forward(model, columns, **_plan(model, columns, "gather"))
        _loss(logits, columns["labels"]).backward()
        return logits.detach(), {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

    one_logits, one_grads = run()
    one_calls = len(calls)
    part = "sliding" if _windows_every_layer(model) else "full"
    budget = max(call["keys"] for call in calls) // 3
    longest_node = int(_plan(model, columns, "gather")[TREE_ATTENTION_KEY][part]["max_seqlen_k"])
    assert longest_node <= budget, "the tree must leave room for whole nodes under the budget"
    for module in (tree_plan, tree_attention):
        monkeypatch.setattr(module, "GATHER_KEYS_PER_CALL", budget)
    chunked_logits, chunked_grads = run()

    assert len(calls) > one_calls and all(call["keys"] <= budget for call in calls)
    assert torch.equal(chunked_logits, one_logits)
    scale = max(grad.abs().max().item() for grad in one_grads.values())
    assert max((chunked_grads[name] - grad).abs().max().item() for name, grad in one_grads.items()) <= 1e-6 * scale


@pytest.mark.parametrize(
    ("model_type", "form", "use_reentrant"),
    CHECKPOINTED_CELLS,
    ids=[
        f"{model_type}-{form}-{'reentrant' if use_reentrant else 'non_reentrant'}"
        for model_type, form, use_reentrant in CHECKPOINTED_CELLS
    ],
)
def test_a_tree_row_trains_identically_under_gradient_checkpointing(
    model_type, form, use_reentrant, tree, monkeypatch
):
    """A checkpointed layer runs its forward again in the backward, so the flash view and a stateful family's
    convolution and scan must read the plan as the first pass did."""
    _, _, columns = tree
    tiny_family, overrides = FAMILIES[model_type]
    torch.manual_seed(0)
    model = tiny_family_model(tiny_family, overrides=overrides)
    randomize_sinks(model)
    _install_reference_flash_kernel(monkeypatch, [])
    _install(model, monkeypatch, form)
    plan = _plan(model, columns, form)

    def step() -> torch.Tensor:
        logits = _tree_forward(model, columns, **plan)
        _loss(logits, columns["labels"]).backward()
        return logits.detach()

    logit_gap, gradient_gap = checkpointing_gaps(model, step, use_reentrant=use_reentrant)
    assert logit_gap <= 1e-6 and gradient_gap <= 1e-6


def test_a_lora_wrapped_model_reads_the_tree_under_the_adapter(tree, monkeypatch):
    """A PeftModel calls the model it wraps through its own forward and nests the attention layers one wrapper down."""
    _, _, columns = tree
    tiny_family, overrides = FAMILIES["qwen3_moe"]
    torch.manual_seed(0)
    adapter = LoraConfig(r=4, target_modules=["q_proj", "v_proj"], init_lora_weights=False)
    model = get_peft_model(tiny_family_model(tiny_family, overrides=overrides), adapter).eval()
    table = build_node_table(columns[POSITION_COLUMN], columns[DEPTH_COLUMN])
    with torch.no_grad():
        alone = [
            (rows, model(input_ids=columns["input_ids"][rows][None], use_cache=False).logits[0])
            for rows in example_rows(table)
        ]
        _install_reference_flash_kernel(monkeypatch, [])
        _install(model, monkeypatch, "split")
        assert _worst_gap(_tree_forward(model, columns, **_plan(model, columns, "split")), alone) < 5e-5
        assert _worst_gap(_tree_forward(model, columns), alone) > 1e-2


def test_a_projection_conv_keeps_the_trees_of_one_row_apart(tree, monkeypatch):
    """The second tree's root has no path behind it, so its first taps would otherwise read the gathered tokens of
    the tree before it."""
    paths, _, columns = tree
    document = paths[0][::-1][:9]
    row = concat_columns([columns, tree_columns([document], [[True] * len(document)])])
    tiny_family, overrides = FAMILIES["zaya"]
    model = tiny_family_model(tiny_family, overrides=overrides).eval()
    table = build_node_table(row[POSITION_COLUMN], row[DEPTH_COLUMN])
    with torch.no_grad():
        alone = [
            (rows, model(input_ids=row["input_ids"][rows][None], use_cache=False).logits[0])
            for rows in example_rows(table)
        ]
        _install_reference_flash_kernel(monkeypatch, [])
        _install(model, monkeypatch, "gather")
        assert len(alone) == 5
        assert _worst_gap(_tree_forward(model, row, **_plan(model, row, "gather")), alone) < 5e-5


def test_a_projection_conv_refuses_a_plan_without_its_path_conv_part(tree, monkeypatch):
    """A pair-prompt plan carries attention parts only; read as one sequence, the conv would cross the branches."""
    _, _, columns = tree
    tiny_family, overrides = FAMILIES["zaya"]
    model = tiny_family_model(tiny_family, overrides=overrides).eval()
    _install_reference_flash_kernel(monkeypatch, [])
    _install(model, monkeypatch, "gather")
    table = build_node_table(columns[POSITION_COLUMN], columns[DEPTH_COLUMN])
    plan = build_tree_attention_plan(table, sliding_window=None, full_form="gather")
    with pytest.raises(ValueError, match="no path conv part"), torch.no_grad():
        _tree_forward(model, columns, **{TREE_ATTENTION_KEY: plan})


def test_the_ancestor_merge_matches_finite_differences():
    generator = torch.Generator().manual_seed(1)
    out = torch.randn(9, 3, 4, dtype=torch.double, generator=generator, requires_grad=True)
    lse = torch.randn(3, 9, dtype=torch.double, generator=generator, requires_grad=True)
    out_anc = torch.randn(4, 3, 4, dtype=torch.double, generator=generator, requires_grad=True)
    lse_anc = torch.randn(3, 4, dtype=torch.double, generator=generator, requires_grad=True)
    index = torch.tensor([2, 3, 7, 8])
    assert torch.autograd.gradcheck(
        lambda *t: _MergeAncestors.apply(*t, index), (out, lse, out_anc, lse_anc), atol=1e-7
    )

    merged = _MergeAncestors.apply(out, lse, out_anc, lse_anc, index)
    weight = torch.softmax(torch.stack([lse[:, index], lse_anc]), dim=0).transpose(1, 2).unsqueeze(-1)
    assert torch.allclose(merged[index], weight[0] * out[index] + weight[1] * out_anc)
    untouched = torch.tensor([0, 1, 4, 5, 6])
    assert torch.equal(merged[untouched], out[untouched])


def test_the_query_key_normalization_is_the_scans_own_and_matches_finite_differences():
    module = TREE_FAMILIES["qwen3_5_text"].module
    states = torch.randn(2, 5, 3, 8, dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: _L2Norm.apply(x, 1e-6), (states,), atol=1e-7)
    narrow = torch.randn(1, 7, 3, 8)
    assert torch.allclose(_L2Norm.apply(narrow, 1e-6), module.l2norm(narrow, eps=1e-6), atol=1e-7, rtol=0)
    # Under bf16 states the scale is computed in fp32, as the kernels compute it.
    half = narrow.to(torch.bfloat16)
    assert torch.equal(_L2Norm.apply(half, 1e-6), module.l2norm(half.float(), eps=1e-6).to(torch.bfloat16))


def test_a_tree_row_normalizes_query_and_key_once_not_once_per_depth(tree, monkeypatch):
    """The kernel keys a compile on the token count it normalizes; a depth holds any number of tokens."""
    _, _, columns = tree
    tiny_family, overrides = FAMILIES["qwen3_5_text"]
    model = tiny_family_model(tiny_family, overrides=overrides).eval()
    family = TREE_FAMILIES["qwen3_5_text"]
    stock, normalizes = getattr(family.module, family.stateful.recurrence), []

    def recording(*args, **kwargs):
        normalizes.append(kwargs["use_qk_l2norm_in_kernel"])
        return stock(*args, **kwargs)

    monkeypatch.setattr(family.module, family.stateful.recurrence, recording)
    backend = model.config._attn_implementation
    _install(model, monkeypatch, "gather")
    monkeypatch.setattr(model.config, "_attn_implementation", backend)
    with torch.no_grad():
        model(input_ids=columns["input_ids"][:5][None], use_cache=False)
        assert normalizes == [True] * len(normalizes) and normalizes, "the stock row asks the scan to normalize"
        normalizes.clear()
        _tree_forward(model, columns, attention_mask=_oracle_masks(model, columns), **_plan(model, columns, "gather"))
    depths = int(columns[DEPTH_COLUMN].max()) + 1
    assert normalizes == [False] * len(normalizes) and len(normalizes) % depths == 0 and normalizes


def test_every_depth_reads_a_view_of_one_permuted_copy_of_each_input(tree):
    """A gather per depth instead zero-fills, scatters and sums a full-size gradient per depth for every input."""
    _, _, columns = tree
    plan = _stateful_plan(columns)
    seen = []

    def scan(query, key, value, *, g, beta, initial_state, output_final_state, cu_seqlens, cu_seqlens_cpu):
        seen.append((query, key, value, g, beta))
        return value * 2, value.new_zeros(len(cu_seqlens_cpu) - 1, 2)

    tokens = len(columns["input_ids"])
    states = [torch.randn(1, tokens, 2, 4, requires_grad=True) for _ in range(3)]
    gates = [torch.randn(1, tokens, 2, requires_grad=True) for _ in range(2)]
    out, _ = _tree_recurrence(scan)(*states, g=gates[0], beta=gates[1], **{TREE_ATTENTION_KEY: plan})
    assert len(seen) == len(plan["levels"]) == 3
    for slot in range(5):
        permuted = seen[0][slot]._base
        assert permuted is not None and all(depth[slot]._base is permuted for depth in seen)
        assert type(permuted.grad_fn).__name__ == "_PermuteTokensBackward"
    assert type(out.grad_fn).__name__ == "_PermuteTokensBackward"


def _per_depth_gathers(scan, plan, query, key, value, g, beta) -> torch.Tensor:
    """The form the depth-order permutation replaces, kept as a reference."""
    outputs, state, start = [], None, 0
    levels = plan["levels"]
    for depth, level in enumerate(levels):
        index = plan["depth_order"][start : start + level["cu_seqlens_host"][-1]]
        start += len(index)
        out, state = scan(
            *(states.index_select(1, index) for states in (query, key, value)),
            g=g.index_select(1, index),
            beta=beta.index_select(1, index),
            initial_state=None if state is None else state.index_select(0, level["parent"]),
            output_final_state=depth + 1 < len(levels),
            cu_seqlens=level["cu_seqlens"],
        )
        outputs.append(out)
    return torch.cat(outputs, dim=1).index_select(1, plan["restore"])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
# GatedDeltaNet decays per head, KDA per channel.
@pytest.mark.parametrize(("model_type", "per_channel_decay"), [("qwen3_5_text", False), ("glm5_next_text", True)])
def test_the_depth_order_permutation_gives_the_per_depth_gathers_values(tree, model_type, per_channel_decay, dtype):
    """Through the family's own delta-rule scan (its CPU fallback here). Gradients compare as values: a gather's
    zero-filled scatter turns a -0.0 into +0.0, which the permutation keeps."""
    _, _, columns = tree
    family = TREE_FAMILIES[model_type]
    scan = getattr(family.module, family.stateful.recurrence)
    plan = _stateful_plan(columns)
    generator = torch.Generator().manual_seed(2)
    tokens, heads, dim = len(columns["input_ids"]), 2, 8
    gate_shape = (1, tokens, heads, dim) if per_channel_decay else (1, tokens, heads)
    query, key, value = (torch.randn(1, tokens, heads, dim, generator=generator) for _ in range(3))
    log_decay = -torch.randn(gate_shape, generator=generator).abs()
    beta = torch.randn(1, tokens, heads, generator=generator).sigmoid()
    inputs = [states.to(dtype) for states in (query, key, value, log_decay, beta)]
    upstream = torch.randn(1, tokens, heads, dim, generator=generator).to(dtype)

    def run(forward) -> list[torch.Tensor]:
        leaves = [states.clone().requires_grad_(True) for states in inputs]
        out = forward(*leaves)
        out.backward(upstream)
        return [out.detach(), *(leaf.grad for leaf in leaves)]

    permuted = run(lambda q, k, v, g, b: _tree_recurrence(scan)(q, k, v, g=g, beta=b, **{TREE_ATTENTION_KEY: plan})[0])
    gathered = run(lambda q, k, v, g, b: _per_depth_gathers(scan, plan, q, k, v, g, b))
    bits = {torch.float32: torch.int32, torch.bfloat16: torch.int16}[dtype]
    assert torch.equal(permuted[0].view(bits), gathered[0].view(bits))
    assert all(grad.abs().sum() > 0 for grad in gathered[1:]), "every input carries a gradient"
    assert all(torch.equal(mine, reference) for mine, reference in zip(permuted[1:], gathered[1:], strict=True))


def test_the_recurrence_hands_the_scan_each_depths_bounds_from_the_host(tree):
    """fla reads ``cu_seqlens_cpu`` when given it instead of reading the device bounds back, a host sync per depth per
    layer. On a meta-device plan any device read raises."""
    _, _, columns = tree
    plan = _stateful_plan(columns)
    calls = []

    def scan(query, key, value, *, g, beta, initial_state, output_final_state, cu_seqlens, cu_seqlens_cpu):
        calls.append((cu_seqlens, cu_seqlens_cpu))
        return value, value.new_empty(len(cu_seqlens_cpu) - 1, 2)

    tokens = len(columns["input_ids"])
    states = [torch.empty(1, tokens, 2, 4, device="meta") for _ in range(3)]
    gates = [torch.empty(1, tokens, 2, device="meta") for _ in range(2)]
    meta_plan = _on_device(plan, torch.device("meta"))
    out, _ = _tree_recurrence(scan)(*states, g=gates[0], beta=gates[1], **{TREE_ATTENTION_KEY: meta_plan})
    assert out.shape == states[2].shape and len(calls) == len(plan["levels"]) == 3
    for (device_bounds, host_bounds), level in zip(calls, plan["levels"], strict=True):
        assert device_bounds.is_meta and host_bounds.device.type == "cpu"
        assert host_bounds.tolist() == level["cu_seqlens"].tolist()


def test_a_one_level_plan_hands_every_layer_the_same_bounds_objects():
    """fla caches the chunk indices of its last call, keyed on the identity of the bounds; a fresh host tensor per call
    would rebuild the indices in every layer."""
    positions = torch.cat([torch.arange(length) for length in (7, 12, 5)])
    table = build_node_table(positions, torch.zeros_like(positions))
    plan = build_tree_attention_plan(table, sliding_window=None, full_form="gather", conv_kernel=4)
    calls = []

    def scan(query, key, value, *, g, beta, initial_state, output_final_state, cu_seqlens, cu_seqlens_cpu):
        calls.append((cu_seqlens, cu_seqlens_cpu))
        return value, None

    tokens = len(positions)
    states = [torch.randn(1, tokens, 2, 4) for _ in range(3)]
    gates = [torch.randn(1, tokens, 2) for _ in range(2)]
    for _layer in range(2):
        _tree_recurrence(scan)(*states, g=gates[0], beta=gates[1], **{TREE_ATTENTION_KEY: plan})
    assert len(plan["levels"]) == 1 and len(calls) == 2
    assert calls[0][0] is calls[1][0] and calls[0][1] is calls[1][1]
    assert calls[0][1].tolist() == plan["levels"][0]["cu_seqlens"].tolist() == [0, 7, 19, 24]


def test_the_key_gather_sums_a_shared_tokens_gradient_in_fp32():
    states = torch.randn(1, 2, 6, 4).to(torch.bfloat16).requires_grad_(True)
    index = torch.tensor([0, 1, 2, 0, 1, 3, 0, 1, 4, 5])
    gathered = _GatherTokens.apply(states, index, 2)
    assert torch.equal(gathered, states.index_select(2, index))
    upstream = torch.randn(gathered.shape).to(torch.bfloat16)
    gathered.backward(upstream)
    expected = torch.zeros(states.shape).index_add_(2, index, upstream.float()).to(torch.bfloat16)
    assert states.grad.dtype == torch.bfloat16 and torch.equal(states.grad, expected)


@pytest.mark.parametrize(
    ("tiny_family", "attn", "form", "match"),
    [
        pytest.param(
            TINY_MOE_FAMILIES["deepseek_v4"], "flash_attention_4", "split", "not available for model_type", id="family"
        ),
        pytest.param(TINY_MOE_FAMILIES["gpt_oss"], "eager", "split", "is verified on", id="backend"),
        pytest.param(TINY_MOE_FAMILIES["gpt_oss"], "flash_attention_3", "gather", "is verified on", id="fa3"),
        pytest.param(
            TINY_MOE_FAMILIES["gpt_oss"], "flash_attention_2", "split", "tree_full_attention: gather", id="lse"
        ),
    ],
)
def test_tree_attention_refuses_what_it_cannot_run(tiny_family, attn, form, match, monkeypatch):
    model = tiny_family_model(tiny_family)
    monkeypatch.setattr(model.config, "_attn_implementation", attn)
    registries = {family.module: family.module.ALL_ATTENTION_FUNCTIONS for family in TREE_FAMILIES.values()}
    with pytest.raises(ValueError, match=match):
        install_tree_attention(model, form)
    assert all(module.ALL_ATTENTION_FUNCTIONS is registry for module, registry in registries.items())


@pytest.mark.parametrize(
    ("attn", "head_dim", "requested", "expected"),
    [
        ("flash_attention_4", 128, None, "split"),
        ("flash_attention_4", 256, None, "gather"),
        ("flash_attention_2", 128, None, "gather"),
        ("flash_attention_4", 128, "gather", "gather"),
        ("flash_attention_2", 128, "split", "split"),
    ],
    ids=["fa4", "fa4_head_dim_256", "fa2", "explicit_gather", "explicit_split_reaches_the_refusal"],
)
def test_an_unset_form_takes_split_only_where_its_gradient_exists(attn, head_dim, requested, expected):
    config = tiny_family_model(TINY_MOE_FAMILIES["gpt_oss"], overrides={"head_dim": head_dim}).config
    assert resolve_tree_full_form(config, attn, requested) == expected


@pytest.mark.parametrize("family", ["gpt_oss", "qwen3_5_moe_text"])
def test_the_split_form_is_refused_on_fa4s_head_dim_256_kernel(family, monkeypatch):
    """That kernel's backward asserts on a log-sum-exp gradient, which only the split form produces."""
    model = tiny_family_model(TINY_MOE_FAMILIES[family], overrides={"head_dim": 256})
    monkeypatch.setattr(model.config, "_attn_implementation", "flash_attention_4")
    with pytest.raises(ValueError, match="head_dim-256 kernel"):
        install_tree_attention(model, "split")


@pytest.mark.parametrize("family", ["gpt_oss", "qwen3_5_moe_text"])
def test_the_gather_form_installs_on_fa4s_head_dim_256_kernel(family, monkeypatch):
    _install(tiny_family_model(TINY_MOE_FAMILIES[family], overrides={"head_dim": 256}), monkeypatch, "gather")


def test_attention_layers_from_another_module_are_refused(monkeypatch):
    """A remote-code class resolves its interface in its own module, so the view would sit unused on the stock one and
    every plan would be dropped without a word."""
    model = tiny_family_model(TINY_MOE_FAMILIES["gpt_oss"])
    monkeypatch.setattr(model.config, "_attn_implementation", "flash_attention_4")
    attention = model.model.layers[0].self_attn
    attention.__class__ = type("RemoteAttention", (type(attention),), {"__module__": "transformers_modules.remote"})
    module = TREE_FAMILIES["gpt_oss"].module
    registry = module.ALL_ATTENTION_FUNCTIONS
    with pytest.raises(ValueError, match="attention layers come from .*transformers_modules.remote"):
        install_tree_attention(model, "split")
    assert module.ALL_ATTENTION_FUNCTIONS is registry


def test_prompt_state_plans_are_refused_where_a_projection_convolves():
    """KTO's prompt fork asks before its load; Zaya's CCA conv has no part in a prompt-state plan."""
    with pytest.raises(ValueError, match="prompt-state plan carries no conv part"):
        reject_prompt_state_plans(tiny_family_model(TINY_MOE_FAMILIES["zaya"]).config)
    reject_prompt_state_plans(tiny_family_model(TINY_DENSE_FAMILY).config)


def test_a_llama4_row_longer_than_its_attention_chunk_fails_loudly(tree, monkeypatch):
    """The tree plan has no chunked layout, so a chunk shorter than the row must stop the forward, not run unchunked."""
    _, _, columns = tree
    family, overrides = FAMILIES["llama4_text"]
    model = tiny_family_model(family, overrides={**overrides, "attention_chunk_size": WINDOW}).eval()
    _install_reference_flash_kernel(monkeypatch, [])
    _install(model, monkeypatch, "gather")
    with pytest.raises(ValueError, match="chunked attention"):
        _tree_forward(model, columns, **_plan(model, columns, "gather"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
