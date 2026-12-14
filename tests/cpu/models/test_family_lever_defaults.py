"""Which family each declared lever defaults on for. Mistral 4's levers were measured on its offline GRPO row; every
other family keeps them off unless a run sets the field, so their own rows compute and run as before."""

from types import SimpleNamespace

import pytest

from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.distributed.expert_parallel.families.mistral4 import EPMistral4MoELayer
from halo.distributed.expert_parallel.families.roster import ep_layer_classes
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.attention.tree import TREE_FAMILIES
from halo.models.capabilities import get_kept_layers_reserved_gib, get_model_capabilities

OTHER_ENTRY_TYPES = ("gpt_oss", "gemma4_text", "qwen3_5_text", "nemotron_h", "muse_glimmer_text")


def test_only_mistral4_keeps_receive_counts_on_device_and_one_placement_plan():
    for cls in ep_layer_classes():
        on_device = cls is EPMistral4MoELayer
        assert cls.RECEIVE_COUNTS_ON_DEVICE_BY_DEFAULT is on_device, cls.__name__
        plans = 1 if on_device else 0
        assert plans == cls.EXPERT_PLACEMENT_PLANS, cls.__name__
    assert not EPGptOssMoELayer.SUPPORTS_RECEIVE_COUNTS_ON_DEVICE


@pytest.mark.parametrize(
    ("asked", "supports", "default", "expected"),
    [(None, True, True, True), (None, True, False, False), (False, True, True, False), (True, True, False, True)],
)
def test_receive_counts_on_device_resolve_from_the_field_then_the_family(asked, supports, default, expected):
    layer = SimpleNamespace(
        ep_config=SimpleNamespace(receive_counts_on_device=asked),
        SUPPORTS_RECEIVE_COUNTS_ON_DEVICE=supports,
        RECEIVE_COUNTS_ON_DEVICE_BY_DEFAULT=default,
    )
    assert EPMoELayerBase._resolve_receive_counts_on_device(layer) is expected  # pyright: ignore[reportArgumentType]


def test_receive_counts_on_device_are_refused_where_the_family_needs_host_counts():
    layer = SimpleNamespace(
        ep_config=SimpleNamespace(receive_counts_on_device=True),
        SUPPORTS_RECEIVE_COUNTS_ON_DEVICE=False,
        RECEIVE_COUNTS_ON_DEVICE_BY_DEFAULT=False,
    )
    with pytest.raises(ValueError, match="ep_receive_counts_on_device=true"):
        EPMoELayerBase._resolve_receive_counts_on_device(layer)  # pyright: ignore[reportArgumentType]


def test_unset_fields_defer_to_the_family():
    config = ParallelismConfig()
    assert config.ep_receive_counts_on_device is None and config.ep_placement_plans is None
    assert config.fsdp_early_first_gathers is None
    # Deferred expert updates apply only under fp32 experts, which no other entry's row trains.
    assert config.ep_defer_expert_updates


def test_mistral4_capabilities_and_no_other_entry():
    mistral4 = SimpleNamespace(model_type="mistral4")
    assert get_kept_layers_reserved_gib(mistral4) == 8.0 and get_model_capabilities(mistral4).early_first_gathers
    for model_type in OTHER_ENTRY_TYPES:
        config = SimpleNamespace(model_type=model_type)
        assert get_kept_layers_reserved_gib(config) is None, model_type
        assert not get_model_capabilities(config).early_first_gathers, model_type


def test_only_mistral4_gathers_keys_and_values_in_one_launch():
    assert [name for name, family in TREE_FAMILIES.items() if family.fused_key_value_gather] == ["mistral4"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
