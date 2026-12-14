#!/usr/bin/env python
"""Loading a Gemma 4 text model registers its compiled-layer glue, so the layers ``compile_dense_layers`` compiles take
the forward of ``halo.models.families.gemma4``."""

import pytest
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

from halo.model_loading.model_preparation import apply_family_patches
from halo.models import compiled_layers
from halo.models.compiled_layers import COMPILED_LAYER_FAMILIES
from halo.models.families.gemma4 import apply_gemma4_compiled_glue
from tests.common.models import TINY_GEMMA4_MOE_CONFIG


def test_a_gemma4_load_registers_its_layer_glue(monkeypatch):
    monkeypatch.setattr(compiled_layers, "COMPILED_LAYER_FAMILIES", dict(COMPILED_LAYER_FAMILIES))
    apply_family_patches(Gemma4TextConfig(**TINY_GEMMA4_MOE_CONFIG), "sdpa")
    assert compiled_layers.COMPILED_LAYER_FAMILIES["gemma4_text"].layer_glue is apply_gemma4_compiled_glue


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
