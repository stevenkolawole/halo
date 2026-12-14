"""No module under ``halo/trainers/`` or ``halo/distributed/`` names a model family: no string literal there equals a
model type a family registry declares (tree attention, prompt-state carry, MoE family specs, capability rows). Shared
code asks ``halo.models.capabilities`` or the registry instead; the expert-parallel family adapters are the exception."""

import ast

import pytest

from halo.models.attention.tree import PREFIX_FAMILIES, TREE_FAMILIES
from halo.models.capabilities import MODEL_CAPABILITIES
from halo.models.moe.family_specs import MOE_FAMILY_SPECS
from tests.common.repo import REPO_ROOT

_SHARED_ROOTS = (REPO_ROOT / "halo" / "trainers", REPO_ROOT / "halo" / "distributed")
_FAMILY_ADAPTERS = REPO_ROOT / "halo" / "distributed" / "expert_parallel" / "families"
# Names Halo's base already tests in shared code, by module: (module, literal).
_BASE_EXCEPTIONS = frozenset({("halo/trainers/distillation/self_distillation.py", "lfm2_vl")})


def _registered_model_types() -> frozenset[str]:
    names = set(TREE_FAMILIES) | set(PREFIX_FAMILIES)
    for spec in MOE_FAMILY_SPECS:
        names.update(spec.model_types)
    for row in MODEL_CAPABILITIES:
        names.update(row.model_types)
    return frozenset(names)


def family_name_literals(source: str, model_types: frozenset[str]) -> list[tuple[int, str]]:
    """``(line, literal)`` for every string constant of ``source`` equal to one of ``model_types``."""
    return [
        (node.lineno, node.value)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in model_types
    ]


def _shared_modules() -> list:
    return sorted(
        path for root in _SHARED_ROOTS for path in root.rglob("*.py") if not path.is_relative_to(_FAMILY_ADAPTERS)
    )


def test_registries_declare_model_types():
    assert {"gpt_oss", "gemma4_text", "nemotron_h"} <= _registered_model_types()


@pytest.mark.parametrize("path", _shared_modules(), ids=lambda path: str(path.relative_to(REPO_ROOT)))
def test_no_family_names_in_shared_code(path):
    module = str(path.relative_to(REPO_ROOT))
    found = [
        (line, literal)
        for line, literal in family_name_literals(path.read_text(), _registered_model_types())
        if (module, literal) not in _BASE_EXCEPTIONS
    ]
    assert not found, (
        f"{module} names model families {found}: read the fact from halo.models.capabilities or "
        f"the family's registry, not a model_type string."
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
