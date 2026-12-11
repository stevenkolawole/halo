"""The step's ``model.train()`` returns at once when every module is already training, and walks as before otherwise."""

import copy

import pytest
import torch.nn as nn

from halo.trainers.distributed_trainer import _skip_settled_train_walk


def test_train_walks_only_when_a_module_is_out_of_mode():
    model = nn.Sequential(nn.Linear(2, 2), nn.Sequential(nn.Dropout(), nn.Linear(2, 2)))
    _skip_settled_train_walk(model)
    _skip_settled_train_walk(model)  # installed once
    assert model.train() is model and all(module.training for module in model.modules())
    model.eval()
    assert not any(module.training for module in model.modules())
    model.train()
    assert all(module.training for module in model.modules())
    model[1][0].eval()  # one submodule out of mode: the walk runs
    assert model.train() is model and all(module.training for module in model.modules())
    model.train(False)
    assert not any(module.training for module in model.modules())
    copied = copy.deepcopy(model)  # the copy tests and walks its own modules
    copied.train()
    assert all(module.training for module in copied.modules()) and not model.training


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
