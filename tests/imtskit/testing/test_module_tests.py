r"""Tests for `imtskit.testing.module_tests`."""

import torch
from torch import Tensor

from imtskit.testing.module_tests import assert_forward_stable


def test_forward_stability() -> None:
    def identity(x: Tensor) -> Tensor:
        return x

    # All 100 samples must pass a 3σ check, so ≈24% of seeds fail by chance (e.g. 0).
    torch.manual_seed(0)
    assert_forward_stable(
        identity,
        input_shapes=[(10, 10)],
        num_runs=100,
    )
