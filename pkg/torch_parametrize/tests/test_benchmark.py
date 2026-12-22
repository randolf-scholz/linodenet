r"""Benchmark an RNN whose recurrent weight is parametrized as an orthogonal matrix.

Regular test runs execute each benchmark once as a smoke test. To measure, use

    uv run pytest tests/test_benchmark.py --benchmark-enable
"""

from collections.abc import Iterator
from contextlib import nullcontext
from functools import partial

import pytest
import torch
from pytest_benchmark.fixture import BenchmarkFixture
from torch import Tensor, nn
from torch.nn.functional import mse_loss
from torch.nn.utils import parametrize as torch_reference
from torch.optim import SGD
from torch.testing import assert_close

import torch_parametrize

HIDDEN_SIZE = 64
BATCH_SIZE = 32
SEQUENCE_LENGTH = 100


class SkewSymmetric(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        a = x.triu(1)
        return a - a.mT


class CayleyMap(nn.Module):
    r"""Maps skew-symmetric to orthogonal matrices via $X ↦ (I - X)⁻¹(I + X)$."""

    identity: Tensor

    def __init__(self, n: int) -> None:
        super().__init__()
        self.register_buffer("identity", torch.eye(n))

    def forward(self, x: Tensor) -> Tensor:
        return torch.linalg.solve(self.identity - x, self.identity + x)


class RNNCell(nn.Module):
    r"""Computes $h' = \tanh(Wₓx + Wₕh + b)$."""

    def __init__(self) -> None:
        super().__init__()
        self.W_x = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)
        self.W_h = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE, bias=False)

    def forward(self, x: Tensor, h: Tensor) -> Tensor:
        return torch.tanh(self.W_x(x) + self.W_h(h))


@pytest.fixture(autouse=True)
def stable_cpu_timings() -> Iterator[None]:
    r"""Avoid threading overhead on small tensors and slow denormal numbers."""
    num_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)  # vanishing gradients become denormal
    yield
    torch.set_flush_denormal(False)
    torch.set_num_threads(num_threads)


@pytest.mark.parametrize("mode", ["eager", "compiled"])
@pytest.mark.parametrize("variant", ["unparametrized", "torch-cached", "ours-cached"])
def test_rnn_training_step(
    benchmark: BenchmarkFixture, variant: str, mode: str
) -> None:
    r"""Time a full training step, including the cache refresh."""
    benchmark.group = f"rnn-training-step/{mode}"
    torch.manual_seed(0)
    torch.compiler.reset()

    cell = RNNCell()
    # NOTE: torch clears its cache on exit, whereas ours refreshes it.
    context = nullcontext
    match variant:
        case "torch-cached":
            for parametrization in (SkewSymmetric(), CayleyMap(HIDDEN_SIZE)):
                torch_reference.register_parametrization(
                    cell.W_h, "weight", parametrization
                )
            context = torch_reference.cached
        case "ours-cached":
            for parametrization in (SkewSymmetric(), CayleyMap(HIDDEN_SIZE)):
                torch_parametrize.register_parametrization(
                    cell.W_h, "weight", parametrization
                )
            context = partial(torch_parametrize.cached, cell)

    model = torch.compile(cell) if mode == "compiled" else cell
    optimizer = SGD(cell.parameters(), lr=0.01)
    inputs = torch.randn(SEQUENCE_LENGTH, BATCH_SIZE, HIDDEN_SIZE)
    target = torch.randn(BATCH_SIZE, HIDDEN_SIZE)

    def training_step() -> Tensor:
        with context():
            optimizer.zero_grad()
            h = torch.zeros(BATCH_SIZE, HIDDEN_SIZE)
            for x in inputs:
                h = model(x, h)
            loss = mse_loss(h, target)
            loss.backward()
            optimizer.step()
        return loss.detach()

    loss = benchmark.pedantic(training_step, rounds=200, warmup_rounds=10)
    assert loss.isfinite()
    if variant != "unparametrized":
        W = cell.W_h.weight
        assert_close(W.mT @ W, torch.eye(HIDDEN_SIZE), atol=1e-4, rtol=0)
