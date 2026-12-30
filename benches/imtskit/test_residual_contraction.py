import pytest
import torch
from pytest_benchmark.fixture import BenchmarkFixture
from tests.testing.constants import DEVICES

from imtskit.mappings import (
    LinearContraction,
    ResidualContraction,
    ResidualContractionFallback,
)

IMPLS = {
    "loop": ResidualContractionFallback,
    "fixpoint_solve": ResidualContraction,
}


@pytest.mark.parametrize("dtype", [torch.float32], ids=str)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", IMPLS)
class TestPerformance:
    BATCH_SIZE = 32
    PERF_SEED = 0
    PERF_INPUT_SIZE = 256
    PERF_ROUNDS = 20
    PERF_WARMUP_ROUNDS = 1

    def test_decode_performance(
        self,
        benchmark: BenchmarkFixture,
        name: str,
        dtype: torch.dtype,
        device: str,
    ) -> None:
        r"""Benchmark the compiled inverse pass on a representative large input."""
        benchmark.group = (
            f"contractive_decode/{device}/{dtype}/seed={self.PERF_SEED}/"
            f"input_size={self.PERF_INPUT_SIZE}"
        )
        benchmark.name = f"[{name}]"  # "[" needed for group-by=group,func
        torch.manual_seed(self.PERF_SEED)
        layer = LinearContraction(
            self.PERF_INPUT_SIZE,
            self.PERF_INPUT_SIZE,
            bias=True,
            device=device,
            dtype=dtype,
        )
        flow = IMPLS[name](layer, gate="identity")

        # NOTE: required for fullgraph=True
        # REF: https://docs.pytorch.org/tutorials/intermediate/compiled_autograd_tutorial.html
        # torch._dynamo.reset()
        # torch._dynamo.config.trace_autograd_ops = True
        # torch._dynamo.config.compiled_autograd = True
        compiled_decode = torch.compile(flow.decode)
        # trigger compile
        y_demo = torch.randn(
            self.BATCH_SIZE,
            self.PERF_INPUT_SIZE,
            device=device,
            dtype=dtype,
        )
        compiled_decode(y_demo)

        y = torch.randn(
            self.BATCH_SIZE,
            self.PERF_INPUT_SIZE,
            device=device,
            dtype=dtype,
        )

        benchmark.pedantic(
            lambda: compiled_decode(y),
            rounds=self.PERF_ROUNDS,
            warmup_rounds=self.PERF_WARMUP_ROUNDS,
            iterations=10,
        )
