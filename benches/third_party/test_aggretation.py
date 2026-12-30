r"""Compare speed of different aggregation algorithms."""

import pytest
import torch
from pytest_benchmark.fixture import BenchmarkFixture
from torch import Tensor


def square_norm(x: Tensor) -> Tensor:
    r"""Manual Square norm."""
    return (x**2).sum()


aggregations = {
    "norm2-mul-sum": lambda x: x.mul(x).sum(),
    "norm2-pow2-sum": lambda x: x.pow(2).sum(),
    "norm2-einsum": lambda x: torch.einsum("..., ... -> ", x, x),
}

if (  # fmt
    (jit := getattr(torch, "jit", None)) is not None
    and callable(jit_script := getattr(jit, "script", None))
):
    aggregations["norm2-jit"] = jit.script(square_norm)


@pytest.mark.benchmark
@pytest.mark.parametrize("name", aggregations)
class TestAggregation:
    r"""Compare speed of different aggregation algorithms."""

    small = torch.randn(100)
    medium = torch.randn(1000)
    large = torch.randn(10_000)
    xlarge = torch.randn(100_000)
    xxlarge = torch.randn(1_000_000)
    xxxlarge = torch.randn(10_000_000)

    def test_small(self, benchmark: BenchmarkFixture, name: str) -> None:
        func = aggregations[name]
        benchmark.group = f"square_norm/size={self.small.numel()}"
        benchmark.name = f"[{name}]"  # "[" needed for group-by=group,func
        benchmark(func, self.small)

    def test_medium(self, benchmark: BenchmarkFixture, name: str) -> None:
        func = aggregations[name]
        benchmark.group = f"square_norm/size={self.medium.numel()}"
        benchmark.name = f"[{name}]"  # "[" needed for group-by=group,func
        benchmark(func, self.medium)

    def test_large(self, benchmark: BenchmarkFixture, name: str) -> None:
        func = aggregations[name]
        benchmark.group = f"square_norm/size={self.large.numel()}"
        benchmark.name = f"[{name}]"  # "[" needed for group-by=group,func
        benchmark(func, self.large)

    def test_xlarge(self, benchmark: BenchmarkFixture, name: str) -> None:
        func = aggregations[name]
        benchmark.group = f"square_norm/size={self.xlarge.numel()}"
        benchmark.name = f"[{name}]"  # "[" needed for group-by=group,func
        benchmark(func, self.xlarge)

    def test_xxlarge(self, benchmark: BenchmarkFixture, name: str) -> None:
        func = aggregations[name]
        benchmark.group = f"square_norm/size={self.xxlarge.numel()}"
        benchmark.name = f"[{name}]"  # "[" needed for group-by=group,func
        benchmark(func, self.xxlarge)

    def test_xxxlarge(self, benchmark: BenchmarkFixture, name: str) -> None:
        func = aggregations[name]
        benchmark.group = f"square_norm/size={self.xxxlarge.numel()}"
        benchmark.name = f"[{name}]"  # "[" needed for group-by=group,func
        benchmark(func, self.xxxlarge)


#
# @pytest.mark.parametrizations("size", [10, 100, 1000, 10000])
# @pytest.mark.parametrizations("name", aggregations)
# @pytest.mark.benchmark(group_by="name")
# def test_speed(benchmark, name: str, size: int) -> None:
#     r"""Compare speed of different aggregation algorithms."""
#     func = aggregations[name]
#     x = torch.randn(size)
#     benchmark(func, x)
