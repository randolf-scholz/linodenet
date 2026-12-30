import pytest
import torch
from pytest_benchmark.fixture import BenchmarkFixture
from tests.testing.constants import DEVICES, DTYPES

from imtskit_special.compiled import ndtri_exp as ndtri_exp_cpp
from imtskit_special.fallbacks import ndtri_exp as ndtri_exp_py

IMPLS = {
    "py": ndtri_exp_py,
    "cpp": ndtri_exp_cpp,
}


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("device", DEVICES, ids=str)
@pytest.mark.parametrize("name", IMPLS, ids=str)
class TestPerformance:
    def test_performance(
        self,
        name: str,
        benchmark: BenchmarkFixture,
        dtype: torch.dtype,
        device: str,
    ) -> None:
        impl = IMPLS[name]
        benchmark.group = f"ndtri_exp/{device}/{dtype}"
        benchmark.name = f"[{name}]"  # "[" needed for group-by=group,func
        log_p = -torch.logspace(2, -6, steps=256, dtype=dtype, device=device)
        log_p = log_p.unsqueeze(0).repeat(32, 1)

        def bench():
            impl(log_p)
            if log_p.device == "cuda":
                torch.cuda.synchronize()

        benchmark.pedantic(bench, (), iterations=10, rounds=20, warmup_rounds=100)
