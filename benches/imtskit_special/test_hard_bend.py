import math

import pytest
import torch
from pytest_benchmark.fixture import BenchmarkFixture
from tests.testing import DEVICES

from imtskit_special.compiled import hard_bend as hard_bend_cpp
from imtskit_special.fallbacks import hard_bend as hard_bend_py

IMPLS = {
    "py": hard_bend_py,
    "py+compiled": torch.compile(hard_bend_py, fullgraph=True),
    "cpp": hard_bend_cpp,
    "cpp+compiled": torch.compile(hard_bend_cpp, fullgraph=True),
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", IMPLS)
class TestPerformance:
    SHAPE = (256, 1024)
    ROUNDS = 128
    ITERATIONS = 8
    WARMUP_ROUNDS = 16

    @pytest.mark.benchmark(group="hard_bend")
    def test_forward(self, benchmark: BenchmarkFixture, name: str, device: str) -> None:
        r"""Benchmark the forward pass, including the synchronization with the GPU."""
        benchmark.group = f"hard_bend/{device}"
        benchmark.name = f"[{name}]"  # "[" needed for group-by=group,func
        impl = IMPLS[name]

        # The slope changes at |x| = c/(a-m) ≈ 0.31, so the input covers all regions.
        generator = torch.Generator(device=device).manual_seed(0)
        x = torch.randn(self.SHAPE, device=device, generator=generator)
        # Create the parameters on the device to exclude the transfer from the timing.
        a = torch.tensor(math.e**2, device=device)
        c = torch.tensor(2.0, device=device)
        m = torch.tensor(1.0, device=device)

        def forward() -> None:
            impl(x, a, c, m)
            if device == "cuda":
                torch.cuda.synchronize()

        with torch.no_grad():
            # Check correctness and trigger the compilation outside the timing.
            torch.testing.assert_close(impl(x, a, c, m), hard_bend_py(x, a, c, m))
            benchmark.pedantic(
                forward,
                rounds=self.ROUNDS,
                iterations=self.ITERATIONS,
                warmup_rounds=self.WARMUP_ROUNDS,
            )
