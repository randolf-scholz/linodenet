import pytest
import torch
from pytest_benchmark.fixture import BenchmarkFixture
from tests.testing import DEVICES, as_torch_generator
from torch import Tensor, nn

from imtskit_special import spectral_norm_native
from imtskit_special.compiled import spectral_norm as spectral_norm_cpp
from imtskit_special.fallbacks import spectral_norm as spectral_norm_py

SPECTRAL_NORM_IMPLS = {
    "py+compiled": torch.compile(spectral_norm_py),
    "cpp+compile": torch.compile(spectral_norm_cpp),
    "svd+compile": torch.compile(spectral_norm_native),
}
SHAPES = [(64, 64), (128, 64), (64, 128)]


@pytest.mark.parametrize("shape", SHAPES, ids=lambda x: f"{x[0]}x{x[1]}")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", SPECTRAL_NORM_IMPLS)
class TestPerformance:
    SPECTRAL_NORMS = SPECTRAL_NORM_IMPLS
    SHAPES = SHAPES
    ROUNDS = 64
    WARMUP_ROUNDS = 16

    def make_test_case(
        self,
        shape: tuple[int, int],
        *,
        device: str | torch.device,
        rng: int | torch.Generator,
    ) -> nn.Parameter:
        r"""Get a random parameter of shape (m, n)."""
        generator = as_torch_generator(rng, device=device)
        n = shape[-1]
        A = torch.randn(shape, device=device, generator=generator) / torch.sqrt(
            torch.tensor(n)
        )
        return nn.Parameter(A)

    def test_spectral_norm_forward(
        self,
        benchmark: BenchmarkFixture,
        name: str,
        *,
        device: str,
        shape: tuple[int, int],
    ) -> None:
        r"""Test the spectral norm forward pass."""
        benchmark.group = f"spectral_norm_forward/{device}/{shape[0]}x{shape[1]}"
        impl = self.SPECTRAL_NORMS[name]
        generator = torch.Generator(device=device)
        generator.manual_seed(0)

        def setup() -> tuple[tuple, dict]:  # get args and kwargs for benchmark
            torch.set_float32_matmul_precision("high")
            param = self.make_test_case(shape, device=device, rng=generator)
            return (param,), {}

        with torch.no_grad():
            benchmark.pedantic(
                impl,
                setup=setup,
                rounds=self.ROUNDS,
                warmup_rounds=self.WARMUP_ROUNDS,
            )

    def test_spectral_norm_backward(
        self,
        benchmark: BenchmarkFixture,
        name: str,
        *,
        device: str,
        shape: tuple[int, int],
    ) -> None:
        r"""Test the spectral norm backward pass."""
        benchmark.group = f"spectral_norm_backward/{device}/{shape[0]}x{shape[1]}"
        impl = self.SPECTRAL_NORMS[name]

        generator = torch.Generator(device=device)
        generator.manual_seed(0)
        g_s = torch.randn((), device=device, generator=generator)

        def backward(s: Tensor, /) -> None:
            loss = g_s * s
            loss.backward()
            if loss.device.type == "cuda":
                torch.cuda.synchronize()

        def setup() -> tuple[tuple, dict]:  # get args and kwargs for benchmark
            torch.set_float32_matmul_precision("high")
            param = self.make_test_case(shape, device=device, rng=generator)
            output = impl(param)
            return (output,), {}

        benchmark.pedantic(
            backward,
            setup=setup,
            rounds=self.ROUNDS,
            warmup_rounds=self.WARMUP_ROUNDS,
        )
