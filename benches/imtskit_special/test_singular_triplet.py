import pytest
import torch
from pytest_benchmark.fixture import BenchmarkFixture
from tests.testing.constants import DEVICES
from tests.testing.misc import as_torch_generator
from torch import Tensor, nn

from imtskit_special import singular_triplet, singular_triplet_native

SINGULAR_TRIPLET_IMPLS = {
    "custom": singular_triplet,
    "native": singular_triplet_native,
}
SHAPES = [(64, 64), (128, 64), (64, 128)]


@pytest.mark.parametrize("shape", SHAPES, ids=lambda x: f"{x[0]}x{x[1]}")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", SINGULAR_TRIPLET_IMPLS)
class TestPerformance:
    SINGULAR_TRIPLETS = SINGULAR_TRIPLET_IMPLS
    ROUNDS = 64
    WARMUP_ROUNDS = 16

    @staticmethod
    def make_test_case(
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

    @pytest.mark.benchmark(group="singular_triplet_forward")
    def test_forward(
        self,
        benchmark: BenchmarkFixture,
        name: str,
        *,
        device: str,
        shape: tuple[int, int],
    ) -> None:
        r"""Test the spectral norm implementation."""
        benchmark.group = f"singular_triplet_forward/{device}/{shape[0]}x{shape[1]}"
        impl = self.SINGULAR_TRIPLETS[name]

        generator = torch.Generator(device=device)
        generator.manual_seed(0)

        def setup() -> tuple[tuple, dict]:  # get args and kwargs for benchmark
            param = self.make_test_case(shape, device=device, rng=generator)
            return (param,), {}

        with torch.no_grad():
            benchmark.pedantic(
                impl,
                setup=setup,
                rounds=self.ROUNDS,
                warmup_rounds=self.WARMUP_ROUNDS,
            )

    @pytest.mark.benchmark(group="singular_triplet_backward")
    def test_plain_backward(
        self,
        benchmark: BenchmarkFixture,
        name: str,
        *,
        device: str,
        shape: tuple[int, int],
    ) -> None:
        r"""Test simplified backward when only singular value used."""
        benchmark.group = (
            f"singular_triplet_simple_backward/{device}/{shape[0]}x{shape[1]}"
        )
        impl = self.SINGULAR_TRIPLETS[name]

        torch.manual_seed(0)
        generator = torch.Generator(device=device)
        generator.manual_seed(0)
        g_s = torch.randn((), device=device, generator=generator)

        def backward(s: Tensor, /) -> None:
            loss = g_s * s
            loss.backward()

        def setup() -> tuple[tuple, dict]:  # get args and kwargs for benchmark
            param = self.make_test_case(shape, device=device, rng=generator)
            s, _, _ = impl(param)
            return (s,), {}

        benchmark.pedantic(
            backward,
            setup=setup,
            rounds=self.ROUNDS,
            warmup_rounds=self.WARMUP_ROUNDS,
        )

    @pytest.mark.benchmark(group="singular_triplet_full_backward")
    def test_full_backward(
        self,
        benchmark: BenchmarkFixture,
        name: str,
        *,
        device: str,
        shape: tuple[int, int],
    ) -> None:
        r"""Test full backward when singular triplet used."""
        benchmark.group = (
            f"singular_triplet_full_backward/{device}/{shape[0]}x{shape[1]}"
        )
        impl = self.SINGULAR_TRIPLETS[name]

        torch.manual_seed(0)
        m, n = shape
        generator = torch.Generator(device=device)
        generator.manual_seed(0)
        g_s = torch.randn((), device=device, generator=generator)
        g_u = torch.randn(m, device=device, generator=generator)
        g_v = torch.randn(n, device=device, generator=generator)

        def backward(s: Tensor, u: Tensor, v: Tensor, /) -> None:
            loss = g_s * s + g_u.dot(u) + g_v.dot(v)
            loss.backward()

        def setup() -> tuple[tuple, dict]:  # get args and kwargs for benchmark
            param = self.make_test_case(shape, device=device, rng=generator)
            s, u, v = impl(param)
            return (s, u, v), {}

        benchmark.pedantic(
            backward,
            setup=setup,
            rounds=self.ROUNDS,
            warmup_rounds=self.WARMUP_ROUNDS,
        )
