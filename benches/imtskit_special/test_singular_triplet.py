from functools import partial

import pytest
import torch
from pytest_benchmark.fixture import BenchmarkFixture
from tests.testing import DEVICES, as_torch_generator
from torch import Tensor, nn

from imtskit_special.compiled import singular_triplet as singular_triplet_cpp
from imtskit_special.fallbacks import singular_triplet as singular_triplet_py


def spectral_norm_native(
    A: Tensor,
    /,
    *,
    u0: Tensor | None = None,  # ruff: ignore[ARG001]
    v0: Tensor | None = None,  # ruff: ignore[ARG001]
    maxiter: int | None = None,  # ruff: ignore[ARG001]
    atol: float = 1e-6,  # ruff: ignore[ARG001]
    rtol: float = 1e-6,  # ruff: ignore[ARG001]
) -> Tensor:
    r"""Computes the spectral norm."""
    return torch.linalg.matrix_norm(A, ord=2)


def singular_triplet_native(
    A: Tensor,
    /,
    *,
    u0: Tensor | None = None,  # ruff: ignore[ARG001]
    v0: Tensor | None = None,  # ruff: ignore[ARG001]
    maxiter: int | None = None,  # ruff: ignore[ARG001]
    atol: float = 1e-6,  # ruff: ignore[ARG001]
    rtol: float = 1e-6,  # ruff: ignore[ARG001]
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Computes the singular triplet."""
    U, S, Vh = torch.linalg.svd(A)
    # cols of U = LSV, rows of Vh: RSV
    return S[0], U[:, 0], Vh[0, :]


SINGULAR_TRIPLET_IMPLS = {
    "py+compiled": torch.compile(singular_triplet_py),
    "cpp+compiled": torch.compile(singular_triplet_cpp),
    "py+one_sided+compiled": torch.compile(
        partial(singular_triplet_py, algorithm="one_sided")
    ),
    "cpp+one_sided+compiled": torch.compile(
        partial(singular_triplet_cpp, algorithm="one_sided")
    ),
    "native+compiled": torch.compile(singular_triplet_native),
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
        r"""Benchmark the forward pass."""
        benchmark.group = f"singular_triplet_forward/{device}/{shape[0]}x{shape[1]}"
        benchmark.name = f"[{name}]"  # "[" needed for group-by=group,func
        impl = self.SINGULAR_TRIPLETS[name]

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

    @pytest.mark.benchmark(group="singular_triplet_backward_sigma")
    def test_backward_sigma(
        self,
        benchmark: BenchmarkFixture,
        name: str,
        *,
        device: str,
        shape: tuple[int, int],
    ) -> None:
        r"""Benchmark the backward pass if only σ receives a gradient."""
        benchmark.group = (
            f"singular_triplet_backward_sigma/{device}/{shape[0]}x{shape[1]}"
        )
        benchmark.name = f"[{name}]"  # "[" needed for group-by=group,func
        impl = self.SINGULAR_TRIPLETS[name]

        torch.manual_seed(0)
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
            s, _, _ = impl(param)
            return (s,), {}

        benchmark.pedantic(
            backward,
            setup=setup,
            rounds=self.ROUNDS,
            warmup_rounds=self.WARMUP_ROUNDS,
        )

    @pytest.mark.benchmark(group="singular_triplet_backward_triplet")
    def test_backward_triplet(
        self,
        benchmark: BenchmarkFixture,
        name: str,
        *,
        device: str,
        shape: tuple[int, int],
    ) -> None:
        r"""Benchmark the backward pass if σ, u and v receive gradients."""
        benchmark.group = (
            f"singular_triplet_backward_triplet/{device}/{shape[0]}x{shape[1]}"
        )
        benchmark.name = f"[{name}]"  # "[" needed for group-by=group,func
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
            if loss.device.type == "cuda":
                torch.cuda.synchronize()

        def setup() -> tuple[tuple, dict]:  # get args and kwargs for benchmark
            torch.set_float32_matmul_precision("high")
            param = self.make_test_case(shape, device=device, rng=generator)
            s, u, v = impl(param)
            return (s, u, v), {}

        benchmark.pedantic(
            backward,
            setup=setup,
            rounds=self.ROUNDS,
            warmup_rounds=self.WARMUP_ROUNDS,
        )
