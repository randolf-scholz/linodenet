import pytest
import torch
from pytest_benchmark.fixture import BenchmarkFixture
from tests.testing import DEVICES
from torch import Tensor

from imtskit_special.fallbacks import principal_eigenvector3


def principal_eigenvector3_eigh(A: Tensor, /) -> Tensor:
    r"""Reference implementation, which computes all eigenvectors."""
    return torch.linalg.eigh(A).eigenvectors[..., -1]


# Note: `dynamic=False` compiles a separate graph for each shape. CUDA graphs require this.
IMPLS = {
    "eigh": principal_eigenvector3_eigh,
    "eager": principal_eigenvector3,
    "compiled": torch.compile(principal_eigenvector3, fullgraph=True, dynamic=False),
    # "cudagraphs": torch.compile(
    #     principal_eigenvector3, fullgraph=True, dynamic=False, backend="cudagraphs"
    # ),
    "max-autotune": torch.compile(
        principal_eigenvector3, fullgraph=True, dynamic=False, mode="max-autotune"
    ),
    "reduce-overhead": torch.compile(
        principal_eigenvector3, fullgraph=True, dynamic=False, mode="reduce-overhead"
    ),
    # "max-autotune-no-cudagraphs": torch.compile(
    #     principal_eigenvector3,
    #     fullgraph=True,
    #     dynamic=False,
    #     mode="max-autotune-no-cudagraphs",
    # ),
}
BATCH_SHAPES = {
    "unbatched": (),
    "batch=1": (1,),
    "batch=128": (128,),
    "batch=1024": (1024,),
}


@pytest.mark.parametrize("dtype", [torch.float32], ids=str)
@pytest.mark.parametrize("batch", BATCH_SHAPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", IMPLS)
class TestPerformance:
    ROUNDS = 128
    ITERATIONS = 8
    WARMUP_ROUNDS = 16

    @pytest.mark.benchmark(group="principal_eigenvector3")
    def test_forward(
        self,
        benchmark: BenchmarkFixture,
        name: str,
        device: str,
        batch: str,
        dtype: torch.dtype,
    ) -> None:
        r"""Benchmark a single call, including the synchronization with the GPU."""
        if name == "compiled+cudagraphs" and device == "cpu":
            pytest.skip("CUDA graphs require a GPU.")

        benchmark.group = f"principal_eigenvector3/{device}/{dtype}/{batch}"
        benchmark.name = f"[{name}]"  # "[" needed for group-by=group,func
        torch.compiler.reset()  # stay below the recompilation limit.
        impl = IMPLS[name]

        generator = torch.Generator(device=device).manual_seed(0)
        shape = (*BATCH_SHAPES[batch], 3, 3)
        A = torch.randn(shape, dtype=dtype, device=device, generator=generator)
        A = A + A.mT

        def forward() -> None:
            impl(A)
            if device == "cuda":
                torch.cuda.synchronize()

        with torch.no_grad():
            benchmark.pedantic(
                forward,
                rounds=self.ROUNDS,
                iterations=self.ITERATIONS,
                warmup_rounds=self.WARMUP_ROUNDS,
            )
