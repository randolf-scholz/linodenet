r"""Compare batched Jacobian actions at a fixed input.

The operator is a square nonlinear finite-difference residual with periodic
boundary conditions. A matrix-free Newton solve would apply its Jacobian as a
stencil and avoid materializing a dense matrix.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run pytest -o addopts= \
    benches/third_party/test_jvp_vmap.py --benchmark-only --benchmark-group-by=func
```

Each measurement includes constructing the action and applying it to one or
16 batches of directions. The first call checks correctness and warms up
`torch.compile` outside the timing. The compiled `linearize` cases allow graph
breaks because PyTorch cannot capture the tracing inside `linearize` in a full
graph. The other cases require full-graph compilation.
The benchmarks run on CUDA when available and on CPU otherwise. CUDA timings
include waiting for kernels to finish.

`vmap_<op>` maps the transform, including building and applying any derivative
callable inside `vmap`. `<op>_vmap` builds the callable first and maps its
application. Since `jvp` returns tensors, `jvp_vmap` maps a wrapper that extracts
the tangent. The double-VJP variants build a forward action by transposing the
pullback.
"""

from collections.abc import Callable
from functools import partial

import pytest
import torch
from pytest_benchmark.fixture import BenchmarkFixture
from torch import Tensor
from torch.func import jvp, linearize, vjp, vmap

type Operator = Callable[[Tensor], Tensor]
type Implementation = Callable[[Operator, Tensor], Operator]


def vmap_jvp(op: Operator, x: Tensor) -> Operator:
    batched_jvp = vmap(
        jvp,
        in_dims=(None, None, -1),
        # PyTorch's annotation omits None within tuples.
        out_dims=(None, -1),  # type: ignore
    )
    return lambda directions: batched_jvp(op, (x,), (directions,))[1]


def jvp_vmap(op: Operator, x: Tensor) -> Operator:
    return vmap(lambda direction: jvp(op, (x,), (direction,))[1], -1, -1)


def vmap_linearize(op: Operator, x: Tensor) -> Operator:
    def apply(direction: Tensor) -> Tensor:
        _, jvp_fn = linearize(op, x)
        return jvp_fn(direction)

    return vmap(apply, -1, -1)


def linearize_vmap(op: Operator, x: Tensor) -> Operator:
    _, jvp_fn = linearize(op, x)
    return vmap(jvp_fn, -1, -1)


def _double_vjp(op: Operator, x: Tensor) -> Operator:
    y, pullback, *_ = vjp(op, x)
    _, pushforward, *_ = vjp(lambda v: pullback(v)[0], torch.zeros_like(y))
    return lambda direction: pushforward(direction)[0]


def vmap_double_vjp(op: Operator, x: Tensor) -> Operator:
    def apply(direction: Tensor) -> Tensor:
        pushforward = _double_vjp(op, x)
        return pushforward(direction)

    return vmap(apply, -1, -1)


def double_vjp_vmap(op: Operator, x: Tensor) -> Operator:
    return vmap(_double_vjp(op, x), -1, -1)


def vmap_vjp(op: Operator, x: Tensor) -> Operator:
    return vmap(lambda direction: vjp(op, x)[1](direction)[0], -1, -1)


def vjp_vmap(op: Operator, x: Tensor) -> Operator:
    _, vjp_fn, *_ = vjp(op, x)
    return vmap(lambda direction: vjp_fn(direction)[0], -1, -1)


FORWARD_IMPLEMENTATIONS: dict[str, Implementation] = {
    implementation.__name__: implementation
    for implementation in (
        double_vjp_vmap,
        jvp_vmap,
        linearize_vmap,
        vmap_double_vjp,
        vmap_jvp,
        vmap_linearize,
    )
}
REVERSE_IMPLEMENTATIONS: dict[str, Implementation] = {
    implementation.__name__: implementation for implementation in (vmap_vjp, vjp_vmap)
}


@pytest.fixture(params=["cuda"] if torch.cuda.is_available() else ["cpu"])
def device(request: pytest.FixtureRequest) -> torch.device:
    return torch.device(request.param)


def _apply_batches(
    implementation: Implementation,
    op: Operator,
    x: Tensor,
    direction_batches: tuple[Tensor, ...],
) -> tuple[Tensor, ...]:
    action = implementation(op, x)
    # Keep graph breaks from linearize outside a generator expression.
    results = []
    for directions in direction_batches:
        results.append(action(directions))  # noqa: PERF401
    return tuple(results)


def _benchmark(
    benchmark: BenchmarkFixture,
    implementation: Implementation,
    *,
    device: torch.device,
    compiled: bool,
    reverse: bool,
    num_batches: int,
) -> None:
    rng = torch.Generator(device=device).manual_seed(0)
    batch_size, n, num_directions = 8, 2048, 8
    x = torch.randn(batch_size, n, device=device, generator=rng)  # (batch, n)
    left_weight, right_weight = 0.375, 0.125
    center_weight = 1 + left_weight + right_weight

    def op(z: Tensor) -> Tensor:
        # z and the residual both have shape (batch, n).
        return (
            center_weight * z
            + z.tanh()
            - left_weight * z.roll(1, dims=-1)
            - right_weight * z.roll(-1, dims=-1)
        )

    # Each batch contains num_directions columns of length n for each input.
    direction_shape = (batch_size, n, num_directions)
    directions = tuple(
        torch.randn(direction_shape, device=device, generator=rng)
        for _ in range(num_batches)
    )

    # The Jacobian diagonal broadcasts over columns, and transposing swaps the shifts.
    diagonal = (center_weight + 1 - x.tanh().square()).unsqueeze(-1)  # (batch, n, 1)
    left, right = (
        (right_weight, left_weight) if reverse else (left_weight, right_weight)
    )
    expected = tuple(  # Each result has shape (batch, n, num_directions).
        diagonal * batch
        - left * batch.roll(1, dims=-2)
        - right * batch.roll(-1, dims=-2)
        for batch in directions
    )

    run = partial(_apply_batches, implementation, op)
    if compiled:
        # All variants share the same workload function and Dynamo's recompile limit.
        torch.compiler.reset()
        fullgraph = implementation not in (vmap_linearize, linearize_vmap)
        run = torch.compile(run, fullgraph=fullgraph)
    torch.testing.assert_close(run(x, directions), expected)
    if device.type == "cuda":

        def run_cuda() -> tuple[Tensor, ...]:
            result = run(x, directions)
            torch.cuda.synchronize(device)
            return result

        torch.cuda.synchronize(device)
        benchmark(run_cuda)
    else:
        benchmark(run, x, directions)


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compile"])
@pytest.mark.parametrize("implementation", FORWARD_IMPLEMENTATIONS)
def test_forward_single(
    benchmark: BenchmarkFixture,
    device: torch.device,
    compiled: bool,
    implementation: str,
) -> None:
    _benchmark(
        benchmark,
        FORWARD_IMPLEMENTATIONS[implementation],
        device=device,
        compiled=compiled,
        reverse=False,
        num_batches=1,
    )


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compile"])
@pytest.mark.parametrize("implementation", FORWARD_IMPLEMENTATIONS)
def test_forward_many(
    benchmark: BenchmarkFixture,
    device: torch.device,
    compiled: bool,
    implementation: str,
) -> None:
    _benchmark(
        benchmark,
        FORWARD_IMPLEMENTATIONS[implementation],
        device=device,
        compiled=compiled,
        reverse=False,
        num_batches=16,
    )


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compile"])
@pytest.mark.parametrize("implementation", REVERSE_IMPLEMENTATIONS)
def test_reverse_single(
    benchmark: BenchmarkFixture,
    device: torch.device,
    compiled: bool,
    implementation: str,
) -> None:
    _benchmark(
        benchmark,
        REVERSE_IMPLEMENTATIONS[implementation],
        device=device,
        compiled=compiled,
        reverse=True,
        num_batches=1,
    )


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compile"])
@pytest.mark.parametrize("implementation", REVERSE_IMPLEMENTATIONS)
def test_reverse_many(
    benchmark: BenchmarkFixture,
    device: torch.device,
    compiled: bool,
    implementation: str,
) -> None:
    _benchmark(
        benchmark,
        REVERSE_IMPLEMENTATIONS[implementation],
        device=device,
        compiled=compiled,
        reverse=True,
        num_batches=16,
    )
