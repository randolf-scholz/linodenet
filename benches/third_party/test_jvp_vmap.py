r"""Compare batched Jacobian actions at a fixed input.

The operator is the square nonlinear residual `z + tanh(z @ A)`. The analytic
baseline applies its Jacobian or transpose using matrix products and elementwise
scaling. The correctness check uses a dense reference Jacobian outside timing.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run pytest -o addopts= \
    benches/third_party/test_jvp_vmap.py --benchmark-only --benchmark-group-by=func
```

Each measurement includes constructing the action and applying it to one or
1024 batches of directions. The first call checks correctness and warms up
`torch.compile` outside the timing. Only applying the action to one batch is
compiled. Action construction and iteration over batches run eagerly.
The benchmarks run on CUDA when available and on CPU otherwise. CUDA timings
include waiting for kernels to finish.

`vmap_<op>` maps the transform, including building and applying any derivative
callable inside `vmap`. `<op>_vmap` builds the callable first and maps its
application. Since `jvp` returns tensors, `jvp_vmap` maps a wrapper that extracts
the tangent. The double-VJP variants build a forward action by transposing the
pullback. `vjp_vmap_vjp` batches the pullback before transposing it.
"""

from collections.abc import Callable, Sequence
from functools import partial

import pytest
import torch
from pytest_benchmark.fixture import BenchmarkFixture
from torch import Tensor, nn
from torch.func import jvp, linearize, vjp, vmap

type Operator = Callable[[Tensor], Tensor]
type Implementation = Callable[[Residual, Tensor], Operator]

NUM_DIRECTIONS = 8
NUM_BATCHES = 1024


class Residual(nn.Module):
    matrix: Tensor

    def __init__(self, matrix: Tensor) -> None:
        super().__init__()
        self.register_buffer("matrix", matrix)

    def forward(self, z: Tensor) -> Tensor:
        return z + (z @ self.matrix).tanh()

    def expected(
        self, x: Tensor, directions: Sequence[Tensor], *, reverse: bool
    ) -> tuple[Tensor, ...]:
        r"""Apply the dense Jacobian or its transpose to each direction batch."""
        # J = I + diag(tanh'(x @ A)) Aᵀ, with shape (batch, n, n).
        slope = 1 - (x @ self.matrix).tanh().square()
        identity = torch.eye(x.shape[-1], dtype=x.dtype, device=x.device)
        jacobian = identity + slope[..., None] * self.matrix.mT
        reference = jacobian.mT if reverse else jacobian
        return tuple(reference @ batch for batch in directions)


def linearize_vmap(op: Operator, x: Tensor) -> Operator:
    _, jvp_fn = linearize(op, x)
    return vmap(jvp_fn, -1, -1)


def jvp_vmap(op: Operator, x: Tensor) -> Operator:
    # yields batched u -> J(x)u
    return vmap(lambda direction: jvp(op, (x,), (direction,))[1], -1, -1)


def vjp_vmap_vjp(
    op: Operator, x: Tensor, *, num_directions: int = NUM_DIRECTIONS
) -> Operator:
    # yields batched u -> J(x)u
    y, pullback, *_ = vjp(op, x)
    batched_pullback = vmap(lambda v: pullback(v)[0], -1, -1)
    zeros = y.new_zeros((*y.shape, num_directions))  # (batch, n, num_directions)
    _, pushforward, *_ = vjp(batched_pullback, zeros)
    return lambda directions: pushforward(directions)[0]


def _double_vjp(op: Operator, x: Tensor) -> Operator:
    # yields unbatched u -> J(x)u
    y, pullback, *_ = vjp(op, x)
    _, pushforward, *_ = vjp(lambda v: pullback(v)[0], torch.zeros_like(y))
    return lambda direction: pushforward(direction)[0]


def double_vjp_vmap(op: Operator, x: Tensor) -> Operator:
    # yields batched u -> J(x)u
    return vmap(_double_vjp(op, x), -1, -1)


def vjp_vmap(op: Operator, x: Tensor) -> Operator:
    # yield batched u -> J(x)ᵀu
    _, vjp_fn, *_ = vjp(op, x)
    return vmap(lambda direction: vjp_fn(direction)[0], -1, -1)


def _jvp_vjp(op: Operator, x: Tensor) -> Operator:
    # yields u -> J(x)ᵀu
    def pushforward(direction: Tensor) -> Tensor:
        return jvp(op, (x,), (direction,))[1]

    _, pullback, *_ = vjp(pushforward, torch.zeros_like(x))
    return lambda direction: pullback(direction)[0]


def jvp_vjp_vmap(op: Operator, x: Tensor) -> Operator:
    # yields U -> J(x)ᵀU
    return vmap(_jvp_vjp(op, x), -1, -1)


def analytic_action(op: Residual, x: Tensor, *, reverse: bool) -> Operator:
    matrix = op.matrix
    factor = (1 - (x @ matrix).tanh().square()).unsqueeze(-1)  # (batch, n, 1)
    if reverse:
        return lambda u: u + matrix @ (factor * u)
    return lambda u: u + factor * (matrix.mT @ u)


FORWARD_IMPLEMENTATIONS: dict[str, Implementation] = {
    "double_vjp_vmap": double_vjp_vmap,
    "jvp_vmap": jvp_vmap,
    "vjp_vmap_vjp": vjp_vmap_vjp,
    "linearize_vmap": linearize_vmap,
    "analytic": partial(analytic_action, reverse=False),
}
REVERSE_IMPLEMENTATIONS: dict[str, Implementation] = {
    "vjp_vmap": vjp_vmap,
    "jvp_vjp_vmap": jvp_vjp_vmap,
    "analytic": partial(analytic_action, reverse=True),
}


@pytest.fixture(params=["cuda"] if torch.cuda.is_available() else ["cpu"])
def device(request: pytest.FixtureRequest) -> torch.device:
    return torch.device(request.param)


@pytest.fixture(
    params=[
        # pytest.param(False, id="eager"),
        pytest.param(True, id="compiled"),
    ]
)
def compiled(request: pytest.FixtureRequest) -> bool:
    return request.param


def _apply_batch(action: Operator, directions: Tensor) -> Tensor:
    return action(directions)


def _apply_batches(
    make_action: Callable[[Tensor], Operator],
    x: Tensor,
    direction_batches: tuple[Tensor, ...],
    *,
    apply_batch: Callable[[Operator, Tensor], Tensor],
) -> tuple[Tensor, ...]:
    action = make_action(x)
    return tuple(apply_batch(action, directions) for directions in direction_batches)


def _benchmark(
    benchmark: BenchmarkFixture,
    implementation: str,
    *,
    device: torch.device,
    compiled: bool,
    reverse: bool,
    num_batches: int,
) -> None:
    rng = torch.Generator(device=device).manual_seed(0)
    batch_size, n = 32, 512
    x = torch.randn(batch_size, n, device=device, generator=rng)  # (batch, n)
    op = Residual(torch.randn(n, n, device=device, generator=rng))

    # Each batch contains num_directions columns of length n for each input.
    direction_shape = (batch_size, n, NUM_DIRECTIONS)
    directions = tuple(
        torch.randn(direction_shape, device=device, generator=rng)
        for _ in range(num_batches)
    )

    methods = REVERSE_IMPLEMENTATIONS if reverse else FORWARD_IMPLEMENTATIONS
    make_action = partial(methods[implementation], op)

    apply_batch = _apply_batch
    if compiled:
        # All variants share the same single-batch function and Dynamo's recompile limit.
        torch.compiler.reset()
        apply_batch = torch.compile(apply_batch)

    run = partial(_apply_batches, make_action, apply_batch=apply_batch)
    result = run(x, directions)
    expected = op.expected(x, directions, reverse=reverse)
    torch.testing.assert_close(result, expected, atol=5e-5, rtol=1e-4)

    if device.type == "cuda":

        def run_cuda() -> tuple[Tensor, ...]:
            r = run(x, directions)
            torch.cuda.synchronize(device)
            return r

        torch.cuda.synchronize(device)
        benchmark(run_cuda)
    else:
        benchmark(run, x, directions)


@pytest.mark.parametrize("implementation", FORWARD_IMPLEMENTATIONS)
def test_forward_single(
    benchmark: BenchmarkFixture,
    device: torch.device,
    compiled: bool,
    implementation: str,
) -> None:
    _benchmark(
        benchmark,
        implementation,
        device=device,
        compiled=compiled,
        reverse=False,
        num_batches=1,
    )


@pytest.mark.parametrize("implementation", FORWARD_IMPLEMENTATIONS)
def test_forward_many(
    benchmark: BenchmarkFixture,
    device: torch.device,
    compiled: bool,
    implementation: str,
) -> None:
    _benchmark(
        benchmark,
        implementation,
        device=device,
        compiled=compiled,
        reverse=False,
        num_batches=NUM_BATCHES,
    )


@pytest.mark.parametrize("implementation", REVERSE_IMPLEMENTATIONS)
def test_reverse_single(
    benchmark: BenchmarkFixture,
    device: torch.device,
    compiled: bool,
    implementation: str,
) -> None:
    _benchmark(
        benchmark,
        implementation,
        device=device,
        compiled=compiled,
        reverse=True,
        num_batches=1,
    )


@pytest.mark.parametrize("implementation", REVERSE_IMPLEMENTATIONS)
def test_reverse_many(
    benchmark: BenchmarkFixture,
    device: torch.device,
    compiled: bool,
    implementation: str,
) -> None:
    _benchmark(
        benchmark,
        implementation,
        device=device,
        compiled=compiled,
        reverse=True,
        num_batches=NUM_BATCHES,
    )
