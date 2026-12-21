r"""Compare batched Jacobian actions at a fixed input.

The operator is the square nonlinear residual `0.5 * (z + tanh(z @ A))`. The analytic
baseline applies its Jacobian or transpose using matrix products and elementwise
scaling. The correctness check uses the eager analytic action outside timing.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run pytest -o addopts= \
    benches/third_party/test_jvp_vmap.py --benchmark-only --benchmark-group-by=func
```

Each measurement builds the action once and runs one or 1024 fixed-point steps
of `state = action(state)`, starting at a random tensor. The update is
compiled and the loop runs eagerly. The first call checks correctness and warms
up `torch.compile` outside the timing.
The benchmarks run on CUDA when available and on CPU otherwise. CUDA timings
include waiting for kernels to finish.

`vmap_<op>` maps the transform, including building and applying any derivative
callable inside `vmap`. `<op>_vmap` builds the callable first and maps its
application. Since `jvp` returns tensors, `jvp_vmap` maps a wrapper that extracts
the tangent. The double-VJP variants build a forward action by transposing the
pullback. `vjp_vmap_vjp` batches the pullback before transposing it.
"""

from collections.abc import Callable
from functools import partial

import pytest
import torch
from pytest_benchmark.fixture import BenchmarkFixture
from torch import Tensor, nn
from torch.func import jvp, linearize, vjp, vmap

type Operator = Callable[[Tensor], Tensor]
type Implementation = Callable[[Residual, Tensor], Operator]

NUM_DIRECTIONS = 8
NUM_STEPS = 1024


class Residual(nn.Module):
    matrix: Tensor

    def __init__(self, matrix: Tensor) -> None:
        super().__init__()
        self.scale = 0.5  # With ‖A‖₂ ≤ 1, the scaled Jacobian has norm at most 1.
        norm = torch.linalg.matrix_norm(matrix, ord=2)
        self.register_buffer("matrix", matrix / norm.clamp_min(1))

    def forward(self, x: Tensor) -> Tensor:
        return self.scale * (x + (x @ self.matrix).tanh())

    def analytic_action(self, x: Tensor, *, reverse: bool) -> Operator:
        r"""Build a matrix-free Jacobian or transpose action at x."""
        matrix = self.matrix
        scale = self.scale
        factor = (1 - (x @ matrix).tanh().square()).unsqueeze(-1)  # (batch, n, 1)
        if reverse:
            return lambda u: scale * (u + matrix @ (factor * u))
        return lambda u: scale * (u + factor * (matrix.mT @ u))

    def fixed_point(
        self,
        x: Tensor,
        u0: Tensor,
        *,
        make_action: Implementation,
        num_steps: int,
    ) -> Tensor:
        r"""Build the action at x once and apply it to each successive state."""
        action = make_action(self, x)
        state = u0
        for _ in range(num_steps):
            state = action(state)
        return state

    def expected(
        self, x: Tensor, u0: Tensor, *, reverse: bool, num_steps: int
    ) -> Tensor:
        r"""Run the fixed-point iteration eagerly with the analytic action."""
        make_action = partial(type(self).analytic_action, reverse=reverse)
        return self.fixed_point(x, u0, make_action=make_action, num_steps=num_steps)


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


def _benchmark(
    benchmark: BenchmarkFixture,
    impl: Implementation,
    *,
    device: torch.device,
    compiled: bool,
    reverse: bool,
    num_steps: int,
) -> None:
    rng = torch.Generator(device=device).manual_seed(0)
    batch_size, n = 32, 512
    op = Residual(torch.randn(n, n, device=device, generator=rng))

    x = torch.randn(batch_size, n, device=device, generator=rng)  # (batch, n)
    initial = torch.randn(batch_size, n, NUM_DIRECTIONS, device=device, generator=rng)

    def step(action: Operator, state: Tensor) -> Tensor:
        return action(state)

    if compiled:
        torch.compiler.reset()
        step = torch.compile(step)

    def make_action(op: Residual, x: Tensor, /) -> Operator:
        return partial(step, impl(op, x))

    def run() -> Tensor:
        return op.fixed_point(x, initial, make_action=make_action, num_steps=num_steps)

    result = run()
    expected = op.expected(x, initial, reverse=reverse, num_steps=num_steps)
    torch.testing.assert_close(result, expected, atol=5e-5, rtol=1e-4)

    if device.type == "cuda":

        def run_cuda() -> Tensor:
            r = run()
            torch.cuda.synchronize(device)
            return r

        torch.cuda.synchronize(device)
        benchmark(run_cuda)
    else:
        benchmark(run)


@pytest.mark.parametrize(
    "compiled",
    [
        # pytest.param(False, id="eager"),
        pytest.param(True, id="compiled"),
    ],
)
@pytest.mark.parametrize(
    "device",
    [pytest.param(torch.device("cuda"), id="cuda")]
    if torch.cuda.is_available()
    else [pytest.param(torch.device("cpu"), id="cpu")],
)
class TestSuite:
    FORWARD_IMPLEMENTATIONS: dict[str, Implementation] = {
        "double_vjp_vmap": double_vjp_vmap,
        "jvp_vmap": jvp_vmap,
        "vjp_vmap_vjp": vjp_vmap_vjp,
        "linearize_vmap": linearize_vmap,
        "analytic": partial(Residual.analytic_action, reverse=False),
    }
    REVERSE_IMPLEMENTATIONS: dict[str, Implementation] = {
        "vjp_vmap": vjp_vmap,
        "jvp_vjp_vmap": jvp_vjp_vmap,
        "analytic": partial(Residual.analytic_action, reverse=True),
    }

    @pytest.mark.parametrize("method", FORWARD_IMPLEMENTATIONS)
    def test_forward_single(
        self,
        benchmark: BenchmarkFixture,
        device: torch.device,
        compiled: bool,
        method,
    ) -> None:
        _benchmark(
            benchmark,
            self.FORWARD_IMPLEMENTATIONS[method],
            device=device,
            compiled=compiled,
            reverse=False,
            num_steps=1,
        )

    @pytest.mark.parametrize("method", FORWARD_IMPLEMENTATIONS)
    def test_forward_many(
        self,
        benchmark: BenchmarkFixture,
        device: torch.device,
        compiled: bool,
        method,
    ) -> None:
        _benchmark(
            benchmark,
            self.FORWARD_IMPLEMENTATIONS[method],
            device=device,
            compiled=compiled,
            reverse=False,
            num_steps=NUM_STEPS,
        )

    @pytest.mark.parametrize("method", REVERSE_IMPLEMENTATIONS)
    def test_reverse_single(
        self,
        benchmark: BenchmarkFixture,
        device: torch.device,
        compiled: bool,
        method,
    ) -> None:
        _benchmark(
            benchmark,
            self.REVERSE_IMPLEMENTATIONS[method],
            device=device,
            compiled=compiled,
            reverse=True,
            num_steps=1,
        )

    @pytest.mark.parametrize("method", REVERSE_IMPLEMENTATIONS)
    def test_reverse_many(
        self,
        benchmark: BenchmarkFixture,
        device: torch.device,
        compiled: bool,
        method: str,
    ) -> None:
        _benchmark(
            benchmark,
            self.REVERSE_IMPLEMENTATIONS[method],
            device=device,
            compiled=compiled,
            reverse=True,
            num_steps=NUM_STEPS,
        )
