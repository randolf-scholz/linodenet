r"""Compare batched Jacobian actions at a fixed input.

The operator is the square nonlinear residual `z + 0.5 * tanh(z @ A)`. The analytic
baseline applies its Jacobian or transpose using matrix products and elementwise
scaling. The correctness check uses the eager analytic action outside timing.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run pytest -o addopts= \
    benches/third_party/test_vmapped_jvp.py --benchmark-only --benchmark-group-by=func
```

Each measurement builds the action once and runs one or 1024 fixed-point steps
of `state = action(state)`, starting at a random tensor with a leading direction
axis. The compiled variant wraps the entire fixed-point solve in
`torch.compile`. The first call checks correctness and warms up compilation
outside the timing.
The benchmarks run on CUDA when available and on CPU otherwise. CUDA timings
include waiting for kernels to finish.

`vmap_<op>` maps the transform, including building and applying any derivative
callable inside `vmap`. `<op>_vmap` builds the callable first and maps its
application. Since `jvp` returns tensors, `jvp_vmap` maps a wrapper that extracts
the tangent. The double-VJP variants build a forward action by transposing the
pullback. `vjp_vmap_vjp` batches the pullback before transposing it.
`make_jvp` uses a factory built once with the module. It traces a split JVP for
one sample, evaluates the output and the primal intermediates once per solve,
and maps the tangent application over the batch and direction axes.
"""

from collections.abc import Callable
from functools import partial

import pytest
import torch
from pytest_benchmark.fixture import BenchmarkFixture
from torch import Tensor, nn
from torch.func import vmap

from imtskit_special.batched import make_batched_op, make_jvp

type Operator = Callable[[Tensor], Tensor]
type Implementation = Callable[[Residual, Tensor], Operator]


NUM_DIRECTIONS = 8
NUM_STEPS = 1024


class Residual(nn.Module):
    matrix: Tensor

    def __init__(self, matrix: Tensor, *, num_steps: int) -> None:
        super().__init__()
        self.scale = 0.5
        self.num_steps = num_steps
        norm = torch.linalg.matrix_norm(matrix, ord=2)
        # Bound ‖J‖₂ by 1 + 1/512 to limit growth over 1024 float32 steps.
        self.register_buffer("matrix", matrix / (256 * norm).clamp_min(1))
        # Built once, outside `torch.compile`; it traces on its first call.
        self.jvp_factory = make_jvp(self)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.scale * (x @ self.matrix).tanh()

    def analytic_action(self, x: Tensor, *, reverse: bool) -> Operator:
        r"""Build a matrix-free Jacobian or transpose action at x."""
        matrix = self.matrix
        factor = self.scale * (1 - (x @ matrix).tanh().square())
        if reverse:
            return lambda u: u + (factor * u) @ matrix.mT
        return lambda u: u + factor * (u @ matrix)

    def fixed_point(
        self,
        x: Tensor,
        u0: Tensor,
        *,
        make_action: Implementation,
    ) -> Tensor:
        r"""Build the action at x once and apply it to each successive state."""
        action = make_action(self, x)
        state = u0
        for _ in range(self.num_steps):
            state = action(state)
        return state

    def expected(self, x: Tensor, u0: Tensor, *, reverse: bool) -> Tensor:
        r"""Run the fixed-point iteration eagerly with the analytic action."""
        make_action = partial(type(self).analytic_action, reverse=reverse)
        return self.fixed_point(x, u0, make_action=make_action)


def linearize_vmap(op: Operator, x: Tensor) -> Operator:
    _, jvp_fn = torch.func.linearize(op, x)
    return vmap(jvp_fn)


def jvp_vmap(op: Operator, x: Tensor) -> Operator:
    # yields batched u -> J(x)u
    return vmap(lambda direction: torch.func.jvp(op, (x,), (direction,))[1])


def make_jvp_action(op: Residual, x: Tensor) -> Operator:
    # The factory lives on the module, which acts on each row independently.
    return op.jvp_factory(x)[1]


def vjp_vmap_vjp(
    op: Operator, x: Tensor, *, num_directions: int = NUM_DIRECTIONS
) -> Operator:
    # yields batched u -> J(x)u
    y, pullback, *_ = torch.func.vjp(op, x)
    batched_pullback = vmap(lambda v: pullback(v)[0])
    zeros = y.new_zeros((num_directions, *y.shape))
    _, pushforward, *_ = torch.func.vjp(batched_pullback, zeros)
    return lambda directions: pushforward(directions)[0]


def _double_vjp(op: Operator, x: Tensor) -> Operator:
    # yields unbatched u -> J(x)u
    y, pullback, *_ = torch.func.vjp(op, x)
    _, pushforward, *_ = torch.func.vjp(lambda v: pullback(v)[0], torch.zeros_like(y))
    return lambda direction: pushforward(direction)[0]


def double_vjp_vmap(op: Operator, x: Tensor) -> Operator:
    # yields batched u -> J(x)u
    return vmap(_double_vjp(op, x))


def vjp_vmap(op: Operator, x: Tensor) -> Operator:
    # yield batched u -> J(x)ᵀu
    _, vjp_fn, *_ = torch.func.vjp(op, x)
    return vmap(lambda direction: vjp_fn(direction)[0])


def _jvp_vjp(op: Operator, x: Tensor) -> Operator:
    # yields u -> J(x)ᵀu
    def pushforward(direction: Tensor) -> Tensor:
        return torch.func.jvp(op, (x,), (direction,))[1]

    _, pullback, *_ = torch.func.vjp(pushforward, torch.zeros_like(x))
    return lambda direction: pullback(direction)[0]


def jvp_vjp_vmap(op: Operator, x: Tensor) -> Operator:
    # yields U -> J(x)ᵀU
    return vmap(_jvp_vjp(op, x))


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
    x = torch.randn(batch_size, n, device=device, generator=rng)  # (batch, n)
    u0 = torch.randn(NUM_DIRECTIONS, batch_size, n, device=device, generator=rng)
    mat = torch.randn(n, n, device=device, generator=rng)

    op = Residual(mat, num_steps=num_steps)
    fn = partial(op.fixed_point, make_action=impl)

    if compiled:
        torch.compiler.reset()
        fn = torch.compile(fn, fullgraph=True)

    # warmup
    result = fn(x, u0)
    expected = op.expected(x, u0, reverse=reverse)
    torch.testing.assert_close(result, expected, atol=5e-5, rtol=1e-4)

    del result, expected

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        before = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)

        fn(x, u0)
        torch.cuda.synchronize(device)

        peak = torch.cuda.max_memory_allocated(device)
        reserved = torch.cuda.max_memory_reserved(device)
        bytes_per_mib = 1024**2
        benchmark.extra_info.update(
            GPU_ALLOC=peak // bytes_per_mib,
            GPU_MEM=(peak - before) // bytes_per_mib,
            GPU_RESERVED=reserved // bytes_per_mib,
        )

    def run() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        fn(x, u0)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    benchmark(run)


def baseline_forward(op: Operator, x: Tensor) -> Operator:
    return make_batched_op(op, x, mode="forward")[1]


def baseline_unsafe(op: Operator, x: Tensor) -> Operator:
    return make_batched_op(op, x, mode="forward", safe=False)[1]


def baseline_reverse(op: Operator, x: Tensor) -> Operator:
    return make_batched_op(op, x, mode="reverse")[1]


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
        "baseline": baseline_forward,
        "baseline_unsafe": baseline_unsafe,
        "double_vjp_vmap": double_vjp_vmap,
        "jvp_vmap": jvp_vmap,
        "vjp_vmap_vjp": vjp_vmap_vjp,
        # "linearize_vmap": linearize_vmap,  # broken.
        "make_jvp": make_jvp_action,
        "analytic": partial(Residual.analytic_action, reverse=False),
    }
    REVERSE_IMPLEMENTATIONS: dict[str, Implementation] = {
        "baseline": baseline_reverse,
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
