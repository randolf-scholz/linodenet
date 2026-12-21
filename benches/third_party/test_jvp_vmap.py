r"""Compare batched Jacobian actions at a fixed input.

The operator is the square nonlinear residual `z + 0.5 * tanh(z @ A)`. The analytic
baseline applies its Jacobian or transpose using matrix products and elementwise
scaling. The correctness check uses the eager analytic action outside timing.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run pytest -o addopts= \
    benches/third_party/test_jvp_vmap.py --benchmark-only --benchmark-group-by=func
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
`linearize` reimplements `torch.func.linearize` for a single tensor or tuple
argument. It caches a split JVP trace, evaluates the output and the primal
intermediates once per solve, and maps the tangent application over the
direction axis.
"""

from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

import pytest
import torch
from pytest_benchmark.fixture import BenchmarkFixture
from torch import Tensor, nn
from torch.func import vmap
from torch.fx import Graph, GraphModule
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._pytree import tree_flatten, tree_leaves, tree_unflatten

from imtskit_special.batched import Tree, _over_leading_axes, make_batched_op

type Operator = Callable[[Tensor], Tensor]
type Implementation = Callable[[Residual, Tensor], Operator]

type Linearization[X: Tree, R: Tree] = Callable[[X], tuple[R, Callable[[X], R]]]


class PrimalMetadata(NamedTuple):
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device
    requires_grad: bool


type TraceKey = tuple[int, bool, tuple[PrimalMetadata, ...]]


NUM_DIRECTIONS = 8
NUM_STEPS = 1024
_LINEARIZE_TRACES: dict[
    TraceKey, tuple[Callable[[Any], Tree], Linearization[Any, Any]]
] = {}


class Residual(nn.Module):
    matrix: Tensor

    def __init__(self, matrix: Tensor, *, num_steps: int) -> None:
        super().__init__()
        self.scale = 0.5
        self.num_steps = num_steps
        norm = torch.linalg.matrix_norm(matrix, ord=2)
        # Bound ‖J‖₂ by 1 + 1/512 to limit growth over 1024 float32 steps.
        self.register_buffer("matrix", matrix / (256 * norm).clamp_min(1))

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


def _trace_linearize[X: Tree, R: Tree](
    op: Callable[[X], R], x: X, /
) -> Linearization[X, R]:
    r"""Split a JVP into primal preparation and tangent application.

    The trace has separate inputs for the primal x and the direction U.
    For fixed x, split the computation at the values S(x) that are independent
    of U but needed to compute the JVP. The output f(x) is also independent of
    U, so preparation computes it as well:

    $$ J(x)U = \operatorname{apply}(U, S(x)), \qquad (f(x), S(x)) = \operatorname{prepare}(x) $$

    The returned factory runs `prepare` once for each new linearization point.
    Every application of the resulting callable reuses those same intermediates.
    FX tracing and graph construction happen when this helper is called, so
    the factory and its action can run through `torch.compile`.

    Args:
        op: A pure, deterministic operator with fixed captured state, taking a
            tensor or a tuple of tensors and returning a tensor or a tuple of
            tensors.
        x: Example primal whose structure and tensor metadata specialize the
            trace. The factory takes the actual primal at runtime.

    Returns:
        A factory taking a primal structured like `x` and returning the output
        of `op` together with its JVP action. The action takes directions
        structured like `x`, whose tensors share a leading direction shape that
        may be empty, and returns tangents structured like the output of `op`
        with that leading shape prepended.

    Notes:
        The split uses tensor data dependencies. It assumes that operations
        can be moved across the split without changing their meaning.
        Mutation, randomness, and Python control flow driven by tensor values
        are outside the supported scope.
    """
    x_leaves, x_spec = tree_flatten(x)
    num_leaves = len(x_leaves)
    if not num_leaves:
        raise ValueError("Expected at least one primal tensor")

    def flat_jvp(*leaves: Tensor) -> tuple[R, R]:
        primal = tree_unflatten(list(leaves[:num_leaves]), x_spec)
        tangent = tree_unflatten(list(leaves[num_leaves:]), x_spec)
        y, t, *_ = torch.func.jvp(op, (primal,), (tangent,))
        return y, t

    examples = [torch.zeros_like(t) for t in x_leaves]
    traced = make_fx(flat_jvp)(*x_leaves, *examples)

    traced.graph.eliminate_dead_code()
    inputs = [node for node in traced.graph.nodes if node.op == "placeholder"]
    tangents = inputs[num_leaves:]
    (output_node,) = (node for node in traced.graph.nodes if node.op == "output")
    ((y_nodes, t_nodes),) = output_node.args
    y_leaves, y_spec = tree_flatten(y_nodes)
    t_leaves, t_spec = tree_flatten(t_nodes)
    apply_nodes = set(tangents)
    # In topological order, propagate dependence on directions through every input
    # edge. The output node is split into its primal and tangent parts below.
    for node in traced.graph.nodes:
        if node.op != "output" and apply_nodes.intersection(node.all_input_nodes):
            apply_nodes.add(node)

    # These are the values crossing the split. Their order defines both the
    # preparation outputs and the corresponding application inputs. A constant
    # JVP returns a value that does not depend on the directions, so it crosses too.
    saved = [
        node
        for node in traced.graph.nodes
        if node not in apply_nodes
        and node.op not in {"get_attr", "output"}
        and (apply_nodes.intersection(node.users) or node in t_leaves)
    ]
    prepare_graph, apply_graph = Graph(), Graph()
    prepare_values = {}
    apply_values = {
        node: apply_graph.placeholder(node.name) for node in (*tangents, *saved)
    }
    for node in traced.graph.nodes:
        if node.op == "get_attr":
            # Captured attributes can be read directly by either graph.
            prepare_values[node] = prepare_graph.node_copy(node)
            apply_values[node] = apply_graph.node_copy(node)
        elif node.op == "output":
            continue
        elif node not in apply_nodes:
            prepare_values[node] = prepare_graph.node_copy(
                node, prepare_values.__getitem__
            )
        elif node not in tangents:
            apply_values[node] = apply_graph.node_copy(node, apply_values.__getitem__)

    prepare_graph.output(tuple(prepare_values[node] for node in (*saved, *y_leaves)))
    apply_graph.output(
        tree_unflatten([apply_values[node] for node in t_leaves], t_spec)
    )
    # Drop unused attribute reads after copying them into both graphs.
    prepare_graph.eliminate_dead_code()
    apply_graph.eliminate_dead_code()
    prepare = GraphModule(traced, prepare_graph)
    apply = GraphModule(traced, apply_graph)

    def linearization(point: X, /) -> tuple[R, Callable[[X], R]]:
        leaves, spec = tree_flatten(point)
        assert spec == x_spec, f"Expected structure {x_spec}"
        values = prepare(*leaves)
        intermediates = values[: len(saved)]
        y = tree_unflatten(list(values[len(saved) :]), y_spec)
        # Map over directions only. All of them share the primal intermediates.
        # Match the contiguous layout used to trace the directions.
        return y, _over_leading_axes(
            lambda u: apply(*(t.contiguous() for t in tree_leaves(u)), *intermediates),
            point,
            randomness="error",
        )

    return linearization


@torch.compiler.assume_constant_result
def _linearize_trace_key(
    op: Callable[[Any], Tree], is_tuple: bool, /, *leaves: Tensor
) -> TraceKey:
    # Dynamo runs the FX trace during capture and uses only its cache key as a constant.
    # It cannot pass a tuple of tensors as a constant, so the primal arrives as its
    # tensors plus a flag that tells whether they form a tuple.
    metadata = tuple(
        PrimalMetadata(
            shape=tuple(t.shape),
            stride=t.stride(),
            dtype=t.dtype,
            device=t.device,
            requires_grad=t.requires_grad,
        )
        for t in leaves
    )
    key = (id(op), is_tuple, metadata)
    if key not in _LINEARIZE_TRACES:
        # Retain the operator so its identity cannot be reused for a different callable.
        x = leaves if is_tuple else leaves[0]
        _LINEARIZE_TRACES[key] = (op, _trace_linearize(op, x))
    return key


def batched_linearize[X: Tree, R: Tree](
    op: Callable[[X], R], x: X, /
) -> tuple[R, Callable[[X], R]]:
    r"""Return `op(x)` and the batched JVP at `x`, like `torch.func.linearize`.

    Unlike `torch.func.linearize`, `op` takes a single tensor or tuple of tensors,
    and the JVP action accepts any leading direction shape. `op` must be pure
    and deterministic, with fixed captured state.
    """
    is_tuple = isinstance(x, tuple)
    key = _linearize_trace_key(op, is_tuple, *(x if is_tuple else (x,)))
    _, linearization = _LINEARIZE_TRACES[key]
    return linearization(x)


def linearize_action(op: Operator, x: Tensor) -> Operator:
    return batched_linearize(op, x)[1]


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
        "prototype": linearize_action,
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
