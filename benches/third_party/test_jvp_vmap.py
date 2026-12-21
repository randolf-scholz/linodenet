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
`prototype` caches a split batched JVP trace and saves the primal intermediates
once per solve.
"""

from collections.abc import Callable
from functools import partial
from typing import NamedTuple, cast

import pytest
import torch
from pytest_benchmark.fixture import BenchmarkFixture
from torch import Tensor, nn
from torch.func import jvp, linearize, vjp, vmap
from torch.fx import Graph, GraphModule
from torch.fx.experimental.proxy_tensor import make_fx

from imtskit_special.batched import make_batched_op

type Operator = Callable[[Tensor], Tensor]
type Implementation = Callable[[Residual, Tensor], Operator]

type Shape = tuple[int, ...] | int | None
type TensorResult = Tensor | tuple[Tensor, ...]
type PrototypeAction[R] = Callable[[tuple[Tensor, ...]], R]
type PrototypeFactory[R] = Callable[[tuple[Tensor, ...]], PrototypeAction[R]]


class PrimalMetadata(NamedTuple):
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device
    requires_grad: bool


type TraceKey = tuple[int, tuple[PrimalMetadata, ...], Shape]


NUM_DIRECTIONS = 8
NUM_STEPS = 1024
_PROTOTYPE_TRACES: dict[
    TraceKey, tuple[Callable[..., TensorResult], PrototypeFactory[TensorResult]]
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
    _, jvp_fn = linearize(op, x)
    return vmap(jvp_fn)


def jvp_vmap(op: Operator, x: Tensor) -> Operator:
    # yields batched u -> J(x)u
    return vmap(lambda direction: jvp(op, (x,), (direction,))[1])


def _trace_prototype[**P, R: TensorResult](
    op: Callable[P, R], *primals: Tensor, dim: Shape = None
) -> PrototypeFactory[R]:
    r"""Split a batched JVP into primal preparation and tangent application.

    The trace has separate inputs for the primal x and the direction batch U.
    For fixed x, split the computation at the values S(x) that are independent
    of U but needed to compute the JVP:

    $$ J(x)U = \operatorname{apply}(U, S(x)), \qquad S(x) = \operatorname{prepare}(x) $$

    The returned factory runs `prepare` once for each new linearization point.
    Every application of the resulting callable reuses those same intermediates.
    FX tracing and graph construction happen when this helper is called, so
    the factory and its action can run through `torch.compile`.

    Args:
        op: A pure, deterministic operator with fixed captured state, taking
            positional tensors and returning a tensor or a flat tuple of tensors.
        primals: Example primals whose tensor metadata specializes the trace.
            The factory takes the actual primals as a runtime tuple.
        dim: The leading direction shape. An integer specifies one direction
            axis, a tuple specifies multiple axes, and `()` specifies a single
            direction. `None` infers the leading shape from each input.

    Returns:
        A factory taking a tuple of primals and returning an action taking a
        tuple of tangents. All tangents share a leading direction shape and
        each has the trailing shape of its corresponding primal. The result
        preserves the output structure of `op` and prepends the direction shape
        to each output tensor.

    Notes:
        The split uses tensor data dependencies. It assumes that operations
        can be moved across the split without changing their meaning.
        Mutation, randomness, and Python control flow driven by tensor values
        are outside the prototype's supported scope.
    """
    num_primals = len(primals)
    if not num_primals:
        raise ValueError("Expected at least one primal")

    def single_jvp(*args: Tensor) -> R:
        return jvp(op, args[:num_primals], args[num_primals:])[1]

    match dim:
        case None | []:
            # A single-direction trace also supports batching later with a variable size.
            head = ()
        case [d] | int(d):
            head = (d,)
        case _:
            # Collapse fixed direction axes into the trace's contiguous leading axis.
            head = (torch.Size(dim).numel(),)

    trace_fn = (
        vmap(single_jvp, (None,) * num_primals + (0,) * num_primals)
        if head
        else single_jvp
    )
    examples = tuple(x.new_zeros((*head, *x.shape)) for x in primals)
    traced = make_fx(trace_fn)(*primals, *examples)

    traced.graph.eliminate_dead_code()
    inputs = [node for node in traced.graph.nodes if node.op == "placeholder"]
    tangents = inputs[num_primals:]
    apply_nodes = set(tangents)
    # In topological order, propagate dependence on directions through every input
    # edge. The return belongs to application even for a constant JVP.
    for node in traced.graph.nodes:
        if node.op == "output" or apply_nodes.intersection(node.all_input_nodes):
            apply_nodes.add(node)

    # These are the values crossing the split. Their order defines both the
    # preparation outputs and the corresponding application inputs.
    saved = [
        node
        for node in traced.graph.nodes
        if node not in apply_nodes
        and node.op != "get_attr"
        and apply_nodes.intersection(node.users)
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
        elif node not in apply_nodes:
            prepare_values[node] = prepare_graph.node_copy(
                node, prepare_values.__getitem__
            )
        elif node not in tangents:
            apply_values[node] = apply_graph.node_copy(node, apply_values.__getitem__)

    prepare_graph.output(tuple(prepare_values[node] for node in saved))
    # Drop unused attribute reads after copying them into both graphs.
    prepare_graph.eliminate_dead_code()
    apply_graph.eliminate_dead_code()
    prepare = GraphModule(traced, prepare_graph)
    apply = GraphModule(traced, apply_graph)

    def make_action(points: tuple[Tensor, ...], /) -> PrototypeAction[R]:
        intermediates = prepare(*points)
        input_shapes = tuple(x.shape for x in points)
        # Map over directions only. All of them share the primal intermediates.
        apply_batch = (
            vmap(apply, (0,) * num_primals + (None,) * len(intermediates))
            if dim is None
            else apply
        )

        def packed(directions: tuple[Tensor, ...], /) -> R:
            # Match the contiguous layout used to trace the packed directions.
            return apply_batch(*(u.contiguous() for u in directions), *intermediates)

        def restore_shape(y: R, head: torch.Size, /) -> R:
            if isinstance(y, Tensor):
                return cast("R", y.reshape((*head, *y.shape[1:])))
            return cast("R", tuple(t.reshape((*head, *t.shape[1:])) for t in y))

        match dim:
            case None:

                def dynamic(directions: tuple[Tensor, ...], /) -> R:
                    assert len(directions) == num_primals, (
                        "Expected one tangent per primal"
                    )
                    first = directions[0]
                    head = first.shape[: first.ndim - len(input_shapes[0])]
                    assert tuple(u.shape for u in directions) == tuple(
                        (*head, *shape) for shape in input_shapes
                    ), "Expected tangents with a shared leading direction shape"
                    size = head.numel()
                    flattened = tuple(
                        u.reshape((size, *shape))
                        for u, shape in zip(directions, input_shapes, strict=True)
                    )
                    return restore_shape(packed(flattened), head)

                return dynamic

            case []:

                def specialized_0(directions: tuple[Tensor, ...], /) -> R:
                    assert tuple(u.shape for u in directions) == input_shapes, (
                        "Expected primal shapes"
                    )
                    return packed(directions)

                return specialized_0

            case [d] | int(d):
                expected_shapes = tuple((d, *shape) for shape in input_shapes)

                def specialized_1(directions: tuple[Tensor, ...], /) -> R:
                    assert tuple(u.shape for u in directions) == expected_shapes, (
                        "Expected shape (d, *xs)"
                    )
                    return packed(directions)

                return specialized_1

            case _:
                head = torch.Size(dim)
                size = head.numel()
                expected_shapes = tuple((*head, *shape) for shape in input_shapes)

                def specialized_n(directions: tuple[Tensor, ...], /) -> R:
                    assert tuple(u.shape for u in directions) == expected_shapes, (
                        "Expected shape (*us, *xs)"
                    )
                    flattened = tuple(
                        u.reshape((size, *shape))
                        for u, shape in zip(directions, input_shapes, strict=True)
                    )
                    return restore_shape(packed(flattened), head)

                return specialized_n

    return make_action


@torch.compiler.assume_constant_result
def _prototype_trace_key[**P, R: TensorResult](
    op: Callable[P, R], *primals: Tensor, dim: Shape
) -> TraceKey:
    # Dynamo runs the FX trace during capture and uses only its cache key as a constant.
    metadata = tuple(
        PrimalMetadata(
            shape=tuple(x.shape),
            stride=x.stride(),
            dtype=x.dtype,
            device=x.device,
            requires_grad=x.requires_grad,
        )
        for x in primals
    )
    key = (id(op), metadata, dim)
    if key not in _PROTOTYPE_TRACES:
        # Retain the operator so its identity cannot be reused for a different callable.
        _PROTOTYPE_TRACES[key] = (op, _trace_prototype(op, *primals, dim=dim))
    return key


def prototype(op: Operator, x: Tensor, /, *, dim: Shape = None) -> Operator:
    r"""Build the batched JVP at x for a pure operator with fixed captured state."""
    _, prepare_action = _PROTOTYPE_TRACES[_prototype_trace_key(op, x, dim=dim)]
    apply = cast("PrototypeFactory[Tensor]", prepare_action)((x,))
    return lambda u: apply((u,))


def prototype_forward(op: Operator, x: Tensor, /) -> Operator:
    return prototype(op, x, dim=NUM_DIRECTIONS)


def vjp_vmap_vjp(
    op: Operator, x: Tensor, *, num_directions: int = NUM_DIRECTIONS
) -> Operator:
    # yields batched u -> J(x)u
    y, pullback, *_ = vjp(op, x)
    batched_pullback = vmap(lambda v: pullback(v)[0])
    zeros = y.new_zeros((num_directions, *y.shape))
    _, pushforward, *_ = vjp(batched_pullback, zeros)
    return lambda directions: pushforward(directions)[0]


def _double_vjp(op: Operator, x: Tensor) -> Operator:
    # yields unbatched u -> J(x)u
    y, pullback, *_ = vjp(op, x)
    _, pushforward, *_ = vjp(lambda v: pullback(v)[0], torch.zeros_like(y))
    return lambda direction: pushforward(direction)[0]


def double_vjp_vmap(op: Operator, x: Tensor) -> Operator:
    # yields batched u -> J(x)u
    return vmap(_double_vjp(op, x))


def vjp_vmap(op: Operator, x: Tensor) -> Operator:
    # yield batched u -> J(x)ᵀu
    _, vjp_fn, *_ = vjp(op, x)
    return vmap(lambda direction: vjp_fn(direction)[0])


def _jvp_vjp(op: Operator, x: Tensor) -> Operator:
    # yields u -> J(x)ᵀu
    def pushforward(direction: Tensor) -> Tensor:
        return jvp(op, (x,), (direction,))[1]

    _, pullback, *_ = vjp(pushforward, torch.zeros_like(x))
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
    return make_batched_op(op, x, dim=NUM_DIRECTIONS, mode="forward")[1]


def baseline_unsafe(op: Operator, x: Tensor) -> Operator:
    return make_batched_op(op, x, dim=NUM_DIRECTIONS, mode="forward", safe=False)[1]


def baseline_reverse(op: Operator, x: Tensor) -> Operator:
    return make_batched_op(op, x, dim=NUM_DIRECTIONS, mode="reverse")[1]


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
        "linearize_vmap": linearize_vmap,
        "prototype": prototype_forward,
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
