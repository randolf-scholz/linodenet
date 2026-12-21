r"""Operator batching utilities with leading direction axes.

The operators take a single argument, either a tensor or a tuple of tensors, and
return a tensor or a tuple of tensors. Directions share the structure of the
corresponding argument or output, and every tensor in a direction carries the
same leading direction shape `us`.
"""

__all__ = [
    "batched_vjp",
    "batched_jvp",
    "batched_jvp_safe",
    "batched_linearize",
    "make_batched_op",
]


from collections.abc import Callable
from typing import Any, Literal, NamedTuple, overload

import torch
from torch import Tensor
from torch.func import jvp, vjp, vmap
from torch.fx import Graph, GraphModule
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._pytree import tree_flatten, tree_leaves, tree_map, tree_unflatten

type Tree = Tensor | tuple[Tensor, ...]
type Randomness = Literal["error", "same", "different"]
type Linearization[X: Tree, R: Tree] = Callable[[X], tuple[R, Callable[[X], R]]]


class PrimalMetadata(NamedTuple):
    r"""Tensor metadata that specializes a traced linearization.

    Two primal tensors with equal metadata can share one trace, since
    `make_fx` bakes their shapes, strides, dtypes, and devices into the graph.
    """

    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device
    requires_grad: bool


class TraceKey(NamedTuple):
    r"""Cache key of a traced linearization in `_LINEARIZE_TRACES`.

    The operator is identified by `id`, so the cache also retains the operator
    itself, which keeps the identity from being reused by a different callable.
    """

    op_id: int
    r"""The `id` of the traced operator."""
    is_tuple: bool
    r"""Whether the primal is a tuple of tensors rather than a single tensor."""
    primals: tuple[PrimalMetadata, ...]
    r"""The metadata of each primal tensor, in order."""


_LINEARIZE_TRACES: dict[
    TraceKey,
    tuple[Callable[[Any], Tree], Linearization[Any, Any]],
] = {}


def _over_leading_axes[X: Tree, R: Tree](
    fn: Callable[[X], R],  # [*xs] -> [*ys]
    /,
    x: X,
    *,
    randomness: Randomness,
) -> Callable[[X], R]:  # [*us, *xs] -> [*us, *ys]
    r"""Map `fn` over any number of leading direction axes.

    The example input `x` fixes the input structure and the trailing shapes.
    Every tensor of an input must share the same leading shape `us`,
    which is flattened into a single `vmap` axis. Without leading axes, `fn` is
    called directly, so a single direction needs no `vmap` support. Under
    `torch.compile`, each number of leading axes compiles separately, while
    their sizes can stay dynamic.
    """
    x_leaves, x_spec = tree_flatten(x)
    if not x_leaves:
        raise ValueError("Expected at least one input tensor")
    in_shapes = [t.shape for t in x_leaves]
    batched = vmap(fn, randomness=randomness)

    def apply(u: X, /) -> R:
        leaves, spec = tree_flatten(u)
        assert spec == x_spec, f"Expected structure {x_spec}"
        split = leaves[0].ndim - len(in_shapes[0])
        head = leaves[0].shape[:split]
        assert [t.shape for t in leaves] == [(*head, *s) for s in in_shapes], (
            f"Expected shape (..., *xs) for xs in {[tuple(s) for s in in_shapes]}"
        )
        if split == 0:
            return fn(u)
        size = head.numel()
        flattened = [
            t.reshape((size, *s)) for t, s in zip(leaves, in_shapes, strict=True)
        ]
        result, result_spec = tree_flatten(batched(tree_unflatten(flattened, spec)))
        return tree_unflatten(
            [t.reshape((*head, *t.shape[1:])) for t in result], result_spec
        )

    return apply


def _trace_linearize[X: Tree, R: Tree](
    op: Callable[[X], R], x: X, /
) -> Linearization[X, R]:
    r"""Split a JVP into primal preparation and tangent application.

    The trace has separate inputs for the primal $x$ and the direction $U$.
    For fixed $x$, split the computation at the values $S(x)$ that are independent
    of $U$ but needed to compute the JVP. The output $f(x)$ is also independent of
    $U$, so preparation computes it as well:

    $$ J(x)U = \op{apply}(U, S(x)), \qquad (f(x), S(x)) = \op{prepare}(x) $$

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
        y, t, *_ = jvp(op, (primal,), (tangent,))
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


_LINEARIZE_TRACES: dict[
    TraceKey,
    tuple[Callable[[Any], Tree], Linearization[Any, Any]],
] = {}


@torch.compiler.assume_constant_result
def _linearize_trace_key(
    op: Callable[[Any], Tree], /, *leaves: Tensor, is_tuple: bool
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
    key = TraceKey(op_id=id(op), is_tuple=is_tuple, primals=metadata)
    if key not in _LINEARIZE_TRACES:
        # Retain the operator so its identity cannot be reused for a different callable.
        x = leaves if is_tuple else leaves[0]
        _LINEARIZE_TRACES[key] = (op, _trace_linearize(op, x))
    return key


def batched_linearize[X: Tree, R: Tree](
    op: Callable[[X], R],  # [*xs] -> [*ys]
    x: X,  # [*xs]
    /,
) -> tuple[R, Callable[[X], R]]:  # [*ys], [*us, *xs] -> [*us, *ys]
    r"""Construct a reusable batched JVP operator $Uₖ ↦ J(x)Uₖ$ from a traced split.

    Args:
        op: The operator to differentiate. It takes a tensor or a tuple of
            tensors and returns a tensor or a tuple of tensors. It must be pure
            and deterministic, with fixed captured state, and support `jvp`,
            `make_fx` and, for batched directions, `vmap`.
        x: The input to the operator.

    Returns:
        y: The output of the operator at `x`.
        fn: The JVP operator. It maps directions structured like `x`, with
            shapes `(*us, *x.shape)`, to tangents structured like `y`, with
            shapes `(*us, *y.shape)`, for any leading direction shape `us`,
            including `()`.

    Notes:
        Like `torch.func.linearize`, this traces the JVP of `op` once and reuses
        the trace. The trace is split into a preparation part, which computes
        `y` and every intermediate that does not depend on the direction, and
        an application part, which `fn` evaluates on each call. Unlike
        `torch.func.linearize`, `op` takes a single argument and `fn` accepts
        any leading direction shape.

        Traces are cached per operator identity and primal metadata, so a new
        linearization point with the same metadata only reruns the preparation.
        Under `torch.compile`, tracing happens during capture. Mutation,
        randomness, and Python control flow driven by tensor values are outside
        the supported scope.
    """
    if isinstance(x, tuple):
        key = _linearize_trace_key(op, *x, is_tuple=True)
    else:
        key = _linearize_trace_key(op, x, is_tuple=False)

    _, linearization = _LINEARIZE_TRACES[key]
    return linearization(x)


def batched_vjp[X: Tree, R: Tree](
    op: Callable[[X], R],  # [*xs] -> [*ys]
    x: X,  # [*xs]
    /,
    *,
    randomness: Randomness = "error",
) -> tuple[R, Callable[[R], X]]:  # [*ys], [*us, *ys] -> [*us, *xs]
    r"""Construct a reusable batched VJP operator $Uₖ ↦ J(x)ᵀUₖ$.

    Args:
        op: The operator to differentiate. It takes a tensor or a tuple of
            tensors and returns a tensor or a tuple of tensors.
        x: The input to the operator.
        randomness: The `vmap` policy for PyTorch random operations in the
            batched pullback.

    Returns:
        y: The output of the operator.
        fn: The VJP operator. It maps cotangents structured like `y`, with
            shapes `(*us, *y.shape)`, to gradients structured like `x`, with
            shapes `(*us, *x.shape)`, for any leading direction shape `us`,
            including `()`.
    """
    y, vjp_fn, *_ = vjp(op, x)
    return y, _over_leading_axes(lambda v: vjp_fn(v)[0], y, randomness=randomness)


def batched_jvp[X: Tree, R: Tree](
    op: Callable[[X], R],  # [*xs] -> [*ys]
    x: X,  # [*xs]
    /,
    *,
    randomness: Randomness = "error",
) -> tuple[R, Callable[[X], R]]:  # [*ys], [*us, *xs] -> [*us, *ys]
    r"""Construct a reusable batched JVP operator $Uₖ ↦ J(x)Uₖ$.

    Args:
        op: The operator to differentiate. It takes a tensor or a tuple of
            tensors and returns a tensor or a tuple of tensors.
        x: The input to the operator.
        randomness: The `vmap` policy for PyTorch random operations in the
            batched derivative calculation.

    Returns:
        y: The output of the operator.
        fn: The JVP operator. It maps directions structured like `x`, with
            shapes `(*us, *x.shape)`, to tangents structured like `y`, with
            shapes `(*us, *y.shape)`, for any leading direction shape `us`,
            including `()`.

    Notes:
        This function differentiates the reverse-mode pullback with respect to
        its cotangent, so the pullback must support differentiation. The result
        follows reverse-mode semantics. For example, operations inside
        `torch.no_grad()` in `op` can contribute zero here while
        `torch.func.jvp` still propagates tangents through them.

    ### Derivation

    Fix $x$ and write $J = J(x)$ for the Jacobian represented by the
    reverse-mode derivative of `op`. For real tensors, the first VJP gives
    the pullback $P(v) = Jᵀv$. As a function of the cotangent $v$, $P$ is
    linear, so its derivative is $𝐃P(v) = Jᵀ$ at every $v$. The VJP of $P$
    at zero therefore gives the desired pushforward:

    $$ \vjp(P, 0)(u) = (𝐃P(0))ᵀu = (Jᵀ)ᵀu = Ju $$

    For multiple directions, the leading direction axes are flattened into
    one batch axis and `vmap` maps this pushforward over it.
    """
    y, pullback, *_ = vjp(op, x)
    zeros = tree_map(torch.zeros_like, y)
    _, pushforward, *_ = vjp(lambda v: pullback(v)[0], zeros)
    return y, _over_leading_axes(lambda u: pushforward(u)[0], x, randomness=randomness)


def batched_jvp_safe[X: Tree, R: Tree](
    op: Callable[[X], R],  # [*xs] -> [*ys]
    x: X,  # [*xs]
    /,
    *,
    randomness: Randomness = "error",
) -> tuple[R, Callable[[X], R]]:  # [*ys], [*us, *xs] -> [*us, *ys]
    r"""Construct a reusable batched JVP operator $Uₖ ↦ J(x)Uₖ$.

    Args:
        op: The operator to differentiate. It takes a tensor or a tuple of
            tensors and returns a tensor or a tuple of tensors. It must
            support `jvp` and, for batched directions, `vmap`.
        x: The input to the operator.
        randomness: The `vmap` policy for PyTorch random operations during
            batched JVP evaluation.

    Returns:
        y: The output of the operator at `x`.
        fn: The JVP operator. It maps directions structured like `x`, with
            shapes `(*us, *x.shape)`, to tangents structured like `y`, with
            shapes `(*us, *y.shape)`, for any leading direction shape `us`,
            including `()`.

    Notes:
        This function preserves forward-mode semantics through
        `torch.no_grad()` inside `op`. The returned operator evaluates `op`
        at `x` on each call.
    """
    y = op(x)
    return y, _over_leading_axes(
        lambda u: jvp(op, (x,), (u,))[1], x, randomness=randomness
    )


@overload
def make_batched_op[X: Tree, R: Tree](
    op: Callable[[X], R],
    x: X,
    /,
    *,
    mode: Literal["forward"],
    safe: bool = ...,
    randomness: Randomness = ...,
) -> tuple[R, Callable[[X], R]]: ...
@overload
def make_batched_op[X: Tree, R: Tree](
    op: Callable[[X], R],
    x: X,
    /,
    *,
    mode: Literal["reverse"],
    safe: bool = ...,
    randomness: Randomness = ...,
) -> tuple[R, Callable[[R], X]]: ...
@overload
def make_batched_op[X: Tree](
    op: Callable[[X], X],
    x: X,
    /,
    *,
    mode: str,
    safe: bool = ...,
    randomness: Randomness = ...,
) -> tuple[X, Callable[[X], X]]: ...
def make_batched_op(
    op: Callable[[Any], Any],
    x: Tree,
    /,
    *,
    mode: str,
    safe: bool = True,
    randomness: Randomness = "error",
) -> tuple[Any, Callable[[Any], Any]]:
    r"""Construct a batched Jacobian action with leading direction axes.

    A runtime `mode` string requires an operator whose input and output share
    one structure, so that both modes yield an action of the same type.

    Args:
        op: The operator to differentiate.
        x: The input to the operator.
        mode: `"forward"` for $U ↦ J(x)U$ or `"reverse"` for $U ↦ J(x)ᵀU$.
        safe: In forward mode, whether to use `batched_jvp_safe` instead of
            the double-VJP `batched_jvp`.
        randomness: The `vmap` policy for PyTorch random operations.

    Returns:
        y: The output of the operator.
        fn: The Jacobian action over any leading direction shape.
    """
    match mode:
        case "forward":
            return (
                batched_jvp_safe(op, x, randomness=randomness)
                if safe
                else batched_jvp(op, x, randomness=randomness)
            )
        case "reverse":
            return batched_vjp(op, x, randomness=randomness)
        case _:
            raise ValueError(f"invalid mode {mode!r}")
