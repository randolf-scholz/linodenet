r"""Operator batching utilities with leading direction axes.

The operators return a tensor or a tuple of tensors. `batched_vjp`, `batched_jvp` and
`make_batched_op` differentiate operators with a single argument, either a tensor or a
tuple of tensors. `make_jvp` and `make_vjp` differentiate operators with any number of
tensor arguments, like `torch.func.jvp` and `torch.func.vjp`.

`make_jvp` and `make_vjp` trace an operator once and reuse the trace for every
batch, so they suit compiled loops such as fixed-point solves.

### Terminology

- **primal** `x`: The point at which the operator is linearized.
- **output** `y`: The value of the operator at the primal.
- **direction** `u`: What the Jacobian $J = J(x)$ is applied to, structured
  like `x` for $u ↦ Ju$ and like `y` for $u ↦ Jᵀu$.
- **action**: The result $Ju$ or $Jᵀu$ of applying the Jacobian to a direction.
- **tangent**, **cotangent**: The directions and actions of the forward mode
  $u ↦ Ju$ and of the reverse mode $u ↦ Jᵀu$, respectively.
- **direction shape** `us`: The leading shape shared by every tensor of a
  stack of directions. The action carries the same leading shape.
- **sample**: One element of the primal along its batch dimensions. Its
  trailing `event_ndim` dimensions form the event shape.
- **state** `θ`: The parameters and buffers of the module that defines the operator.

### Limitations of `make_jvp` and `make_vjp`

The operator:

- It must act on each sample independently. Operators that mix samples, like batch
  normalization in training mode or attention across the batch, give wrong results
  **without an error**.
- It sees a single sample, without batch dimensions.
- It must not capture tensors other than the parameters and buffers of its module.
- It must not modify its inputs, parameters or buffers in place.
- Neither its control flow nor its output shapes can depend on the values of tensors.
- Random operations require `randomness="same"` or `randomness="different"`.

The first call:

- It fixes the number of inputs and their event shapes. Changing them raises an error.
- For each combination of input dtypes and devices, it also fixes the `train()` or
  `eval()` mode, all Python attributes that the operator reads, and the shapes and dtypes
  of the parameters and buffers. Later changes are ignored **without an error**. Create a
  new factory after such a change, or store changing values as buffers.

Inputs:

- They must be floating point or complex.
- Each one has either the full batch shape or no batch dimensions. There is no general
  broadcasting.
- Inputs and directions that are not contiguous are copied.

Compilation:

- Factories must be created outside `torch.compile`, but can be called inside.
- Batch sizes can be dynamic, but PyTorch compiles the sizes 0 and 1 separately.
- Every new dtype, device, number of batch or direction dimensions, and choice of inputs
  without batch dimensions compiles again. PyTorch allows 8 compilations by default, see
  `torch._dynamo.config.recompile_limit`.
- Traces are kept until the factory is freed.
"""

__all__ = [
    # Protocols
    "JVP_Factory",
    "VJP_Factory",
    # Classes
    "Lambda",
    "EventSpec",
    # Factories
    "make_jvp",
    "make_vjp",
    # Functions
    "batched_vjp",
    "batched_jvp",
    "batched_jvp_safe",
    "make_batched_op",
]


from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Literal, NamedTuple, Protocol, overload

import torch
from torch import Tensor, nn
from torch._guards import tracing
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.func import jvp, vjp, vmap
from torch.fx import Graph, GraphModule
from torch.fx.experimental.proxy_tensor import make_fx
from torch.nn.utils.stateless import _reparametrize_module
from torch.utils._pytree import (
    TreeSpec,
    tree_flatten,
    tree_leaves,
    tree_map,
    tree_unflatten,
)

type Tree = Tensor | tuple[Tensor, ...]
type Randomness = Literal["error", "same", "different"]


class Lambda[**P, R](nn.Module):
    r"""Wrap a function as a module.

    If `func` is a module or a method bound to one, then that module is registered as a
    submodule, so the wrapper has the parameters and buffers that `func` uses. Wrapping
    another `Lambda` wraps its function instead, so wrappers are never nested.
    """

    func: Callable[P, R]
    owner: nn.Module | None

    def __init__(self, func: Callable[P, R], /) -> None:
        super().__init__()
        self.func = func.func if isinstance(func, Lambda) else func
        owner = getattr(self.func, "__self__", None)
        self.owner = owner if isinstance(owner, nn.Module) else None

    @property
    def params(self) -> dict[str, Tensor]:
        r"""The current parameters and buffers, by name."""
        return dict(self.named_parameters()) | dict(self.named_buffers())

    def reparametrize(
        self, params: dict[str, Tensor], /
    ) -> AbstractContextManager[None]:
        r"""Temporarily replace the parameters and buffers."""
        # Note: Without `stack_weights`, PyTorch does not restore the original tensors of
        #   modules that are registered more than once.
        return _reparametrize_module(self, params, tie_weights=True, stack_weights=True)

    def forward(self, *args: P.args, **kwargs: P.kwargs) -> R:
        return self.func(*args, **kwargs)


class JVP_Factory[*Xs, R: Tree](Protocol):
    r"""Linearizes a fixed operator at any point and returns its batched JVP."""

    def __call__(self, *x: *Xs) -> tuple[R, Callable[[*Xs], R]]:
        r"""Return `op(*x)` and the action $U ↦ J(x)U$ over any leading direction shape."""
        ...

    def ensure_traced(self, *x: *Xs) -> tuple[EventSpec, ...]:
        r"""Trace the operator for inputs like `x`, unless there is a trace for them.

        Calling the factory does this automatically. Call it explicitly to reject
        unsupported operators and inputs early. Only the shapes, dtypes and devices of `x`
        matter.

        Returns:
            The signature of the trace, with one entry per input.

        Raises:
            TypeError: If the operator captures tensors that are neither parameters nor
                buffers of its module.
            ValueError: If `x` does not match `event_ndim` or the event shapes of the first
                call.
        """
        ...


class VJP_Factory[*Xs, R: Tree](Protocol):
    r"""Linearizes a fixed operator at any point and returns its batched VJP."""

    def __call__(self, *x: *Xs) -> tuple[R, Callable[[R], tuple[*Xs]]]:
        r"""Return `op(*x)` and the action $U ↦ J(x)ᵀU$ over any leading direction shape."""
        ...

    def ensure_traced(self, *x: *Xs) -> tuple[EventSpec, ...]:
        r"""Trace the operator for inputs like `x`, see `JVP_Factory.ensure_traced`."""
        ...


class EventSpec(NamedTuple):
    r"""What a trace fixes about one input tensor.

    Attributes:
        event_shape: The shape of one sample, without batch dimensions.
        dtype: The dtype of the tensor.
        device: The device of the tensor.
    """

    event_shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device


class _SplitTrace(NamedTuple):
    r"""A traced action split into a preparation and an application part.

    $$ (y, S(x)) = \op{setup}(θ, x), \qquad \op{action}(U) = \op{apply}(S(x), U) $$

    Attributes:
        setup_graph: Maps the tensors of the state followed by those of the
            primal to the tensors of `y` followed by the saved values.
        apply_graph: Maps the saved values followed by the tensors of the
            direction to the tensors of the action.
        saved_dims: For each saved value, `0` if it depends on the sample and
            `None` if it depends only on the state, so all samples share it.
        y_spec: The structure of `y`.
        batched: Both parts mapped over the batch, by which input tensors are
            batched (`True`) or shared (`False`). Filled by `ensure_traced`.
    """

    setup_graph: GraphModule
    apply_graph: GraphModule
    saved_dims: tuple[int | None, ...]
    y_spec: TreeSpec
    batched: dict[tuple[bool, ...], tuple[Callable[..., Any], Callable[..., Any]]]

    def setup(
        self, θ: dict[str, Tensor], x: tuple[Tensor, ...], /
    ) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
        r"""Compute the tensors of `y` and the saved values for one sample."""
        values = self.setup_graph(*θ.values(), *x)
        num_y = self.y_spec.num_leaves
        return values[:num_y], values[num_y:]

    def apply(
        self, saved: tuple[Tensor, ...], u: tuple[Tensor, ...], /
    ) -> tuple[Tensor, ...]:
        r"""Compute the tensors of the action on the direction `u` for one sample."""
        return self.apply_graph(*saved, *u)

    @classmethod
    def from_graph(
        cls, traced: GraphModule, /, *, num_params: int, num_primals: int
    ) -> _SplitTrace:
        r"""Split a traced `(state, primals, directions) ↦ (y, action)` graph.

        For a fixed primal $x$, split the computation at the values $S(x)$ that are
        independent of the directions $U$ but needed for the action. The output $y$
        is also independent of $U$, so preparation computes it as well:

        $$ (y, S(x)) = \op{setup}(θ, x), \qquad \op{action}(U) = \op{apply}(S(x), U) $$
        """
        graph = traced.graph

        # Forward-mode AD inserts shape checks such as `aten.is_same_size`. Their
        # results are unused and are not tensors, which `torch.compile` rejects.
        for node in list(graph.nodes):
            if (
                node.op == "call_function"
                and not node.users
                and not isinstance(node.meta.get("val"), Tensor)
            ):
                graph.erase_node(node)
        graph.eliminate_dead_code()

        # The inputs are the state, the primals and the directions, in this
        # order. The output is the pair `(y, action)`, each a tree of nodes.
        inputs = [node for node in graph.nodes if node.op == "placeholder"]
        directions = inputs[num_params + num_primals :]
        [output_node] = (node for node in graph.nodes if node.op == "output")
        [(y_nodes, action_nodes)] = output_node.args
        y_leaves, y_spec = tree_flatten(y_nodes)
        action_leaves = tree_leaves(action_nodes)

        # Mark the nodes that depend on the directions, which go to `apply`, and
        # those that depend on the primal, which differ between samples. Nodes
        # come in topological order, so one pass propagates both through every
        # input edge. The output node belongs to neither graph and is skipped.
        apply_nodes = set(directions)
        sample_nodes = set(inputs[num_params : num_params + num_primals])
        for node in graph.nodes:
            if node.op == "output":
                continue
            if apply_nodes.intersection(node.all_input_nodes):
                apply_nodes.add(node)
            if sample_nodes.intersection(node.all_input_nodes):
                sample_nodes.add(node)

        # The saved values cross the split: `setup` computes them and `apply`
        # uses them. Their order defines both the trailing outputs of `setup`
        # and the leading inputs of `apply`. An action that does not depend on
        # the directions, like the derivative of a constant, is saved as well.
        saved = [
            node
            for node in graph.nodes
            if node not in apply_nodes
            and node.op not in {"get_attr", "output"}
            and (apply_nodes.intersection(node.users) or node in action_leaves)
        ]

        # Copy every node into the graph that computes it. The maps translate
        # nodes of the trace into nodes of the new graphs. In `apply`, the
        # saved values and the directions become placeholders.
        setup_graph = Graph()
        setup_values = {}
        apply_graph = Graph()
        apply_values = {
            node: apply_graph.placeholder(node.name) for node in (*saved, *directions)
        }
        for node in graph.nodes:
            if node.op == "output":
                continue
            if node.op == "get_attr":
                # Captured attributes can be read directly by either graph.
                setup_values[node] = setup_graph.node_copy(node)
                apply_values[node] = apply_graph.node_copy(node)
            elif node not in apply_nodes:
                setup_values[node] = setup_graph.node_copy(
                    node, setup_values.__getitem__
                )
            elif node not in directions:
                apply_values[node] = apply_graph.node_copy(
                    node, apply_values.__getitem__
                )

        # `setup` returns the tensors of `y` followed by the saved values, and
        # `apply` returns the tensors of the action.
        setup_graph.output(tuple(setup_values[node] for node in (*y_leaves, *saved)))
        apply_graph.output(tuple(apply_values[node] for node in action_leaves))

        # Drop the attribute reads that each graph does not use, since both
        # graphs copied all of them.
        setup_graph.eliminate_dead_code()
        apply_graph.eliminate_dead_code()

        # Saved values that do not depend on the primal are the same for every
        # sample, so `vmap` must not map over them.
        return _SplitTrace(
            setup_graph=GraphModule(traced, setup_graph),
            apply_graph=GraphModule(traced, apply_graph),
            saved_dims=tuple(0 if node in sample_nodes else None for node in saved),
            y_spec=y_spec,
            batched={},
        )


def _fake_trace(fn: Callable[..., Any], /, *args: Any) -> GraphModule:
    r"""Trace `fn` on fake tensors, with one graph input per tensor of `args`.

    `make_fx` can flatten structured arguments itself, but then it also flattens
    the output into a private spec that it omits under `torch.compile`. Passing
    the leaves instead keeps the structure of the output in the graph.

    The trace runs in the fake mode of the tensors in `args`. Inside
    `torch.compile`, `make_fx` would otherwise switch to the fake mode of the
    compiler, whose shapes are dynamic, so the trace would depend on where it
    is first created.
    """
    leaves, spec = tree_flatten(args)
    tracer = make_fx(
        lambda *nodes: fn(*tree_unflatten(nodes, spec)),
        tracing_mode="fake",
    )
    with tracing(None):
        return tracer(*leaves)


class _TracedLinearization:
    r"""Shared implementation of `make_jvp` and `make_vjp`.

    The first call traces the split action for a single sample. Later calls reuse that
    trace, or add another one for new dtypes or devices. At runtime, one `vmap` level maps
    both parts of the trace over the flattened batch dimensions. The parameters and
    buffers are graph inputs, read anew on every call.

    Inputs without batch dimensions are shared: `vmap` does not map them, so all samples
    use them without a copy. If no input has batch dimensions, all of them count as
    batched with the batch shape `()`.
    """

    def __init__(
        self,
        op: Callable[..., Any],
        /,
        *,
        event_ndim: int | Sequence[int],
        randomness: Randomness,
        reverse: bool,
    ) -> None:
        # A single value applies to every input tensor.
        event_ndim = event_ndim if isinstance(event_ndim, int) else tuple(event_ndim)
        if min(event_ndim if isinstance(event_ndim, tuple) else (event_ndim,)) < 0:
            raise ValueError(f"event_ndim must be non-negative, got {event_ndim}")
        self.op = Lambda(op)
        self.reverse = reverse
        self.event_ndim: int | tuple[int, ...] = event_ndim
        self.randomness: Randomness = randomness
        # One trace per combination of dtypes and devices. The event shapes are fixed.
        self.splits: dict[tuple[EventSpec, ...], _SplitTrace] = {}

    def __getstate__(self) -> dict[str, Any]:
        # Traces cannot be pickled, so copies start without them.
        return self.__dict__ | {"splits": {}}

    def linearize(
        self, θ: dict[str, Tensor], x: tuple[Tensor, ...], u: Tree, /
    ) -> tuple[Tree, Tree]:
        r"""Evaluate the operator and its action on `u`, with the module state `θ`."""
        with self.op.reparametrize(θ):
            if self.reverse:
                y, vjp_fn, *_ = vjp(self.op, *x)
                action = vjp_fn(u)
            else:
                y, action, *_ = jvp(self.op, x, u)

            return y, action

    def trace(self, signature: tuple[EventSpec, ...], /) -> _SplitTrace:
        r"""Trace the split action for one sample that matches `signature`."""
        # Tracing reads only the shapes, dtypes and devices of its inputs, so it
        # runs on fake tensors of one strict mode with static shapes. The mode
        # rejects tensors that `op` captures from elsewhere; disallow them
        # explicitly, since PyTorch may change the default.
        with FakeTensorMode(allow_non_fake_inputs=False) as fake_mode:  # pyright: ignore[reportCallIssue]
            θ: dict[str, Tensor] = {
                k: fake_mode.from_tensor(v) for k, v in self.op.params.items()
            }
            x = tuple(
                torch.empty(s.event_shape, dtype=s.dtype, device=s.device)
                for s in signature
            )

            try:
                # Run the plain forward pass first, since AD can fail on captured
                # tensors less clearly.
                with self.op.reparametrize(θ):
                    y = self.op(*x)
            except AssertionError as e:
                if "FakeTensor" not in str(e):
                    raise
                raise TypeError(
                    "The operator captures tensors that are neither parameters nor"
                    " buffers of its module; pass them as inputs or register them on"
                    " the module instead."
                ) from e
            else:
                u_example = tree_map(torch.empty_like, y if self.reverse else x)

        traced = _fake_trace(self.linearize, θ, x, u_example)
        return _SplitTrace.from_graph(
            traced,
            num_params=len(θ),
            num_primals=len(signature),
        )

    @torch.compiler.assume_constant_result
    def ensure_traced(self, *x: Any) -> tuple[EventSpec, ...]:
        r"""Return the signature of `x`, which is the key of its trace.

        Creates the trace and its batched parts if they do not exist yet.

        `torch.compile` runs this eagerly during capture and treats the result
        as a constant, so tracing never happens inside the captured graph.
        """
        if not hasattr(self, "splits"):
            # Dynamo only applies attribute writes of objects it created in the
            # compiled region once capture ends, so this hook sees an empty
            # factory.
            raise RuntimeError(
                "Create the factory outside `torch.compile`, for example in `__init__`."
            )
        assert len(x) > 0, "Expected at least one input tensor"
        match self.event_ndim:
            case int(e):
                event_ndims: tuple[int, ...] = (e,) * len(x)
            case tuple(es) if len(es) == len(x):
                event_ndims = es
            case es:
                raise ValueError(
                    f"Got {len(es)} values for event_ndim,"
                    f" but the operator has {len(x)} inputs."
                )
        if any(t.ndim < e for t, e in zip(x, event_ndims, strict=True)):
            raise ValueError(
                f"Expected tensors with at least {event_ndims} dimensions,"
                f" got {[t.ndim for t in x]}."
            )
        # Note: Sizes can be symbolic, which are not hashable. The trace fixes the event
        #   shapes, so they can be converted.
        signature = tuple(
            EventSpec(
                event_shape=tuple(int(n) for n in t.shape[t.ndim - e :]),
                dtype=t.dtype,
                device=t.device,
            )
            for t, e in zip(x, event_ndims, strict=True)
        )
        if signature not in self.splits:
            first = next(iter(self.splits), signature)
            if [s.event_shape for s in signature] != [s.event_shape for s in first]:
                raise ValueError(
                    f"This factory was traced for {first}, got {signature}."
                    " The event shapes must not change; create a new factory."
                )
            # Otherwise, the trace would contain the casts of the first call. Autocast
            # still applies when the trace runs.
            device_type = signature[0].device.type
            with (
                torch.autocast(device_type, enabled=False)
                if torch.amp.is_autocast_available(device_type)
                else nullcontext()
            ):
                self.splits[signature] = self.trace(signature)

        # A tensor is batched if it has the most batch dimensions.
        batch_ndims = [t.ndim - e for t, e in zip(x, event_ndims, strict=True)]
        mapped = tuple(n == max(batch_ndims) for n in batch_ndims)
        split = self.splits[signature]
        if mapped in split.batched:
            return signature
        x_dims = tuple(0 if m else None for m in mapped)
        # Values that depend only on the module state, like a weight matrix,
        # are the same for every sample. Keep them unbatched, so the action
        # applies them to all samples at once.
        split.batched[mapped] = (
            vmap(
                split.setup,
                in_dims=(None, x_dims),
                out_dims=(0, split.saved_dims),  # type: ignore
                randomness=self.randomness,
            ),
            vmap(
                split.apply,
                # Directions of the reverse mode are structured like `y`, which
                # has the full batch shape.
                in_dims=(split.saved_dims, 0 if self.reverse else x_dims),
                randomness=self.randomness,
            ),
        )
        return signature

    def __call__(self, *x: Any) -> tuple[Any, Callable[..., Any]]:
        signature = self.ensure_traced(*x)
        split = self.splits[signature]
        # The trace has one contiguous sample and can contain views of it.
        x = tuple(t.contiguous() for t in x)

        # Split every tensor into its batch shape and its event shape.
        event_ndims = [len(s.event_shape) for s in signature]
        shapes: list[torch.Size] = [
            t.shape[: t.ndim - e] for t, e in zip(x, event_ndims, strict=True)
        ]
        # `ensure_traced` checks this as well, but compiled code only runs it during
        # capture. The comparison here makes a new event shape trigger a new capture.
        assert all(
            t.shape[len(b) :] == s.event_shape
            for t, b, s in zip(x, shapes, signature, strict=True)
        ), f"Expected event shapes {[s.event_shape for s in signature]}"
        batch_shape = max(shapes, key=len)
        mapped = tuple(len(s) == len(batch_shape) for s in shapes)
        assert all(not s or s == batch_shape for s in shapes), (
            f"Expected broadcastable batch shapes, each {batch_shape} or (), got {shapes}"
        )
        setup, apply = split.batched[mapped]
        NDIM = len(batch_shape)
        y_spec = split.y_spec

        # Flatten the batch dimensions of the batched tensors into one `vmap` axis.
        # The trace works on flat tuples of tensors; only those structured like `y`
        # get their structure back.
        x_flat = tuple(
            t.view(batch_shape.numel(), *t.shape[NDIM:]) if m else t
            for t, m in zip(x, mapped, strict=True)
        )
        y_flat, saved = setup(self.op.params, x_flat)
        y: Tree = tree_unflatten(
            [t.view(*batch_shape, *t.shape[1:]) for t in y_flat],
            y_spec,
        )

        # Tensors structured like `y` are always batched, so only the side
        # structured like `x` distinguishes batched from shared tensors.
        if self.reverse:

            def action(
                u: Tree, /
            ) -> tuple[Tensor, ...]:  # [*batch, *ys] -> [*batch, *xs]
                u_flat = tuple(
                    t.contiguous().view(batch_shape.numel(), *t.shape[NDIM:])
                    for t in tree_leaves(u)
                )
                a_flat = apply(saved, u_flat)
                # The cotangent of a shared tensor sums over the batch.
                return tuple(
                    a.view(*batch_shape, *a.shape[1:]) if m else a.sum(0)
                    for a, m in zip(a_flat, mapped, strict=True)
                )

            # Map over directions only. All of them share the saved values.
            return y, _vectorize(action, y, randomness=self.randomness)

        def action(u: tuple[Tensor, ...], /) -> Tree:  # [*batch, *xs] -> [*batch, *ys]
            u_flat = tuple(
                t.contiguous().view(batch_shape.numel(), *t.shape[NDIM:])
                if m
                else t.contiguous()
                for t, m in zip(u, mapped, strict=True)
            )
            a_flat = apply(saved, u_flat)
            return tree_unflatten(
                [a.view(*batch_shape, *a.shape[1:]) for a in a_flat], y_spec
            )

        batched_action = _vectorize(action, x, randomness=self.randomness)
        return y, lambda *u: batched_action(u)


def make_jvp[*Xs, R: Tree](
    op: Callable[[*Xs], R],  # [*xs] -> [*ys]
    /,
    *,
    event_ndim: int | Sequence[int] = 1,
    randomness: Randomness = "error",
) -> JVP_Factory[*Xs, R]:  # x ↦ ([*ys], [*us, *xs] -> [*us, *ys])
    r"""Construct a factory of batched JVP operators $Uₖ ↦ J(x)Uₖ$ with forward-mode semantics.

    The first call traces the JVP of `op` for a single sample and splits it into a part
    that computes `op(*x)` and everything else that does not depend on the direction, and
    a part that applies the Jacobian to directions. Later calls reuse the trace with the
    current parameters and buffers, and gradients reach them.

    See the module documentation for the **limitations**.

    Args:
        op: The operator $x ↦ y$: an `nn.Module`, a method bound to one, or a plain
            function. It takes any number of tensors and returns a tensor or a tuple of
            tensors.
        event_ndim: The number of trailing dimensions of each input that form one sample:
            one value for all inputs, or one per input. The leading dimensions are batch
            dimensions, which may change between calls. An input without them, like a
            weight matrix with `event_ndim=2`, is shared by all samples without a copy.
        randomness: The `vmap` policy for random operations in `op`.

    Returns:
        A factory. `y, jvp_fn = factory(*x)` returns `y = op(*x)` and the JVP operator at
        `x`. `jvp_fn(*u)` takes one tangent per input, with shapes `(*us, *x.shape)`, and
        returns tangents structured like `y`, with shapes `(*us, *y.shape)`, for any
        direction shape `us`, including `()`. It also works inside `torch.while_loop`.

    Note:
        Like `torch.func.jvp`, the result propagates tangents through `torch.no_grad()`
        regions of `op`.
    """
    return _TracedLinearization(
        op,
        event_ndim=event_ndim,
        randomness=randomness,
        reverse=False,
    )


def make_vjp[*Xs, R: Tree](
    op: Callable[[*Xs], R],  # [*xs] -> [*ys]
    /,
    *,
    event_ndim: int | Sequence[int] = 1,
    randomness: Randomness = "error",
) -> VJP_Factory[*Xs, R]:  # x ↦ ([*ys], [*us, *ys] -> [*us, *xs])
    r"""Construct a factory of batched VJP operators $Uₖ ↦ J(x)ᵀUₖ$ with reverse-mode semantics.

    Works like `make_jvp`, but applies the transposed Jacobian. See the module
    documentation for the **limitations**.

    Args:
        op: The operator $x ↦ y$: an `nn.Module`, a method bound to one, or a plain
            function. It takes any number of tensors and returns a tensor or a tuple of
            tensors.
        event_ndim: The number of trailing dimensions of each input that form one sample:
            one value for all inputs, or one per input. The leading dimensions are batch
            dimensions, which may change between calls. An input without them, like a
            weight matrix with `event_ndim=2`, is shared by all samples without a copy.
        randomness: The `vmap` policy for random operations in `op`.

    Returns:
        A factory. `y, vjp_fn = factory(*x)` returns `y = op(*x)` and the VJP operator at
        `x`. `vjp_fn(u)` takes cotangents structured like `y`, with shapes
        `(*us, *y.shape)`, and returns a tuple with one cotangent per input, with shapes
        `(*us, *x.shape)`, for any direction shape `us`, including `()`. It also works
        inside `torch.while_loop`.
    """
    return _TracedLinearization(
        op,
        event_ndim=event_ndim,
        randomness=randomness,
        reverse=True,
    )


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
            shapes `(*us, *y.shape)`, to cotangents structured like `x`, with
            shapes `(*us, *x.shape)`, for any leading direction shape `us`,
            including `()`.
    """
    y, vjp_fn, *_ = vjp(op, x)
    return y, _vectorize(lambda u: vjp_fn(u)[0], y, randomness=randomness)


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
        fn: The JVP operator. It maps tangents structured like `x`, with
            shapes `(*us, *x.shape)`, to tangents structured like `y`, with
            shapes `(*us, *y.shape)`, for any leading direction shape `us`,
            including `()`.

    Note:
        This function differentiates the reverse-mode pullback, which must support that,
        and follows reverse-mode semantics. For example, operations inside
        `torch.no_grad()` can contribute zero here, while `torch.func.jvp` still
        propagates tangents through them.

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
    return y, _vectorize(lambda u: pushforward(u)[0], x, randomness=randomness)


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
        fn: The JVP operator. It maps tangents structured like `x`, with
            shapes `(*us, *x.shape)`, to tangents structured like `y`, with
            shapes `(*us, *y.shape)`, for any leading direction shape `us`,
            including `()`.

    Notes:
        This function preserves forward-mode semantics through
        `torch.no_grad()` inside `op`. The returned operator evaluates `op`
        at `x` on each call.
    """
    y = op(x)
    return y, _vectorize(lambda u: jvp(op, (x,), (u,))[1], x, randomness=randomness)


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


def _vectorize[X: Tree, R: Tree](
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
    x_leaves: list[Tensor]
    x_leaves, x_spec = tree_flatten(x)
    assert len(x_leaves) > 0, "Expected at least one input tensor"
    in_shapes = [t.shape for t in x_leaves]
    batched_fn = vmap(fn, randomness=randomness)

    def apply(u: X, /) -> R:
        leaves: list[Tensor]
        leaves, spec = tree_flatten(u)
        assert spec == x_spec, f"Expected structure {x_spec}"
        split = leaves[0].ndim - len(in_shapes[0])
        head = leaves[0].shape[:split]
        assert [t.shape for t in leaves] == [(*head, *s) for s in in_shapes], (  # ignore: multiline-assert
            f"Expected shape (..., *xs) for xs in {[tuple(s) for s in in_shapes]}"
        )  # fmt: skip
        if split == 0:
            return fn(u)
        flattened = tree_map(lambda t: t.reshape((head.numel(), *t.shape[split:])), u)
        result = batched_fn(flattened)
        return tree_map(lambda t: t.reshape((*head, *t.shape[1:])), result)

    return apply
