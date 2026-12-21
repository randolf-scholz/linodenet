r"""Operator batching utilities with leading direction axes.

The operators take a single argument, either a tensor or a tuple of tensors, and
return a tensor or a tuple of tensors. Directions share the structure of the
corresponding argument or output, and every tensor in a direction carries the
same leading direction shape `us`.
"""

__all__ = ["batched_vjp", "batched_jvp", "batched_jvp_safe", "make_batched_op"]


from collections.abc import Callable
from typing import Any, Literal, overload

import torch
from torch import Tensor
from torch.func import jvp, vjp, vmap
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten

type Tree = Tensor | tuple[Tensor, ...]
type Randomness = Literal["error", "same", "different"]


def _over_leading_axes[X: Tree, R: Tree](
    fn: Callable[[X], R],  # [*xs] -> [*ys]
    /,
    x: X,
    y: R,
    *,
    randomness: Randomness,
) -> Callable[[X], R]:  # [*us, *xs] -> [*us, *ys]
    r"""Map `fn` over any number of leading direction axes.

    The example input `x` and output `y` fix the structure and the trailing
    shapes. Every tensor of an input must share the same leading shape `us`,
    which is flattened into a single `vmap` axis. Without leading axes, `fn` is
    called directly, so a single direction needs no `vmap` support. Under
    `torch.compile`, each number of leading axes compiles separately, while
    their sizes can stay dynamic.
    """
    x_leaves, x_spec = tree_flatten(x)
    if not x_leaves:
        raise ValueError("Expected at least one input tensor")
    in_shapes = [t.shape for t in x_leaves]
    out_shapes = [t.shape for t in tree_flatten(y)[0]]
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
            [t.reshape((*head, *s)) for t, s in zip(result, out_shapes, strict=True)],
            result_spec,
        )

    return apply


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
    return y, _over_leading_axes(lambda v: vjp_fn(v)[0], y, x, randomness=randomness)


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
    return y, _over_leading_axes(
        lambda u: pushforward(u)[0], x, y, randomness=randomness
    )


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
        lambda u: jvp(op, (x,), (u,))[1], x, y, randomness=randomness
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
