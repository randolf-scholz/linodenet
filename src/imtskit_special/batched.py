r"""Operator batching utilities with leading direction axes."""

__all__ = ["batched_vjp", "batched_jvp", "batched_jvp_safe", "make_batched_op"]


from collections.abc import Callable
from typing import Literal

import torch
from torch import Tensor
from torch.func import jvp, vjp, vmap

type Operator = Callable[[Tensor], Tensor]
type Randomness = Literal["error", "same", "different"]


def _over_leading_axes(
    fn: Operator,  # [*in_shape] -> [*out_shape]
    /,
    in_shape: torch.Size,
    out_shape: torch.Size,
    *,
    randomness: Randomness,
) -> Operator:  # [*us, *in_shape] -> [*us, *out_shape]
    r"""Map `fn` over any number of leading direction axes.

    The leading axes are flattened into a single `vmap` axis. Without leading
    axes, `fn` is called directly, so a single direction needs no `vmap`
    support. Under `torch.compile`, each number of leading axes compiles
    separately, while their sizes can stay dynamic.
    """
    batched = vmap(fn, randomness=randomness)

    def apply(u: Tensor, /) -> Tensor:
        split = u.ndim - len(in_shape)
        assert u.shape[split:] == in_shape, f"Expected shape (..., *{tuple(in_shape)})"
        if split == 0:
            return fn(u)
        head = u.shape[:split]
        result = batched(u.reshape((head.numel(), *in_shape)))
        return result.reshape((*head, *out_shape))

    return apply


def batched_vjp(
    op: Operator,  # [..., *xs] -> [..., *ys]
    x: Tensor,  # [..., *xs]
    /,
    *,
    randomness: Randomness = "error",
) -> tuple[Tensor, Operator]:  # [..., *ys], [*us, ..., *ys] -> [*us, ..., *xs]
    r"""Construct a reusable batched VJP operator $Uₖ ↦ J(x)ᵀUₖ$.

    Args:
        op: The operator to differentiate.
        x: The input to the operator.
        randomness: The `vmap` policy for PyTorch random operations in the
            batched pullback.

    Returns:
        y: The output of the operator.
        fn: The VJP operator. It maps `(*us, *y.shape)` to `(*us, *x.shape)`
            for any leading direction shape `us`, including `()`.
    """
    y, vjp_fn, *_ = vjp(op, x)
    return y, _over_leading_axes(
        lambda v: vjp_fn(v)[0],
        in_shape=y.shape,
        out_shape=x.shape,
        randomness=randomness,
    )


def batched_jvp(
    op: Operator,  # [..., *xs] -> [..., *ys]
    x: Tensor,  # [..., *xs]
    /,
    *,
    randomness: Randomness = "error",
) -> tuple[Tensor, Operator]:  # [..., *ys], [*us, ..., *xs] -> [*us, ..., *ys]
    r"""Construct a reusable batched JVP operator $Uₖ ↦ J(x)Uₖ$.

    Args:
        op: The operator to differentiate.
        x: The input to the operator.
        randomness: The `vmap` policy for PyTorch random operations in the
            batched derivative calculation.

    Returns:
        y: The output of the operator.
        fn: The JVP operator. It maps `(*us, *x.shape)` to `(*us, *y.shape)`
            for any leading direction shape `us`, including `()`.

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
    _, pushforward, *_ = vjp(lambda v: pullback(v)[0], torch.zeros_like(y))
    return y, _over_leading_axes(
        lambda u: pushforward(u)[0],
        in_shape=x.shape,
        out_shape=y.shape,
        randomness=randomness,
    )


def batched_jvp_safe(
    op: Operator,  # [..., *xs] -> [..., *ys]
    x: Tensor,  # [..., *xs]
    /,
    *,
    randomness: Randomness = "error",
) -> tuple[Tensor, Operator]:  # [..., *ys], [*us, ..., *xs] -> [*us, ..., *ys]
    r"""Construct a reusable batched JVP operator $Uₖ ↦ J(x)Uₖ$.

    Args:
        op: The operator to differentiate. It must support `jvp` and, for
            batched directions, `vmap`.
        x: The input to the operator.
        randomness: The `vmap` policy for PyTorch random operations during
            batched JVP evaluation.

    Returns:
        y: The output of the operator at `x`.
        fn: The JVP operator. It maps `(*us, *x.shape)` to `(*us, *y.shape)`
            for any leading direction shape `us`, including `()`.

    Notes:
        This function preserves forward-mode semantics through
        `torch.no_grad()` inside `op`. The returned operator evaluates `op`
        at `x` on each call.
    """
    y = op(x)
    return y, _over_leading_axes(
        lambda u: jvp(op, (x,), (u,))[1],
        in_shape=x.shape,
        out_shape=y.shape,
        randomness=randomness,
    )


def make_batched_op(
    op: Operator,
    x: Tensor,
    /,
    *,
    mode: str,
    safe: bool = True,
    randomness: Randomness = "error",
) -> tuple[Tensor, Operator]:
    r"""Construct a batched Jacobian action with leading direction axes.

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
