r"""Operator batching utilities with leading direction axes."""

__all__ = ["batched_vjp", "batched_jvp", "batched_jvp_safe"]


from collections.abc import Callable
from typing import Literal

import torch
from torch import Tensor
from torch.func import jvp, vjp, vmap

type Operator = Callable[[Tensor], Tensor]
type Randomness = Literal["error", "same", "different"]


def batched_vjp(
    op: Operator,  # [..., *xs] -> [..., *ys]
    x: Tensor,  # [..., *xs]
    /,
    dim: tuple[int, ...] | int | None = None,  # *us
    *,
    randomness: Randomness = "error",
) -> tuple[Tensor, Operator]:  # [..., *ys], [*us, ..., *ys] -> [*us, ..., *xs]
    r"""Construct a reusable batched VJP operator $Uₖ ↦ J(x)ᵀUₖ$.

    Args:
        op: The operator to differentiate.
        x: The input to the operator.
        dim: The leading cotangent shape. `None` infers it from each input.
            An integer specifies one leading dimension, and `()` specifies
            a single cotangent with shape `y.shape`.
        randomness: The `vmap` policy for PyTorch random operations in the
            batched pullback.

    Returns:
        y: The output of the operator.
        fn: The VJP operator. It maps `(*direction_shape, *y.shape)` to
            `(*direction_shape, *x.shape)`.
    """
    y, vjp_fn, *_ = vjp(op, x)

    def pullback(u: Tensor, /) -> Tensor:
        return vjp_fn(u)[0]

    match dim:
        case None:
            batched = vmap(pullback, randomness=randomness)

            def dynamic(u: Tensor, /) -> Tensor:
                split = u.ndim - y.ndim
                assert u.shape[split:] == y.shape, "Expected shape (..., *ys)"
                original_shape = u.shape[:split]
                flattened = u.reshape((original_shape.numel(), *y.shape))
                result = batched(flattened)
                return result.reshape((*original_shape, *x.shape))

            return y, dynamic

        case []:

            def specialized_0(u: Tensor, /) -> Tensor:
                assert u.shape == y.shape, "Expected shape (*y.shape,)"
                return pullback(u)

            return y, specialized_0

        case [d] | int(d):
            batched = vmap(pullback, randomness=randomness)

            def specialized_1(u: Tensor, /) -> Tensor:
                assert u.shape == (d, *y.shape), "Expected shape (d, *ys)"
                return batched(u)

            return y, specialized_1

        case _:
            batched = vmap(pullback, randomness=randomness)
            dims = torch.Size(dim)
            size = dims.numel()

            def specialized_n(u: Tensor, /) -> Tensor:
                assert u.shape == (*dims, *y.shape), "Expected shape (*us, *ys)"
                result = batched(u.reshape((size, *y.shape)))
                return result.reshape((*dims, *x.shape))

            return y, specialized_n


def batched_jvp(
    op: Operator,  # [..., *xs] -> [..., *ys]
    x: Tensor,  # [..., *xs]
    /,
    *,
    dim: tuple[int, ...] | int | None = None,  # *us
    randomness: Randomness = "error",
) -> tuple[Tensor, Operator]:  # [..., *ys], [*us, ..., *xs] -> [*us, ..., *ys]
    r"""Construct a reusable batched JVP operator $Uₖ ↦ J(x)Uₖ$.

    Args:
        op: The operator to differentiate.
        x: The input to the operator.
        dim: The leading direction shape. `None` infers it from each input.
            An integer specifies one leading dimension, and `()` specifies
            a single direction with shape `x.shape`.
        randomness: The `vmap` policy for PyTorch random operations in the
            batched derivative calculation.

    Returns:
        y: The output of the operator.
        fn: The JVP operator. It maps `(*direction_shape, *x.shape)` to
            `(*direction_shape, *y.shape)`.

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

    For multiple directions, flatten the leading direction axes into one
    batch axis. Writing the directions as columns for the derivation, the
    batched pullback $P_{\mathrm{batch}}(V) = JᵀV$ acts independently on
    each column. Its adjoint applies $J$ to each column of $U$, since the
    Frobenius inner product sums the columnwise inner products:

    $$ ⟨JᵀV，U⟩_F = ∑ₖ ⟨Jᵀvₖ，uₖ⟩ = ⟨V，JU⟩_F $$

    Thus `vmap` can batch the pullback before the second VJP when the
    direction shape is known, or batch the resulting pushforward when the
    shape is inferred at application time.
    """
    y, pullback, *_ = vjp(op, x)

    def backward(v: Tensor, /) -> Tensor:  # [..., *ys] -> [..., *xs]
        return pullback(v)[0]

    match dim:
        case None:
            _, pushforward, *_ = vjp(backward, torch.zeros_like(y))
            apply = vmap(lambda u: pushforward(u)[0], randomness=randomness)

            def dynamic(u: Tensor, /) -> Tensor:
                split = u.ndim - x.ndim
                assert u.shape[split:] == x.shape, "Expected shape (..., *xs)"
                original_shape = u.shape[:split]
                flattened = u.reshape((original_shape.numel(), *x.shape))
                result = apply(flattened)
                return result.reshape((*original_shape, *y.shape))

            return y, dynamic

        case []:
            _, pushforward, *_ = vjp(backward, torch.zeros_like(y))

            # [..., *xs] ->  [..., *ys]
            def specialized_0(u: Tensor, /) -> Tensor:
                assert u.shape == x.shape, "Expected shape (*x.shape,)"
                return pushforward(u)[0]

            return y, specialized_0

        case [d] | int(d):
            batched_backward = vmap(backward, randomness=randomness)
            _, pushforward, *_ = vjp(batched_backward, y.new_zeros((d, *y.shape)))

            def specialized_1(u: Tensor, /) -> Tensor:
                assert u.shape == (d, *x.shape), "Expected shape (d, *xs)"
                return pushforward(u)[0]

            return y, specialized_1

        case _:
            batched_backward = vmap(backward, randomness=randomness)
            dims = torch.Size(dim)
            size = dims.numel()

            _, pushforward, *_ = vjp(batched_backward, y.new_zeros((size, *y.shape)))

            def specialized_n(u: Tensor, /) -> Tensor:
                assert u.shape == (*dims, *x.shape), "Expected shape (*us, *xs)"
                flattened = u.reshape((size, *x.shape))
                result = pushforward(flattened)[0]
                return result.reshape((*dims, *y.shape))

            return y, specialized_n


def batched_jvp_safe(
    op: Operator,  # [..., *xs] -> [..., *ys]
    x: Tensor,  # [..., *xs]
    /,
    *,
    dim: tuple[int, ...] | int | None = None,  # *us
    randomness: Randomness = "error",
) -> tuple[Tensor, Operator]:  # [..., *ys], [*us, ..., *xs] -> [*us, ..., *ys]
    r"""Construct a reusable batched JVP operator $Uₖ ↦ J(x)Uₖ$.

    Args:
        op: The operator to differentiate. It must support `jvp` and, for
            batched directions, `vmap`.
        x: The input to the operator.
        dim: The leading direction shape. `None` infers it from each input.
            An integer specifies one leading dimension, and `()` specifies
            a single direction with shape `x.shape`.
        randomness: The `vmap` policy for PyTorch random operations during
            batched JVP evaluation.

    Returns:
        y: The output of the operator at `x`.
        fn: The JVP operator. It maps `(*direction_shape, *x.shape)` to
            `(*direction_shape, *y.shape)`.

    Notes:
        This function preserves forward-mode semantics through
        `torch.no_grad()` inside `op`. The returned operator evaluates `op`
        at `x` on each call.
    """
    y = op(x)

    def pushforward(u: Tensor, /) -> Tensor:
        return jvp(op, (x,), (u,))[1]

    match dim:
        case None:
            batched = vmap(pushforward, randomness=randomness)

            def dynamic(u: Tensor, /) -> Tensor:
                split = u.ndim - x.ndim
                assert u.shape[split:] == x.shape, "Expected shape (..., *xs)"
                original_shape = u.shape[:split]
                flattened = u.reshape((original_shape.numel(), *x.shape))
                result = batched(flattened)
                return result.reshape((*original_shape, *result.shape[1:]))

            return y, dynamic

        case []:
            # [..., *xs] ->  [..., *ys]
            def specialized_0(u: Tensor, /) -> Tensor:
                assert u.shape == x.shape, "Expected shape (*x.shape,)"
                return pushforward(u)

            return y, specialized_0

        case [d] | int(d):
            batched = vmap(pushforward, randomness=randomness)

            def specialized_1(u: Tensor, /) -> Tensor:
                assert u.shape == (d, *x.shape), "Expected shape (d, *xs)"
                return batched(u)

            return y, specialized_1

        case _:
            batched = vmap(pushforward, randomness=randomness)
            dims = torch.Size(dim)
            size = dims.numel()

            def specialized_n(u: Tensor, /) -> Tensor:
                assert u.shape == (*dims, *x.shape), "Expected shape (*us, *xs)"
                result = batched(u.reshape((size, *x.shape)))
                return result.reshape((*dims, *result.shape[1:]))

            return y, specialized_n


def make_batched_op(
    op: Operator,
    x: Tensor,
    /,
    *,
    mode: str,
    safe: bool = True,
    dim: tuple[int, ...] | int | None = None,  # *us
    randomness: Randomness = "error",
) -> tuple[Tensor, Operator]:
    match mode:
        case "forward":
            return (
                batched_jvp_safe(op, x, dim=dim, randomness=randomness)
                if safe
                else batched_jvp(op, x, dim=dim, randomness=randomness)
            )
        case "reverse":
            return batched_vjp(op, x, dim=dim, randomness=randomness)
        case _:
            raise ValueError(f"invalid mode {mode!r}")
