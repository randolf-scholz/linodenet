r"""Operator batching utilities."""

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
) -> tuple[Tensor, Operator]:  # [..., *ys], [..., *ys, *us] -> [..., *xs, *us]
    r"""Construct a reusable batched VJP operator $Uₖ ↦ J(x)ᵀUₖ$.

    Args:
        op: The operator to differentiate.
        x: The input to the operator.
        dim: The trailing cotangent shape. `None` infers it from each input.
            An integer specifies one trailing dimension, and `()` specifies
            a single cotangent with shape `y.shape`.
        randomness: The `vmap` policy for PyTorch random operations in the
            batched pullback.

    Returns:
        y: The output of the operator.
        fn: The VJP operator. Its input starts with `y.shape` and may have
            extra trailing direction dimensions. Its output starts with
            `x.shape` and preserves those trailing dimensions.
    """
    y, vjp_fn, *_ = vjp(op, x)

    def pullback(u: Tensor, /) -> Tensor:
        return vjp_fn(u)[0]

    match dim:
        case None:
            batched = vmap(pullback, -1, -1, randomness=randomness)

            def dynamic(u: Tensor, /) -> Tensor:
                assert u.shape[: y.ndim] == y.shape, "Expected shape (*y.shape, ...)"
                original_shape = u.shape[y.ndim :]
                flattened = u.reshape((*y.shape, original_shape.numel()))
                result = batched(flattened)
                return result.reshape((*x.shape, *original_shape))

            return y, dynamic

        case []:

            def specialized_0(u: Tensor, /) -> Tensor:
                assert u.shape == y.shape, "Expected shape (*y.shape,)"
                return pullback(u)

            return y, specialized_0

        case [d] | int(d):
            batched = vmap(pullback, -1, -1, randomness=randomness)

            def specialized_1(u: Tensor, /) -> Tensor:
                assert u.shape == (*y.shape, d), "Expected shape (*y.shape, d)"
                return batched(u)

            return y, specialized_1

        case _:
            batched = vmap(pullback, -1, -1, randomness=randomness)
            dims = torch.Size(dim)
            size = dims.numel()

            def specialized_n(u: Tensor, /) -> Tensor:
                assert u.shape == (*y.shape, *dims), "Expected shape (*y.shape, *us)"
                result = batched(u.reshape((*y.shape, size)))
                return result.reshape((*x.shape, *dims))

            return y, specialized_n


def batched_jvp(
    op: Operator,  # [..., *xs] -> [..., *ys]
    x: Tensor,  # [..., *xs]
    /,
    *,
    dim: tuple[int, ...] | int | None = None,  # *us
    randomness: Randomness = "error",
) -> tuple[Tensor, Operator]:  # [..., *ys], [..., *xs, *us] -> [..., *ys, *us]
    r"""Construct a reusable batched JVP operator $Uₖ ↦ J(x)Uₖ$.

    Args:
        op: The operator to differentiate.
        x: The input to the operator.
        dim: The trailing direction shape. `None` infers it from each input.
            An integer specifies one trailing dimension, and `()` specifies
            a single direction with shape `x.shape`.
        randomness: The `vmap` policy for PyTorch random operations in the
            batched derivative calculation.

    Returns:
        y: The output of the operator.
        fn: The JVP operator. Its input starts with `x.shape` and its output
            starts with `y.shape`. Both have the same trailing direction shape.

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

    For multiple directions, flatten the trailing direction axes into columns.
    The batched pullback $P_{\mathrm{batch}}(V) = JᵀV$ acts independently on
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
            apply = vmap(lambda u: pushforward(u)[0], -1, -1, randomness=randomness)

            # [..., *xs, ...] ->  [..., *ys, ...]
            def dynamic(u: Tensor, /) -> Tensor:
                assert u.shape[: x.ndim] == x.shape, "Expected shape (*x.shape, ...)"
                original_shape = u.shape[x.ndim :]
                flattened = u.reshape((*x.shape, original_shape.numel()))
                result = apply(flattened)
                return result.reshape((*y.shape, *original_shape))

            return y, dynamic

        case []:
            _, pushforward, *_ = vjp(backward, torch.zeros_like(y))

            # [..., *xs] ->  [..., *ys]
            def specialized_0(u: Tensor, /) -> Tensor:
                assert u.shape == x.shape, "Expected shape (*x.shape,)"
                return pushforward(u)[0]

            return y, specialized_0

        case [d] | int(d):
            batched_backward = vmap(backward, -1, -1, randomness=randomness)
            _, pushforward, *_ = vjp(batched_backward, y.new_zeros((*y.shape, d)))

            # [..., *xs, d] ->  [..., *ys, d]
            def specialized_1(u: Tensor, /) -> Tensor:
                assert u.shape == (*x.shape, d), "Expected shape (*x.shape, d)"
                return pushforward(u)[0]

            return y, specialized_1

        case _:
            batched_backward = vmap(backward, -1, -1, randomness=randomness)
            dims = torch.Size(dim)
            size = dims.numel()

            _, pushforward, *_ = vjp(batched_backward, y.new_zeros((*y.shape, size)))

            # [..., *xs, *us] ->  [..., *ys, *us]
            def specialized_n(u: Tensor, /) -> Tensor:
                assert u.shape == (*x.shape, *dims), "Expected shape (*x.shape, *us)"
                flattened = u.reshape((*x.shape, size))
                result = pushforward(flattened)[0]
                return result.reshape((*y.shape, *dims))

            return y, specialized_n


def batched_jvp_safe(
    op: Operator,  # [..., *xs] -> [..., *ys]
    x: Tensor,  # [..., *xs]
    /,
    *,
    dim: tuple[int, ...] | int | None = None,  # *us
    randomness: Randomness = "error",
) -> tuple[Tensor, Operator]:  # [..., *ys], [..., *xs, *us] -> [..., *ys, *us]
    r"""Construct a reusable batched JVP operator $Uₖ ↦ J(x)Uₖ$.

    Args:
        op: The operator to differentiate. It must support `jvp` and, for
            batched directions, `vmap`.
        x: The input to the operator.
        dim: The trailing direction shape. `None` infers it from each input.
            An integer specifies one trailing dimension, and `()` specifies
            a single direction with shape `x.shape`.
        randomness: The `vmap` policy for PyTorch random operations during
            batched JVP evaluation.

    Returns:
        y: The output of the operator at `x`.
        fn: The JVP operator. Its input starts with `x.shape` and its output
            starts with `y.shape`. Both have the same trailing direction shape.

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
            batched = vmap(pushforward, -1, -1, randomness=randomness)

            # [..., *xs, ...] ->  [..., *ys, ...]
            def dynamic(u: Tensor, /) -> Tensor:
                assert u.shape[: x.ndim] == x.shape, "Expected shape (*x.shape, ...)"
                original_shape = u.shape[x.ndim :]
                flattened = u.reshape((*x.shape, original_shape.numel()))
                result = batched(flattened)
                return result.reshape((*result.shape[:-1], *original_shape))

            return y, dynamic

        case []:
            # [..., *xs] ->  [..., *ys]
            def specialized_0(u: Tensor, /) -> Tensor:
                assert u.shape == x.shape, "Expected shape (*x.shape,)"
                return pushforward(u)

            return y, specialized_0

        case [d] | int(d):
            batched = vmap(pushforward, -1, -1, randomness=randomness)

            # [..., *xs, d] ->  [..., *ys, d]
            def specialized_1(u: Tensor, /) -> Tensor:
                assert u.shape == (*x.shape, d), "Expected shape (*x.shape, d)"
                return batched(u)

            return y, specialized_1

        case _:
            batched = vmap(pushforward, -1, -1, randomness=randomness)
            dims = torch.Size(dim)
            size = dims.numel()

            # [..., *xs, *us] ->  [..., *ys, *us]
            def specialized_n(u: Tensor, /) -> Tensor:
                assert u.shape == (*x.shape, *dims), "Expected shape (*x.shape, *us)"
                result = batched(u.reshape((*x.shape, size)))
                return result.reshape((*result.shape[:-1], *dims))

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
