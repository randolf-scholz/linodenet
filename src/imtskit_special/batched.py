r"""Operator batching utilities."""

__all__ = ["batched_vjp", "batched_jvp", "batched_jvp_safe"]


from collections.abc import Callable

import torch
from torch import Tensor
from torch.func import jvp, vjp, vmap

type Operator = Callable[[Tensor], Tensor]


def batched_vjp(
    op: Operator,  # [..., *xs] -> [..., *ys]
    x: Tensor,  # [..., *xs]
) -> tuple[Tensor, Operator]:  # [..., *ys], [..., *ys, *us] -> [..., *xs, *us]
    r"""Construct a reusable batched VJP operator $Uₖ ↦ J(x)ᵀUₖ$.

    Args:
        op: The operator to differentiate.
        x: The input to the operator.

    Returns:
        y: The output of the operator.
        fn: The VJP operator. Its input starts with `y.shape` and may have
            extra trailing direction dimensions. Its output starts with
            `x.shape` and preserves those trailing dimensions.
    """
    y, vjp_fn, *_ = vjp(op, x)
    batched_vjp_fn = vmap(lambda u: vjp_fn(u)[0], -1, -1)

    def fully_vectorized(u: Tensor, /) -> Tensor:
        assert u.shape[: y.ndim] == y.shape, "Expected shape (*y.shape, ...)"
        original_shape = u.shape[y.ndim :]
        flattened = u.reshape((*y.shape, original_shape.numel()))
        result = batched_vjp_fn(flattened)
        return result.reshape((*x.shape, *original_shape))

    return y, fully_vectorized


def batched_jvp(
    op: Operator,  # [..., *xs] -> [..., *ys]
    x: Tensor,  # [..., *xs]
    *,
    dim: tuple[int, ...] | int | None = None,  # *us
) -> tuple[Tensor, Operator]:  # [..., *ys], [..., *xs, *us] -> [..., *ys, *us]
    r"""Construct a reusable batched JVP operator $Uₖ ↦ J(x)Uₖ$.

    Args:
        op: The operator to differentiate.
        x: The input to the operator.
        dim: The trailing direction shape. `None` infers it from each input.
            An integer specifies one trailing dimension, and `()` specifies
            a single direction with shape `x.shape`.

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
    """
    y, pullback, *_ = vjp(op, x)

    def backward(v: Tensor, /) -> Tensor:  # [..., *ys] -> [..., *xs]
        return pullback(v)[0]

    match dim:
        case None:
            _, pushforward, *_ = vjp(backward, torch.zeros_like(y))
            apply = vmap(lambda u: pushforward(u)[0], -1, -1)

            # [..., *xs, *us] ->  [..., *ys, *us]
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
            def specialized(u: Tensor, /) -> Tensor:
                assert u.shape == x.shape, "Expected shape (*x.shape,)"
                return pushforward(u)[0]

            return y, specialized

        case [d] | int(d):
            batched_backward = vmap(backward, -1, -1)
            _, pushforward, *_ = vjp(batched_backward, y.new_zeros((*y.shape, d)))

            # [..., *xs, d] ->  [..., *ys, d]
            def specialized(u: Tensor, /) -> Tensor:
                assert u.shape == (*x.shape, d), "Expected shape (*x.shape, d)"
                return pushforward(u)[0]

            return y, specialized

        case _:
            dims = torch.Size(dim)
            numel = dims.numel()
            batched_backward = vmap(backward, -1, -1)
            _, pushforward, *_ = vjp(batched_backward, y.new_zeros((*y.shape, numel)))

            # [..., *xs, *us] ->  [..., *ys, *us]
            def specialized(u: Tensor, /) -> Tensor:
                assert u.shape == (*x.shape, *dims), "Expected shape (*x.shape, ...)"
                flattened = u.reshape((*x.shape, numel))
                result = pushforward(flattened)[0]
                return result.reshape((*y.shape, *dims))

            return y, specialized


def batched_jvp_safe(op: Operator, x: Tensor) -> Operator:
    r"""Construct a batched JVP using forward-mode autodiff.

    Args:
        op: The operator to differentiate. It must support `jvp` and `vmap`.
        x: The input to the operator.

    Returns:
        The JVP operator. Its input starts with `x.shape`, and its output starts
        with `op(x).shape`. Both have the same trailing direction shape, which
        may be empty for a single direction.

    Notes:
        This function preserves forward-mode semantics through
        `torch.no_grad()` inside `op`. Each call evaluates `op` at `x`.
    """
    batched = vmap(lambda u: jvp(op, (x,), (u,))[1], -1, -1)

    def apply(u: Tensor, /) -> Tensor:
        assert u.shape[: x.ndim] == x.shape, "Expected shape (*x.shape, ...)"
        dims = u.shape[x.ndim :]
        result = batched(u.reshape((*x.shape, dims.numel())))
        return result.reshape((*result.shape[:-1], *dims))

    return apply
