r"""Operator batching utilities."""

__all__ = ["batched_vjp", "batched_jvp"]


from collections.abc import Callable

import torch
from torch import Tensor
from torch.func import vjp, vmap

type Operator = Callable[[Tensor], Tensor]


def batched_vjp(
    op: Operator,  # [..., *xs] -> [..., *ys]
    x: Tensor,  # [..., *xs]
) -> tuple[Tensor, Operator]:  # [..., *ys], [..., *xs, *us] -> [..., *ys, *us]
    r"""Construct a reusable batched VJP operator $Uₖ ↦ J(x)ᵀUₖ$.

    Args:
        op: The operator to differentiate.
        x: The input to the operator.

    Returns:
        y: The output of the operator.
        fn: The VJP operator.
    """
    y, vjp_fn, *_ = vjp(op, x)
    batched_vjp_fn = vmap(lambda u: vjp_fn(u)[0], -1, -1)

    def fully_vectorized(u: Tensor, /) -> Tensor:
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
        dim: The shape of the extra dimensions.

    Returns:
        y: The output of the operator.
        fn: The JVP operator.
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
                original_shape = u.shape[x.ndim :]
                flattened = u.reshape((*x.shape, original_shape.numel()))
                result = apply(flattened)
                return result.reshape((*y.shape, *original_shape))

            return y, dynamic

        case []:
            _, pushforward, *_ = vjp(backward, torch.zeros_like(y))

            # [..., *xs] ->  [..., *ys]
            def specialized(u: Tensor, /) -> Tensor:
                return pushforward(u)[0]

            return y, specialized

        case [d] | int(d):
            batched_backward = vmap(backward, -1, -1)
            _, pushforward, *_ = vjp(batched_backward, y.new_zeros((*y.shape, d)))

            # [..., *xs, d] ->  [..., *ys, d]
            def specialized(u: Tensor, /) -> Tensor:
                return pushforward(u)[0]

            return y, specialized

        case _:
            extra_shape = torch.Size(dim)
            numel = extra_shape.numel()
            batched_backward = vmap(backward, -1, -1)
            _, pushforward, *_ = vjp(batched_backward, y.new_zeros((*y.shape, numel)))

            # [..., *xs, *us] ->  [..., *ys, *us]
            def specialized(u: Tensor, /) -> Tensor:
                flattened = u.reshape((*x.shape, numel))
                result = pushforward(flattened)[0]
                return result.reshape((*y.shape, *extra_shape))

            return y, specialized
