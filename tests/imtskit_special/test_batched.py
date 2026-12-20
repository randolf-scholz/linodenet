r"""Tests for batched Jacobian actions."""

import pytest
import torch

from imtskit_special.batched import batched_jvp, batched_jvp_safe, batched_vjp


def test_batched_vjp_rejects_wrong_leading_shape() -> None:
    _, apply = batched_vjp(torch.square, torch.ones(2, 3))

    with pytest.raises(AssertionError, match="Expected cotangents"):
        apply(torch.ones(3, 2, 5))


@pytest.mark.parametrize(
    ("dim", "direction_shape"),
    [(None, (3, 2, 5)), ((), (3, 2)), (5, (3, 2, 5)), ((2, 5), (2, 3, 10))],
)
def test_batched_jvp_rejects_wrong_direction_shape(
    dim: tuple[int, ...] | int | None, direction_shape: tuple[int, ...]
) -> None:
    _, apply = batched_jvp(torch.square, torch.ones(2, 3), dim=dim)

    with pytest.raises(AssertionError, match="Expected"):
        apply(torch.ones(direction_shape))


def test_batched_jvp_accepts_scalar_direction() -> None:
    y, apply = batched_jvp(torch.square, torch.tensor(2.0))

    torch.testing.assert_close(y, torch.tensor(4.0))
    torch.testing.assert_close(apply(torch.tensor(3.0)), torch.tensor(12.0))


@pytest.mark.parametrize("dims", [(), (2, 3)])
def test_batched_jvp_no_grad_semantics(dims: tuple[int, ...]) -> None:
    def op(z: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return z.square().sum()

    x = torch.tensor([2.0, 3.0])
    shape = torch.Size((2, *dims))
    directions = torch.arange(shape.numel(), dtype=x.dtype).reshape(shape)

    actual = batched_jvp_safe(op, x)(directions)
    _, apply = batched_jvp(op, x)

    torch.testing.assert_close(actual, torch.einsum("i,i...->...", 2 * x, directions))
    torch.testing.assert_close(apply(directions), torch.zeros_like(actual))
