r"""Tests for batched Jacobian actions."""

from collections.abc import Callable

import pytest
import torch
from torch._dynamo.testing import CompileCounter

from imtskit_special.batched import (
    batched_jvp,
    batched_jvp_safe,
    batched_vjp,
    make_batched_op,
)


@pytest.mark.parametrize(
    ("dim", "shape"),
    [(None, (2, 3, 5)), ((), (3, 2)), (5, (2, 3, 5)), ((2, 5), (2, 3, 2, 5))],
)
def test_batched_vjp_rejects_wrong_cotangent_shape(
    dim: tuple[int, ...] | int | None, shape: tuple[int, ...]
) -> None:
    _, apply = batched_vjp(torch.square, torch.ones(2, 3), dim=dim)

    with pytest.raises(AssertionError, match="Expected shape"):
        apply(torch.ones(shape))


@pytest.mark.parametrize(
    ("dim", "dims"),
    [(None, ()), (None, (2, 3)), ((), ()), (3, (3,)), ((3,), (3,)), ((2, 3), (2, 3))],
)
def test_batched_vjp_preserves_cotangent_shape(
    dim: tuple[int, ...] | int | None, dims: tuple[int, ...]
) -> None:
    matrix = torch.arange(6.0).reshape(2, 3)
    x = torch.tensor([2.0, 3.0])
    shape = torch.Size((*dims, 3))
    cotangents = torch.arange(shape.numel(), dtype=x.dtype).reshape(shape)

    y, apply = make_batched_op(lambda z: z @ matrix, x, mode="reverse", dim=dim)

    torch.testing.assert_close(y, x @ matrix)
    torch.testing.assert_close(
        apply(cotangents), torch.einsum("ij,...j->...i", matrix, cotangents)
    )


@pytest.mark.parametrize(
    ("dim", "direction_shape"),
    [(None, (2, 3, 5)), ((), (3, 2)), (5, (2, 3, 5)), ((2, 5), (2, 3, 2, 5))],
)
@pytest.mark.parametrize("safe", [False, True], ids=["double-vjp", "forward-ad"])
def test_batched_jvp_rejects_wrong_direction_shape(
    dim: tuple[int, ...] | int | None,
    direction_shape: tuple[int, ...],
    safe: bool,
) -> None:
    factory = batched_jvp_safe if safe else batched_jvp
    _, apply = factory(torch.square, torch.ones(2, 3), dim=dim)

    with pytest.raises(AssertionError, match="Expected"):
        apply(torch.ones(direction_shape))


def test_batched_jvp_accepts_scalar_direction() -> None:
    y, apply = batched_jvp(torch.square, torch.tensor(2.0))

    torch.testing.assert_close(y, torch.tensor(4.0))
    torch.testing.assert_close(apply(torch.tensor(3.0)), torch.tensor(12.0))
    directions = torch.arange(6.0).reshape(2, 3)
    torch.testing.assert_close(apply(directions), 4 * directions)


@pytest.mark.parametrize(
    ("dim", "dims"),
    [(None, ()), (None, (2, 3)), ((), ()), (3, (3,)), ((3,), (3,)), ((2, 3), (2, 3))],
)
def test_batched_jvp_no_grad_semantics(
    dim: tuple[int, ...] | int | None, dims: tuple[int, ...]
) -> None:
    def op(z: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return z.square().sum()

    x = torch.tensor([2.0, 3.0])
    shape = torch.Size((*dims, 2))
    directions = torch.arange(shape.numel(), dtype=x.dtype).reshape(shape)

    y, apply_safe = batched_jvp_safe(op, x, dim=dim)
    _, apply = batched_jvp(op, x, dim=dim)
    actual = apply_safe(directions)

    torch.testing.assert_close(y, torch.tensor(13.0))
    torch.testing.assert_close(actual, torch.einsum("i,...i->...", 2 * x, directions))
    torch.testing.assert_close(apply(directions), torch.zeros_like(actual))


@pytest.mark.parametrize("safe", [False, True])
def test_make_batched_op_forwards_dim(safe: bool) -> None:
    _, apply = make_batched_op(
        torch.square, torch.ones(2), mode="forward", safe=safe, dim=3
    )

    torch.testing.assert_close(apply(torch.ones(3, 2)), torch.full((3, 2), 2.0))
    with pytest.raises(AssertionError, match="Expected shape"):
        apply(torch.ones(4, 2))


@pytest.mark.parametrize("dim", [None, 4, (2, 2)])
def test_make_batched_op_forwards_randomness(dim: tuple[int, ...] | int | None) -> None:
    def op(z: torch.Tensor) -> torch.Tensor:
        return torch.rand_like(z) * z

    x = torch.ones(3)
    _, apply = make_batched_op(op, x, mode="forward", dim=dim, randomness="same")
    directions = torch.ones(2, 2, 3) if isinstance(dim, tuple) else torch.ones(4, 3)

    tangents = apply(directions).reshape(4, 3)

    torch.testing.assert_close(tangents, tangents[:1].expand_as(tangents))


@pytest.mark.parametrize(
    "direction_shapes",
    [
        pytest.param([(3,), (7,)], id="same_rank"),
        pytest.param(
            [(6,), (1, 2, 3)],
            id="dynamic_rank",
            marks=pytest.mark.xfail(
                reason=(
                    "Dynamo guards on the number of input dimensions; dynamic shapes"
                    " cover sizes but not rank, so a new rank recompiles"
                    " (no upstream issue found)."
                ),
                strict=True,
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    "factory",
    [batched_vjp, batched_jvp, batched_jvp_safe],
    ids=["batched_vjp", "batched_jvp", "batched_jvp_safe"],
)
def test_dynamic_dim_compiles_once(
    factory: Callable[..., tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]],
    direction_shapes: list[tuple[int, ...]],
) -> None:
    x = torch.randn(2, 4)

    def action(directions: torch.Tensor) -> torch.Tensor:
        _, apply = factory(lambda z: z + z.tanh(), x, dim=None)
        return apply(directions)

    torch.compiler.reset()
    counter = CompileCounter()
    compiled = torch.compile(action, backend=counter, fullgraph=True, dynamic=True)

    for shape in direction_shapes:
        directions = torch.randn(*shape, *x.shape)
        torch.testing.assert_close(compiled(directions), action(directions))

    assert counter.frame_count == 1, f"Recompiled: {counter.frame_count=}"
