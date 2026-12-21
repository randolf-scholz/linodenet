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


@pytest.mark.parametrize("shape", [(2, 3, 5), (3, 2), (3,)])
def test_batched_vjp_rejects_wrong_cotangent_shape(shape: tuple[int, ...]) -> None:
    _, apply = batched_vjp(torch.square, torch.ones(2, 3))

    with pytest.raises(AssertionError, match="Expected shape"):
        apply(torch.ones(shape))


@pytest.mark.parametrize("dims", [(), (3,), (2, 3)])
def test_batched_vjp_preserves_cotangent_shape(dims: tuple[int, ...]) -> None:
    matrix = torch.arange(6.0).reshape(2, 3)
    x = torch.tensor([2.0, 3.0])
    shape = torch.Size((*dims, 3))
    cotangents = torch.arange(shape.numel(), dtype=x.dtype).reshape(shape)

    y, apply = make_batched_op(lambda z: z @ matrix, x, mode="reverse")

    torch.testing.assert_close(y, x @ matrix)
    torch.testing.assert_close(
        apply(cotangents), torch.einsum("ij,...j->...i", matrix, cotangents)
    )


@pytest.mark.parametrize("direction_shape", [(2, 3, 5), (3, 2), (3,)])
@pytest.mark.parametrize("safe", [False, True], ids=["double-vjp", "forward-ad"])
def test_batched_jvp_rejects_wrong_direction_shape(
    direction_shape: tuple[int, ...], safe: bool
) -> None:
    factory = batched_jvp_safe if safe else batched_jvp
    _, apply = factory(torch.square, torch.ones(2, 3))

    with pytest.raises(AssertionError, match="Expected shape"):
        apply(torch.ones(direction_shape))


def test_batched_jvp_accepts_scalar_direction() -> None:
    y, apply = batched_jvp(torch.square, torch.tensor(2.0))

    torch.testing.assert_close(y, torch.tensor(4.0))
    torch.testing.assert_close(apply(torch.tensor(3.0)), torch.tensor(12.0))
    directions = torch.arange(6.0).reshape(2, 3)
    torch.testing.assert_close(apply(directions), 4 * directions)


@pytest.mark.parametrize("dims", [(), (3,), (2, 3)])
def test_batched_jvp_no_grad_semantics(dims: tuple[int, ...]) -> None:
    def op(z: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return z.square().sum()

    x = torch.tensor([2.0, 3.0])
    shape = torch.Size((*dims, 2))
    directions = torch.arange(shape.numel(), dtype=x.dtype).reshape(shape)

    y, apply_safe = batched_jvp_safe(op, x)
    _, apply = batched_jvp(op, x)
    actual = apply_safe(directions)

    torch.testing.assert_close(y, torch.tensor(13.0))
    torch.testing.assert_close(actual, torch.einsum("i,...i->...", 2 * x, directions))
    torch.testing.assert_close(apply(directions), torch.zeros_like(actual))


def test_single_direction_skips_vmap() -> None:
    def op(z: torch.Tensor) -> torch.Tensor:
        return torch.rand_like(z) * z

    # The default randomness policy "error" rejects random operations under vmap.
    _, apply = batched_jvp_safe(op, torch.ones(3))

    assert apply(torch.ones(3)).shape == (3,)
    with pytest.raises(RuntimeError, match="randomness"):
        apply(torch.ones(2, 3))


@pytest.mark.parametrize(
    ("mode", "safe"), [("forward", True), ("forward", False), ("reverse", True)]
)
def test_make_batched_op_dispatches_mode(mode: str, safe: bool) -> None:
    _, apply = make_batched_op(torch.square, torch.ones(2), mode=mode, safe=safe)

    torch.testing.assert_close(apply(torch.ones(3, 2)), torch.full((3, 2), 2.0))


def test_make_batched_op_rejects_invalid_mode() -> None:
    with pytest.raises(ValueError, match="invalid mode"):
        make_batched_op(torch.square, torch.ones(2), mode="sideways")


@pytest.mark.parametrize("dims", [(4,), (2, 2)])
def test_make_batched_op_forwards_randomness(dims: tuple[int, ...]) -> None:
    def op(z: torch.Tensor) -> torch.Tensor:
        return torch.rand_like(z) * z

    x = torch.ones(3)
    _, apply = make_batched_op(op, x, mode="forward", randomness="same")

    tangents = apply(torch.ones(*dims, 3)).reshape(4, 3)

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
def test_dynamic_directions_compile_once(
    factory: Callable[..., tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]],
    direction_shapes: list[tuple[int, ...]],
) -> None:
    x = torch.randn(2, 4)

    def action(directions: torch.Tensor) -> torch.Tensor:
        _, apply = factory(lambda z: z + z.tanh(), x)
        return apply(directions)

    torch.compiler.reset()
    counter = CompileCounter()
    compiled = torch.compile(action, backend=counter, fullgraph=True, dynamic=True)

    for shape in direction_shapes:
        directions = torch.randn(*shape, *x.shape)
        torch.testing.assert_close(compiled(directions), action(directions))

    assert counter.frame_count == 1, f"Recompiled: {counter.frame_count=}"
