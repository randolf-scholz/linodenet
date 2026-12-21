r"""Tests for batched Jacobian actions."""

from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import Tensor, nn
from torch._dynamo.testing import CompileCounter

from imtskit_special.batched import (
    batched_jvp,
    batched_jvp_safe,
    batched_vjp,
    make_batched_op,
    make_jvp,
    make_vjp,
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
    def op(z: Tensor) -> Tensor:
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
    def op(z: Tensor) -> Tensor:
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
    def op(z: Tensor) -> Tensor:
        return torch.rand_like(z) * z

    x = torch.ones(3)
    _, apply = make_batched_op(op, x, mode="forward", randomness="same")

    tangents = apply(torch.ones(*dims, 3)).reshape(4, 3)

    torch.testing.assert_close(tangents, tangents[:1].expand_as(tangents))


class _Module(nn.Module):
    r"""Wrap a function without state as a module, as the factories require."""

    def __init__(self, fn: Callable[[Any], Any], /) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x: Any, /) -> Any:
        return self.fn(x)


def _residual(z: Tensor) -> Tensor:
    return z + z.tanh()


def _coupled(state: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
    a, b = state
    return a + b.tanh(), a * b


def _coupled_jacobian(
    state: tuple[Tensor, Tensor], directions: tuple[Tensor, Tensor], *, reverse: bool
) -> tuple[Tensor, Tensor]:
    r"""Apply the elementwise Jacobian of `_coupled` or its transpose."""
    a, b = state
    u, v = directions
    sech2 = 1 - b.tanh().square()
    if reverse:
        return u + b * v, sech2 * u + a * v
    return u + sech2 * v, b * u + a * v


@pytest.mark.parametrize("dims", [(), (3,), (2, 3)])
@pytest.mark.parametrize(
    ("factory", "reverse"),
    [
        (batched_vjp, True),
        (batched_jvp, False),
        (batched_jvp_safe, False),
        (lambda op, x: make_jvp(_Module(op))(x), False),
        (lambda op, x: make_vjp(_Module(op))(x), True),
    ],
    ids=["batched_vjp", "batched_jvp", "batched_jvp_safe", "make_jvp", "make_vjp"],
)
def test_tuple_state(
    factory: Callable[
        ..., tuple[tuple[Tensor, Tensor], Callable[..., tuple[Tensor, Tensor]]]
    ],
    reverse: bool,
    dims: tuple[int, ...],
) -> None:
    state = (torch.randn(4), torch.randn(4))
    directions = (torch.randn(*dims, 4), torch.randn(*dims, 4))

    y, apply = factory(_coupled, state)
    actual = apply(directions)

    torch.testing.assert_close(y, _coupled(state))
    assert isinstance(actual, tuple)
    torch.testing.assert_close(
        actual, _coupled_jacobian(state, directions, reverse=reverse)
    )
    # Input and output share one structure, so the action can be iterated.
    torch.testing.assert_close(
        apply(actual), _coupled_jacobian(state, actual, reverse=reverse)
    )


@pytest.mark.parametrize("dims", [(), (3,), (2, 3)])
@pytest.mark.parametrize("safe", [False, True], ids=["double-vjp", "forward-ad"])
def test_tuple_to_tensor(safe: bool, dims: tuple[int, ...]) -> None:
    def op(state: tuple[Tensor, Tensor]) -> Tensor:
        return state[0] * state[1]

    a, b = torch.randn(4), torch.randn(4)
    u, v = torch.randn(*dims, 4), torch.randn(*dims, 4)

    _, forward = (batched_jvp_safe if safe else batched_jvp)(op, (a, b))
    _, reverse = batched_vjp(op, (a, b))

    torch.testing.assert_close(forward((u, v)), b * u + a * v)
    torch.testing.assert_close(reverse(u), (b * u, a * u))


@pytest.mark.parametrize(
    "directions",
    [
        pytest.param((torch.ones(2, 4), torch.ones(3, 4)), id="leading_mismatch"),
        pytest.param((torch.ones(2, 4), torch.ones(2, 5)), id="trailing_mismatch"),
    ],
)
def test_tuple_state_rejects_wrong_shapes(directions: tuple[Tensor, Tensor]) -> None:
    _, apply = batched_jvp_safe(_coupled, (torch.ones(4), torch.ones(4)))

    with pytest.raises(AssertionError, match="Expected shape"):
        apply(directions)


def test_tuple_state_rejects_wrong_structure() -> None:
    _, apply = batched_jvp_safe(_coupled, (torch.ones(4), torch.ones(4)))

    wrong: Any = torch.ones(2, 4)

    with pytest.raises(AssertionError, match="Expected structure"):
        apply(wrong)


def _identity(z: Tensor) -> Tensor:
    return z


def _constant(z: Tensor) -> Tensor:
    # The output does not depend on z, so the JVP is zero for every direction.
    return torch.ones_like(z) + 0 * z.detach()


@pytest.mark.parametrize("dims", [(), (3,), (2, 3)])
@pytest.mark.parametrize("batch", [(), (2,), (2, 3)])
@pytest.mark.parametrize(
    "op",
    [_residual, _identity, _constant],
    ids=["residual", "identity", "constant"],
)
@pytest.mark.parametrize(
    ("make", "reference"),
    [(make_jvp, batched_jvp_safe), (make_vjp, batched_vjp)],
    ids=["make_jvp", "make_vjp"],
)
def test_factory_matches_reference(
    make: Callable[..., Callable[[Tensor], tuple[Tensor, Callable[..., Tensor]]]],
    reference: Callable[..., tuple[Tensor, Callable[..., Tensor]]],
    op: Callable[[Tensor], Tensor],
    batch: tuple[int, ...],
    dims: tuple[int, ...],
) -> None:
    x = torch.randn(*batch, 4)
    directions = torch.randn(*dims, *batch, 4)

    y, apply = make(_Module(op))(x)
    expected_y, expected = reference(op, x)

    torch.testing.assert_close(y, expected_y)
    torch.testing.assert_close(apply(directions), expected(directions))


@pytest.mark.parametrize(
    ("make", "reference"),
    [(make_jvp, batched_jvp_safe), (make_vjp, batched_vjp)],
    ids=["make_jvp", "make_vjp"],
)
def test_factory_reuses_trace_for_new_batches(
    make: Callable[..., Any],
    reference: Callable[..., tuple[Tensor, Callable[..., Tensor]]],
) -> None:
    module = nn.Sequential(nn.Linear(4, 4), nn.Tanh())
    factory = make(module)
    factory(torch.randn(2, 4))
    traced = factory.split

    # New batch shapes, including another number of batch dimensions.
    for batch in ((5,), (2, 3), ()):
        x, directions = torch.randn(*batch, 4), torch.randn(3, *batch, 4)
        y, apply = factory(x)
        expected_y, expected = reference(module, x)
        torch.testing.assert_close(y, expected_y)
        torch.testing.assert_close(apply(directions), expected(directions))

    assert factory.split is traced


@pytest.mark.parametrize(
    ("make", "reference"),
    [(make_jvp, batched_jvp_safe), (make_vjp, batched_vjp)],
    ids=["make_jvp", "make_vjp"],
)
def test_factory_tracks_parameters(
    make: Callable[..., Callable[[Tensor], tuple[Tensor, Callable[..., Tensor]]]],
    reference: Callable[..., tuple[Tensor, Callable[..., Tensor]]],
) -> None:
    layer = nn.Linear(4, 4)
    module = nn.Sequential(layer, nn.Tanh())
    factory = make(module)
    x, directions = torch.randn(5, 4), torch.randn(3, 5, 4)
    factory(x)

    # In-place updates of the parameters are seen by the next linearization.
    with torch.no_grad():
        layer.weight.mul_(0.5)
    _, apply = factory(x)
    apply(directions).square().sum().backward()
    grad = layer.weight.grad
    assert grad is not None
    module.zero_grad()
    _, expected = reference(module, x)
    expected(directions).square().sum().backward()

    torch.testing.assert_close(grad, layer.weight.grad)


@pytest.mark.parametrize("make", [make_jvp, make_vjp], ids=["make_jvp", "make_vjp"])
def test_factory_accepts_bound_method(make: Callable[..., Any]) -> None:
    layer = nn.Linear(4, 4)
    x = torch.randn(5, 4)

    y, _ = make(layer.forward)(x)

    torch.testing.assert_close(y, layer(x))


@pytest.mark.parametrize(
    ("make", "reference"),
    [(make_jvp, batched_jvp_safe), (make_vjp, batched_vjp)],
    ids=["make_jvp", "make_vjp"],
)
def test_factory_accepts_tied_weights(
    make: Callable[..., Callable[[Tensor], tuple[Tensor, Callable[..., Tensor]]]],
    reference: Callable[..., tuple[Tensor, Callable[..., Tensor]]],
) -> None:
    r"""A parameter shared by two layers is listed once, but used by both."""
    first, second = nn.Linear(4, 4), nn.Linear(4, 4)
    second.weight = first.weight
    module = nn.Sequential(first, nn.Tanh(), second)
    x, directions = torch.randn(5, 4), torch.randn(3, 5, 4)

    y, apply = make(module)(x)

    expected_y, expected = reference(module, x)
    torch.testing.assert_close(y, expected_y)
    torch.testing.assert_close(apply(directions), expected(directions))


@pytest.mark.parametrize(
    ("make", "reference"),
    [(make_jvp, batched_jvp_safe), (make_vjp, batched_vjp)],
    ids=["make_jvp", "make_vjp"],
)
def test_factory_accepts_non_contiguous_inputs(
    make: Callable[..., Callable[[Tensor], tuple[Tensor, Callable[..., Tensor]]]],
    reference: Callable[..., tuple[Tensor, Callable[..., Tensor]]],
) -> None:
    r"""The trace records views for contiguous samples, so inputs must be copied."""
    module = _Module(lambda z: z.flatten(-2).tanh().unflatten(-1, (3, 2)))
    x, directions = torch.randn(4, 2, 3).mT, torch.randn(5, 4, 2, 3).mT

    _, apply = make(module, event_ndim=2)(x)

    _, expected = reference(module, x)
    torch.testing.assert_close(apply(directions), expected(directions))


@pytest.mark.parametrize("make", [make_jvp, make_vjp], ids=["make_jvp", "make_vjp"])
def test_factory_rejects_plain_function(make: Callable[..., Any]) -> None:
    with pytest.raises(TypeError, match=r"nn\.Module"):
        make(_residual)


@pytest.mark.parametrize("make", [make_jvp, make_vjp], ids=["make_jvp", "make_vjp"])
def test_factory_rejects_captured_tensor(make: Callable[..., Any]) -> None:
    weight = torch.randn(4, 4)
    factory = make(_Module(lambda z: z @ weight))

    with pytest.raises(TypeError, match="neither parameters nor buffers"):
        factory(torch.randn(5, 4))


@pytest.mark.parametrize("make", [make_jvp, make_vjp], ids=["make_jvp", "make_vjp"])
def test_factory_rejects_new_event_shape(make: Callable[..., Any]) -> None:
    factory = make(_Module(_residual))
    factory(torch.randn(5, 4))

    with pytest.raises(ValueError, match="Only the leading batch sizes may change"):
        factory(torch.randn(5, 3))


@pytest.mark.parametrize("make", [make_jvp, make_vjp], ids=["make_jvp", "make_vjp"])
def test_factory_rejects_wrong_structure(make: Callable[..., Any]) -> None:
    _, apply = make(_Module(_coupled))((torch.ones(4), torch.ones(4)))

    wrong: Any = torch.ones(2, 4)

    with pytest.raises(AssertionError, match="Expected structure"):
        apply(wrong)


def test_make_batched_op_runtime_mode_types() -> None:
    mode: str = "reverse"
    _, apply = make_batched_op(_coupled, (torch.ones(4), torch.ones(4)), mode=mode)

    result = apply((torch.ones(4), torch.ones(4)))

    assert isinstance(result, tuple)
    assert len(result) == 2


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
    ("op", "make_state"),
    [
        pytest.param(_residual, lambda *s: torch.randn(*s, 2, 4), id="tensor"),
        pytest.param(
            _coupled,
            lambda *s: (torch.randn(*s, 2, 4), torch.randn(*s, 2, 4)),
            id="tuple",
        ),
    ],
)
@pytest.mark.parametrize(
    "factory",
    [batched_vjp, batched_jvp, batched_jvp_safe],
    ids=["batched_vjp", "batched_jvp", "batched_jvp_safe"],
)
def test_dynamic_directions_compile_once(
    factory: Callable[..., tuple[object, Callable[..., object]]],
    op: Callable[..., object],
    make_state: Callable[..., object],
    direction_shapes: list[tuple[int, ...]],
) -> None:
    x = make_state()

    def action(directions: object) -> object:
        _, apply = factory(op, x)
        return apply(directions)

    torch.compiler.reset()
    counter = CompileCounter()
    compiled = torch.compile(action, backend=counter, fullgraph=True, dynamic=True)

    for shape in direction_shapes:
        directions = make_state(*shape)
        torch.testing.assert_close(compiled(directions), action(directions))

    assert counter.frame_count == 1, f"Recompiled: {counter.frame_count=}"


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(batched_vjp, id="batched_vjp"),
        pytest.param(batched_jvp, id="batched_jvp"),
        pytest.param(
            batched_jvp_safe,
            id="batched_jvp_safe",
            marks=pytest.mark.xfail(
                reason=(
                    "Under jvp and vmap, F.linear guards on the primal batch size,"
                    " so each new batch size recompiles."
                ),
                strict=True,
            ),
        ),
    ],
)
def test_new_primal_batch_compiles_once(
    factory: Callable[..., tuple[Tensor, Callable[[Tensor], Tensor]]],
) -> None:
    r"""A fresh batch of primals, as in a residual flow, must not recompile.

    Like `ResidualContraction`, the operator is a new closure on every call. Batch
    sizes avoid one, which `torch.compile` always specializes.
    """
    layer = nn.Linear(4, 4)

    def action(x: Tensor) -> Tensor:
        _, apply = factory(lambda z: torch.tanh(layer(z)), x)
        return apply(torch.ones(8, *x.shape))

    torch.compiler.reset()
    counter = CompileCounter()
    compiled = torch.compile(action, backend=counter, fullgraph=True, dynamic=True)

    for batch_size in (3, 5, 9):
        x = torch.randn(batch_size, 4)
        torch.testing.assert_close(compiled(x), action(x))

    assert counter.frame_count == 1, f"Recompiled: {counter.frame_count=}"


@pytest.mark.parametrize("loop", [False, True], ids=["plain", "while_loop"])
@pytest.mark.parametrize("make", [make_jvp, make_vjp], ids=["make_jvp", "make_vjp"])
def test_factory_new_primal_batch_compiles_once(
    make: Callable[..., Callable[[Tensor], tuple[Tensor, Callable[..., Tensor]]]],
    loop: bool,
) -> None:
    r"""A fresh batch of primals must not recompile, also inside `torch.while_loop`.

    This mirrors the fixed-point solve of a residual flow, which iterates
    $u ← g + J(x)ᵀu$ for each new batch. The factory is created once, outside the
    compiled region. Batch sizes avoid one, which `torch.compile` always
    specializes.
    """
    factory = make(nn.Sequential(nn.Linear(4, 4), nn.Tanh()))

    def action(x: Tensor) -> Tensor:
        _, apply = factory(x)
        g = torch.ones_like(x)
        if not loop:
            return apply(g.expand(8, *x.shape))
        _, u = torch.while_loop(
            lambda i, _: i < 5,
            lambda i, u: (i + 1, g + 0.5 * apply(u)),
            (torch.tensor(0), g),
        )
        return u

    torch.compiler.reset()
    counter = CompileCounter()
    compiled = torch.compile(action, backend=counter, fullgraph=True, dynamic=True)

    for batch_size in (3, 5, 9):
        x = torch.randn(batch_size, 4)
        torch.testing.assert_close(compiled(x), action(x))

    assert counter.frame_count == 1, f"Recompiled: {counter.frame_count=}"


@pytest.mark.parametrize("make", [make_jvp, make_vjp], ids=["make_jvp", "make_vjp"])
def test_factory_created_in_compiled_region_raises(make: Callable[..., Any]) -> None:
    module = nn.Sequential(nn.Linear(4, 4), nn.Tanh())

    def action(x: Tensor) -> Tensor:
        _, apply = make(module)(x)
        return apply(x)

    torch.compiler.reset()
    compiled = torch.compile(action, backend="eager", fullgraph=True)

    with pytest.raises(Exception, match="Create the factory outside"):
        compiled(torch.randn(3, 4))


@pytest.mark.parametrize("make", [make_jvp, make_vjp], ids=["make_jvp", "make_vjp"])
def test_factory_traces_tuple_in_compiled_region(make: Callable[..., Any]) -> None:
    factory = make(_Module(_coupled))
    x = (torch.randn(3, 4), torch.randn(3, 4))

    def action(x: tuple[Tensor, Tensor]) -> Any:
        _, apply = factory(x)
        return apply(x)

    torch.compiler.reset()
    compiled = torch.compile(action, backend="eager", fullgraph=True)

    torch.testing.assert_close(compiled(x), make(_Module(_coupled))(x)[1](x))
