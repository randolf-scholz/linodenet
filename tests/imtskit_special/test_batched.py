r"""Tests for batched Jacobian actions."""

import pickle
from collections.abc import Callable
from functools import partial
from typing import Any

import pytest
import torch
from torch import Tensor, nn
from torch._dynamo.testing import CompileCounter
from torch.func import jvp, vmap
from torch.utils._pytree import tree_leaves

from imtskit_special.batched import (
    make_batched_op,
    make_jvp,
    make_vjp,
)

_batched_jvp = partial(make_batched_op, mode="forward")
_batched_vjp = partial(make_batched_op, mode="reverse")


def _forward_ad(
    op: Callable[[Any], Any], x: Any, /
) -> tuple[Any, Callable[[Any], Any]]:
    r"""Reference for `make_jvp`: forward-mode AD, with one `vmap` per direction axis."""

    def apply(u: Any, /) -> Any:
        fn = lambda u: jvp(op, (x,), (u,))[1]
        for _ in range(tree_leaves(u)[0].ndim - tree_leaves(x)[0].ndim):
            fn = vmap(fn)
        return fn(u)

    return op(x), apply


class _RandomPullback(torch.autograd.Function):
    r"""The identity, with a pullback that draws random numbers on every call."""

    generate_vmap_rule = True

    @staticmethod
    def forward(x: Tensor) -> Tensor:
        return x.clone()

    @staticmethod
    def setup_context(ctx: Any, inputs: Any, output: Any) -> None:
        pass

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor) -> Tensor:
        del ctx  # nothing was saved
        [grad] = grad_outputs
        return torch.rand_like(grad) * grad


@pytest.mark.parametrize("shape", [(2, 3, 5), (3, 2), (3,)])
def test_batched_vjp_rejects_wrong_cotangent_shape(shape: tuple[int, ...]) -> None:
    _, apply = _batched_vjp(torch.square, torch.ones(2, 3))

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
def test_batched_jvp_rejects_wrong_direction_shape(
    direction_shape: tuple[int, ...],
) -> None:
    _, apply = _batched_jvp(torch.square, torch.ones(2, 3))

    with pytest.raises(AssertionError, match="Expected shape"):
        apply(torch.ones(direction_shape))


def test_batched_jvp_accepts_scalar_direction() -> None:
    y, apply = _batched_jvp(torch.square, torch.tensor(2.0))

    torch.testing.assert_close(y, torch.tensor(4.0))
    torch.testing.assert_close(apply(torch.tensor(3.0)), torch.tensor(12.0))
    directions = torch.arange(6.0).reshape(2, 3)
    torch.testing.assert_close(apply(directions), 4 * directions)


@pytest.mark.parametrize("dims", [(), (3,), (2, 3)])
def test_batched_jvp_no_grad_semantics(dims: tuple[int, ...]) -> None:
    r"""Regions without gradients contribute zero, unlike in `torch.func.jvp`."""

    def op(z: Tensor) -> Tensor:
        with torch.no_grad():
            return z.square().sum()

    x = torch.tensor([2.0, 3.0])
    shape = torch.Size((*dims, 2))
    directions = torch.arange(shape.numel(), dtype=x.dtype).reshape(shape)

    y, apply = _batched_jvp(op, x)
    _, forward_ad = _forward_ad(op, x)
    expected = forward_ad(directions)

    torch.testing.assert_close(y, torch.tensor(13.0))
    torch.testing.assert_close(expected, torch.einsum("i,...i->...", 2 * x, directions))
    torch.testing.assert_close(apply(directions), torch.zeros_like(expected))


def test_single_direction_skips_vmap() -> None:
    # The default randomness policy "error" rejects random operations under vmap.
    _, apply = _batched_vjp(_RandomPullback.apply, torch.ones(3))

    assert apply(torch.ones(3)).shape == (3,)
    with pytest.raises(RuntimeError, match="randomness"):
        apply(torch.ones(2, 3))


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_make_batched_op_dispatches_mode(mode: str) -> None:
    _, apply = make_batched_op(torch.square, torch.ones(2), mode=mode)

    torch.testing.assert_close(apply(torch.ones(3, 2)), torch.full((3, 2), 2.0))


def test_make_batched_op_rejects_invalid_mode() -> None:
    with pytest.raises(ValueError, match="invalid mode"):
        make_batched_op(torch.square, torch.ones(2), mode="sideways")


@pytest.mark.parametrize("dims", [(4,), (2, 2)])
def test_make_batched_op_forwards_randomness(dims: tuple[int, ...]) -> None:
    _, apply = make_batched_op(
        _RandomPullback.apply, torch.ones(3), mode="reverse", randomness="same"
    )

    cotangents = apply(torch.ones(*dims, 3)).reshape(4, 3)

    torch.testing.assert_close(cotangents, cotangents[:1].expand_as(cotangents))


def test_batched_jvp_fixes_random_jacobian() -> None:
    r"""The operator is evaluated once, so all directions see the same Jacobian."""

    def op(z: Tensor) -> Tensor:
        return torch.rand_like(z) * z

    y, apply = _batched_jvp(op, torch.ones(3))

    for _ in range(2):
        torch.testing.assert_close(apply(torch.ones(4, 3)), y.expand(4, 3))


def _unpack(op: Callable[[Any], Any], /) -> Callable[..., Any]:
    r"""Turn an operator on a tuple into one with several arguments."""
    return lambda *x: op(x)


def _linearize(factory: Any, x: Any, /) -> tuple[Any, Callable[[Any], Any]]:
    r"""Call a factory like `_batched_vjp` and `_batched_jvp`, with one structured input."""
    y, apply = factory(*x) if isinstance(x, tuple) else factory(x)
    match factory.reverse, isinstance(x, tuple):
        case (True, False):
            return y, lambda u: apply(u)[0]
        case (False, True):
            return y, lambda u: apply(*u)
        case _:
            return y, apply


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
        (_batched_vjp, True),
        (_batched_jvp, False),
        (lambda op, x: _linearize(make_jvp(_unpack(op)), x), False),
        (lambda op, x: _linearize(make_vjp(_unpack(op)), x), True),
    ],
    ids=["batched_vjp", "batched_jvp", "make_jvp", "make_vjp"],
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
def test_tuple_to_tensor(dims: tuple[int, ...]) -> None:
    def op(state: tuple[Tensor, Tensor]) -> Tensor:
        return state[0] * state[1]

    a, b = torch.randn(4), torch.randn(4)
    u, v = torch.randn(*dims, 4), torch.randn(*dims, 4)

    _, forward = _batched_jvp(op, (a, b))
    _, reverse = _batched_vjp(op, (a, b))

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
    _, apply = _batched_jvp(_coupled, (torch.ones(4), torch.ones(4)))

    with pytest.raises(AssertionError, match="Expected shape"):
        apply(directions)


def test_tuple_state_rejects_wrong_structure() -> None:
    _, apply = _batched_jvp(_coupled, (torch.ones(4), torch.ones(4)))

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
    [(make_jvp, _forward_ad), (make_vjp, _batched_vjp)],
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

    y, apply = _linearize(make(op), x)
    expected_y, expected = reference(op, x)

    torch.testing.assert_close(y, expected_y)
    torch.testing.assert_close(apply(directions), expected(directions))


@pytest.mark.parametrize(
    ("make", "reference"),
    [(make_jvp, _forward_ad), (make_vjp, _batched_vjp)],
    ids=["make_jvp", "make_vjp"],
)
def test_factory_reuses_trace_for_new_batches(
    make: Callable[..., Any],
    reference: Callable[..., tuple[Tensor, Callable[..., Tensor]]],
) -> None:
    module = nn.Sequential(nn.Linear(4, 4), nn.Tanh())
    factory = make(module)
    factory(torch.randn(2, 4))
    traced = dict(factory.splits)

    # New batch shapes, including another number of batch dimensions.
    for batch in ((5,), (2, 3), ()):
        x, directions = torch.randn(*batch, 4), torch.randn(3, *batch, 4)
        y, apply = _linearize(factory, x)
        expected_y, expected = reference(module, x)
        torch.testing.assert_close(y, expected_y)
        torch.testing.assert_close(apply(directions), expected(directions))

    assert factory.splits == traced


@pytest.mark.parametrize(
    ("make", "reference"),
    [(make_jvp, _forward_ad), (make_vjp, _batched_vjp)],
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
    _, apply = _linearize(factory, x)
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
    [(make_jvp, _forward_ad), (make_vjp, _batched_vjp)],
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

    y, apply = _linearize(make(module), x)

    expected_y, expected = reference(module, x)
    torch.testing.assert_close(y, expected_y)
    torch.testing.assert_close(apply(directions), expected(directions))


@pytest.mark.parametrize("make", [make_jvp, make_vjp], ids=["make_jvp", "make_vjp"])
def test_factory_accepts_non_contiguous_tensors(make: Callable[..., Any]) -> None:
    r"""Inputs and directions are copied, since the trace can contain views of them."""
    factory = make(lambda z: z.flatten(-2).tanh().unflatten(-1, (3, 2)), event_ndim=2)
    x0, u0 = torch.randn(4, 5, 2, 3).mT, torch.randn(4, 5, 2, 3).mT
    for x, u in ((x0, u0.contiguous()), (x0.contiguous(), u0), (x0, u0)):
        y, apply = _linearize(factory, x)
        torch.testing.assert_close(y, x.tanh())
        torch.testing.assert_close(apply(u), u * (1 - x.tanh().square()))


@pytest.mark.parametrize("make", [make_jvp, make_vjp], ids=["make_jvp", "make_vjp"])
def test_factory_ignores_autocast_when_tracing(make: Callable[..., Any]) -> None:
    r"""A first call under autocast must not affect later calls."""
    module, x = nn.Linear(4, 4), torch.randn(5, 4)
    factory = make(module)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert factory(x)[0].dtype == torch.bfloat16
    y, apply = _linearize(factory, x)
    expected_y, expected = _linearize(make(module), x)
    torch.testing.assert_close(y, expected_y)
    torch.testing.assert_close(apply(x), expected(x))


@pytest.mark.parametrize("make", [make_jvp, make_vjp], ids=["make_jvp", "make_vjp"])
def test_factory_supports_meta_device(make: Callable[..., Any]) -> None:
    x = torch.ones(5, 4, device="meta")
    y, apply = _linearize(make(torch.sin), x)
    assert y.shape == apply(x).shape == x.shape


@pytest.mark.parametrize("make", [make_jvp, make_vjp], ids=["make_jvp", "make_vjp"])
def test_factory_can_be_pickled_after_use(make: Callable[..., Any]) -> None:
    factory, x = make(nn.Linear(4, 4)), torch.randn(5, 4)
    y, apply = _linearize(factory, x)
    copied_y, copied = _linearize(pickle.loads(pickle.dumps(factory)), x)
    torch.testing.assert_close(copied_y, y)
    torch.testing.assert_close(copied(x), apply(x))


@pytest.mark.parametrize("make", [make_jvp, make_vjp], ids=["make_jvp", "make_vjp"])
def test_factory_accepts_several_arguments(make: Callable[..., Any]) -> None:
    r"""The factories follow the signatures of `torch.func.jvp` and `torch.func.vjp`."""
    a, b, u, v = torch.randn(4, 5, 3)

    y, apply = make(torch.mul)(a, b)

    torch.testing.assert_close(y, a * b)
    if make is make_vjp:
        torch.testing.assert_close(apply(u), (b * u, a * u))
        # The result is a tuple, even if there is only one input.
        torch.testing.assert_close(make(torch.square)(a)[1](u), (2 * a * u,))
    else:
        torch.testing.assert_close(apply(u, v), b * u + a * v)


@pytest.mark.parametrize("make", [make_jvp, make_vjp], ids=["make_jvp", "make_vjp"])
def test_factory_rejects_captured_tensor(make: Callable[..., Any]) -> None:
    weight = torch.randn(4, 4)
    factory = make(lambda z: z @ weight)

    with pytest.raises(TypeError, match="neither parameters nor buffers"):
        factory(torch.randn(5, 4))


@pytest.mark.parametrize("make", [make_jvp, make_vjp], ids=["make_jvp", "make_vjp"])
def test_factory_rejects_new_event_shape(make: Callable[..., Any]) -> None:
    factory = make(_residual)
    factory(torch.randn(5, 4))

    with pytest.raises(ValueError, match="event shapes must not change"):
        factory(torch.randn(5, 3))


@pytest.mark.parametrize("make", [make_jvp, make_vjp], ids=["make_jvp", "make_vjp"])
def test_factory_keeps_one_trace_per_dtype(make: Callable[..., Any]) -> None:
    factory = make(torch.sin)
    for dtype in (torch.float32, torch.float64) * 2:
        x = torch.randn(5, 4, dtype=dtype)
        y, apply = _linearize(factory, x)
        torch.testing.assert_close(y, x.sin())
        torch.testing.assert_close(apply(torch.ones_like(x)), x.cos())

    assert len(factory.splits) == 2


@pytest.mark.parametrize("make", [make_jvp, make_vjp], ids=["make_jvp", "make_vjp"])
def test_factory_rejects_wrong_structure(make: Callable[..., Any]) -> None:
    _, apply = make(_unpack(_coupled))(torch.ones(4), torch.ones(4))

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
    [_batched_vjp, _batched_jvp],
    ids=["batched_vjp", "batched_jvp"],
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
        pytest.param(_batched_vjp, id="batched_vjp"),
        pytest.param(_batched_jvp, id="batched_jvp"),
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
        _, apply = _linearize(factory, x)
        g = torch.ones_like(x)
        if not loop:
            return apply(g.expand(8, *x.shape).contiguous())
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
def test_compiled_factory_rejects_new_event_shape(make: Callable[..., Any]) -> None:
    r"""The trace contains the event shape, so dynamic shapes must not reuse it."""
    factory = make(lambda z: z * z.shape[-1])
    torch.compiler.reset()
    compiled = torch.compile(
        lambda x: _linearize(factory, x)[1](x), backend="eager", dynamic=True
    )
    x = torch.ones(5, 4)
    torch.testing.assert_close(compiled(x), 4 * x)

    with pytest.raises(Exception, match="event shapes must not change"):
        compiled(torch.ones(5, 3))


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
    factory = make(_unpack(_coupled))
    x = (torch.randn(3, 4), torch.randn(3, 4))

    def action(x: tuple[Tensor, Tensor]) -> Any:
        _, apply = _linearize(factory, x)
        return apply(x)

    torch.compiler.reset()
    compiled = torch.compile(action, backend="eager", fullgraph=True)

    _, expected = _linearize(make(_unpack(_coupled)), x)
    torch.testing.assert_close(compiled(x), expected(x))


@pytest.mark.parametrize("batch", [(), (3,)], ids=["unbatched", "batched"])
@pytest.mark.parametrize("make", [make_jvp, make_vjp], ids=["make_jvp", "make_vjp"])
def test_factory_supports_scalar_outputs(
    make: Callable[..., Any], batch: tuple[int, ...]
) -> None:
    x = torch.randn(*batch, 4)
    y, apply = _linearize(make(lambda z: z.square().sum(-1)), x)
    torch.testing.assert_close(y, x.square().sum(-1))
    u = torch.randn_like(y if make is make_vjp else x)
    expected = 2 * x * u[..., None] if make is make_vjp else (2 * x * u).sum(-1)
    torch.testing.assert_close(apply(u), expected)


@pytest.mark.parametrize(
    ("shape_a", "shape_b"),
    [
        pytest.param((2, 3, 4), (3, 4), id="suffix"),
        pytest.param((2, 3, 4), (4,), id="unbatched"),
        pytest.param((1, 3, 4), (2, 1, 4), id="mutual"),
    ],
)
@pytest.mark.parametrize("make", [make_jvp, make_vjp], ids=["make_jvp", "make_vjp"])
def test_factory_broadcasts_batch_shapes(
    make: Callable[..., Any],
    shape_a: tuple[int, ...],
    shape_b: tuple[int, ...],
) -> None:
    r"""Broadcast inputs must match the reference on inputs expanded to full shape.

    The tangents of a broadcast input broadcast as well, and its cotangents sum
    over the broadcast dimensions.
    """
    reverse = make is make_vjp
    a, b = torch.randn(shape_a), torch.randn(shape_b)
    batch = torch.broadcast_shapes(shape_a[:-1], shape_b[:-1])
    expanded = (a.expand(*batch, 4), b.expand(*batch, 4))

    y, apply = _linearize(make(_unpack(_coupled)), (a, b))
    expected_y, expected = (_batched_vjp if reverse else _forward_ad)(
        _coupled, expanded
    )
    torch.testing.assert_close(y, expected_y)

    # Align a shape with the batch shape behind the leading direction axis.
    def padded(shape: tuple[int, ...]) -> tuple[int, ...]:
        return (5, *(1,) * (len(batch) + 1 - len(shape)), *shape)

    if reverse:
        directions = (torch.randn(5, *batch, 4), torch.randn(5, *batch, 4))
        da, db = expected(directions)
        expected_action = (
            da.sum_to_size(padded(shape_a)).reshape(5, *shape_a),
            db.sum_to_size(padded(shape_b)).reshape(5, *shape_b),
        )
    else:
        directions = (torch.randn(5, *shape_a), torch.randn(5, *shape_b))
        expected_action = expected((
            directions[0].reshape(padded(shape_a)).expand(5, *batch, 4),
            directions[1].reshape(padded(shape_b)).expand(5, *batch, 4),
        ))
    torch.testing.assert_close(apply(directions), expected_action)


@pytest.mark.parametrize("make", [make_jvp, make_vjp], ids=["make_jvp", "make_vjp"])
def test_factory_rejects_incompatible_batch_shapes(make: Callable[..., Any]) -> None:
    with pytest.raises(RuntimeError, match="broadcastable"):
        make(_unpack(_coupled))(torch.ones(2, 4), torch.ones(3, 4))


def _matvec(state: tuple[Tensor, Tensor]) -> Tensor:
    x, w = state
    return torch.tanh(torch.einsum("...ij,...j->...i", w, x))


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("make", [make_jvp, make_vjp], ids=["make_jvp", "make_vjp"])
def test_factory_per_input_event_ndim(make: Callable[..., Any], compiled: bool) -> None:
    r"""An unbatched weight matrix with `event_ndim=2` is shared by all samples.

    Its cotangent sums over the samples, and under `torch.compile` new batch sizes
    must not recompile.
    """
    reverse = make is make_vjp
    factory = make(_unpack(_matvec), event_ndim=(1, 2))
    w = torch.randn(4, 4)

    def action(x: Tensor, w: Tensor, u: Any) -> Any:
        _, apply = _linearize(factory, (x, w))
        return apply(u)

    torch.compiler.reset()
    counter = CompileCounter()
    impl = (
        torch.compile(action, backend=counter, fullgraph=True, dynamic=True)
        if compiled
        else action
    )

    for batch in ((3,), (5,), (2, 3)):
        x = torch.randn(*batch, 4)
        expanded = (x, w.expand(*batch, 4, 4))
        if reverse:
            u = torch.randn(2, *batch, 4)
            dx, dw = _batched_vjp(_matvec, expanded)[1](u)
            reference = (dx, dw.sum(tuple(range(1, len(batch) + 1))))
        else:
            u = (torch.randn(2, *batch, 4), torch.randn(2, 4, 4))
            reference = _forward_ad(_matvec, expanded)[1]((
                u[0],
                u[1].reshape(2, *(1,) * len(batch), 4, 4).expand(2, *batch, 4, 4),
            ))
        torch.testing.assert_close(impl(x, w, u), reference)

    if compiled:
        # One graph per number of batch dimensions.
        assert counter.frame_count == 2, f"Recompiled: {counter.frame_count=}"


def test_factory_rejects_event_ndim_length() -> None:
    factory = make_vjp(_unpack(_matvec), event_ndim=(1, 2, 1))
    with pytest.raises(ValueError, match="values for event_ndim"):
        factory(torch.ones(3, 4), torch.ones(4, 4))
