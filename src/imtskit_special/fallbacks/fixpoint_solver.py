r"""Fixed point solver with implicit differentiation."""

__all__ = ["FixpointSolver"]

# ruff: file-ignore[SLF001]

from collections.abc import Callable, Iterator, Sequence
from itertools import count
from typing import Any, Concatenate, Final, NamedTuple
from weakref import WeakValueDictionary, ref

import torch
from torch import Tensor, nn
from torch.nn.utils.stateless import _reparametrize_module
from torch.utils._python_dispatch import _disable_current_modes

from imtskit_special.batched import _TracedLinearization, make_vjp

_NAMESPACE: Final[str] = "imtskit_special"
_COUNTER: Final[Iterator[int]] = count()
_SOLVERS: Final[WeakValueDictionary[str, FixpointSolver]] = WeakValueDictionary()
r"""All living solvers by the name of their operator."""
_EXPORTED: Final[set[FixpointSolver]] = set()
r"""Solvers used by exported programs, which only refer to them by name."""


class _UnpackArgs(nn.Module):
    r"""Adapt $f(x, θ)$ to `make_vjp`, which requires a module with a single input."""

    def __init__(self, op: Callable[Concatenate[Tensor, ...], Tensor], /) -> None:
        super().__init__()
        self.op = op
        owner = getattr(op, "__self__", None)
        if isinstance(owner, nn.Module):
            self.owner = owner  # registers the parameters used by a bound method.

    def forward(self, xs: tuple[Tensor, ...], /) -> Tensor:
        return self.op(*xs)


class State(NamedTuple):
    budget: Tensor
    converged: Tensor
    x: Tensor


def _iterate(
    fn: Callable[[Tensor], Tensor],
    /,
    x0: Tensor,
    *,
    maxiter: Tensor,
    atol: Tensor,
    rtol: Tensor,
) -> Tensor:
    r"""Iterate $x ← f(x)$ until the elementwise change is within the tolerance.

    Only the last evaluation of `fn` is differentiable, the iterates before it are treated
    as constants.
    """
    with torch.no_grad():

        def cond_fn(state: State, /) -> Tensor:
            return (state.budget > 0) & ~state.converged

        def body_fn(state: State, /) -> State:
            x = fn(state.x).contiguous()
            residual = (x - state.x).abs()
            converged = (residual <= rtol * x.abs() + atol).all()
            return State(state.budget - 1, converged, x)

        initial_state = State(
            budget=maxiter,
            converged=torch.zeros((), dtype=torch.bool, device=x0.device),
            # Note: The clone is needed in case fn uses x0, which leads to an alias error.
            #   The memory format must match the output of `body_fn`.
            x=x0.clone(memory_format=torch.contiguous_format),
        )
        final_state: State = torch.while_loop(cond_fn, body_fn, (initial_state,))

    # Evaluate `fn` once more with gradient tracking.
    return fn(final_state.x)


class FixpointSolver:
    r"""Solve $x = f(x, θ)$ by fixed point iteration with implicit differentiation.

    The forward pass iterates $x ← f(x, θ)$. For an upstream cotangent $g$, the backward
    pass solves the following equation by the same kind of iteration:

    $$ u = g + (∂f/∂x)ᵀu $$

    and returns the gradients $(∂f/∂θ)ᵀu$ for the extra arguments and for the parameters
    of the module. The starting point `x0` receives no gradient. Both iterations converge
    if $f$ is a contraction in $x$. They stop when the elementwise change is at most
    $\mathrm{atol} + \mathrm{rtol}|x|$, or after `maxiter` steps.

    Both iterations use `torch.while_loop`, so that `torch.compile` captures them. The
    backward iteration evaluates $(∂f/∂x)ᵀu$ with `make_vjp`, which traces `op` once.

    ```python
    class Residual(nn.Module):
        def __init__(self, contraction: nn.Module) -> None:
            super().__init__()
            self.contraction = contraction
            self.solver = FixpointSolver(self.step)

        def step(self, x: Tensor, y: Tensor) -> Tensor:
            return y - self.contraction(x)

        def decode(self, y: Tensor) -> Tensor:
            return self.solver(y, y)
    ```

    Args:
        op: The map $f$: an `nn.Module`, a method bound to one, or a pure function. It
            takes $x$ followed by any number of tensors, and returns a tensor with the
            shape and dtype of $x$. It must act on each sample independently and must not
            modify the parameters or buffers of the module. Tensors must either belong to
            the module or be passed as arguments, `op` must not capture any others.
        event_ndim: The number of trailing dimensions of each input that form one sample:
            one value for all inputs, or one per input, starting with $x$. For example,
            `torch.nn.functional.linear` requires `(1, 2, 1)`. See `make_vjp`.
        maxiter: Maximum number of iterations in both the forward and backward solve.
        atol: Absolute tolerance for convergence.
        rtol: Relative tolerance for convergence.
        name: Name of the custom operator, unique among all living solvers. Only needed
            to load a saved `torch.export` program in another process, where a solver
            with the same name must exist first. If `None`, a name is generated.

    Warning:
        The first differentiable call fixes the event shapes, dtypes and devices, and all
        Python attributes that `op` reads. If such an attribute changes later, then the
        gradients are silently wrong. Store values that change as buffers.

    Note:
        Create solvers outside of `torch.compile`, for example in the `__init__` of the
        module that uses them.

    Note:
        Copied and unpickled solvers register new operators with a generated name.

    Note:
        A solver used by `torch.export` is never freed, since the exported program only
        refers to it by name.

    Note:
        Second derivatives are not supported.
    """

    op: Callable[Concatenate[Tensor, ...], Tensor]
    event_ndim: int | tuple[int, ...]
    maxiter: int
    atol: float
    rtol: float

    def __init__(
        self,
        op: Callable[Concatenate[Tensor, ...], Tensor],
        /,
        *,
        event_ndim: int | Sequence[int] = 1,
        maxiter: int = 256,
        atol: float = 1e-6,
        rtol: float = 1e-6,
        name: str | None = None,
    ) -> None:
        if maxiter <= 0:
            raise ValueError(f"maxiter must be a positive integer, got {maxiter=}")
        if atol < 0 or rtol < 0:
            raise ValueError(f"Tolerances must be non-negative, got {atol=}, {rtol=}")
        self.op = op
        self.event_ndim = (
            event_ndim if isinstance(event_ndim, int) else tuple(event_ndim)
        )
        self.maxiter = maxiter
        self.atol = atol
        self.rtol = rtol
        self._register(name)

    def __getstate__(self) -> dict[str, Any]:
        # The operator and trace belong to this instance, so copies must create their own.
        keys = ("op", "event_ndim", "maxiter", "atol", "rtol")
        return {key: getattr(self, key) for key in keys}

    def __setstate__(self, state: dict[str, Any], /) -> None:
        self.__dict__.update(state)
        self._register(None)

    def __call__(self, x0: Tensor, /, *args: Tensor) -> Tensor:
        r"""Return the fixed point of $x ↦ f(x, θ)$, starting from `x0`."""
        # Note: `torch.while_loop` cannot capture numbers that are symbolic when compiling.
        maxiter = torch.as_tensor(self.maxiter, dtype=torch.int32, device=x0.device)
        atol = torch.as_tensor(self.atol, dtype=x0.dtype, device=x0.device)
        rtol = torch.as_tensor(self.rtol, dtype=x0.dtype, device=x0.device)
        x = _iterate(
            lambda x: self.op(x, *args),
            x0=x0.detach(),
            maxiter=maxiter,
            atol=atol,
            rtol=rtol,
        )
        if not x.requires_grad:
            return x

        # Note: Copy x, since the caller may modify the returned tensor in-place.
        x_star = x.detach().clone(memory_format=torch.contiguous_format)
        tensors = (x_star, *(t.detach().contiguous() for t in args))
        if torch.compiler.is_exporting():
            # `torch.export` discards hooks, but keeps custom operators.
            module = self._module
            state = [t.detach() for t in (*module.parameters(), *module.buffers())]
            return self._implicit_op(x, list(tensors), state, maxiter, atol, rtol)

        # Trace before the backward pass, which compilers run on fake tensors.
        self._vjp.ensure_traced(*tensors, is_tuple=True)
        # Note: The compiler must see the loop directly. If it runs in the backward of an
        #   operator, `torch.while_loop` starts a nested compilation, which does not support
        #   dynamic shapes and can deadlock on CUDA.
        # Note: The cotangent is `None` if no gradient reaches the solution.
        x.register_hook(
            lambda g: self._solve_backward(
                g, tensors, maxiter=maxiter, atol=atol, rtol=rtol
            )
        )
        return x

    def _register(self, name: str | None, /) -> None:
        r"""Create the VJP, and the operator that solves for $u$ in exported programs."""
        name = f"fixpoint_solver_{next(_COUNTER)}" if name is None else name
        if name in _SOLVERS:
            raise ValueError(f"A solver with {name=} already exists.")
        self._module = _UnpackArgs(self.op)
        vjp = make_vjp(self._module, event_ndim=self.event_ndim)
        assert isinstance(vjp, _TracedLinearization)
        self._vjp = vjp

        # PyTorch never frees the functions of an operator, so they must not own the solver.
        self_ref = ref(self)

        def get_solver() -> FixpointSolver:
            solver = self_ref()
            if solver is None:
                raise RuntimeError(f"The FixpointSolver {name!r} no longer exists.")
            return solver

        def identity(
            x: Tensor,
            tensors: list[Tensor],  # noqa: ARG001
            state: list[Tensor],  # noqa: ARG001
            maxiter: Tensor,  # noqa: ARG001
            atol: Tensor,  # noqa: ARG001
            rtol: Tensor,  # noqa: ARG001
        ) -> Tensor:
            return x.clone()  # the output must not alias an input.

        def meta(x: Tensor, *_: Any) -> Tensor:
            if torch.compiler.is_exporting():
                _EXPORTED.add(get_solver())
            return torch.empty_like(x)

        def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Tensor) -> None:  # noqa: ARG001
            _, tensors, state, *options = inputs
            ctx.sizes = (len(tensors), len(state))
            ctx.save_for_backward(*options, *tensors, *state)

        def backward(ctx: Any, g: Tensor) -> tuple[Any, ...]:
            maxiter, atol, rtol, *saved = ctx.saved_tensors
            m, n = ctx.sizes
            solver = get_solver()
            tensors = tuple(saved[:m])
            with _disable_current_modes():
                solver._vjp.ensure_traced(*tensors, is_tuple=True)

            # Use the given state, since exported programs own copies of the parameters.
            module = solver._module
            names = [
                name
                for name, _ in (*module.named_parameters(), *module.named_buffers())
            ]
            state = dict(zip(names, saved[m:], strict=True))
            with _reparametrize_module(module, state, tie_weights=True):
                u = solver._solve_backward(
                    g, tensors, maxiter=maxiter, atol=atol, rtol=rtol
                )
            return u, [None] * m, [None] * n, None, None, None

        implicit_def = torch.library.custom_op(
            f"{_NAMESPACE}::{name}", identity, mutates_args=()
        )
        implicit_def.register_fake(meta)
        implicit_def.register_autograd(backward, setup_context=setup_context)
        self._implicit_op = implicit_def._opoverload
        _SOLVERS[name] = self

    def _solve_backward(
        self,
        g: Tensor | None,
        tensors: tuple[Tensor, ...],
        /,
        *,
        maxiter: Tensor,
        atol: Tensor,
        rtol: Tensor,
    ) -> Tensor | None:
        r"""Solve $u = g + (∂f/∂x)ᵀu$ by fixed point iteration."""
        if g is None:
            return None
        if torch.is_grad_enabled() and not torch.compiler.is_compiling():
            raise NotImplementedError("FixpointSolver has no second derivatives.")
        with torch.no_grad():
            _, vjp_fn = self._vjp(tensors)
            return _iterate(
                lambda u: g + vjp_fn(u)[0],
                x0=g,
                maxiter=maxiter,
                atol=atol,
                rtol=rtol,
            )
