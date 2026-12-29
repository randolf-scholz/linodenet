r"""Fixed point iteration with implicit differentiation."""

__all__ = [
    "FixpointSolution",
    "fixpoint_solve",
]

from collections.abc import Callable
from typing import Concatenate, Final, NamedTuple

import torch
from torch import Tensor, nn

_DEFAULT_MAXITER: Final[int] = 256


class FixpointSolution(NamedTuple):
    r"""Fixed point solution."""

    x: Tensor
    residual: Tensor
    budget: int

    maxiter: int
    atol: float
    rtol: float


class _LoopState(NamedTuple):
    r"""Loop state for forward fixed-point iteration."""

    x: Tensor
    residual: Tensor
    budget: Tensor


def _python_while_loop(
    cond_fn: Callable[[_LoopState], Tensor | bool],
    body_fn: Callable[[_LoopState], _LoopState],
    state: _LoopState,
    /,
) -> _LoopState:
    while cond_fn(state):
        state = body_fn(state)
    return state


@torch.no_grad()
def _fixpoint_solve_impl(
    fn: Callable[[Tensor], Tensor],
    x0: Tensor,
    /,
    maxiter: Tensor,
    atol: Tensor,
    rtol: Tensor,
) -> _LoopState:
    def cond_fn(state: _LoopState, /) -> Tensor:
        x, residual, budget = state
        tolerance = rtol * x.abs() + atol
        return (budget > 0) & (residual > tolerance).any()

    def body_fn(state: _LoopState, /) -> _LoopState:
        x_prev, _, budget = state
        x = fn(x_prev)
        r = (x - x_prev).abs()
        return _LoopState(x, r, budget - 1)

    r0 = torch.full_like(x0, torch.inf)
    # Note: x0.clone() needed in case fn uses x0 which leads to alias error.
    initial_state = _LoopState(x0.clone(), r0, maxiter)

    return torch.while_loop(cond_fn, body_fn, (initial_state,))


@torch.no_grad()
def _fallback_solve_impl(
    fn: Callable[[Tensor], Tensor],
    x0: Tensor,
    /,
    *,
    maxiter: Tensor,
    atol: Tensor,
    rtol: Tensor,
) -> _LoopState:
    def cond_fn(state: _LoopState, /) -> Tensor:
        x, residual, budget = state
        tolerance = rtol * x.abs() + atol
        return (budget > 0) & (residual > tolerance).any()

    def body_fn(state: _LoopState, /) -> _LoopState:
        x_prev, _, budget = state
        x = fn(x_prev)
        r = (x - x_prev).abs()
        return _LoopState(x, r, budget - 1)

    r0 = torch.full_like(x0, torch.inf)
    initial_state = _LoopState(x0, r0, maxiter)
    final_state: _LoopState = _python_while_loop(
        cond_fn,
        body_fn,
        initial_state,
    )
    return final_state


def fixpoint_solve(
    fn: Callable[Concatenate[Tensor, ...], Tensor] | nn.Module,
    x0: Tensor,
    *,
    args: tuple[Tensor, ...] = (),
    maxiter: int = _DEFAULT_MAXITER,
    atol: float = 1e-6,
    rtol: float = 1e-6,
) -> Tensor:
    r"""Solve `x = fn(x, *args)` by fixed point iteration.

    Convergence requires suitable conditions on `fn`, such as contraction.
    The forward iteration stops when the elementwise change is at most
    $\mathrm{atol} + \mathrm{rtol}|x|$, or the iteration budget is exhausted.
    The returned value includes one additional evaluation of `fn` so that
    gradients reach tensor arguments and module parameters. A backward hook
    applies implicit differentiation at the approximate fixed point.

    Args:
        fn: Mapping defining the fixed point equation $x = f(x, θ)$.
            The callable must accept $x$ as its first argument,
            and any additional tensor parameters afterwards.
        x0: Starting point of the iteration.
        args: Tensor parameters passed through to `fn`.
        maxiter: Maximum number of fixed point iterations used in both forward
            and backward solves.
        atol: Absolute tolerance for convergence.
        rtol: Relative tolerance for convergence.

    Note:
        This is a general implementation for eager mode: `fn` can capture any tensors and
        its samples can interact. The backward solve is a Python loop, which cannot be
        compiled, and `torch.export` silently drops it. Use `FixpointSolver` for these.

    Warning:
        The backward pass evaluates `fn` again. If tensors that `fn` uses are modified in
        place before, then the gradients are silently wrong.

    Note:
        Second derivatives are not supported.
    """
    t_maxiter = torch.as_tensor(maxiter, dtype=torch.int32, device=x0.device)
    t_atol = torch.as_tensor(atol, dtype=x0.dtype, device=x0.device)
    t_rtol = torch.as_tensor(rtol, dtype=x0.dtype, device=x0.device)

    sol = _fixpoint_solve_impl(
        lambda z: fn(z, *args),
        x0,
        maxiter=t_maxiter,
        atol=t_atol,
        rtol=t_rtol,
    )

    # Note: sol.x has no gradients, add one more pass through fn,
    #   to pick up gradients from parameters if fn is a nn.Module
    x_star = fn(sol.x, *args)

    # FIXME: raises NotImplementedError in torch.compile
    # x_star, vjp_fn, *_ = torch.func.vjp(
    #     lambda z: fn(z, *args),
    #     sol.x.clone().detach().requires_grad_(True),
    # )

    if not x_star.requires_grad:
        return x_star

    def backward_hook(g: Tensor | None, /) -> Tensor | None:
        if g is None:
            return None
        if torch.is_grad_enabled():
            # Note: The iteration below is not differentiable, so second derivatives
            #   would be silently wrong.
            raise NotImplementedError("fixpoint_solve has no second derivatives.")

        with torch.enable_grad():
            # FIXME: https://github.com/pytorch/pytorch/issues/179510
            #  cant use torch.func.vjp due to torch.compile bug.
            # we also need ∂f/∂x for the backward pass
            z0 = sol.x.clone().detach().requires_grad_(True)
            f0 = fn(z0, *args)
            vjp_fn = lambda u: torch.autograd.grad(f0, z0, u, retain_graph=True)

        # SEC: solve u = g + (∂f/∂x)ᵀu by fixed point iteration
        # FIXME: vjp_fn doesn't compose with while_loop when compiling.
        #  raises UncapturedHigherOrderOpError
        return _fallback_solve_impl(
            lambda u: g + vjp_fn(u)[0],
            g,
            maxiter=t_maxiter,
            atol=t_atol,
            rtol=t_rtol,
        ).x

    # SEC: return ∂y/∂x = (∂f/∂θ)ᵀu⁎
    x_star.register_hook(backward_hook)
    return x_star
