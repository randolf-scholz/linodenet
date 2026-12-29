r"""Fixed point solver with implicit differentiation."""

__all__ = ["FixpointSolver"]

from collections.abc import Callable, Sequence
from typing import Any, Concatenate, NamedTuple

import torch
from torch import Tensor, nn
from torch.nn.utils.stateless import _reparametrize_module

from imtskit_special.batched import _TracedLinearization, make_vjp


class _UnpackArgs(nn.Module):
    r"""Adapt $f(x, z)$ to `make_vjp`, which requires a module with a single input."""

    def __init__(self, op: Callable[Concatenate[Tensor, ...], Tensor], /) -> None:
        super().__init__()
        self.op = op
        owner = getattr(op, "__self__", None)
        if isinstance(owner, nn.Module):
            self.owner = owner  # registers the parameters used by a bound method.

    def forward(self, inputs: tuple[Tensor, ...], /) -> Tensor:
        x, *args = inputs
        return self.op(x, *args)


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
    r"""Solve $x = f_θ(x, z)$ by fixed point iteration with implicit differentiation.

    There are three kinds of variables:

    - $x$: The tensor that is iterated. The caller provides the initial guess `x0`.
    - $z$: Any number of additional tensors `args`, which the caller provides as well.
    - $θ$: The parameters and buffers `params` of the module that `op` belongs to. The
      module is captured by `__init__`, and each call uses its current parameters.

    The forward pass iterates $x ← f_θ(x, z)$. For an upstream cotangent $g$, the backward
    pass solves the following equation by the same kind of iteration:

    $$ u = g + (∂f/∂x)ᵀu $$

    and returns the gradients $(∂f/∂z)ᵀu$ and $(∂f/∂θ)ᵀu$. The initial guess `x0` receives
    no gradient. Both iterations converge if $f$ is a contraction in $x$. They stop when
    the elementwise change is at most $\mathrm{atol} + \mathrm{rtol}|x|$, or after
    `maxiter` steps.

    Both iterations use `torch.while_loop`, so that `torch.compile` captures them. The
    backward iteration evaluates $(∂f/∂x)ᵀu$ with `make_vjp`, which traces `op` once.

    ```python
    class Residual(nn.Module):
        def __init__(self, contraction: nn.Module) -> None:
            super().__init__()
            self.contraction = contraction
            self.solver = FixpointSolver(self.step)

        def step(self, x: Tensor, z: Tensor) -> Tensor:
            return z - self.contraction(x)

        def decode(self, y: Tensor) -> Tensor:
            return self.solver(y, y)  # x0 = y, z = y
    ```

    Args:
        op: The map $f_θ$: an `nn.Module`, a method bound to one, or a pure function. It
            is called as `op(x, *args)` and returns a tensor with the shape and dtype of
            $x$. It must act on each sample independently and must not
            modify the parameters or buffers of the module. Tensors must either belong to
            the module or be passed as arguments, `op` must not capture any others.
        event_ndim: The number of trailing dimensions of each input that form one sample:
            one value for all inputs, or one per input, starting with $x$. For example,
            `torch.nn.functional.linear` requires `(1, 2, 1)`. See `make_vjp`.
        maxiter: Maximum number of iterations in both the forward and backward solve.
        atol: Absolute tolerance for convergence.
        rtol: Relative tolerance for convergence.

    Warning:
        The first differentiable call fixes the event shapes, dtypes and devices, and all
        Python attributes that `op` reads. If such an attribute changes later, then the
        gradients are silently wrong. Store values that change as buffers.

    Note:
        Create solvers outside of `torch.compile`, for example in the `__init__` of the
        module that uses them.

    Note:
        Programs exported with `torch.export` only support the forward pass, since
        `torch.export` discards the backward of a `torch.autograd.Function`.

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
        self.module = _UnpackArgs(op)
        self.vjp: _TracedLinearization = make_vjp(
            self.module, event_ndim=self.event_ndim
        )
        del maxiter, atol, rtol, op

        class Solve(torch.autograd.Function):
            r"""Maps `(x0, maxiter, atol, rtol, *args, *params)` to the fixed point."""

            @staticmethod
            def forward(
                ctx: Any,
                x0: Tensor,
                maxiter_t: Tensor,
                atol_t: Tensor,
                rtol_t: Tensor,
                *inputs: Tensor,  # args+params
            ) -> Tensor:
                # `params` are only passed to receive gradients, `op` reads them directly.
                args = inputs[: len(inputs) - len(self.vjp.state_dict)]
                with torch.no_grad():
                    x_star = _iterate(
                        lambda x: self.op(x, *args),
                        x0=x0,
                        maxiter=maxiter_t,
                        atol=atol_t,
                        rtol=rtol_t,
                    )
                ctx.save_for_backward(x_star, maxiter_t, atol_t, rtol_t, *inputs)
                return x_star

            @staticmethod
            def backward(ctx: Any, *outer: Tensor) -> tuple[Tensor | None, ...]:
                if torch.is_grad_enabled() and not torch.compiler.is_compiling():
                    raise NotImplementedError(
                        "FixpointSolver has no second derivatives."
                    )

                x_star, maxiter_t, atol_t, rtol_t, *inputs = ctx.saved_tensors
                [grad] = outer

                names = list(self.vjp.state_dict)
                num_args = len(inputs) - len(names)
                args = inputs[:num_args]
                params = dict(zip(names, inputs[num_args:], strict=True))

                with torch.no_grad():
                    # Solve u = g + (∂f/∂x)ᵀu.
                    # Note: `torch.while_loop` rejects captured tensors that share memory.
                    primals = tuple(
                        t.clone(memory_format=torch.contiguous_format)
                        for t in (x_star, *args)
                    )
                    params_copy = {name: t.clone() for name, t in params.items()}

                    with _reparametrize_module(
                        self.module, params_copy, tie_weights=True
                    ):
                        _, vjp_fn = self.vjp(primals)

                    u_star = _iterate(
                        lambda u: grad + vjp_fn(u)[0],
                        x0=grad,
                        maxiter=maxiter_t,
                        atol=atol_t,
                        rtol=rtol_t,
                    )

                    # Compute (∂f/∂z)ᵀu and (∂f/∂θ)ᵀu for all inputs that require gradients.
                    needs_grad = ctx.needs_input_grad[4:]

                    def partial(*active: Tensor) -> Tensor:
                        it = iter(active)
                        full = [
                            next(it) if needed else t
                            for t, needed in zip(inputs, needs_grad, strict=True)
                        ]
                        args = full[:num_args]
                        params = dict(zip(names, full[num_args:], strict=True))
                        # Note: Call `op` through the module. Otherwise, Dynamo can miss
                        #   the replaced parameters, which yields zero gradients.
                        return torch.func.functional_call(
                            self.module,
                            params,
                            ((x_star, *args),),
                            tie_weights=True,
                        )

                    active = (
                        t
                        for t, needed in zip(inputs, needs_grad, strict=True)
                        if needed
                    )

                    _, vjp_fn, *_ = torch.func.vjp(partial, *active)
                    grads = iter(vjp_fn(u_star))

                return (
                    *(None, None, None, None),
                    *(next(grads) if needed else None for needed in needs_grad),
                )

        self._solve = Solve.apply

    def __call__(self, x0: Tensor, /, *args: Tensor) -> Tensor:
        r"""Return the fixed point of $x ↦ f_θ(x, z)$, where $z$ is `args`, starting from `x0`."""
        x0 = x0.detach()

        if torch.is_grad_enabled():
            # Trace before the backward pass, which compilers run on fake tensors. This
            # also raises if `op` captures tensors, which would not receive gradients.
            tensors = (t.detach().contiguous() for t in (x0, *args))
            self.vjp.ensure_traced(*tensors, is_tuple=True)

        params = self.vjp.state_dict

        # Note: `torch.while_loop` cannot capture numbers that are symbolic when compiling.
        return self._solve(
            x0,
            torch.as_tensor(self.maxiter, dtype=torch.int32, device=x0.device),
            torch.as_tensor(self.atol, dtype=x0.dtype, device=x0.device),
            torch.as_tensor(self.rtol, dtype=x0.dtype, device=x0.device),
            *args,
            *params.values(),
        )

    def __getstate__(self) -> dict[str, Any]:
        # `Solve` and the trace belong to this instance, so copies must create their own.
        keys = ("op", "event_ndim", "maxiter", "atol", "rtol")
        return {key: getattr(self, key) for key in keys}

    def __setstate__(self, state: dict[str, Any], /) -> None:
        self.__init__(state.pop("op"), **state)
