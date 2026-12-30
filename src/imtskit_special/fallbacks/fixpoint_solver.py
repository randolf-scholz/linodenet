r"""Fixed point solver with implicit differentiation."""

__all__ = ["FixpointSolver", "fixpoint_solve", "FixpointSolution"]

import warnings
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Concatenate, Final, NamedTuple

import torch
from torch import Tensor, nn

from imtskit_special.batched import Lambda, make_vjp

from ._export import _exportable

type Operator = Callable[Concatenate[Tensor, ...], Tensor]

_DEFAULT_MAXITER: Final[int] = 256


class FixpointSolution(NamedTuple):
    r"""Fixed point solution with diagnostic information.

    Attributes:
        x: The solution, the only differentiable field.
        residual: The elementwise change $|f(x) - x|$ in the last evaluation.
        converged: Whether the iteration stopped within the tolerance and all
            elements are finite.
        steps: The number of iterations.
        maxiter: The maximum number of iterations.
        atol: The absolute tolerance.
        rtol: The relative tolerance.
    """

    x: Tensor  # Float[...]
    residual: Tensor  # Float[...]
    converged: Tensor  # Bool[]
    steps: Tensor  # Integer[]

    maxiter: Tensor  # Integer[]
    atol: Tensor  # Float[]
    rtol: Tensor  # Float[]

    def diagnose(self, name: str, /) -> None:
        r"""Warn if the solve called `name` did not converge.

        Does nothing in compiled code, since reading the result waits for the GPU.
        """
        # Note: Tracing without Dynamo uses subclasses of `Tensor`, which have no values.
        if torch.compiler.is_compiling() or type(self.converged) is not Tensor:
            return
        if self.converged:
            return
        warnings.warn(
            f"The {name} did not converge after {int(self.steps)} steps"
            f" (maxiter={int(self.maxiter)}): The largest residual is"
            f" {self.residual.max().item():.2e} (atol={self.atol.item():.2e},"
            f" rtol={self.rtol.item():.2e}), and {int((~self.x.isfinite()).sum())}"
            f" elements are not finite.",
            RuntimeWarning,
            stacklevel=2,
        )


class State(NamedTuple):
    r"""The loop state of `_iterate` and `_iterate_python`.

    Attributes:
        budget: The number of remaining iterations.
        converged: Whether the last iteration reached the tolerance.
        x: The current iterate.
    """

    budget: Tensor  # Integer[]
    converged: Tensor  # Bool[]
    x: Tensor  # Float[...]


def _iterate(
    fn: Callable[[Tensor], Tensor],
    /,
    x0: Tensor,
    *,
    maxiter: Tensor,
    atol: Tensor,
    rtol: Tensor,
) -> FixpointSolution:
    r"""Iterate $x ← f(x)$ until the elementwise change is within the tolerance.

    Only the last evaluation of `fn` is differentiable, the iterates before it are treated
    as constants.
    """
    with torch.no_grad():
        # Note: The clone is needed in case fn uses x0, which leads to an alias error.
        #   The memory format must match the output of `body_fn`.
        x0 = x0.clone(memory_format=torch.contiguous_format)
        converged0 = torch.zeros((), dtype=torch.bool, device=x0.device)

        def cond_fn(state: State, /) -> Tensor:
            return (state.budget > 0) & ~state.converged

        def body_fn(state: State, /) -> State:
            x = fn(state.x).contiguous()
            residual = (x - state.x).abs()
            # Note: Unlike `(residual <= tolerance).all()`, this stops for NaN and inf.
            converged = ~(residual > rtol * x.abs() + atol).any()
            return State(state.budget - 1, converged, x)

        initial_state = State(budget=maxiter, converged=converged0, x=x0)
        final_state: State = torch.while_loop(cond_fn, body_fn, (initial_state,))

    # Evaluate `fn` once more with gradient tracking.
    x_star = fn(final_state.x)
    return FixpointSolution(
        x=x_star,
        residual=(x_star.detach() - final_state.x).abs(),
        converged=final_state.converged & x_star.detach().isfinite().all(),
        steps=maxiter - final_state.budget,
        maxiter=maxiter,
        atol=atol,
        rtol=rtol,
    )


def _python_while_loop(
    cond_fn: Callable[[State], Tensor | bool],
    body_fn: Callable[[State], State],
    state: State,
    /,
) -> State:
    while cond_fn(state):
        state = body_fn(state)
    return state


def _iterate_python(
    fn: Callable[[Tensor], Tensor],
    /,
    x0: Tensor,
    *,
    maxiter: Tensor,
    atol: Tensor,
    rtol: Tensor,
) -> FixpointSolution:
    r"""Like `_iterate`, but with a Python loop, so `fn` can use `torch.autograd.grad`."""
    with torch.no_grad():
        converged0 = torch.zeros((), dtype=torch.bool, device=x0.device)

        def cond_fn(state: State, /) -> Tensor:
            return (state.budget > 0) & ~state.converged

        def body_fn(state: State, /) -> State:
            x = fn(state.x)
            residual = (x - state.x).abs()
            # Note: Unlike `(residual <= tolerance).all()`, this stops for NaN and inf.
            converged = ~(residual > rtol * x.abs() + atol).any()
            return State(state.budget - 1, converged, x)

        initial_state = State(budget=maxiter, converged=converged0, x=x0)
        final_state = _python_while_loop(cond_fn, body_fn, initial_state)

    # Evaluate `fn` once more with gradient tracking.
    x_star = fn(final_state.x)
    return FixpointSolution(
        x=x_star,
        residual=(x_star.detach() - final_state.x).abs(),
        converged=final_state.converged & x_star.detach().isfinite().all(),
        steps=maxiter - final_state.budget,
        maxiter=maxiter,
        atol=atol,
        rtol=rtol,
    )


def _solve_meta(x0: Tensor, *_: Tensor) -> Tensor:
    return torch.empty_like(x0)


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
    `maxiter` steps. Elements that become NaN or infinite do not
    delay this. In eager mode, a `RuntimeWarning` reports solves that did not converge.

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

    On CUDA, `cudagraphs` is the preferred backend, since it runs both iterations entirely
    on the GPU. Eager mode and the default backend synchronize in every iteration to check
    for convergence.

    ```python
    decode = torch.compile(model.decode, backend="cudagraphs", dynamic=False)
    ```

    - Use `dynamic=False`, which records one graph per input shape. The backend does not
      support dynamic shapes, and fails when the batch size changes. After 8 shapes,
      PyTorch silently falls back to eager mode, unless `torch.compile` is called with
      `fullgraph=True`, which raises an error instead. To support more shapes, increase
      `torch._dynamo.config.recompile_limit`.
    - The next call overwrites the outputs and gradients of the previous one. Clone those
      that are needed for longer, and reset gradients to `None` in each step.
    - PyTorch raises an error if the first steps drop the solution before the backward
      pass, but a later one keeps it.
    - `mode="reduce-overhead"`, which combines CUDA graphs with the default backend, fails
      with PyTorch 2.16.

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
        The first differentiable call fixes the event shapes, and the first one for each
        combination of dtypes and devices fixes the `train()` or `eval()` mode and all
        Python attributes that `op` reads. If they change later, then the gradients are
        silently wrong. Store values that change as buffers.

    Note:
        Create solvers outside of `torch.compile`, for example in the `__init__` of the
        module that uses them.

    Note:
        A solver used by `torch.export` is never freed. The exported program can only be
        used in the same process, saving it and loading it elsewhere is not supported.
        To use an exported program with `torch.compile`, call the solver or run a backward
        pass once before compiling, since `op` cannot be traced during compilation.

    Note:
        Second derivatives are not supported.
    """

    op: Lambda[Concatenate[Tensor, ...], Tensor]
    event_ndim: int | tuple[int, ...]
    maxiter: int
    atol: float
    rtol: float

    def __init__(
        self,
        op: Operator,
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
        self.event_ndim = (
            event_ndim if isinstance(event_ndim, int) else tuple(event_ndim)
        )
        self.maxiter = maxiter
        self.atol = atol
        self.rtol = rtol
        self.op = Lambda(op)
        self.vjp = make_vjp(self.op, event_ndim=self.event_ndim)

        del maxiter, atol, rtol, op

        class Solver(torch.autograd.Function):
            r"""Maps `(x0, maxiter, atol, rtol, *params, *args)` to the fixed point."""

            @staticmethod
            def evaluate(
                x: Tensor, params: dict[str, Tensor], args: Iterable[Tensor]
            ) -> Tensor:
                r"""Evaluate `op` with the given parameters instead of the module's own."""
                with self.op.reparametrize(params):
                    return self.op(x, *args)

            @staticmethod
            def forward(
                x0: Tensor,
                maxiter_t: Tensor,
                atol_t: Tensor,
                rtol_t: Tensor,
                *inputs: Tensor,  # params+args
            ) -> Tensor:
                # Note: Exported programs own copies of the parameters, so `op` must use
                #   the given ones instead of those of the module.
                n = len(self.op.params)
                params = dict(zip(self.op.params, inputs[:n], strict=True))
                args = inputs[n:]
                solution = _iterate(
                    lambda x: Solver.evaluate(x, params, args),
                    x0=x0,
                    maxiter=maxiter_t,
                    atol=atol_t,
                    rtol=rtol_t,
                )
                solution.diagnose("forward solve")
                return solution.x

            @staticmethod
            def setup_context(ctx, inputs: tuple[Tensor, ...], output: Tensor) -> None:
                ctx.save_for_backward(output, *inputs[1:])

            @staticmethod
            def backward(ctx: Any, *outer: Tensor) -> tuple[Tensor | None, ...]:
                if torch.is_grad_enabled() and not torch.compiler.is_compiling():
                    raise NotImplementedError(
                        "FixpointSolver has no second derivatives."
                    )

                x_star, maxiter_t, atol_t, rtol_t, *inputs = ctx.saved_tensors
                [grad] = outer

                n = len(self.op.params)
                params = dict(zip(self.op.params, inputs[:n], strict=True))
                args = inputs[n:]

                # Note: Only matters for second derivatives with compiled autograd, which skip the
                #   check above. Without it, they would be silently wrong instead of raising an error.
                with torch.no_grad():
                    with self.op.reparametrize(params):
                        # Note: The copies are needed, since `vjp_fn` can save its inputs, and
                        #   `torch.while_loop` rejects captured tensors that share memory.
                        primals = tuple(t.clone() for t in (x_star, *args))
                        _, vjp_fn = self.vjp(*primals)

                    # Solve u = g + (∂f/∂x)ᵀu.
                    solution = _iterate(
                        lambda u: grad + vjp_fn(u)[0],
                        x0=grad,
                        maxiter=maxiter_t,
                        atol=atol_t,
                        rtol=rtol_t,
                    )
                    solution.diagnose("backward solve")

                    # Compute (∂f/∂z)ᵀu and (∂f/∂θ)ᵀu for all inputs that require gradients.
                    needs_grad = ctx.needs_input_grad[4:]
                    active_params = {
                        name: t
                        for i, (name, t) in enumerate(params.items())
                        if needs_grad[i]
                    }
                    active_args = {
                        i: t for i, t in enumerate(args) if needs_grad[n + i]
                    }

                    # Note: Do not reuse the name `vjp_fn`, the lambda above captures it.
                    _, pullback, *_ = torch.func.vjp(
                        lambda θ, z: Solver.evaluate(
                            x_star,
                            params | θ,
                            (dict(enumerate(args)) | z).values(),
                        ),
                        active_params,
                        active_args,
                    )
                    grad_params, grad_args = pullback(solution.x)

                return (
                    *(None, None, None, None),
                    *(grad_params.get(name) for name in params),
                    *(grad_args.get(i) for i in range(len(args))),
                )

        self._solver_autograd_fn = Solver
        self.solve: Operator = _exportable(Solver, _solve_meta)

    def __call__(self, x0: Tensor, /, *args: Tensor) -> Tensor:
        r"""Return the fixed point of $x ↦ f_θ(x, z)$, where $z$ is `args`, starting from `x0`."""
        x0 = x0.detach()

        if torch.is_grad_enabled() and not torch.compiler.is_exporting():
            # Raise early if `op` captures tensors, which would not receive gradients. The
            # backward pass also checks this, but does not run if no input requires gradients.
            # Note: Exported programs trace in the first backward pass instead, since the
            #   parameters are fake tensors during the export.
            self.vjp.ensure_traced(x0, *(t.detach() for t in args))

        # Note: `torch.while_loop` cannot capture numbers that are symbolic when compiling.
        return self.solve(
            x0,
            torch.as_tensor(self.maxiter, dtype=torch.int32, device=x0.device),
            torch.as_tensor(self.atol, dtype=x0.dtype, device=x0.device),
            torch.as_tensor(self.rtol, dtype=x0.dtype, device=x0.device),
            *self.op.params.values(),
            *args,
        )

    def __getstate__(self) -> dict[str, Any]:
        # `Solver` and the trace belong to this instance, so copies must create their own.
        keys = ("op", "event_ndim", "maxiter", "atol", "rtol")
        return {key: getattr(self, key) for key in keys}

    def __setstate__(self, state: dict[str, Any], /) -> None:
        self.__init__(state.pop("op"), **state)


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
    Elements that become NaN or infinite do not
    delay this. In eager mode, a `RuntimeWarning` reports solves that did not converge.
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

    # Note: The last evaluation of fn picks up gradients from args and parameters.
    solution = _iterate(
        lambda x: fn(x, *args),
        x0,
        maxiter=t_maxiter,
        atol=t_atol,
        rtol=t_rtol,
    )
    solution.diagnose("forward solve")
    x_star = solution.x

    # FIXME: raises NotImplementedError in torch.compile
    # x_star, vjp_fn, *_ = torch.func.vjp(
    #     lambda z: fn(z, *args),
    #     x_star.clone().detach().requires_grad_(True),
    # )

    if not x_star.requires_grad:
        return x_star

    # Note: The hook must not refer to x_star, which would create a reference cycle.
    x_ref = x_star.detach().clone()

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
            z0 = x_ref.clone().requires_grad_(True)
            f0 = fn(z0, *args)
            vjp_fn = lambda u: torch.autograd.grad(f0, z0, u, retain_graph=True)

        # SEC: solve u = g + (∂f/∂x)ᵀu by fixed point iteration
        # FIXME: https://github.com/pytorch/pytorch/issues/203927
        #  vjp_fn doesn't compose with while_loop when compiling.
        #  raises UncapturedHigherOrderOpError
        sol = _iterate_python(
            lambda u: g + vjp_fn(u)[0],
            g,
            maxiter=t_maxiter,
            atol=t_atol,
            rtol=t_rtol,
        )
        sol.diagnose("backward solve")
        return sol.x

    # SEC: return ∂y/∂x = (∂f/∂θ)ᵀu⁎
    x_star.register_hook(backward_hook)
    return x_star
