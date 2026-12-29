r"""Test linear flows and compare linear ODE solutions with SciPy."""

import datetime as dt
import logging
import random
import subprocess
from math import e
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from scipy.integrate import solve_ivp
from tqdm.autonotebook import trange

from imtskit.domains.matrix_tests import is_skew_symmetric
from imtskit.initializations import SkewSymmetric
from imtskit.state_propagation import LinearFlow, LinearGaussianFlow, linear_flow
from imtskit_special import scaled_norm
from tests.testing import DEVICES, DTYPES, PROJECT, visualize_distribution
from torch_parametrize import is_parametrized

RESULT_DIR = PROJECT.RESULTS_DIR[__file__]
logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("PIL").setLevel(logging.WARNING)


def test_linear_flow_registers_kernel_parametrization() -> None:
    flow = LinearFlow(
        4,
        kernel_initialization=torch.randn(4, 4),
        kernel_parametrization="skew-symmetric",
    )

    assert is_parametrized(flow, "weight")
    assert is_skew_symmetric(flow.weight).item() is True


def test_linear_flow_tensor_kernel_initialization_uses_constant() -> None:
    weight = torch.randn(4, 4)

    flow = LinearFlow(4, kernel_initialization=weight)

    assert torch.equal(flow.weight, weight)


def test_linear_flow_module_kernel_initialization() -> None:
    flow = LinearFlow(4, kernel_initialization=SkewSymmetric(4))

    assert is_skew_symmetric(flow.weight).item() is True


def test_linear_flow_registers_bias_parameter_when_requested() -> None:
    flow = LinearFlow(4, kernel_initialization=torch.randn(4, 4), use_bias=True)

    assert flow.bias is not None
    torch.testing.assert_close(flow.bias, torch.zeros(4))


def test_linear_flow_with_bias_matches_functional_form() -> None:
    flow = LinearFlow(4, kernel_initialization=torch.randn(4, 4), use_bias=True)
    assert flow.bias is not None
    with torch.no_grad():
        flow.bias.copy_(torch.randn(4))
    timedeltas = torch.linspace(0.0, 1.0, 5)
    x0 = torch.randn(4)

    expected = linear_flow(timedeltas, x0, flow.rezero(flow.weight), flow.bias)
    actual = flow(timedeltas, x0)

    torch.testing.assert_close(actual, expected)


def test_linear_gaussian_flow_registers_kernel_parametrization() -> None:
    flow = LinearGaussianFlow(
        4,
        kernel_initialization=torch.randn(4, 4),
        kernel_parametrization="skew-symmetric",
    )

    assert is_parametrized(flow, "A")
    assert is_skew_symmetric(flow.A).item() is True


def test_linear_gaussian_flow_tensor_kernel_initialization_uses_constant() -> None:
    weight = torch.randn(4, 4)

    flow = LinearGaussianFlow(4, kernel_initialization=weight)

    assert torch.equal(flow.A, weight)


def test_linear_gaussian_flow_module_kernel_initialization() -> None:
    flow = LinearGaussianFlow(4, kernel_initialization=SkewSymmetric(4))

    assert is_skew_symmetric(flow.A).item() is True


def compute_linode_error(
    *,
    num: int | None = None,
    dim: int | None = None,
    precision: Literal["single", "double"] = "single",
    relative_error: bool = True,
    device: str | torch.device | None = None,
) -> tuple[float, float, float]:
    r"""Compare `LinODE` against `scipy.odeint` on linear system.

    .. Signature:: `` -> (q, N)``
    """
    N = num or random.choice([10 * k for k in range(2, 11)])
    D = dim or random.choice([2**k for k in range(1, 8)])
    logger = logging.getLogger(f"{__name__}/{LinearFlow.__name__}-test-{N}-{D}")

    numpy_dtype: type[np.number]
    torch_dtype: torch.dtype
    rng = np.random.default_rng()

    if precision == "single":
        eps = 2**-24
        numpy_dtype = np.float32
        torch_dtype = torch.float32
    elif precision == "double":
        eps = 2**-53
        numpy_dtype = np.float64
        torch_dtype = torch.float64
    else:
        raise ValueError

    A = (rng.normal(size=(D, D)) / np.sqrt(D)).astype(numpy_dtype)
    x0: NDArray = rng.normal(size=(D,)).astype(numpy_dtype)

    t0, t1 = rng.uniform(low=-10, high=10, size=(2,)).astype(numpy_dtype)
    t0, t1 = min(t0, t1), max(t0, t1) + 1e-5  # make sure t0 < t1
    t_span = rng.uniform(low=t0, high=t1, size=N - 2).astype(numpy_dtype)
    t_span = np.unique(np.concatenate(([t0], t_span, [t1])))

    def func(_: NDArray, x: NDArray) -> NDArray:
        return A @ x

    sol = solve_ivp(
        func,
        [float(t0), float(t1)],
        y0=x0,
        t_eval=t_span,
        vectorized=True,
    )
    assert sol.y.shape == (D, len(t_span)), "Shape mismatch"

    X = torch.tensor(sol.y.T, dtype=torch_dtype)

    # A_torch = torch.tensor(A, dtype=torch_dtype, device=device)
    T_torch = torch.tensor(t_span, dtype=torch_dtype, device=device)
    x0_torch = torch.tensor(x0, dtype=torch_dtype, device=device)

    flow = LinearFlow(
        input_size=D,
        kernel_initialization=torch.as_tensor(A),
        use_rezero=False,
    )
    flow.to(dtype=torch_dtype, device=device)
    # assert model.cell.scalar == 1.0

    Xhat = flow.forecast(T_torch, x0_torch, t0=float(t0))
    Xhat = Xhat.clone().detach().cpu()

    residual = (X - Xhat).abs()

    if relative_error:
        residual /= X.abs() + eps

    # NOTE: shape:
    logger.debug("shapes: X:%s Xhat:%s err:5%s", X.shape, Xhat.shape, residual.shape)
    return (
        float(scaled_norm(residual, p=1, keepdim=False)),
        float(scaled_norm(residual, p=2, keepdim=False)),
        float(scaled_norm(residual, p=np.inf, keepdim=False)),
    )


def get_error_plots(
    *,
    error_single: NDArray,
    error_double: NDArray,
    logger: logging.Logger,
) -> None:
    r"""Create histogram plot of the errors."""
    assert error_single.shape == error_double.shape, "Single and double shape mismatch"
    num_samples = error_single.shape[1]

    with plt.style.context("bmh"):
        fig, ax = plt.subplots(
            ncols=3,
            nrows=2,
            figsize=(10, 5),
            tight_layout=True,
            sharey="row",
            sharex="all",
        )

    logger.info("generating figure")
    for i, err in enumerate((error_single, error_double)):
        for j, p in enumerate((1, 2, np.inf)):
            visualize_distribution(err[j], log=True, ax=ax[i, j])
            if j == 0:
                ax[i, 0].annotate(
                    f"FP{32 * (i + 1)}",
                    xy=(0, 0.5),
                    xytext=(-ax[i, 0].yaxis.labelpad - 5, 0),
                    xycoords=ax[i, 0].yaxis.label,
                    textcoords="offset points",
                    size="xx-large",
                    ha="right",
                    va="center",
                )
            if i == 1:
                ax[i, j].set_xlabel(f"scaled, relative L{p} distance")

    # add current date and time to the figure
    now = dt.datetime.now(tz=dt.UTC).strftime("%Y-%m-%d %H:%M:%S")
    fig.text(0.99, 0.01, now, ha="right", va="bottom", fontsize=8, color="gray")

    # add current git commit hash to the figure
    try:
        git_hash = (
            subprocess
            .check_output(["/usr/bin/git", "rev-parse", "--short", "HEAD"])
            .strip()
            .decode("utf-8")
        )
    except Exception:
        logger.exception("Could not get git hash")
    else:
        fig.text(
            0.01,
            0.01,
            f"git:{git_hash}",
            ha="left",
            va="bottom",
            fontsize=8,
            color="gray",
        )

    fig.suptitle(
        r"Difference $x^{\text{(LinODE)}}$ and $x^{\text{(odeint)}}$"
        f" -- {num_samples} random systems"
    )

    fig.savefig(RESULT_DIR / "LinODE_odeint_comparison.pdf")
    fig.savefig(RESULT_DIR / "LinODE_odeint_comparison.svg")
    fig.savefig(RESULT_DIR / "LinODE_odeint_comparison.png", dpi=300)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize(
    ("kernel", "expected"),
    [
        # A diagonal system evolves each coordinate as a scalar exponential.
        pytest.param(
            [[-1.0, 0.0], [0.0, 1.0]],
            [[e, 2 / e], [1.0, 2.0], [1 / e, 2 * e]],
            id="diagonal",
        ),
        # A² = 0, so exp(Δt A) = I + Δt A.
        pytest.param(
            [[0.0, 1.0], [0.0, 0.0]],
            [[-1.0, 2.0], [1.0, 2.0], [3.0, 2.0]],
            id="nilpotent",
        ),
    ],
)
def test_linear_flow_forecast(
    kernel: list[list[float]],
    expected: list[list[float]],
    *,
    device: str,
    dtype: torch.dtype,
) -> None:
    r"""Check closed-form forecasts before, at, and after a nonzero origin."""
    flow = LinearFlow(
        2,
        kernel_initialization=torch.tensor(kernel, dtype=dtype, device=device),
        use_rezero=False,
    )
    timestamps = torch.tensor([2.0, 3.0, 4.0], dtype=dtype, device=device)
    x0 = torch.tensor([1.0, 2.0], dtype=dtype, device=device)
    actual = flow.forecast(timestamps, x0, t0=3.0)
    reference = torch.tensor(expected, dtype=dtype, device=device)
    # Allow for rounding in the matrix exponential and matrix-vector product.
    tol = 32 * torch.finfo(dtype).eps
    torch.testing.assert_close(actual, reference, atol=tol, rtol=tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_linear_flow_forecast_batched_origins(device: str, dtype: torch.dtype) -> None:
    r"""Broadcast a distinct tensor origin across each row of timestamps."""
    kernel = torch.tensor([[0.0, 1.0], [0.0, 0.0]], dtype=dtype, device=device)
    flow = LinearFlow(2, kernel_initialization=kernel, use_rezero=False)
    timestamps = torch.tensor(
        [[2.0, 3.0, 5.0], [-4.0, -1.0, 0.0]], dtype=dtype, device=device
    )
    t0 = torch.tensor([[3.0], [-1.0]], dtype=dtype, device=device)
    x0 = torch.tensor([[1.0, 2.0], [-2.0, 1.0]], dtype=dtype, device=device)
    # The nilpotent kernel gives x₁(t) = x₁(t₀) + (t − t₀)x₂(t₀).
    expected = torch.tensor(
        [
            [[-1.0, 2.0], [1.0, 2.0], [5.0, 2.0]],
            [[-5.0, 1.0], [-2.0, 1.0], [-1.0, 1.0]],
        ],
        dtype=dtype,
        device=device,
    )

    actual = flow.forecast(timestamps, x0, t0=t0)
    tol = 32 * torch.finfo(dtype).eps
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize(
    ("dim", "horizon", "seed"), [(8, 4.0, 0), (32, 8.0, 1), (64, 12.0, 2)]
)
def test_linear_flow_forecast_dense(
    *, dim: int, horizon: float, seed: int, device: str, dtype: torch.dtype
) -> None:
    r"""Compare each seeded dense system with a double-precision SciPy solution."""
    rng = np.random.default_rng(seed)
    kernel = torch.tensor(rng.normal(size=(dim, dim)) / np.sqrt(dim), dtype=dtype)
    x0 = torch.tensor(rng.normal(size=dim), dtype=dtype)
    t_eval = horizon * np.array([0.0, 0.0625, 0.25, 0.5, 0.75, 1.0])
    t0 = -2.5

    # Integrate the same rounded kernel and initial state used by LinearFlow.
    A = kernel.double().numpy()
    solution = solve_ivp(
        lambda _, x: A @ x,
        (0.0, horizon),
        y0=x0.double().numpy(),
        t_eval=t_eval,
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
    )
    assert solution.success, solution.message
    expected = torch.from_numpy(solution.y.T)

    flow = LinearFlow(dim, kernel_initialization=kernel.to(device), use_rezero=False)
    timestamps = torch.tensor(t0 + t_eval, dtype=dtype, device=device)
    actual = flow.forecast(timestamps, x0.to(device), t0=t0)

    # Scale each error by its state norm so a near-zero coordinate is judged
    # against the size of the whole coupled state. Allow for both solvers' error.
    scale = expected.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
    tol = 128 * torch.finfo(dtype).eps + 1e-11
    torch.testing.assert_close(
        actual.detach().cpu() / scale, expected / scale, atol=tol, rtol=0.0
    )


@pytest.mark.slow
def test_make_error_plot(num_samples: int = 100) -> None:  # ruff: ignore[PT028]
    logger = logging.getLogger(f"{__name__}/{LinearFlow.__name__}")
    logger.info("Testing %s.", LinearFlow)

    logger.info(f"Generating {num_samples} samples in single precision")
    err_single = np.array(
        [compute_linode_error(precision="single") for _ in trange(num_samples)],
        dtype=np.float32,
    ).T

    logger.info(f"Generating {num_samples} samples in double precision")
    err_double = np.array(
        [compute_linode_error(precision="double") for _ in trange(num_samples)],
        dtype=np.float64,
    ).T

    get_error_plots(
        error_single=err_single,
        error_double=err_double,
        logger=logger,
    )
