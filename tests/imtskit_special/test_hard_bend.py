from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from matplotlib.axes import Axes
from matplotlib.widgets import Slider
from torch import Tensor

from imtskit_special.fallbacks import hard_bend
from tests.testing import PROJECT, TestSuite

from .fixtures import Inputs, Operator, TestOperatorRegistration

RESULT_DIR = PROJECT.RESULTS_DIR[__file__]
X_MIN, X_MAX = -8.0, 8.0
Y_MIN, Y_MAX = -8.0, 8.0


def hard_expand(x: Tensor, a: Tensor | float = 1.0, c: Tensor | float = 1.0) -> Tensor:
    r"""Apply the hard expand activation function.

    $$
    f(x, a, c) = \begin{cases}
        x+c  &  (a-1)x  >  c   \\
        ax   & |(a-1)x| ≤  c   \\
        x-c  &  (a-1)x  < -c
    \end{cases}
    $$

    For $a > 1$, the transitions occur at $x⁎ = ±c/(a-1)$.
    When $a = 1$, the function is the identity.

    Args:
        x: The input tensor to be activated.
        a: The slope of the middle region. Must satisfy $a ≥ 1$.
        c: The offset of the parallel lines. Must satisfy $c > 0$.

    Note:
        For $a ≥ 1$ and $c > 0$, this is the special case `hard_bend(x, a, c, 1)`.
        `hard_expand(x, a, c)` is the inverse of `hard_contract(x, 1/a, c)`.
        `hard_expand` is a piecewise linear approximation of `gaussian_to_bimodal`.
    """
    return torch.where((a - 1) * x.abs() <= c, a * x, x + x.sign() * c)


def hard_contract(x: Tensor, a: Tensor | float = 1, c: Tensor | float = 1) -> Tensor:
    r"""Apply the hard contract activation, the inverse of hard expand.

    $$
    f(x, a, c) = \begin{cases}
        x-c &   (1-a)x  >  c   \\
        ax  &  |(1-a)x| ≤  c   \\
        x+c &   (1-a)x  < -c
    \end{cases}
    $$

    For $0 < a < 1$, the transitions occur at $x⁎ = ±c/(1-a)$.
    When $a = 1$, the function is the identity.

    Args:
        x: The input tensor to be activated.
        a: The slope of the middle region. Must satisfy $0 < a ≤ 1$ for invertibility.
        c: The offset of the parallel lines. Must satisfy $c > 0$.

    Note:
        For $0 < a ≤ 1$ and $c > 0$, this is the special case `hard_bend(x, a, c, 1)`.
        `hard_contract(x, a, c)` is the inverse of `hard_expand(x, 1/a, c)`.
        `hard_contract` is a piecewise linear approximation of `bimodal_to_gaussian`.
    """
    return torch.where((1 - a) * x.abs() <= c, a * x, x - x.sign() * c)


class TestRegistration(TestOperatorRegistration):
    @pytest.fixture(
        params=[torch.ops.imtskit_special.hard_bend.default, hard_bend],
        ids=["cpp", "python"],
    )
    def op(self, request: pytest.FixtureRequest) -> Operator:
        return request.param

    def make_inputs(self, device: str) -> Inputs:
        x = torch.linspace(-3.0, 3.0, steps=9, device=device, requires_grad=True)
        params = tuple(x.new_tensor(p, requires_grad=True) for p in (2.0, 2.0, 1.0))
        return (x, *params), {}


@pytest.mark.parametrize(
    "a", [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0], ids=lambda a: f"a={a}"
)
class TestCorrectness(TestSuite):
    RTOL = 1e-14
    ATOL = 1e-14
    STEPS = 257

    def get_test_grid(self, a: float, c: float, m: float = 1.0, /) -> Tensor:
        if a == m:
            return torch.linspace(-8 * c, 8 * c, steps=257, dtype=torch.float64)

        threshold = c / abs(a - m)
        points = torch.tensor(
            [
                -threshold - 2 * c,
                -threshold - c,
                -threshold,
                -0.5 * threshold,
                0.0,
                0.5 * threshold,
                threshold,
                threshold + c,
                threshold + 2 * c,
            ],
            dtype=torch.float64,
        )
        return torch.cat((
            torch.linspace(-4 * threshold, 4 * threshold, steps=self.STEPS),
            points,
        )).unique()

    @pytest.mark.parametrize("c", [-3, -2, -0.5, 0.5, 1.0, 3.0], ids=lambda c: f"c={c}")
    @pytest.mark.parametrize("m", [0.125, 0.5, 1.0, 2.0], ids=lambda m: f"m={m}")
    def test_hard_bend_reversible(self, a: float, c: float, m: float) -> None:
        x = self.get_test_grid(a, c, m)
        y = hard_bend(x, a, c, m)
        x_recovered = hard_bend(y, 1 / a, c / m, 1 / m)

        self.assert_close(x_recovered, x, atol=1e-6, rtol=1e-6)

    @pytest.mark.parametrize("c", [0.25, 1.0, 3.0], ids=lambda c: f"c={c}")
    def test_hard_contract_reversible(self, a: float, c: float) -> None:
        x = self.get_test_grid(a, c)
        y = hard_contract(x, a=a, c=c)
        x_recovered = hard_expand(y, a=1 / a, c=c)

        self.assert_close(x_recovered, x, atol=1e-6, rtol=1e-6)

    @pytest.mark.parametrize("c", [0.25, 1.0, 3.0], ids=lambda c: f"c={c}")
    def test_hard_expand_reversible(self, a: float, c: float) -> None:
        x = self.get_test_grid(a, c)
        y = hard_expand(x, a=a, c=c)
        x_recovered = hard_contract(y, a=1 / a, c=c)

        self.assert_close(x_recovered, x, atol=1e-6, rtol=1e-6)


class TestVisual:
    @staticmethod
    def _format_centered_axes(ax: Axes, /) -> None:
        ax.set_xlim(X_MIN, X_MAX)
        ax.set_ylim(Y_MIN, Y_MAX)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_position(("data", 0))
        ax.spines["left"].set_position(("data", 0))
        ax.xaxis.set_ticks_position("bottom")
        ax.yaxis.set_ticks_position("left")

    def _plot_hard_bend_grid(
        self,
        func: Callable[..., Tensor],
        /,
        *,
        a_values: tuple[float, float, float],
        c_values: tuple[float, float, float],
        filename: str,
    ) -> None:
        x = torch.linspace(X_MIN, X_MAX, steps=1000)
        ys: dict[tuple[float, float], Tensor] = {}

        for a in a_values:
            for c in c_values:
                ys[a, c] = func(x, a=a, c=c)

        with plt.style.context("bmh"):
            fig, axes = plt.subplots(
                nrows=3,
                ncols=3,
                figsize=(10, 10),
                constrained_layout=True,
                squeeze=False,
                sharex=True,
                sharey=True,
            )
            for row, c in enumerate(c_values):
                for col, a in enumerate(a_values):
                    ax = axes[row][col]
                    ax.plot(x, ys[a, c], zorder=2, lw=3)
                    ax.plot(x, x + c, linestyle="--", color="black", lw=1)
                    ax.plot(x, x - c, linestyle="--", color="black", lw=1)
                    ax.set_title(f"a={a}, c={c}")
                    self._format_centered_axes(ax)

            fig.savefig(RESULT_DIR / filename, dpi=200)
            plt.close(fig)

    def test_plot_hard_contract(self) -> None:
        self._plot_hard_bend_grid(
            hard_contract,
            a_values=(1.0, 0.5, 0.25),
            c_values=(0.25, 1.0, 3.0),
            filename="hard_contract_grid.png",
        )

    def test_plot_hard_expand(self) -> None:
        self._plot_hard_bend_grid(
            hard_expand,
            a_values=(1.0, 2.0, 4.0),
            c_values=(0.25, 1.0, 3.0),
            filename="hard_expand_grid.png",
        )

    def test_bend_histogram_grid(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(20000)
        a_values = (1.0, 2.0, 4.0, 8.0)
        c_values = (0.5, 1.0, 2.0, 4.0)
        xmin = -5
        xmax = 5

        with plt.style.context("bmh"):
            fig, axes = plt.subplots(
                nrows=4,
                ncols=4,
                figsize=(12, 12),
                constrained_layout=True,
                squeeze=False,
                sharex=True,
                sharey=True,
            )
            for col, a in enumerate(a_values):
                for row, c in enumerate(c_values):
                    ax = axes[row][col]
                    ax.set_xlim(xmin, xmax)
                    y = hard_bend(x, a, c)
                    ax.hist(y.numpy(), bins=50, density=True)
                    ax.set_title(f"bend(x, a={a}, c={c})")
            fig.savefig(RESULT_DIR / "bend_hist_grid.png", dpi=200)
            plt.close(fig)

    @staticmethod
    def _slider_positions(
        count: int,
        /,
        *,
        bottom: float = 0.02,
        height: float = 0.03,
        gap: float = 0.01,
    ) -> list[tuple[float, float, float, float]]:
        return [
            (0.12, bottom + i * (height + gap), 0.76, height)
            for i in range(count - 1, -1, -1)
        ]

    @pytest.mark.interactive
    def test_hard_bend_interactive(self) -> None:
        x = torch.linspace(X_MIN, X_MAX, steps=1000, dtype=torch.float64)
        a = 0.0
        c = 1.0
        m = 1.0
        y = hard_bend(x, a, c, m)

        with plt.style.context("bmh"):
            fig, ax = plt.subplots(figsize=(10, 8))
            fig.subplots_adjust(bottom=0.18)

            (line,) = ax.plot(x, y, lw=3, label="hard_bend(x, a, c)")
            (upper_line,) = ax.plot(x, m * x + c, "k--", lw=1, label="m x + c")
            (lower_line,) = ax.plot(x, m * x - c, "k--", lw=1, label="m x - c")

            self._format_centered_axes(ax)
            ax.set_title("Interactive hard_bend")
            ax.legend(loc="upper left")

            slider_specs = [
                ("a", "a", -3.0, 3.0, a),
                ("c", "c", -3.0, 3.0, c),
                ("m", "m", -3.0, 3.0, m),
            ]
            slider_axes = [
                fig.add_axes(pos) for pos in self._slider_positions(len(slider_specs))
            ]
            sliders = {
                key: Slider(ax_, label, min_, max_, valinit=init)
                for ax_, (key, label, min_, max_, init) in zip(
                    slider_axes, slider_specs, strict=True
                )
            }

            def update(_: float) -> None:
                a_value = sliders["a"].val
                c_value = sliders["c"].val
                m_value = sliders["m"].val
                line.set_ydata(hard_bend(x, a_value, c_value, m_value))
                m_value = np.copysign(m_value, a_value)
                upper_line.set_ydata(m_value * x + c_value)
                lower_line.set_ydata(m_value * x - c_value)
                ax.set_xlim(X_MIN, X_MAX)
                ax.set_ylim(Y_MIN, Y_MAX)
                fig.canvas.draw_idle()

            for slider in sliders.values():
                slider.on_changed(update)

            plt.show()
