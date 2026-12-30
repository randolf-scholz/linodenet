r"""Separable flows."""
# Shape conventions
# *S: sample shape
# ...: batch shape
# *H: head shape
# D: number of components of moses (=*H)
# $Q / $K: query size (dense / flattened)
# $X / $N: context size (dense / flattened)
# E: context feature dim
# F: query feature dim
# M: latent dim
# R: low rank covariance dim

__all__ = [
    # constants
    "DEFAULT_MIN_BIN_HEIGHT",
    "DEFAULT_MIN_BIN_WIDTH",
    "DEFAULT_MIN_DERIVATIVE",
    # classes
    "MarginalizableNormalizingFlow",
    "Moses",
    "BinKnots",
    "LearnableLRS",
    "LinearRationalSpline",
    "MixtureWeightsModel",
    "ModuleSequence",
    "MultiHeadGaussian",
    "SplineCoefficients",
    "ConditionalSplineFlow",
    "SplineFlow",
    "UnconstrainedLinearRationalSpline",
    "PositionalEmbedding",
    "SeparableEncoder",
    "MultiHeadAttention",
    "ChannelEmbedding",
    "ConditionalGaussian",
    "ConditionalLRS",
    # functions
    "inverse_softplus",
]


import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Final, NamedTuple, overload

import torch
from torch import Generator, Tensor, nan, nn
from torch.linalg import cholesky, solve_triangular
from torch.nn import functional as F

from .utils import TripletTimeData

DEFAULT_MIN_BIN_WIDTH: Final[float] = 1e-3
DEFAULT_MIN_BIN_HEIGHT: Final[float] = 1e-3
DEFAULT_MIN_DERIVATIVE: Final[float] = 1e-3
_LOG2PI: Final[float] = math.log(2.0 * math.pi)


class ModuleSequence[M: nn.Module](nn.ModuleList, Sequence[M]):
    r"""Wrapper for ModuleList to make it a generic Sequence type."""

    if TYPE_CHECKING:
        _modules: Mapping[str, M]  # type: ignore

        # noinspection PyMissingConstructor
        def __init__(self, _: Iterable[M] = (), /) -> None: ...
        def __iter__(self) -> Iterator[M]: ...

    @overload
    def __getitem__(self, index: int, /) -> M: ...  # pyrefly: ignore[bad-override]
    @overload
    def __getitem__(self, index: slice, /) -> ModuleSequence[M]: ...
    def __getitem__(self, index: int | slice, /) -> M | ModuleSequence[M]:  # type: ignore
        if isinstance(index, slice):
            modules = list(self._modules.values())
            selection = modules[index]
            return ModuleSequence(selection)
        return self._modules[self._get_abs_string_index(index)]


def _centered_cumulative_knots(widths: Tensor, center: Tensor, /) -> Tensor:
    r"""Convert positive increments to centered knot coordinates."""
    cum_widths = torch.cat(
        [
            widths.new_zeros(*widths.shape[:-1], 1),
            widths.cumsum(dim=-1),
        ],
        dim=-1,
    )
    num_knots = cum_widths.shape[-1]
    if num_knots % 2 == 1:
        center_idx = num_knots // 2
        center_offset = cum_widths[..., center_idx : center_idx + 1]
    else:
        right_center_idx = num_knots // 2
        left_center_idx = right_center_idx - 1
        center_offset = 0.5 * (
            cum_widths[..., left_center_idx : left_center_idx + 1]
            + cum_widths[..., right_center_idx : right_center_idx + 1]
        )

    return cum_widths - center_offset + center.unsqueeze(-1)


class BinKnots(NamedTuple):
    r"""Knot parameters that specify a rational linear spline.

    Attributes:
        x: Input coordinates of the knots.
        y: Output coordinates of the knots.
        lambdas: Relative position of the intermediate knot within each bin.
        derivatives: Derivatives of the spline at the knots.
    """

    x: Tensor  # Float[..., K+1]
    y: Tensor  # Float[..., K+1]
    lambdas: Tensor  # Float[..., K]
    derivatives: Tensor  # Float[..., K+1]

    def to(self, dtype: torch.dtype | None, device: torch.device | None) -> BinKnots:
        return BinKnots(
            x=self.x.to(dtype=dtype, device=device),
            y=self.y.to(dtype=dtype, device=device),
            lambdas=self.lambdas.to(dtype=dtype, device=device),
            derivatives=self.derivatives.to(dtype=dtype, device=device),
        )

    def to_coefficients(self) -> SplineCoefficients:
        return SplineCoefficients.from_knots(self)


class SplineCoefficients(NamedTuple):
    r"""Tuple of coefficients for a rational linear spline.

    Each bin is split at an intermediate knot. The suffixes `a`, `b` and `c` denote
    the left, right and intermediate knot of the bin, respectively.

    Each coefficient has shape `(..., K)` if created by `from_knots`, and shape `(...)`
    if created by `from_selected_knots`, which selects a single bin.

    Attributes:
        lam: Relative position of the intermediate knot within the bin.
        wa: Weight of the left knot.
        wb: Weight of the right knot.
        wc: Weight of the intermediate knot.
        ya: Output coordinate of the left knot.
        yb: Output coordinate of the right knot.
        yc: Output coordinate of the intermediate knot.
        xa: Input coordinate of the left knot.
        xb: Input coordinate of the right knot.
        xc: Input coordinate of the intermediate knot.
    """

    lam: Tensor  # Float[..., K]
    wa: Tensor  # Float[..., K]
    wb: Tensor  # Float[..., K]
    wc: Tensor  # Float[..., K]
    ya: Tensor  # Float[..., K]
    yb: Tensor  # Float[..., K]
    yc: Tensor  # Float[..., K]
    xa: Tensor  # Float[..., K]
    xb: Tensor  # Float[..., K]
    xc: Tensor  # Float[..., K]

    @staticmethod
    def from_knots(knots: BinKnots) -> SplineCoefficients:
        r"""Get one set of spline coefficients per bin.

        Knot coordinates and derivatives have shape `(..., K+1)`, while mixing
        fractions and the resulting coefficients have shape `(..., K)`.
        """
        x = knots.x  # (..., K)
        y = knots.y  # (..., K)
        λ = knots.lambdas  # (..., K)
        d = knots.derivatives  # (..., K)
        widths = x.diff(dim=-1)  # (..., K)
        heights = y.diff(dim=-1)  # (..., K)
        deltas = heights / widths  # (..., K)
        d_now = d[..., :-1]  # (..., K)
        d_next = d[..., 1:]  # (..., K)

        wa = torch.ones_like(d_now)
        wb = torch.sqrt(d_now / d_next) * wa
        wc = ((1 - λ) * wb * d_next + λ * wa * d_now) / deltas

        ya = y[..., :-1]  # (..., K)
        yb = y[..., 1:]  # (..., K)
        yc = ((1 - λ) * wa * ya + λ * wb * yb) / ((1 - λ) * wa + λ * wb)

        xa = x[..., :-1]  # (..., K)
        xb = x[..., 1:]
        xc = (1 - λ) * xa + λ * xb

        return SplineCoefficients(λ, wa, wb, wc, ya, yb, yc, xa, xb, xc)

    @staticmethod
    def from_selected_knots(knots: BinKnots, bin_idx: Tensor, /) -> SplineCoefficients:
        r"""Get the spline coefficients for the selected bins.

        Args:
            knots: Knot coordinates and derivatives of shape `(..., K+1)` and
                bin mixing fractions of shape `(..., K)`.
            bin_idx: Selected bin indices of shape `(..., 1)` with entries in
                `{0, …, K-1}`. The final singleton dimension is removed.

        Returns:
            Coefficients for the selected bins, each with shape `(...)`.
        """
        # bin_idx: LongTensor with entries 0...K-1
        xa = knots.x.gather(-1, bin_idx).squeeze(-1)  # (...)
        xb = knots.x.gather(-1, bin_idx + 1).squeeze(-1)  # (...)

        ya = knots.y.gather(-1, bin_idx).squeeze(-1)  # (...)
        yb = knots.y.gather(-1, bin_idx + 1).squeeze(-1)  # (...)

        da = knots.derivatives.gather(-1, bin_idx).squeeze(-1)  # (...)
        db = knots.derivatives.gather(-1, bin_idx + 1).squeeze(-1)  # (...)

        λ = knots.lambdas.gather(-1, bin_idx).squeeze(-1)  # (...)

        wa = torch.ones_like(da)
        wb = torch.sqrt(da / db) * wa
        wc = ((1 - λ) * wb * db + λ * wa * da) * (xb - xa) / (yb - ya)
        xc = (1 - λ) * xa + λ * xb
        yc = ((1 - λ) * wa * ya + λ * wb * yb) / ((1 - λ) * wa + λ * wb)

        return SplineCoefficients(λ, wa, wb, wc, ya, yb, yc, xa, xb, xc)


# (...), (..., K+1) -> (...), (...)
def _lrs_encode(inputs: Tensor, knots: BinKnots) -> tuple[Tensor, Tensor]:
    r"""Evaluate the bounded LRS forward map and log|det J| at inputs."""
    num_bins = knots.x.shape[-1] - 1
    bin_idx = torch.searchsorted(
        knots.x[..., 1:-1].contiguous(), inputs.unsqueeze(-1), side="right"
    ).clip(0, num_bins - 1)

    lam, wa, wb, wc, ya, yb, yc, xa, xb, _ = SplineCoefficients.from_selected_knots(
        knots, bin_idx
    )

    phi = (inputs - xa) / (xb - xa)
    numerator = torch.where(
        phi <= lam,
        (lam - phi) * wa * ya + phi * wc * yc,
        (1 - phi) * wc * yc + (phi - lam) * wb * yb,
    )
    denominator = torch.where(
        phi <= lam,
        (lam - phi) * wa + phi * wc,
        (1 - phi) * wc + (phi - lam) * wb,
    )
    derivative_numerator = torch.where(
        phi <= lam,
        lam * wa * wc * (yc - ya),
        (1 - lam) * wb * wc * (yb - yc),
    ) / (xb - xa)  # fmt: skip
    logabsdet = derivative_numerator.log() - 2 * denominator.abs().log()
    return numerator / denominator, logabsdet


# (...), (..., K+1) -> (...), (...)
def _lrs_decode(inputs: Tensor, knots: BinKnots) -> tuple[Tensor, Tensor]:
    r"""Evaluate the bounded LRS inverse map and log|det J| at inputs."""
    num_bins = knots.y.shape[-1] - 1
    bin_idx = torch.searchsorted(
        knots.y[..., 1:-1].contiguous(),
        inputs[..., None].contiguous(),
        side="right",
    ).clip(0, num_bins - 1)

    lam, wa, wb, wc, ya, yb, yc, xa, xb, _ = SplineCoefficients.from_selected_knots(
        knots, bin_idx
    )

    numerator = torch.where(
        inputs <= yc,
        lam * wa * (ya - inputs),
        lam * wb * (yb - inputs) + wc * (inputs - yc),
    )
    denominator = torch.where(
        inputs <= yc,
        (wc - wa) * inputs + wa * ya - wc * yc,
        (wc - wb) * inputs + wb * yb - wc * yc,
    )
    derivative_numerator = (xb - xa) * torch.where(
        inputs <= yc,
        lam * wa * wc * (yc - ya),
        (1 - lam) * wb * wc * (yb - yc),
    )
    logabsdet = derivative_numerator.log() - 2 * denominator.abs().log()
    return (xb - xa) * (numerator / denominator) + xa, logabsdet


class LinearRationalSpline(nn.Module):
    r"""Non-trainable Linear Rational Spline."""

    # BUFFERS
    MIN_BIN_WIDTH: Tensor
    MIN_BIN_HEIGHT: Tensor
    MIN_DERIVATIVE: Tensor

    use_fp64: Final[bool]

    def __init__(
        self,
        *,
        min_bin_width: float = DEFAULT_MIN_BIN_WIDTH,
        min_bin_height: float = DEFAULT_MIN_BIN_HEIGHT,
        min_derivative: float = DEFAULT_MIN_DERIVATIVE,
        use_fp64: bool = True,
    ) -> None:
        super().__init__()
        self.use_fp64 = use_fp64
        dtype = torch.float64 if use_fp64 else torch.float32
        self.register_buffer(
            "MIN_DERIVATIVE", torch.tensor(float(min_derivative), dtype=dtype)
        )
        self.register_buffer(
            "MIN_BIN_WIDTH", torch.tensor(float(min_bin_width), dtype=dtype)
        )
        self.register_buffer(
            "MIN_BIN_HEIGHT", torch.tensor(float(min_bin_height), dtype=dtype)
        )

    def get_spline_knots(
        self,
        *,
        widths: Tensor,  # Float[..., K]
        heights: Tensor,  # Float[..., K]
        lambdas: Tensor,  # Float[..., K]
        derivatives: Tensor,  # Float[..., K]
        x_center: Tensor,  # Float[...,]
        y_center: Tensor,  # Float[...,]
    ) -> BinKnots:
        r"""Construct spline knots from constrained bin parameters.

        Note:
            Inputs are positive bin widths and heights, mixing fractions in $(0,1)$,
            and positive knot derivatives. They are already constrained rather than
            unconstrained trainable parameters. Center coordinates may be any real
            values. Derivatives are clipped to `MIN_DERIVATIVE`.

        Args:
            widths: Bin widths of shape `(..., K)`, at least `MIN_BIN_WIDTH`.
            heights: Bin heights of shape `(..., K)`, at least `MIN_BIN_HEIGHT`.
            lambdas: Bin mixing fractions of shape `(..., K)`, each in $(0,1)$.
            derivatives: Positive knot derivatives of shape `(..., K+1)`.
            x_center: Coordinate assigned to the middle knot, or the midpoint
                of the two middle knots. Broadcastable to shape `(...)`.
            y_center: Corresponding center coordinate for the output knots,
                broadcastable to shape `(...)`.

        Returns:
            Knot coordinates, mixing fractions, and clipped derivatives.
        """
        work_dtype = self.MIN_DERIVATIVE.dtype
        widths = widths.to(dtype=work_dtype)
        heights = heights.to(dtype=work_dtype)
        lambdas = lambdas.to(dtype=work_dtype)
        derivatives = derivatives.to(dtype=work_dtype)
        x_center = x_center.to(dtype=work_dtype)
        y_center = y_center.to(dtype=work_dtype)

        num_bins = widths.shape[-1]
        assert num_bins > 0
        assert (widths >= self.MIN_BIN_WIDTH).all()
        assert (heights >= self.MIN_BIN_HEIGHT).all()
        assert (lambdas > 0.0).all()
        assert (lambdas < 1.0).all()
        assert (derivatives > 0.0).all()

        x = _centered_cumulative_knots(widths, x_center)
        y = _centered_cumulative_knots(heights, y_center)

        lambdas = torch.broadcast_to(lambdas, (*x.shape[:-1], -1))
        derivatives = torch.broadcast_to(derivatives, (*x.shape[:-1], -1))
        derivatives = derivatives.clip(self.MIN_DERIVATIVE)

        return BinKnots(x=x, y=y, lambdas=lambdas, derivatives=derivatives)

    def encode_and_logabsdet(
        self,
        inputs: Tensor,  # Float[...]
        *,
        widths: Tensor,  # Float[..., K]
        heights: Tensor,  # Float[..., K]
        lambdas: Tensor,  # Float[..., K]
        derivatives: Tensor,  # Float[..., K+1]
    ) -> tuple[Tensor, Tensor]:  # Float[...], Float[...]
        original_dtype = inputs.dtype
        inputs = inputs.to(dtype=self.MIN_DERIVATIVE.dtype)
        knots = self.get_spline_knots(
            widths=widths,
            heights=heights,
            lambdas=lambdas,
            derivatives=derivatives,
            x_center=torch.zeros_like(inputs),
            y_center=torch.zeros_like(inputs),
        )
        outputs, logabsdet = _lrs_encode(inputs, knots)
        return outputs.to(dtype=original_dtype), logabsdet.to(dtype=original_dtype)

    def decode_and_logabsdet(
        self,
        inputs: Tensor,  # Float[...]
        *,
        widths: Tensor,  # Float[..., K]
        heights: Tensor,  # Float[..., K]
        lambdas: Tensor,  # Float[..., K]
        derivatives: Tensor,  # Float[..., K+1]
    ) -> tuple[Tensor, Tensor]:  # Float[...], Float[...]
        original_dtype = inputs.dtype
        inputs = inputs.to(dtype=self.MIN_DERIVATIVE.dtype)
        knots = self.get_spline_knots(
            widths=widths,
            heights=heights,
            lambdas=lambdas,
            derivatives=derivatives,
            x_center=torch.zeros_like(inputs),
            y_center=torch.zeros_like(inputs),
        )
        outputs, logabsdet = _lrs_decode(inputs, knots)
        return outputs.to(dtype=original_dtype), logabsdet.to(dtype=original_dtype)


class UnconstrainedLinearRationalSpline(LinearRationalSpline):
    r"""Non-trainable unconstrained LRS with linear tails."""

    def encode_and_logabsdet(
        self,
        inputs: Tensor,  # Float[...]
        *,
        widths: Tensor,  # Float[..., K]
        heights: Tensor,  # Float[..., K]
        lambdas: Tensor,  # Float[..., K]
        derivatives: Tensor,  # Float[..., K+1]
    ) -> tuple[Tensor, Tensor]:  # Float[...], Float[...]
        r"""Use linear tails anchored at the learned spline endpoints."""
        original_dtype = inputs.dtype
        inputs = inputs.to(dtype=self.MIN_DERIVATIVE.dtype)
        knots = self.get_spline_knots(
            widths=widths,
            heights=heights,
            lambdas=lambdas,
            derivatives=derivatives,
            x_center=torch.zeros_like(inputs),
            y_center=torch.zeros_like(inputs),
        )
        outputs, logabsdet = _lrs_encode(inputs, knots)

        left_x, right_x = knots.x[..., 0], knots.x[..., -1]
        left_d, right_d = knots.derivatives[..., 0], knots.derivatives[..., -1]
        left_mask, right_mask = inputs < left_x, inputs > right_x
        outputs = torch.where(
            left_mask, knots.y[..., 0] + left_d * (inputs - left_x), outputs
        )
        outputs = torch.where(
            right_mask, knots.y[..., -1] + right_d * (inputs - right_x), outputs
        )
        logabsdet = torch.where(left_mask, left_d.log(), logabsdet)
        logabsdet = torch.where(right_mask, right_d.log(), logabsdet)

        return outputs.to(dtype=original_dtype), logabsdet.to(dtype=original_dtype)

    def decode_and_logabsdet(
        self,
        inputs: Tensor,  # Float[...]
        *,
        widths: Tensor,  # Float[..., K]
        heights: Tensor,  # Float[..., K]
        lambdas: Tensor,  # Float[..., K]
        derivatives: Tensor,  # Float[..., K+1]
    ) -> tuple[Tensor, Tensor]:  # Float[...], Float[...]
        r"""Invert the linear tails anchored at the learned spline endpoints."""
        original_dtype = inputs.dtype
        inputs = inputs.to(dtype=self.MIN_DERIVATIVE.dtype)
        knots = self.get_spline_knots(
            widths=widths,
            heights=heights,
            lambdas=lambdas,
            derivatives=derivatives,
            x_center=torch.zeros_like(inputs),
            y_center=torch.zeros_like(inputs),
        )
        outputs, logabsdet = _lrs_decode(inputs, knots)

        left_y, right_y = knots.y[..., 0], knots.y[..., -1]
        left_x, right_x = knots.x[..., 0], knots.x[..., -1]
        left_d, right_d = knots.derivatives[..., 0], knots.derivatives[..., -1]
        left_mask, right_mask = inputs < left_y, inputs > right_y
        outputs = torch.where(left_mask, left_x + (inputs - left_y) / left_d, outputs)
        outputs = torch.where(
            right_mask, right_x + (inputs - right_y) / right_d, outputs
        )
        logabsdet = torch.where(left_mask, -left_d.log(), logabsdet)
        logabsdet = torch.where(right_mask, -right_d.log(), logabsdet)

        return outputs.to(dtype=original_dtype), logabsdet.to(dtype=original_dtype)


class LearnableLRS(nn.Module):
    r"""Trainable Linear Rational Spline."""

    n_heads: Final[torch.Size]  # tuple[*H]
    r"""Shape of the independent spline heads."""
    num_bins: Final[int]
    r"""Number of bins in each rational linear spline."""

    # Parameters
    widths: Tensor  # (*H, K)
    heights: Tensor  # (*H, K)
    lambdas: Tensor  # (*H, K)
    derivatives: Tensor  # (*H, K+1)
    x_center: Tensor  # (*H,)
    y_center: Tensor  # (*H,)

    spline: UnconstrainedLinearRationalSpline

    def __init__(
        self,
        num_heads: int | tuple[int, ...],
        *,
        num_bins: int,
        x_bounds: tuple[float, float],
        y_bounds: tuple[float, float],
        use_fp64: bool = True,
    ) -> None:
        super().__init__()
        #  Constants
        self.num_bins = num_bins
        self.x_bounds = x_bounds
        self.y_bounds = y_bounds
        self.n_heads = torch.Size(
            (num_heads,) if isinstance(num_heads, int) else num_heads
        )
        left, right = x_bounds
        bottom, top = y_bounds
        assert left < right
        assert bottom < top
        slope = (top - bottom) / (right - left)
        assert slope > 0.0
        width_init = (right - left) / self.num_bins
        height_init = (top - bottom) / self.num_bins
        min_bin_width = float(DEFAULT_MIN_BIN_WIDTH)
        min_bin_height = float(DEFAULT_MIN_BIN_HEIGHT)
        assert width_init > min_bin_width
        assert height_init > min_bin_height

        def _inverse_softplus(value: float, /) -> float:
            return value + math.log(-math.expm1(-value))

        # Parameters
        # Initialize to a globally affine map by using uniform widths/heights,
        # λ = 0.5 in every bin, and derivatives equal to the interval slope.
        # When x_bounds == y_bounds, the initial transform is exactly the identity.
        self.widths = nn.Parameter(
            torch.full(
                (*self.n_heads, num_bins),
                _inverse_softplus(width_init - min_bin_width),
            )
        )
        self.heights = nn.Parameter(
            torch.full(
                (*self.n_heads, num_bins),
                _inverse_softplus(height_init - min_bin_height),
            )
        )
        self.lambdas = nn.Parameter(torch.zeros(*self.n_heads, num_bins))
        self.derivatives = nn.Parameter(
            torch.full((*self.n_heads, num_bins + 1), _inverse_softplus(slope))
        )
        self.x_center = nn.Parameter(torch.full(self.n_heads, 0.5 * (left + right)))
        self.y_center = nn.Parameter(torch.full(self.n_heads, 0.5 * (bottom + top)))
        # Submodules
        self.spline = UnconstrainedLinearRationalSpline(use_fp64=use_fp64)

    def spline_parameters(
        self, batch_shape: tuple[int, ...], /
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        r"""Expand spline parameters to match the batch shape."""
        widths = self.spline.MIN_BIN_WIDTH + F.softplus(self.widths)
        heights = self.spline.MIN_BIN_HEIGHT + F.softplus(self.heights)
        lambdas = torch.sigmoid(self.lambdas)
        derivatives = F.softplus(self.derivatives)

        return (
            widths.expand(*batch_shape, *widths.shape),
            heights.expand(*batch_shape, *heights.shape),
            lambdas.expand(*batch_shape, *lambdas.shape),
            derivatives.expand(*batch_shape, *derivatives.shape),
        )

    @torch.no_grad()
    def marginalize(self, kept: list[int] | Tensor) -> LearnableLRS:
        r"""Return a spline restricted to the retained feature indices.

        Assumes `n_heads = (*heads, dims)`, with the final head dimension indexing
        features. `kept` selects the retained features by integer indices or a
        Boolean mask of length `dims`. Parameters are copied into a new module.
        """
        device = self.widths.device
        kept = torch.as_tensor(kept, device=device)
        if kept.dtype == torch.bool:
            assert kept.shape == (self.n_heads[-1],)
            num_kept = int(kept.sum().item())
            kept = kept.nonzero(as_tuple=False).squeeze(-1)
        else:
            assert kept.min() >= 0
            assert kept.max() < self.n_heads[-1]
            num_kept = len(kept)

        new_heads = (*self.n_heads[:-1], num_kept)
        new = LearnableLRS(
            num_heads=new_heads,
            num_bins=self.num_bins,
            x_bounds=self.x_bounds,
            y_bounds=self.y_bounds,
        ).to(device=device)

        # remove the specified variables from the parameters
        marg_widths = self.widths.index_select(dim=-2, index=kept)
        marg_heights = self.heights.index_select(dim=-2, index=kept)
        marg_lambdas = self.lambdas.index_select(dim=-2, index=kept)
        marg_derivatives = self.derivatives.index_select(dim=-2, index=kept)
        marg_x_center = self.x_center.index_select(dim=-1, index=kept)
        marg_y_center = self.y_center.index_select(dim=-1, index=kept)

        new.widths.copy_(marg_widths)
        new.heights.copy_(marg_heights)
        new.lambdas.copy_(marg_lambdas)
        new.derivatives.copy_(marg_derivatives)
        new.x_center.copy_(marg_x_center)
        new.y_center.copy_(marg_y_center)
        return new

    def encode_and_logabsdet(self, x: Tensor, /) -> tuple[Tensor, Tensor]:
        r"""Compute the forward flow and its log absolute Jacobian determinant.

        Args:
            x: input tensor of shape `(..., *n_heads, K)`

        Returns:
            y: transformed tensor of shape `(..., *n_heads, K)`
            ldj: log determinant of the Jacobian of shape `(..., *n_heads)`
        """
        batch_shape = x.shape[: -len(self.n_heads)] if self.n_heads else x.shape
        widths, heights, lambdas, derivatives = self.spline_parameters(batch_shape)
        y, logabsdet = self.spline.encode_and_logabsdet(
            x - self.x_center,
            widths=widths,
            heights=heights,
            lambdas=lambdas,
            derivatives=derivatives,
        )
        y = y + self.y_center
        return y, logabsdet.sum(dim=-1) if self.n_heads else logabsdet

    def decode_and_logabsdet(self, y: Tensor, /) -> tuple[Tensor, Tensor]:
        r"""Compute the inverse flow and its log absolute Jacobian determinant.

        Args:
            y: Input tensor of shape `(..., *n_heads, K)`.

        Returns:
            x: transformed tensor of shape `(..., *n_heads, K)`
            ldj: log determinant of the Jacobian of shape `(..., *n_heads)`
        """
        batch_shape = y.shape[: -len(self.n_heads)] if self.n_heads else y.shape
        widths, heights, lambdas, derivatives = self.spline_parameters(batch_shape)
        y = y - self.y_center
        x, logabsdet = self.spline.decode_and_logabsdet(
            y,
            widths=widths,
            heights=heights,
            lambdas=lambdas,
            derivatives=derivatives,
        )
        x = x + self.x_center
        return x, logabsdet.sum(dim=-1) if self.n_heads else logabsdet


class ConditionalLRS(nn.Module):
    r"""Conditional Linear Rational Spline."""

    width_model: nn.Module
    height_model: nn.Module
    lambda_model: nn.Module
    derivative_model: nn.Module
    spline: UnconstrainedLinearRationalSpline

    # buffers
    widths: Tensor
    heights: Tensor
    lambdas: Tensor
    derivatives: Tensor
    x_center: Tensor
    y_center: Tensor

    def __init__(
        self,
        dim_context: int,
        *,
        num_bins: int,
        num_heads: int | tuple[int, ...] = (),
        x_bounds: tuple[float, float],
        y_bounds: tuple[float, float],
        use_fp64: bool = True,
    ) -> None:
        super().__init__()
        self.head_shape = torch.Size(
            (num_heads,) if isinstance(num_heads, int) else num_heads
        )
        self.use_fp64 = use_fp64
        self.num_bins = num_bins
        self.x_bounds = x_bounds
        self.y_bounds = y_bounds
        self.spline = UnconstrainedLinearRationalSpline(use_fp64=use_fp64)
        self.dim_context = dim_context
        left, right = x_bounds
        bottom, top = y_bounds
        assert left < right
        assert bottom < top
        slope = (top - bottom) / (right - left)
        assert slope > 0.0
        width_init = (right - left) / self.num_bins
        height_init = (top - bottom) / self.num_bins
        min_bin_width = float(DEFAULT_MIN_BIN_WIDTH)
        min_bin_height = float(DEFAULT_MIN_BIN_HEIGHT)
        assert width_init > min_bin_width
        assert height_init > min_bin_height

        self.width_model = nn.Linear(dim_context, num_bins)
        self.height_model = nn.Linear(dim_context, num_bins)
        self.lambda_model = nn.Linear(dim_context, num_bins)
        self.derivative_model = nn.Linear(dim_context, num_bins + 1)
        self.x_center = nn.Parameter(torch.full(self.head_shape, 0.5 * (left + right)))
        self.y_center = nn.Parameter(torch.full(self.head_shape, 0.5 * (bottom + top)))

        with torch.no_grad():
            width_bias = inverse_softplus(
                torch.tensor(
                    width_init - min_bin_width, dtype=self.width_model.bias.dtype
                )
            ).item()
            height_bias = inverse_softplus(
                torch.tensor(
                    height_init - min_bin_height, dtype=self.height_model.bias.dtype
                )
            ).item()
            derivative_bias = inverse_softplus(
                torch.tensor(slope, dtype=self.derivative_model.bias.dtype)
            ).item()
            for module in (
                self.width_model,
                self.height_model,
                self.lambda_model,
                self.derivative_model,
            ):
                nn.init.zeros_(module.weight)
                nn.init.zeros_(module.bias)
            self.width_model.bias.fill_(width_bias)
            self.height_model.bias.fill_(height_bias)
            self.derivative_model.bias.fill_(derivative_bias)

        self.register_buffer("widths", None, persistent=False)
        self.register_buffer("heights", None, persistent=False)
        self.register_buffer("lambdas", None, persistent=False)
        self.register_buffer("derivatives", None, persistent=False)

    def forward(self, context: Tensor, /) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        r"""Condition the spline parameters on the given context tensor."""
        if context.shape[-1] != self.dim_context:
            raise ValueError(
                f"context dim must be {self.dim_context}, got {context.shape[-1]}"
            )
        work_dtype = torch.float64 if self.use_fp64 else context.dtype
        eps = torch.finfo(work_dtype).eps

        width_param = self.width_model(context).to(dtype=work_dtype)
        height_param = self.height_model(context).to(dtype=work_dtype)
        lambda_param = self.lambda_model(context).to(dtype=work_dtype)
        derivative_param = self.derivative_model(context).to(dtype=work_dtype)

        widths = self.spline.MIN_BIN_WIDTH + F.softplus(width_param)
        heights = self.spline.MIN_BIN_HEIGHT + F.softplus(height_param)
        lambdas = torch.sigmoid(lambda_param) * (1 - 2 * eps) + eps  # (ε, 1-ε)
        derivatives = F.softplus(derivative_param)
        self.widths = widths.detach()
        self.heights = heights.detach()
        self.lambdas = lambdas.detach()
        self.derivatives = derivatives.detach()
        return widths, heights, lambdas, derivatives

    def encode_and_logabsdet(
        self,
        x: Tensor,  # Float[..., *H, $K]
        context: Tensor,  # Float[..., *H, $K, M]
        /,
        *,
        valid_mask: Tensor | None = None,  # Bool[..., *H, $K]
    ) -> tuple[Tensor, Tensor]:  # Float[..., *H, $K], Float[..., *H]
        r"""Forward pass of the flow."""
        # Shape legend:
        # ...: batch_shape
        # *H: head_shape
        # $K: number of values (dynamic)
        # M: context dim (static)
        if valid_mask is not None:
            # sanitize arguments
            x = torch.where(valid_mask, x, 0.0)
            context = torch.where(valid_mask[..., None], context, 0.0)

        widths, heights, lambdas, derivatives = self(context)
        batch_ndim = x.ndim - len(self.head_shape) - 1
        x_center = self.x_center[(None,) * batch_ndim + (..., None)]  # (..., *H, 1)
        y_center = self.y_center[(None,) * batch_ndim + (..., None)]  # (..., *H, 1)

        y, logabsdet = self.spline.encode_and_logabsdet(
            x - x_center,
            widths=widths,
            heights=heights,
            lambdas=lambdas,
            derivatives=derivatives,
        )

        if valid_mask is not None:
            # sanitize results
            y = torch.where(valid_mask, y, nan)
            logabsdet = torch.where(valid_mask, logabsdet, 0.0)

        return y + y_center, logabsdet.sum(dim=-1)

    def decode_and_logabsdet(
        self,
        y: Tensor,  # Float[..., *H, $K]
        context: Tensor,  # Float[..., *H, $K, M]
        /,
        *,
        valid_mask: Tensor | None = None,  # Bool[..., *H, $K]
    ) -> tuple[Tensor, Tensor]:  # Float[..., *H, $K], Float[..., *H]
        r"""Inverse pass of the flow."""
        if valid_mask is not None:
            # sanitize arguments
            y = torch.where(valid_mask, y, 0.0)
            context = torch.where(valid_mask[..., None], context, 0.0)

        widths, heights, lambdas, derivatives = self(context)
        batch_ndim = y.ndim - len(self.head_shape) - 1
        x_center = self.x_center[(None,) * batch_ndim + (..., None)]  # (..., *H, 1)
        y_center = self.y_center[(None,) * batch_ndim + (..., None)]  # (..., *H, 1)

        x, logabsdet = self.spline.decode_and_logabsdet(
            y - y_center,
            widths=widths,
            heights=heights,
            lambdas=lambdas,
            derivatives=derivatives,
        )

        if valid_mask is not None:
            # sanitize results
            x = torch.where(valid_mask, x, nan)
            logabsdet = torch.where(valid_mask, logabsdet, 0.0)

        return x + x_center, logabsdet.sum(dim=-1)


class ConditionalSplineFlow(ModuleSequence[ConditionalLRS]):
    r"""Implements a sequence of conditional rational linear spline layers."""

    @classmethod
    def from_iterable(
        cls, layers: Iterable[ConditionalLRS], /
    ) -> ConditionalSplineFlow:
        r"""Create a ConditionalSplineFlow from an iterable of conditional LRS layers."""
        new = ConditionalSplineFlow.__new__(ConditionalSplineFlow)
        super(ConditionalSplineFlow, new).__init__(layers)
        return new

    def __init__(
        self,
        dim_context: int,
        *,
        num_heads: int | tuple[int, ...] = (),
        num_flow_layers: int,
        num_bins: int,
        x_bounds: tuple[float, float],
        y_bounds: tuple[float, float],
        use_fp64: bool = True,
    ) -> None:
        layers = [
            ConditionalLRS(
                dim_context,
                num_bins=num_bins,
                num_heads=num_heads,
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                use_fp64=use_fp64,
            )
            for _ in range(num_flow_layers)
        ]
        super().__init__(layers)

    def encode_and_logabsdet(
        self,
        x: Tensor,  # Float[..., *H, $K]
        context: Tensor,  # Float[..., *H, $K, D]
        /,
        *,
        valid_mask: Tensor | None = None,  # Bool[..., *H, $K]
    ) -> tuple[Tensor, Tensor]:  # Float[..., *H, $K], Float[..., *H]
        logabsdet = torch.zeros_like(x[..., 0])
        for layer in self:
            x, ldj = layer.encode_and_logabsdet(x, context, valid_mask=valid_mask)
            logabsdet = logabsdet + ldj
        return x, logabsdet

    def decode_and_logabsdet(
        self,
        y: Tensor,  # Float[..., *H, $K]
        context: Tensor,  # Float[..., *H, $K, D]
        /,
        *,
        valid_mask: Tensor | None = None,  # Bool[..., *H, $K]
    ) -> tuple[Tensor, Tensor]:  # Float[..., *H, $K], Float[..., *H]
        logabsdet = torch.zeros_like(y[..., 0])
        for layer in reversed(self):
            y, ldj = layer.decode_and_logabsdet(y, context, valid_mask=valid_mask)
            logabsdet = logabsdet + ldj
        return y, logabsdet


class SplineFlow(ModuleSequence[LearnableLRS]):
    r"""Implements a sequence of rational linear spline layers."""

    @classmethod
    def from_iterable(cls, layers: Iterable[LearnableLRS], /) -> SplineFlow:
        r"""Create a SplineFlow from an iterable of LRS layers."""
        new = SplineFlow.__new__(SplineFlow)
        super(SplineFlow, new).__init__(layers)
        return new

    def __init__(
        self,
        num_heads: int | tuple[int, ...] = (),
        *,
        num_flow_layers: int,
        num_bins: int,
        x_bounds: tuple[float, float],
        y_bounds: tuple[float, float],
        use_fp64: bool = True,
    ) -> None:
        layers = [
            LearnableLRS(
                num_heads,
                num_bins=num_bins,
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                use_fp64=use_fp64,
            )
            for _ in range(num_flow_layers)
        ]
        super().__init__(layers)

    def marginalize(self, variables: list[int] | Tensor) -> SplineFlow:
        r"""Marginalize out the specified variables."""
        return SplineFlow.from_iterable(layer.marginalize(variables) for layer in self)

    def encode_and_logabsdet(self, x: Tensor, /) -> tuple[Tensor, Tensor]:
        logabsdet = torch.zeros_like(x[..., 0]) if x.ndim else torch.zeros_like(x)
        for layer in self:
            x, ldj = layer.encode_and_logabsdet(x)
            logabsdet = logabsdet + ldj
        return x, logabsdet

    def decode_and_logabsdet(self, y: Tensor, /) -> tuple[Tensor, Tensor]:
        logabsdet = torch.zeros_like(y[..., 0]) if y.ndim else torch.zeros_like(y)
        for layer in reversed(self):
            y, ldj = layer.decode_and_logabsdet(y)
            logabsdet = logabsdet + ldj
        return y, logabsdet


def inverse_softplus(y: Tensor) -> Tensor:
    r"""Compute the inverse of the softplus function.

    For $y=\log(1+eˣ)>0$, the inverse is

    $$ x = \log(eʸ-1) = y + \log(1-e⁻ʸ) $$

    The implementation evaluates the last term as `log(-expm1(-y))` to avoid
    cancellation near zero.
    """
    return y + torch.log(-torch.expm1(-y))


class MultiHeadGaussian(nn.Module):
    r"""Implements a multi-head Gaussian distribution."""

    normalization_constant: Tensor
    r"""CONST: Normalization constant of a Gaussian distribution."""
    num_heads: Final[int]
    r"""CONST: Shape of heads."""
    num_features: Final[int]
    r"""CONST: Number of features in input."""

    # parameters/buffers
    means: Tensor
    r"""PARAM: Means of the Gaussians."""
    scale_tril: Tensor  # shape: (n_gaussians, n_inputs, n_inputs)
    r"""PARAM: Parameters determining the covariances."""

    # non-permanent buffers
    eye: Tensor
    r"""BUFFER: Identity matrix."""
    covs: Tensor
    r"""BUFFER: Covariances of the Gaussians."""
    cholesky_factor: Tensor  # shape: (n_gaussians, n_inputs, n_inputs)
    r"""BUFFER: Cholesky factor of the covariance matrix."""
    samples: Tensor
    r"""BUFFER: Stored samples when sampling."""
    latents: Tensor
    r"""BUFFER: Stored latents when evaluating log_probs."""
    log_probs: Tensor
    r"""BUFFER: Stored log_probs when evaluating log_probs."""

    @staticmethod
    def _sample_default_means(n_heads: int, n_feats: int) -> Tensor:
        r"""Sample default means $μᵢ∼𝓝(0,1)$, normalized."""
        means = torch.randn(n_heads, n_feats)
        means = means / means.norm(dim=-1, keepdim=True)
        return means

    @staticmethod
    def _sample_default_covs(n_heads: int, n_feats: int) -> Tensor:
        r"""Sample default covariances."""
        noise = (2 * torch.rand(n_heads, n_feats, n_feats) - 1) / (2 * n_feats)
        return torch.eye(n_feats) + noise

    def __init__(
        self,
        num_feats: int,
        *,
        num_heads: int,
        means: Tensor | None = None,
        covs: Tensor | None = None,
    ) -> None:
        super().__init__()

        # CONSTANTS
        self.num_heads = num_heads
        self.num_features = num_feats
        normalization_constant = (
            0.5 * self.num_features * math.log(2 * math.pi)
        )  # -log (2π)^{-k/2}
        self.register_buffer(
            "normalization_constant", torch.tensor(normalization_constant)
        )
        self.register_buffer("eye", torch.eye(num_feats, dtype=torch.bool))

        # BUFFERS
        self.register_buffer("covs", torch.empty(0), persistent=False)
        self.register_buffer("cholesky_factor", torch.empty(0), persistent=False)
        self.register_buffer("samples", torch.empty(0), persistent=False)
        self.register_buffer("latents", torch.empty(0), persistent=False)
        self.register_buffer("log_probs", torch.empty(0), persistent=False)

        # initialize the means
        self.means = nn.Parameter(
            torch.as_tensor(means)
            if means is not None
            else self._sample_default_means(num_heads, num_feats)
        )
        # initialize the covariances
        self.scale_tril = nn.Parameter(  # not a parameter!
            torch.as_tensor(covs).tril()
            if covs is not None
            else self._sample_default_covs(num_heads, num_feats).tril()
        )

        assert self.means.shape == (num_heads, num_feats)
        assert self.scale_tril.shape == (num_heads, num_feats, num_feats)

    @torch.no_grad()
    def marginalize(self, kept: list[int] | Tensor, /) -> MultiHeadGaussian:
        r"""Marginalize the distribution over the given indices.

        Given p(x,y) = 𝓝(μ, Σ), μ=[μₓ, μᵧ], Σ=[[Σₓₓ, Σₓᵧ], [Σᵧₓ, Σᵧᵧ]],
        the marginal distribution p(y) is given by 𝓝(μᵧ, Σᵧᵧ).
        """
        device = self.means.device
        kept = torch.as_tensor(kept, device=device)

        if kept.dtype == torch.bool:
            assert kept.shape == (self.num_features,)
            num_kept = int(kept.sum().item())
        else:
            assert kept.min() >= 0
            assert kept.max() < self.num_features
            num_kept = len(kept)

        orig_means = self.means
        marg_means = orig_means[:, kept]
        orig_covs = self.get_covariance()
        marg_covs = orig_covs[..., kept, :][..., :, kept]
        marg_chol = cholesky(marg_covs)
        marg_diag = marg_chol.diagonal(dim1=-2, dim2=-1)
        marg_tril = torch.where(
            self.eye[..., kept, :][..., :, kept],
            self._map_diagonal_inverse(marg_diag).unsqueeze(-1),
            marg_chol,
        )

        marg_model = MultiHeadGaussian(
            num_heads=self.num_heads,
            num_feats=num_kept,
        ).to(device=device)
        marg_model.means.copy_(marg_means)
        marg_model.scale_tril.copy_(marg_tril)

        # double check covariance match
        assert torch.allclose(marg_covs, marg_model.get_covariance())

        return marg_model

    @torch.no_grad()
    def condition(
        self, variables: list[int] | Tensor, values: list[float] | Tensor, /
    ) -> MultiHeadGaussian:
        r"""Condition the distribution on the given indices and values.

        For a joint Gaussian $p(u,v)=𝓝(μ,Σ)$ with mean blocks $μᵤ, μᵥ$ and
        covariance blocks $Σᵤᵤ, Σᵤᵥ, Σᵥᵤ, Σᵥᵥ$, the conditional distribution is

        $$ p(u∣v=v⁎) = 𝓝(μᵤ + ΣᵤᵥΣᵥᵥ⁻¹(v⁎-μᵥ), Σᵤᵤ - ΣᵤᵥΣᵥᵥ⁻¹Σᵥᵤ) $$

        The implementation factors $Σᵥᵥ=LLᵀ$ and uses triangular solves:

        $$\begin{aligned}
            S &= L⁻¹Σᵥᵤ, & s &= L⁻¹(v⁎-μᵥ) \\
            μᵤ∣ᵥ &= μᵤ + Sᵀs, & Σᵤ∣ᵥ &= Σᵤᵤ - SᵀS
        \end{aligned}$$

        Args:
            variables: Indices of the features to condition on.
            values: Observed values for those features.

        Returns:
            A new Gaussian over the remaining features, with copied parameters.
        """
        device = self.means.device
        values = torch.as_tensor(values, device=device)
        variables = torch.as_tensor(variables, device=device)
        remaining = torch.tensor(
            [i for i in range(self.num_features) if i not in variables],
            device=device,
        )
        assert variables.max() < self.num_features
        assert variables.shape == values.shape[-1:]

        mu_u = self.means[:, remaining]
        mu_v = self.means[:, variables]
        orig_covs = self.get_covariance()
        sigma_uu = orig_covs[..., remaining, :][..., :, remaining]
        # sigma_uv = orig_covs[..., remaining, :][..., :, variables]
        sigma_vu = orig_covs[..., variables, :][..., :, remaining]
        sigma_vv = orig_covs[..., variables, :][..., :, variables]

        L = cholesky(sigma_vv)
        S = solve_triangular(L, sigma_vu, upper=False)  # S = L⁻¹ Σᵤᵥ, s = L⁻¹(v⁎ - μᵥ)
        s = solve_triangular(L, (values - mu_v).unsqueeze(-1), upper=False)
        cond_means = mu_u + torch.einsum("kpm, kpd -> km", S, s)  # μᵤ + Sᵀ s
        cond_covs = sigma_uu - torch.einsum("kpm, kpn -> kmn", S, S)  # Σᵤᵤ - Sᵀ S
        cond_chol = cholesky(cond_covs)

        # convert cholesky factor to unconstrained parameters (reverting softplus)
        tril_diag = self._map_diagonal_inverse(cond_chol.diagonal(dim1=-2, dim2=-1))
        cond_tril = torch.where(
            self.eye[..., remaining, :][..., :, remaining],
            tril_diag.unsqueeze(-1),
            cond_chol,
        )

        cond_model = MultiHeadGaussian(
            num_heads=self.num_heads,
            num_feats=self.num_features - len(variables),
        ).to(device=device)

        cond_model.means.copy_(cond_means)
        cond_model.scale_tril.copy_(cond_tril)

        # double check covariance match
        assert torch.allclose(cond_covs, cond_model.get_covariance())

        return cond_model

    def _map_diagonal(self, diag: Tensor) -> Tensor:
        r"""Map the diagonal of the Cholesky factor to positive values."""
        return F.softplus(diag) + 1e-6

    def _map_diagonal_inverse(self, diag: Tensor) -> Tensor:
        r"""Map the diagonal of the Cholesky factor to unconstrained values."""
        return inverse_softplus(diag - 1e-6)

    def get_cholesky(self) -> Tensor:
        r"""Compute Cholesky factor of covariance matrix."""
        lower = self.scale_tril.tril()
        diag = lower.diagonal(dim1=-2, dim2=-1)
        diag = self._map_diagonal(diag)
        # (D, D), (M, D, 1), (M, D, D) -> (M, D, D)
        self.cholesky_factor = torch.where(self.eye, diag.unsqueeze(-1), lower)
        return self.cholesky_factor

    def get_covariance(self) -> Tensor:
        r"""Compute covariance matrix from Cholesky factor."""
        L = self.get_cholesky()  # M x D x D
        self.covs = torch.einsum("mij,mkj->mik", L, L)  # L Lᵀ
        return self.covs

    def forward(self, x: Tensor) -> Tensor:
        r"""Transform $x ↦ y = Lx + μ$.

        Args:
            x: Input tensor with shape `(..., H, D)`.

        Returns:
            y: Transformed tensor with shape `(..., H, D)`.
        """
        L = self.get_cholesky()
        y = self.means + torch.einsum("...mj, mij -> ...mi", x, L)
        return y

    def inverse(self, y: Tensor) -> tuple[Tensor, Tensor]:
        r"""Transform $y ↦ x = L⁻¹(y-μ)$.

        Args:
            y: Input tensor with shape `(..., H, D)`.

        Returns:
            x: Transformed tensor with shape `(..., H, D)`.
            ldj: Log absolute Jacobian determinant with shape `(H,)`.
        """
        L = self.get_cholesky()

        # compute z = L⁻¹(x-μ)
        y = y - self.means
        y = y.unsqueeze(-1)  # (..., H, D) -> (..., H, D, 1)
        # (..., D, D), (..., D, 1) -> (..., D, 1)
        u = solve_triangular(L, y, upper=False)
        u = u.squeeze(-1)  # (..., D, 1) -> (..., D)

        # compute log |det L⁻¹| = - log |det L|
        #      = -log ∏ᵢ Lᵢᵢ = -∑ᵢ log Lᵢᵢ
        ldj = -L.diagonal(dim1=-2, dim2=-1).log().sum(-1)
        return u, ldj

    def sample(
        self, size: int | tuple[int, ...], *, rng: Generator | None = None
    ) -> Tensor:
        r"""Sample from the model.

        Args:
            size: Leading sample shape.
            rng: Optional random number generator to use for sampling.

        Returns:
            u: Sample with shape `(..., H, D)`.
        """
        shape = (size,) if isinstance(size, int) else size
        shape = (*shape, self.num_heads, self.num_features)
        z = torch.randn(
            *shape,
            device=self.normalization_constant.device,
            generator=rng,
        )
        u = self.forward(z)
        self.samples = u  # store buffer for post-hoc analysis
        return u

    def log_prob(self, u: Tensor, /) -> Tensor:
        r"""Compute the log-likelihood of the input.

        Args:
            u: Input tensor with shape `(..., H, D)`.

        Returns:
            log_prob: Log-likelihoods with shape `(..., H)`.
        """
        self.latents = u  # store buffer for post-hoc analysis

        # parse through the gaussians
        z, ldj = self.inverse(u)

        # compute the base log-likelihood
        # log p(u) = -½ D log(2π) - ½‖z‖² - log|det L|
        log_prob = -self.normalization_constant - 0.5 * (z * z).sum(-1)  # (..., H)
        log_prob = log_prob + ldj  # (..., H)
        self.log_probs = log_prob  # store buffer for post-hoc analysis
        return log_prob


class MarginalizableNormalizingFlow(nn.Module):
    r"""Implements a Marginalizable Normalizing Flow (unconditional density model)."""

    num_features: Final[int]
    r"""Number of features in input."""
    num_components: Final[int]
    r"""Number of mixture components."""
    num_flow_layers: Final[int]
    r"""Number of rational linear spline layers."""
    num_bins: Final[int]
    r"""Number of bins in the rational linear splines."""
    bounds: Final[tuple[float, float]]
    r"""Tail bound of the rational linear splines."""

    mixture_params: Tensor  # shape: (n_gaussians,)
    r"""PARAM: Parameters determining the weights."""

    # buffers
    mixture_weights: Tensor
    r"""BUFFER: Mixture weights of the Gaussians."""
    mixture_logits: Tensor
    r"""BUFFER: Mixture weight logits log wₖ."""
    sample_indices: Tensor
    r"""BUFFER: Indices of the mixture components."""
    latents: Tensor
    r"""BUFFER: Latent state of the model."""
    log_probs_per_head: Tensor
    r"""BUFFER: NLL of each Gaussian component."""
    log_probs: Tensor
    r"""BUFFER: NLL of the Gaussian base distribution."""
    samples: Tensor
    r"""BUFFER: Samples from the model."""
    logits: Tensor
    r"""BUFFER: Mixture logits."""

    # submodules
    flow: SplineFlow
    base: MultiHeadGaussian

    def __init__(
        self,
        num_feats: int,
        *,
        num_heads: int,
        num_flow_layers: int,
        num_bins: int = 16,
        bounds: tuple[float, float] = (-5, +5),
    ) -> None:
        super().__init__()
        # constants
        self.num_features = num_feats
        self.num_flow_layers = num_flow_layers
        self.num_components = num_heads
        self.num_bins = num_bins
        self.bounds = bounds if isinstance(bounds, tuple) else (bounds, bounds)

        # parameters
        initial_mixture = torch.ones(num_heads) / num_heads  # initialize 𝜔 = 1/M
        self.mixture_params = nn.Parameter(initial_mixture)

        # non-permanent buffers
        self.register_buffer("mixture_weights", torch.empty(0), persistent=False)
        self.register_buffer("mixture_logits", torch.empty(0), persistent=False)
        self.register_buffer("sample_indices", torch.empty(0), persistent=False)
        self.register_buffer("latents", torch.empty(0), persistent=False)
        self.register_buffer("samples", torch.empty(0), persistent=False)
        self.register_buffer("log_probs", torch.empty(0), persistent=False)
        self.register_buffer("log_probs_per_head", torch.empty(0), persistent=False)

        # NOTE: splines should be local, so instead of mapping fixed [left, right] -> [bottom, top]
        #  we should perform an offset accoring to the mean of each gaussian.

        # submodules
        self.flow = SplineFlow(
            (num_heads, num_feats),
            num_flow_layers=num_flow_layers,
            num_bins=num_bins,
            x_bounds=self.bounds,
            y_bounds=self.bounds,
        )
        self.base = MultiHeadGaussian(num_heads=num_heads, num_feats=num_feats)

    def get_mixture_weights(self) -> Tensor:
        r"""Compute mixture weights from mixture parameters."""
        weights = self.mixture_params.softmax(dim=0)
        self.mixture_weights = weights
        return weights

    def get_mixture_logits(self) -> Tensor:
        r"""Compute mixture logits from mixture parameters."""
        logits = self.mixture_params.log_softmax(dim=0)
        self.mixture_logits = logits
        return logits

    def log_prob(self, inputs: Tensor, /) -> Tensor:
        r"""Compute the log-likelihood of the input."""
        # (..., D) -> ...

        # create copy for each component (..., D) -> (..., H, D)
        x = inputs.unsqueeze(-2).repeat_interleave(self.num_components, dim=-2)

        # ℹ️ TRICK - shift by mean
        # x = x - self.base.means

        # parse through the flow
        u, log_det_flow = self.flow.encode_and_logabsdet(x)

        # ℹ️ TRICK - shift by mean
        # u = u + self.base.means

        self.latents = u  # store buffer for post-hoc analysis

        # compute the base log probability
        #  NOTE: shape (..., H) instead of (..., H, D), since operations are element-wise
        log_probs = self.base.log_prob(u) + log_det_flow  # (..., H)
        self.log_probs_per_head = log_probs  # store log pₖ(x) in buffer

        # compute the mixture logits
        logits = self.get_mixture_logits()  # (H)

        # (..., M), (..., M) -> ...
        log_prob = (logits + log_probs).logsumexp(dim=-1)  # (H), (..., H) -> (...)
        self.log_probs = log_prob  # store log p(x) in buffer
        return log_prob

    def sample(self, num: int, *, rng: Generator | None = None) -> Tensor:
        r"""Sample from the model."""
        # sample from the base distribution
        u = self.base.sample(num, rng=rng)
        self.latents = u  # store buffer for post-hoc analysis

        # ℹ️ TRICK - shift by mean
        # u = u - self.base.means

        x, _ = self.flow.decode_and_logabsdet(u)

        # ℹ️ TRICK - shift by mean
        # x = x + self.base.means

        # select mixture components (N, M, D), (N) -> (N, D)
        select = self.sample_mixture(num, rng=rng)
        idx = torch.arange(num, device=select.device)
        samples = x[idx, select]  # NOTE: this is NOT the same as x[:, idx]
        self.samples = samples  # store buffer for post-hoc analysis
        return samples

    def sample_mixture(
        self, num: int, *, rng: Generator | None = None
    ) -> Tensor:  # shape: N
        r"""Return indices of the mixture."""
        p = self.get_mixture_weights()
        indices = torch.multinomial(p, num, replacement=True, generator=rng)
        self.sample_indices = indices  # save buffer for post-hoc analysis
        return indices

    @torch.no_grad()
    def marginalize(self, kept: list[int] | Tensor) -> MarginalizableNormalizingFlow:
        r"""Return a new MarginalizableNormalizingFlow with the specified features marginalized out."""
        device = self.mixture_params.device

        kept = torch.as_tensor(kept, device=device)
        if kept.dtype == torch.bool:
            assert kept.shape == (self.num_features,)
            num_kept = int(kept.sum().item())
        else:
            assert kept.min() >= 0
            assert kept.max() < self.num_features
            num_kept = len(kept)

        new = MarginalizableNormalizingFlow(
            num_feats=num_kept,
            num_heads=self.num_components,
            num_flow_layers=self.num_flow_layers,
            num_bins=self.num_bins,
            bounds=self.bounds,
        ).to(device=device)
        new.mixture_params.copy_(self.mixture_params)
        new.flow = self.flow.marginalize(kept)
        new.base = self.base.marginalize(kept)

        return new

    @torch.no_grad()
    def condition(
        self, variables: list[int] | Tensor, values: list[float] | Tensor
    ) -> MarginalizableNormalizingFlow:
        r"""Return a new MarginalizableNormalizingFlow with the specified features conditioned on the given values.

        Since p(x) = ∑ₖ wₖpₖ(f⁻¹(x))|det Jₖ(f⁻¹(x))|, we can compute the conditional mixture weights as follows:
        we have p(x∣y) = ∑ₖ wₖ'pₖ(f⁻¹(x)∣y)|det Jₖ(f⁻¹(x))|,
        where log wₖ' = log wₖ + log pₖ(y) - log p(y).
        """
        device = self.mixture_params.device
        dtype = self.mixture_params.dtype
        values = torch.as_tensor(values, device=device, dtype=dtype)
        assert values.shape == (len(variables),)
        variables = torch.as_tensor(variables, device=device)
        remaining = torch.tensor(
            [i for i in range(self.num_features) if i not in variables], device=device
        )
        marg_ndim = len(variables)
        cond_ndim = len(remaining)

        # compute the conditional mixture weights
        # log wₖ' = log wₖ + log pₖ(v⁎) - log p(v⁎)
        marg_model = self.marginalize(variables)  # p(v)
        log_p_v = marg_model.log_prob(values)  # log p(v⁎), shape=()
        log_p_v_k = marg_model.log_probs_per_head  # log pₖ(v⁎), shape=(H)
        log_w_k = marg_model.mixture_logits
        log_w = log_w_k + log_p_v_k - log_p_v

        # compute the conditional base distribution
        marg_flow = self.flow.marginalize(variables)
        latent_values, _ = marg_flow.encode_and_logabsdet(values)
        assert latent_values.shape == (self.num_components, marg_ndim)

        cond_model = MarginalizableNormalizingFlow(  # p(u | v)
            num_feats=cond_ndim,
            num_heads=self.num_components,
            num_flow_layers=self.num_flow_layers,
            num_bins=self.num_bins,
            bounds=self.bounds,
        ).to(device=device)

        cond_model.mixture_params.copy_(log_w)
        cond_model.flow = self.flow.marginalize(remaining)
        cond_model.base = self.base.condition(variables, latent_values)

        return cond_model


class PositionalEmbedding(nn.Module):
    r"""Time2Vec positional embedding.

    References:
        - Time2Vec: Learning a Vector Representation of Time \
          <https://arxiv.org/abs/1907.05321>
    """

    def __init__(self, num_frequencies: int) -> None:
        super().__init__()
        self.num_freq = num_frequencies
        self.frequencies = nn.Parameter(
            torch.logspace(0, num_frequencies - 1, num_frequencies, base=2.0)
        )
        self.offsets = nn.Parameter(torch.zeros(num_frequencies))

    # (...,) -> (..., F+1)
    def forward(self, t: Tensor, /) -> Tensor:
        r"""Compute the positional embedding for the given time step."""
        # sin(at+b)
        t = t.unsqueeze(-1)  # (..., 1)
        z = F.linear(t, self.frequencies[..., None], self.offsets)  # (..., F)
        return torch.cat([t, z.sin()], dim=-1)


class ChannelEmbedding(nn.Module):
    r"""Channel embedding (one-hot)."""

    def __init__(self, num_channels: int) -> None:
        super().__init__()
        self.num_channels = num_channels

    # (...) -> (..., C)
    def forward(self, c: Tensor, /) -> Tensor:
        valid = c >= 0  # invalid values marked with -1
        c = torch.where(valid, c, 0)
        e = F.one_hot(c, num_classes=self.num_channels).float()
        return torch.where(valid[..., None], e, nan)


class MultiHeadAttention(nn.Module):
    r"""Computes residual multi-head attention.

    $$\begin{aligned}
        hᵢ &= \operatorname{Attn}(QWᵢᵠ, KWᵢᵏ, VWᵢᵛ)    \\
        y &= Q + \operatorname{concat}(h₁, …, h_{H})Wᵒ
    \end{aligned}$$
    """

    def __init__(
        self,
        q_dim: int,
        k_dim: int,
        v_dim: int,
        *,
        dim_head: int,
        num_heads: int,
        bias: bool = True,
    ) -> None:
        super().__init__()

        self.q_dim = q_dim
        self.dim_head = dim_head
        self.dim_hidden = dim_head * num_heads
        self.num_heads = num_heads

        self.q_proj = nn.Linear(q_dim, self.dim_hidden, bias=bias)
        # A key bias adds the same constant to every logit for a fixed query, so
        # softmax cancels it and the parameter cannot affect the attention map.
        self.k_proj = nn.Linear(k_dim, self.dim_hidden, bias=False)
        self.v_proj = nn.Linear(v_dim, self.dim_hidden, bias=bias)
        self.out_proj = nn.Linear(self.dim_hidden, q_dim, bias=bias)

    def forward(
        self,
        x_q: Tensor,  # Float[..., $Q, d_q]
        x_k: Tensor,  # Float[..., $X, d_k]
        x_v: Tensor,  # Float[..., $X, d_v]
        /,
        *,
        query_mask: Tensor | None = None,  # Bool[..., $Q]
        key_mask: Tensor | None = None,  # Bool[..., $X]
    ) -> Tensor:  # Float[..., $Q, d_q]
        # sanitize arguments
        if query_mask is not None:
            x_q = torch.where(query_mask[..., :, None], x_q, 0.0)
        if key_mask is not None:
            x_k = torch.where(key_mask[..., :, None], x_k, 0.0)
            x_v = torch.where(key_mask[..., :, None], x_v, 0.0)

        q = self.q_proj(x_q)  # (..., $Q, H×d_h)
        k = self.k_proj(x_k)  # (..., $X, H×d_h)
        v = self.v_proj(x_v)  # (..., $X, H×d_h)

        q = q.unflatten(-1, (self.num_heads, self.dim_head))  # (..., $Q, H, d_h)
        k = k.unflatten(-1, (self.num_heads, self.dim_head))  # (..., $X, H, d_h)
        v = v.unflatten(-1, (self.num_heads, self.dim_head))  # (..., $X, H, d_h)

        h = F.scaled_dot_product_attention(  # Float[..., H, $Q, d_h]
            q.swapaxes(-2, -3),  # Float[..., H, $Q, d_h]
            k.swapaxes(-2, -3),  # Float[..., H, $X, d_h]
            v.swapaxes(-2, -3),  # Float[..., H, $X, d_h]
            attn_mask=(  # (..., 1, 1, $X)
                key_mask[..., None, None, :] if key_mask is not None else None
            ),
            dropout_p=0.0,
        )
        # recombine heads
        h = h.swapaxes(-2, -3).flatten(-2)  # (..., $Q, H×d_h)
        y = x_q + self.out_proj(h)  # (..., $Q, d_q)

        # sanitize results
        if query_mask is not None:
            y = torch.where(query_mask[..., None], y, nan)  # mask out invalid queries

        return y


class MixtureWeightsModel(nn.Module):
    r"""Implements the mixture model used by moses.

    Given mixture-query embeddings `β ∈ ℝᶜˣᴹ` and a sequence of encoder
    embeddings `h ∈ ℝᴺˣᴰ`, this module returns one mixture log-weight vector
    per batch element.

    The paper writes

    $$ w = softmax(MHA(β, 𝐡, 𝐡)) $$

    We interpret this as a shorthand for the attention map induced by the
    learned queries `β` over the sequence `h`: multi-head attention
    produces one attended embedding per query, which is then projected to a
    scalar logit and normalized across the query axis.
    """

    num_components: Final[int]
    num_heads: Final[int]
    dim_input: Final[int]
    dim_hidden: Final[int]
    mixture_queries: Tensor
    attention: MultiHeadAttention
    output_proj: nn.Linear

    # buffers
    samples: Tensor
    log_probs: Tensor

    def __init__(
        self,
        *,
        dim_input: int,
        dim_hidden: int,
        num_components: int,
        num_attn_heads: int,
    ) -> None:
        super().__init__()
        if num_components <= 0:
            raise ValueError(f"{num_components=} must be positive.")
        if num_attn_heads <= 0:
            raise ValueError(f"{num_attn_heads=} must be positive.")
        if dim_input <= 0:
            raise ValueError(f"{dim_input=} must be positive.")
        if dim_hidden <= 0:
            raise ValueError(f"{dim_hidden=} must be positive.")
        if dim_hidden % num_attn_heads != 0:
            raise ValueError(f"{dim_hidden=} must be divisible by {num_attn_heads=}.")

        self.num_components = num_components
        self.num_heads = num_attn_heads
        self.dim_input = dim_input
        self.dim_hidden = dim_hidden

        self.mixture_queries = nn.Parameter(  # (C, M)
            torch.empty(num_components, dim_hidden),
        )
        nn.init.xavier_normal_(self.mixture_queries)

        # All component logits are jointly log-normalized, so additive attention
        # biases either cancel identically (output bias) or only inject a shared
        # shift through the value path. Disabling biases avoids structurally
        # weak or unidentifiable parameters in this gating block.
        self.attention = MultiHeadAttention(
            q_dim=dim_hidden,
            k_dim=dim_input,
            v_dim=dim_input,
            dim_head=dim_hidden // num_attn_heads,
            num_heads=num_attn_heads,
            bias=False,
        )
        self.output_proj = nn.Linear(dim_hidden, 1, bias=False)

        self.register_buffer("samples", None, persistent=False)
        self.register_buffer("log_probs", None, persistent=False)

    def forward(
        self,
        embeddings: Tensor,  # Float[..., $N, M]
        *,
        valid_mask: Tensor,  # Bool[..., $N]
    ) -> Tensor:  # (..., D), one normalized log-weight vector per batch element
        r"""Compute one mixture log-weight vector per batch element.

        Args:
            embeddings: Sequence embeddings with shape `(..., N, M)`.
            valid_mask: Optional boolean mask selecting valid sequence entries.
                If omitted, it is inferred from finite rows of `embeddings`.

        Returns:
            Mixture log-weights with shape `(..., D)`. Each batch element
            log-normalizes across the mixture-query axis.
        """
        *batch_shape, seq_len, dim = embeddings.shape

        assert dim == self.dim_input
        assert valid_mask.dtype == torch.bool
        assert valid_mask.shape == (*batch_shape, seq_len)

        queries = self.mixture_queries.expand(
            *batch_shape,
            self.num_components,
            self.dim_hidden,
        )
        attended = self.attention(  # (..., D, M)
            queries,
            embeddings,
            embeddings,
            key_mask=valid_mask,
        )
        logits = self.output_proj(attended).squeeze(-1)  # (..., D)

        return logits.log_softmax(dim=-1)  # (..., D)

    def _gather_log_weights(
        self,
        indices: Tensor,  # Long[*S, ...]
        log_weights: Tensor,  # Float[..., D]
        /,
    ) -> Tensor:  # Float[*S, ...]
        r"""Select component log-weights for batched sample indices."""
        sample_ndim = indices.ndim - (log_weights.ndim - 1)
        return torch.take_along_dim(
            log_weights[(None,) * sample_ndim],
            indices[..., None],
            dim=-1,
        ).squeeze(-1)

    def sample_from_weights(
        self,
        size: int | tuple[int, ...],  # *S
        log_weights: Tensor,  # Float[..., D]
        /,
        *,
        rng: Generator | None = None,
    ) -> Tensor:  # Long[*S, ...]
        r"""Sample component indices with leading sample axes."""
        sample_shape = (size,) if isinstance(size, int) else size
        batch_shape = log_weights.shape[:-1]
        probs = log_weights.exp()  # (B, D)
        flat_samples = torch.multinomial(  # (B, S)
            probs.reshape(-1, self.num_components),  # (B, D)
            num_samples=math.prod(sample_shape),  # S
            replacement=True,
            generator=rng,
        )
        return flat_samples.mT.reshape((*sample_shape, *batch_shape))  # (*S, ...)

    def log_prob(
        self,
        indices: Tensor,  # Long[*S, ...]
        /,
        embeddings: Tensor,  # Float[..., $N, M]
        valid_mask: Tensor,  # Bool[..., $N]
    ) -> Tensor:  # Float[*S, ...]
        log_weights = self.forward(embeddings, valid_mask=valid_mask)
        log_prob = self._gather_log_weights(indices, log_weights)
        self.log_probs = log_prob
        return log_prob

    def sample(
        self,
        size: int | tuple[int, ...] = (),  # *S
        *,
        embeddings: Tensor,  # Float[..., $N, M]
        valid_mask: Tensor,  # Bool[..., $N]
        rng: Generator | None = None,
    ) -> Tensor:  # Long[*S, ...]
        log_weights = self.forward(embeddings, valid_mask=valid_mask)
        samples = self.sample_from_weights(size, log_weights, rng=rng)
        self.samples = samples
        return samples

    def sample_and_log_prob(
        self,
        size: int | tuple[int, ...] = (),  # *S
        *,
        embeddings: Tensor,  # Float[..., $N, M]
        valid_mask: Tensor,  # Bool[..., $N]
        rng: Generator | None = None,
    ) -> tuple[Tensor, Tensor]:  # Long[*S, ...], Float[*S, ...]
        log_weights = self.forward(embeddings, valid_mask=valid_mask)
        samples = self.sample_from_weights(size, log_weights, rng=rng)
        log_prob = self._gather_log_weights(samples, log_weights)
        self.samples = samples
        self.log_probs = log_prob
        return samples, log_prob


class SeparableEncoder(nn.Module):
    r"""Encode context observations and query positions with attention.

    $$
    \def\onehot{\operatorname{one\_hot}}
    \def\posembed{\operatorname{pos\_embed}}
    \begin{aligned}
        𝐱 &= [\posembed(t), \onehot(c), v] \\
        𝐪 &= [\posembed(t), \onehot(c)] \\
        𝐡ᵒᵇˢ &= \operatorname{MHA}(Wˣ𝐱, Wˣ𝐱, Wˣ𝐱) \\
        𝐡 &= Wʰ\operatorname{MHA}(Wᵠ𝐪, 𝐡ᵒᵇˢ, 𝐡ᵒᵇˢ)
    \end{aligned}$$
    """

    def __init__(
        self,
        *,
        num_channels: int,
        dim_output: int,
        num_heads: int | tuple[int, ...] = (),
        dim_head: int = 128,
        num_attn_heads: int = 4,
        num_frequencies: int = 10,
    ) -> None:
        super().__init__()
        self.dim_output = dim_output
        self.num_channels = num_channels
        self.head_shape = (num_heads,) if isinstance(num_heads, int) else num_heads
        self.head_count = math.prod(self.head_shape)

        self.positional_embedding = PositionalEmbedding(num_frequencies)
        self.channel_embedding = ChannelEmbedding(num_channels)
        self.ctx_embed_dim = (num_frequencies + 1) + num_channels + 1
        self.qry_embed_dim = (num_frequencies + 1) + num_channels

        self.context_input_proj = nn.Linear(self.ctx_embed_dim, dim_output)
        self.query_input_proj = nn.Linear(self.qry_embed_dim, dim_output)
        self.context_self_attention = MultiHeadAttention(
            q_dim=dim_output,
            k_dim=dim_output,
            v_dim=dim_output,
            dim_head=dim_head,
            num_heads=num_attn_heads,
        )
        self.cross_attention = MultiHeadAttention(
            q_dim=dim_output,
            k_dim=dim_output,
            v_dim=dim_output,
            dim_head=dim_head,
            num_heads=num_attn_heads,
        )
        self.head_proj = nn.Linear(dim_output, self.head_count * dim_output)

    def forward(
        self,
        *,
        query_times: Tensor,  # Float[..., $Q], padded with NaN
        query_channels: Tensor,  # Long[..., $Q], padded with -1
        query_valid: Tensor | None = None,  # Bool[..., $Q],
        context_times: Tensor,  # Float[..., $X], padded with NaN
        context_channels: Tensor,  # Long[..., $X], padded with -1
        context_values: Tensor,  # Float[..., $X], padded with NaN
        context_valid: Tensor | None = None,  # Bool[..., $X],
    ) -> tuple[Tensor, Tensor]:  # Float[..., $X, M], Float[..., *H, $Q, M]
        r"""Compute context embeddings and embeddings for each query and head.

        Args:
            query_times: Query timestamps with shape `(..., Q)`.
                Invalid or padded positions should be encoded as `NaN`
                when `query_valid` is omitted.
            query_channels: Query channel indices with shape `(..., Q)`.
                Invalid or padded positions should be encoded as `-1`.
            query_valid: Optional boolean mask with shape `(..., Q)` marking
                valid query positions. If omitted, validity is inferred from `query_times`.
            context_times: Context timestamps with shape `(..., X)`.
                Invalid or padded positions should be encoded as `NaN`
                when `context_valid` is omitted.
            context_channels: Context channel indices with shape `(..., X)`.
                Invalid or padded positions should be encoded as `-1`.
            context_values: Context values with shape `(..., X)`.
                Invalid or padded positions should be encoded as `NaN`.
            context_valid: Optional boolean mask with shape `(..., X)`
                marking valid context positions. If omitted, validity is
                inferred from `context_times` and `context_values`.

        Returns:
            𝐡ᵒᵇˢ: Context embeddings with shape `(..., X, M)`.
            𝐡: Per-query embeddings with shape `(..., *head_shape, Q, M)`.
        """
        qry_valid = ~query_times.isnan() if query_valid is None else query_valid
        ctx_valid = (
            ~(context_times.isnan() | context_values.isnan())
            if context_valid is None
            else context_valid
        )

        context_times = context_times.masked_fill(~ctx_valid, 0.0)
        query_times = query_times.masked_fill(~qry_valid, 0.0)

        x = torch.cat(  # (..., $X, M₁)
            [
                self.positional_embedding(context_times),
                self.channel_embedding(context_channels),
                context_values.unsqueeze(-1),
            ],
            dim=-1,
        )

        q = torch.cat(  # (..., $Q, M₂)
            [
                self.positional_embedding(query_times),
                self.channel_embedding(query_channels),
            ],
            dim=-1,
        )

        h_obs = self.context_input_proj(x.nan_to_num(0.0))
        h_obs = self.context_self_attention(  # (..., $X, M)
            h_obs, h_obs, h_obs, query_mask=ctx_valid, key_mask=ctx_valid
        )
        h_q = self.query_input_proj(q.nan_to_num(0.0))
        h_mix = self.cross_attention(  # (..., $Q, M)
            h_q, h_obs, h_obs, query_mask=qry_valid, key_mask=ctx_valid
        )
        h_mix = self.head_proj(h_mix.nan_to_num(0.0))  # (..., $Q, *H×M)
        h_mix = h_mix.reshape(  # (..., $Q, *H, M)
            *query_times.shape, *self.head_shape, self.dim_output
        ).movedim(query_times.ndim - 1, -2)  # (..., *H, $Q, M)
        return (
            h_obs.masked_fill(~ctx_valid[..., None], nan),
            h_mix.masked_fill(~qry_valid[..., None, :, None], nan),
        )


class ConditionalGaussian(nn.Module):
    r"""Conditional Gaussian with a low-rank covariance update.

    Compared with the original model, this implementation adds a learnable
    positive isotropic covariance scale $σ$:

    $$ μ(𝐡) = 𝐡W, \qquad Σ(𝐡) = σ²𝕀 + (𝐡θ)(𝐡θ)ᵀ/(4M) $$

    The context embedding $𝐡$ has shape `(..., *head_shape, K, M)`, where
    $K$ is the number of query values and $M$ is the embedding dimension.
    In a mixture model, the head dimension indexes mixture components.
    The configured covariance rank $r$ determines the number of columns in $𝐡θ$.

    The Woodbury identity reduces density evaluation to an $r×r$ solve, with
    cost $O(Kr²+r³)$ per component instead of a dense $O(K³)$ factorization.
    """

    eye: Tensor
    r"""BUFFER: cached identity matrix."""

    def __init__(
        self,
        latent_dim: int,
        covariance_rank: int | None = None,
        num_heads: int | tuple[int, ...] = (),
        cov_scale_min: float = 1e-4,
    ) -> None:
        super().__init__()
        self.head_shape = (num_heads,) if isinstance(num_heads, int) else num_heads
        self.latent_dim = latent_dim
        covariance_rank = (
            max(1, latent_dim // 16) if covariance_rank is None else covariance_rank
        )
        self.covariance_rank = covariance_rank
        self.cov_scale_min = cov_scale_min

        if covariance_rank <= 0:
            raise ValueError(f"covariance_rank must be positive, got {covariance_rank}")
        if cov_scale_min < 0:
            raise ValueError(f"cov_scale_min must be non-negative, got {cov_scale_min}")

        # μ(𝐡) = 𝐡W, Σ(𝐡) = σ²𝕀 + (𝐡θ)(𝐡θ)ᵀ/√M
        self.mean_param = nn.Parameter(torch.randn(*self.head_shape, latent_dim))
        self.cov_param = nn.Parameter(
            torch.randn(*self.head_shape, latent_dim, covariance_rank)
        )
        self.cov_scale_param = nn.Parameter(torch.zeros(self.head_shape))
        self.scale = 0.5 / math.sqrt(latent_dim)
        self.register_buffer("eye", torch.eye(covariance_rank))

    def cov_scale(self) -> Tensor:
        r"""Return the positive isotropic covariance scale σ."""
        return self.cov_scale_min + F.celu(self.cov_scale_param) + 1.0

    def embed(
        self,
        context: Tensor,  # Float[..., *H, $K, M]
        /,
        *,
        valid_mask: Tensor | None = None,  # Bool[..., *H, $K]
    ) -> tuple[Tensor, Tensor, Tensor]:  # (..., *H, $K), (..., *H, $K, R), (*H,)
        r"""Compute the mean, low-rank factor, and isotropic scale."""
        if valid_mask is not None:
            context = torch.where(valid_mask[..., None], context, 0.0)
        mean = torch.einsum("...kd, ...d -> ...k", context, self.mean_param)
        cov_factor = torch.einsum("...kd, ...df -> ...kf", context, self.cov_param)
        cov_scale = self.cov_scale()
        return mean, self.scale * cov_factor, cov_scale

    def _log_prob(
        self,
        x: Tensor,  # Float[..., *H, $K]
        mean: Tensor,  # Float[..., *H, $K]
        cov_factor: Tensor,  # Float[..., *H, $K, R]
        cov_scale: Tensor,  # Float[..., *H]
        /,
        *,
        valid_mask: Tensor | None = None,  # Bool[..., *H, $K]
    ) -> Tensor:  # Float[..., *H]
        if valid_mask is not None:
            cov_factor = torch.where(valid_mask[..., None], cov_factor, 0.0)
            centered = torch.where(valid_mask, x - mean, 0.0)
            event_size = valid_mask.sum(dim=-1)
        else:
            centered = x - mean
            event_size = x.shape[-1]

        # Write Σ = σ²(I + VVᵀ) with V = U / σ and U = cov_factor. Woodbury
        # gives (I + VVᵀ)⁻¹ = I - V(I + VᵀV)⁻¹Vᵀ, so the only factorization is
        # the small rank×rank system I + VᵀV.
        inv_cov_scale = cov_scale.reciprocal()
        scaled_factor = cov_factor * inv_cov_scale[..., None, None]

        gram = scaled_factor.mT @ scaled_factor  # (..., *H, R, R)
        chol = cholesky(self.eye + gram)  # (..., *H, R, R)

        # xᵀΣ⁻¹x = σ⁻²(xᵀx - xᵀV(I + VᵀV)⁻¹Vᵀx) = σ⁻²(‖x‖² - ‖L⁻¹ Vᵀx‖²)
        projected = scaled_factor.mT @ centered.unsqueeze(-1)  # (..., *H, R, 1)
        whitened = solve_triangular(chol, projected, upper=False)
        quadratic = inv_cov_scale.square() * (
            centered.square().sum(dim=-1) - whitened.square().sum(dim=(-2, -1))
        ).clamp_min(0)

        # log p(x) = -½(xᵀΣ⁻¹x + log det Σ + K log 2π)
        # log det Σ = 2K log σ + 2∑ᵢ log Lᵢᵢ for Σ = σ²(I + VVᵀ).
        return -0.5 * (
            quadratic
            + event_size * (_LOG2PI + 2 * cov_scale.log())
            + 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1)
        )

    def _sample(
        self,
        size: int | tuple[int, ...],  # *S
        mean: Tensor,  # Float[..., *H, $K]
        cov_factor: Tensor,  # Float[..., *H, $K, R]
        cov_scale: Tensor,  # Float[..., *H]
        /,
        *,
        rng: Generator | None = None,
    ) -> Tensor:  # Float[*S, ..., *H, $K]
        # Write Σ = σ²I + UUᵀ with U = cov_factor. Then [σI, U] is a
        # rectangular square root because [σI, U][σI, U]ᵀ = σ²I + UUᵀ = Σ.
        sample_shape = (size,) if isinstance(size, int) else size
        *batch_and_head_shape, _, feat_dim = cov_factor.shape

        # Sampling ε ∼ 𝓝(0, Iₖ) and ξ ∼ 𝓝(0, Iᵣ) independently is equivalent to
        # drawing [ε; ξ] ∼ 𝓝(0, Iₖ₊ᵣ) and applying the usual reparameterization
        # x = μ + [σI, U][ε; ξ] = μ + σε + Uξ, without forming a dense K×K
        # factor.
        white_noise = torch.randn(  # (*S, ..., *H, $K)
            (*sample_shape, *mean.shape),
            dtype=mean.dtype,
            device=mean.device,
            generator=rng,
        )
        rank_noise = torch.randn(  # (*S, ..., *H, R)
            (*sample_shape, *batch_and_head_shape, feat_dim),
            dtype=cov_factor.dtype,
            device=cov_factor.device,
            generator=rng,
        )
        return (  # (*S, ..., *H, $K)
            mean
            + cov_scale[..., None] * white_noise
            + torch.einsum("...kf, ...f -> ...k", cov_factor, rank_noise)
        )

    def log_prob(
        self,
        x: Tensor,  # Float[*S, ..., *H, $K]
        context: Tensor,  # Float[..., *H, $K, M]
        /,
        *,
        valid_mask: Tensor | None = None,  # Bool[..., *H, $K]
    ) -> Tensor:  # Float[*S, ..., *H]
        r"""Compute the log-likelihood of the input."""
        mean, cov_factor, cov_scale = self.embed(context, valid_mask=valid_mask)
        return self._log_prob(x, mean, cov_factor, cov_scale, valid_mask=valid_mask)

    def sample(
        self,
        size: int | tuple[int, ...],  # *S
        context: Tensor,  # Float[..., *H, $K, M]
        /,
        *,
        valid_mask: Tensor | None = None,  # Bool[..., *H, $K]
        rng: Generator | None = None,
    ) -> Tensor:  # Float[*S, ..., *H, $K]
        r"""Draw samples from the conditional Gaussian distribution."""
        mean, cov_factor, cov_scale = self.embed(context, valid_mask=valid_mask)
        return self._sample(size, mean, cov_factor, cov_scale, rng=rng)

    def sample_and_log_prob(
        self,
        size: int | tuple[int, ...],  # *S
        context: Tensor,  # Float[..., *H, $K, M]
        /,
        *,
        valid_mask: Tensor | None = None,  # Bool[..., *H, $K]
        rng: Generator | None = None,
    ) -> tuple[Tensor, Tensor]:  # Float[*S, ..., *H, $K], Float[*S, ..., *H]
        r"""Draw samples from the conditional Gaussian distribution."""
        mean, cov_factor, cov_scale = self.embed(context, valid_mask=valid_mask)
        samples = self._sample(size, mean, cov_factor, cov_scale, rng=rng)
        log_prob = self._log_prob(
            samples, mean, cov_factor, cov_scale, valid_mask=valid_mask
        )
        return samples, log_prob


class Moses(nn.Module):
    r"""Context-conditioned mixture normalizing flow for irregular time-series forecasting.

    A separable encoder maps observations to context embeddings and query
    positions to component-specific embeddings with shape `(..., D, K, M)`.
    Context embeddings determine one mixture-weight vector per batch element.
    Query embeddings condition each component's Gaussian distribution and
    coordinate-wise spline flow. Each Gaussian can correlate query values
    through its low-rank covariance factor.

    Sampling draws one mixture component for the entire query vector. Density
    evaluation combines the component joint densities with those mixture weights.

    Args:
        input_dim: Number of observed channels `E`.
        latent_dim: GraFITi / linear-projection embedding size `M`.
        num_mixture_components: Number of mixture components `D`.
        num_flow_layers: Number of spline layers per component.
        num_bins: Number of rational-spline bins.
        bounds: Symmetric spline input/output domain `(lo, hi)`.
        num_encoder_heads: Number of separable-encoder attention heads.
        covariance_rank: Low-rank covariance factor rank for the conditional Gaussian.
    """

    num_mixture_components: Final[int]
    num_bins: Final[int]
    bounds: Final[tuple[float, float]]

    # sub-modules / parameters
    encoder: SeparableEncoder
    conditional_mixture: MixtureWeightsModel
    conditional_flow: ConditionalSplineFlow
    base_distribution: ConditionalGaussian

    # buffers
    samples: Tensor | None
    log_probs: Tensor | None
    indices: Tensor | None

    @classmethod
    def from_config(
        cls,
        *,
        input_dim: int,
        latent_dim: int = 128,
        num_mixture_components: int = 4,
        num_flow_layers: int = 3,
        num_bins: int = 16,
        bounds: tuple[float, float] = (-5.0, 5.0),
        num_encoder_heads: int = 4,
        covariance_rank: int | None = None,
    ) -> Moses:
        raise NotImplementedError

    def __init__(
        self,
        *,
        input_dim: int,
        latent_dim: int = 128,
        num_mixture_components: int = 4,
        num_flow_layers: int = 3,
        num_bins: int = 16,
        bounds: tuple[float, float] = (-5.0, 5.0),
        num_encoder_heads: int = 4,
        covariance_rank: int | None = None,
    ) -> None:
        super().__init__()
        self.num_mixture_components = num_mixture_components
        self.num_bins = num_bins
        self.bounds = bounds

        # Separable Encoder (eq 12)
        self.encoder = SeparableEncoder(
            num_heads=num_mixture_components,
            num_channels=input_dim,
            num_attn_heads=num_encoder_heads,
            num_frequencies=10,
            dim_head=128,
            dim_output=latent_dim,
        )

        # Separable Gaussian mixture model (eq 13)
        self.base_distribution = ConditionalGaussian(
            num_heads=num_mixture_components,
            latent_dim=latent_dim,
            covariance_rank=covariance_rank,
        )

        # One head per component. (eq 14)
        self.conditional_flow = ConditionalSplineFlow(
            num_heads=num_mixture_components,
            dim_context=latent_dim,
            num_flow_layers=num_flow_layers,
            num_bins=num_bins,
            x_bounds=bounds,
            y_bounds=bounds,
        )

        # X -> w(X) (eq 15)
        self.conditional_mixture = MixtureWeightsModel(
            num_components=num_mixture_components,
            dim_input=latent_dim,
            dim_hidden=latent_dim,
            num_attn_heads=4,
        )

        # register buffers
        self.register_buffer("samples", None, persistent=False)
        self.register_buffer("log_probs", None, persistent=False)
        self.register_buffer("indices", None, persistent=False)

    def _log_prob_triplets(self, triplets: TripletTimeData, /) -> Tensor:
        r"""Compute the log-likelihood for a single trimmed triplet batch."""
        y = triplets.target_values  # (*S, ..., $K)
        assert y is not None
        query_valid = triplets.query_channels.ge(0).unsqueeze(-2)

        # compute embeddings (𝐡ᵒᵇˢ, 𝐡)
        h_obs, h = self.encoder.forward(  # (..., $N, M), (..., D, $K, M)
            query_times=triplets.query_times,
            query_channels=triplets.query_channels,
            # query_valid=triplets.query_valid,
            context_times=triplets.context_times,
            context_channels=triplets.context_channels,
            context_values=triplets.context_values,
            # context_valid=triplets.context_valid,
        )
        # compute mixture weights w(𝐡ᵒᵇˢ)
        log_weights = self.conditional_mixture.forward(  # (..., D)
            h_obs, valid_mask=triplets.context_channels.ge(0)
        )

        y = y.unsqueeze(-2)  # (*S, ..., 1, $K)

        # log p(x) = log ∑ wᵢ pᵢ(x) = logsumexp(log wᵢ + log pᵢ(x))
        # log pᵢ(x) = log qᵢ(f⁻¹(x)) + log |det J(f⁻¹(x))|
        z, logabsdet = self.conditional_flow.encode_and_logabsdet(
            y, h, valid_mask=query_valid
        )
        base_log_prob = self.base_distribution.log_prob(
            z, h, valid_mask=query_valid
        )  # (*S, ..., D)

        # log wᵢ + log pᵢ(x)
        value_log_probs = base_log_prob + logabsdet  # (*S, ..., D)
        # log p(x) = logsumexp(log wᵢ + log pᵢ(x))
        log_probs = torch.logsumexp(log_weights + value_log_probs, dim=-1)  # (*S, ...)

        # store samples
        self.samples = None
        self.indices = None
        self.log_probs = log_probs
        return log_probs  # (*S, ...,)

    def _sample_triplets(
        self,
        size: int | tuple[int, ...],
        triplets: TripletTimeData,
        /,
        *,
        rng: Generator | None = None,
    ) -> Tensor:  # (*S, ..., $K)
        r"""Sample from the conditional distribution."""
        # compute embeddings (𝐡ᵒᵇˢ, 𝐡)
        h_obs, h = self.encoder.forward(  # (..., $N, M), (..., *H, $K, M)
            query_times=triplets.query_times,
            query_channels=triplets.query_channels,
            # query_valid=triplets.query_valid,
            context_times=triplets.context_times,
            context_channels=triplets.context_channels,
            context_values=triplets.context_values,
            # context_valid=triplets.context_valid,
        )

        # sample from base distribution (*S, ..., D, $K), (*S, ..., D)
        query_valid = triplets.query_channels.ge(0).unsqueeze(-2)
        z, _ = self.base_distribution.sample_and_log_prob(
            size, h, valid_mask=query_valid, rng=rng
        )

        # decode through the flow (*S, ..., D, $K), (*S, ..., D)
        y, _ = self.conditional_flow.decode_and_logabsdet(z, h, valid_mask=query_valid)

        # compute mixture weights w(𝐡ᵒᵇˢ)  (..., D)
        log_weights = self.conditional_mixture.forward(
            h_obs, valid_mask=triplets.context_channels.ge(0)
        )

        # sample indices from the mixture (*S, ...)
        indices = self.conditional_mixture.sample_from_weights(
            size, log_weights, rng=rng
        )

        # select one component along the head axis D: (*S, ..., D, $K) -> (*S, ..., $K)
        samples = y.take_along_dim(indices[..., None, None], dim=-2).squeeze(-2)

        # store buffers
        self.samples = samples
        self.indices = indices
        self.log_probs = None

        return samples

    def log_prob(
        self,
        values: Tensor,  # Float[*S, ..., $Q, F]
        *,
        query_times: Tensor,  # Float[..., $Q], padded NaN, non-decreasing
        query_mask: Tensor,  # Bool[..., $Q, F]  padded False
        context_times: Tensor,  # Float[..., $X], padded NaN, non-decreasing
        context_values: Tensor,  # Float[..., $X, E], padded NaN, sparse
        context_mask: Tensor,  # Bool[..., $X, E], padded False
    ) -> Tensor:  # (*S, ...)
        r"""Compute the joint log-likelihood of the target values.

        Evaluates each component's joint Gaussian density and flow Jacobian,
        then combines the component scores with the context-dependent mixture
        weights. Query values can be correlated within each component.

        Args:
            values: Observed target values; finite at every `True` position in `query_mask`.
            query_times: Sorted time stamps for all query time steps.
            query_mask: Boolean mask selecting query (target) positions.
            context_times: Sorted time stamps for all context time steps.
            context_values: Context observations; `NaN` at unobserved positions.
            context_mask: Boolean mask selecting observed context positions.

        Returns:
            Joint log-likelihood with shape `(*S, ...)`.
        """
        sample_shape = values.shape[:-2]
        context_times = context_times.expand(*sample_shape, -1)
        context_values = context_values.expand(*sample_shape, -1, -1)
        context_mask = context_mask.expand(*sample_shape, -1, -1)
        query_times = query_times.expand(*sample_shape, -1)
        query_mask = query_mask.expand(*sample_shape, -1, -1)
        triplets = TripletTimeData.from_request(
            context_times=context_times,
            context_values=context_values,
            context_mask=context_mask,
            query_times=query_times,
            query_mask=query_mask,
            target_values=values,
            validate=False,
        )
        return self._log_prob_triplets(triplets)

    def sample(
        self,
        size: int | tuple[int, ...] = (),  # *S
        *,
        query_times: Tensor,  # Float[..., $Q], padded NaN, non-decreasing
        query_mask: Tensor,  # Bool[..., $Q, F]  padded False
        context_times: Tensor,  # Float[..., $X], padded NaN, non-decreasing
        context_values: Tensor,  # Float[..., $X, E], padded NaN, sparse
        context_mask: Tensor,  # Bool[..., $X, E], padded False
        rng: Generator | None = None,
    ) -> Tensor:  # (*S, ..., $Q, F)
        r"""Sample joint query vectors from the conditional mixture distribution.

        Args:
            size: Number of samples (leading sample dimensions `*S`).
            query_times: Sorted time stamps for all query time steps.
            query_mask: Boolean mask selecting query (target) positions.
            context_times: Sorted time stamps for all context time steps.
            context_values: Context observations; `NaN` at unobserved positions.
            context_mask: Boolean mask selecting observed context positions.
            rng: Optional random number generator to use for sampling.

        Returns:
            Samples with shape `(*S, ..., Q, F)`, `NaN` at non-query positions.
        """
        triplets = TripletTimeData.from_request(
            context_times=context_times,
            context_values=context_values,
            context_mask=context_mask,
            query_times=query_times,
            query_mask=query_mask,
        )

        samples_flat = self._sample_triplets(size, triplets, rng=rng)  # (*S, ..., $K)

        # reshape the samples from (*S, ..., $K) to (*S, ..., $Q, F)
        samples = samples_flat[..., *triplets.query_indices]  # (*S, ..., Q′, F)
        *shape, sample_size, qry_dim = samples.shape
        *_, qry_size, _ = query_mask.shape
        padding = samples.new_full((*shape, qry_size - sample_size, qry_dim), nan)
        samples = torch.cat([samples, padding], dim=-2)  # (*S, ..., Q, F)
        return samples.masked_fill(~query_mask, nan)

    def sample_and_log_prob(
        self,
        size: int | tuple[int, ...] = (),  # *S
        *,
        query_times: Tensor,  # Float[..., $Q], padded NaN, non-decreasing
        query_mask: Tensor,  # Bool[..., $Q, F]  padded False
        context_times: Tensor,  # Float[..., $X], padded NaN, non-decreasing
        context_values: Tensor,  # Float[..., $X, E], padded NaN, sparse
        context_mask: Tensor,  # Bool[..., $X, E], padded False
        rng: Generator | None = None,
    ) -> tuple[Tensor, Tensor]:  # (*S, ..., $Q, F), (*S, ...)
        triplets = TripletTimeData.from_request(
            context_times=context_times,
            context_values=context_values,
            context_mask=context_mask,
            query_times=query_times,
            query_mask=query_mask,
        )

        # compute embeddings (𝐡ᵒᵇˢ, 𝐡)
        h_obs, h = self.encoder.forward(  # (..., $N, M), (..., *H, $K, M)
            query_times=triplets.query_times,
            query_channels=triplets.query_channels,
            # query_valid=triplets.query_valid,
            context_times=triplets.context_times,
            context_channels=triplets.context_channels,
            context_values=triplets.context_values,
            # context_valid=triplets.context_valid,
        )

        # compute mixture weights w(𝐡ᵒᵇˢ)  (..., D)
        log_weights = self.conditional_mixture.forward(
            h_obs, valid_mask=triplets.context_channels.ge(0)
        )

        # sample from base distribution (*S, ..., D, $K), (*S, ..., D)
        query_valid = triplets.query_channels.ge(0).unsqueeze(-2)
        z, _ = self.base_distribution.sample_and_log_prob(
            size, h, valid_mask=query_valid, rng=rng
        )

        # decode through the flow (*S, ..., D, $K), (*S, ..., D)
        y, _ = self.conditional_flow.decode_and_logabsdet(z, h, valid_mask=query_valid)

        # sample indices from the mixture (*S, ...)
        indices = self.conditional_mixture.sample_from_weights(
            size, log_weights, rng=rng
        )

        # select one component along the head axis D: (*S, ..., D, $K) -> (*S, ..., $K)
        samples_flat = y.take_along_dim(indices[..., None, None], dim=-2).squeeze(-2)

        # Broadcast the selected samples back across D to evaluate the full mixture log-prob.
        # log p(x) = log ∑ wᵢ pᵢ(x) = logsumexp(log wᵢ + log pᵢ(x))
        # log pᵢ(x) = log qᵢ(f⁻¹(x)) + log |det J(f⁻¹(x))|
        z_selected, logabsdet = self.conditional_flow.encode_and_logabsdet(
            samples_flat.unsqueeze(-2), h, valid_mask=query_valid
        )
        base_log_prob = self.base_distribution.log_prob(
            z_selected, h, valid_mask=query_valid
        )  # (*S, ..., D)

        # log wᵢ + log pᵢ(x)
        component_log_probs = base_log_prob + logabsdet  # (*S, ..., D)
        # log p(x) = logsumexp(log wᵢ + log pᵢ(x))  (*S, ...)
        log_probs = torch.logsumexp(log_weights + component_log_probs, dim=-1)

        # store buffers
        self.indices = indices  # (*S, ...)
        self.samples = samples_flat  # (*S, ..., $K)
        self.log_probs = log_probs  # (*S, ...)

        # reshape the samples from (*S, ..., $K) to (*S, ..., $Q, F)
        samples = samples_flat[..., *triplets.query_indices]  # (*S, ..., Q′, F)
        *shape, sample_size, qry_dim = samples.shape
        *_, qry_size, _ = query_mask.shape
        padding = samples.new_full((*shape, qry_size - sample_size, qry_dim), nan)
        samples = torch.cat([samples, padding], dim=-2)  # (*S, ..., Q, F)
        samples = samples.masked_fill(~query_mask, nan)

        return samples, log_probs
