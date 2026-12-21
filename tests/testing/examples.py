__all__ = [
    "ExampleWithKnownSVD",
]

from dataclasses import dataclass, field

import torch
from numpy.random import default_rng
from scipy.stats import ortho_group
from torch import Tensor, nn

from imtskit.distributions import MarchenkoPastur

from .misc import as_seed, as_torch_generator


@dataclass(frozen=True)
class ExampleWithKnownSVD:
    r"""Test matrix with known SVD."""

    U: Tensor  # left singular vectors (..., m, k)
    S: Tensor  # singular values (..., k)
    V: Tensor  # right singular vectors (..., n, k)

    value: nn.Parameter = field(init=False)
    r"""Reconstructed matrix A = U diag(S) Vᵀ."""

    def __post_init__(self):
        A = torch.einsum("...mk, ...k, ...nk -> ...mn", self.U, self.S, self.V)
        object.__setattr__(self, "value", nn.Parameter(A, requires_grad=True))

    @property
    def sigma(self) -> Tensor:
        assert (self.S[0] >= self.S[1:]).all()
        return self.S[0]

    @property
    def u(self) -> Tensor:
        return self.U[..., 0]

    @property
    def v(self) -> Tensor:
        return self.V[..., 0]

    @property
    def spectral_norm(self) -> Tensor:
        r"""Spectral norm of the matrix."""
        return self.S.max(dim=-1).values  # (...,)

    @property
    def spectral_norm_gradient(self):
        r"""Gradient of the spectral norm of the matrix.

        The gradient is analytically given as:

        ..math:: \dv{‖A‖₂}{A} = uvᵀ
        """
        u, _, v = self.singular_triplet
        return torch.einsum("...m, ...n -> ...mn", u, v)

    @property
    def singular_triplet(self) -> tuple[Tensor, Tensor, Tensor]:
        r"""Maximum singular value and its vectors."""
        U, S, V = self.U, self.S, self.V
        idx_star = S.argmax(dim=-1, keepdim=True)  # (..., 1)
        s = S.gather(dim=-1, index=idx_star)  # (..., 1)
        idx_vec = idx_star.unsqueeze(-1)  # (..., 1, 1)
        u = U.gather(dim=-1, index=idx_vec.expand(*U.shape[:-1], 1))  # (..., m, 1)
        v = V.gather(dim=-1, index=idx_vec.expand(*V.shape[:-1], 1))  # (..., n, 1)
        return u.squeeze(-1), s.squeeze(-1), v.squeeze(-1)

    def singular_triplet_vjp(self, g_u: Tensor, g_s: Tensor, g_v: Tensor) -> Tensor:
        r"""Return the VJP of the dominant singular triplet with respect to $A$.

        For a simple dominant singular triplet $(u, σ, v)$ satisfying
        $Av = σu$, $Aᵀu = σv$, $uᵀu = 1$, and $vᵀv = 1$, the backward map is

        .. math::

           g_A = gₛ\,uvᵀ + (𝕀ₘ - uuᵀ) p vᵀ + u qᵀ (𝕀ₙ - vvᵀ),

        where $p ∈ ℝᵐ$ and $q ∈ ℝⁿ$ solve the augmented linear system

        .. math::

           \begin{bmatrix}
               σ𝕀ₘ & -A & u & 0 \\
               -Aᵀ & σ𝕀ₙ & 0 & v
           \end{bmatrix}
           \begin{bmatrix}
               p \\ q \\ μ \\ ν
           \end{bmatrix}
           =
           \begin{bmatrix}
               gᵤ \\ gᵥ
           \end{bmatrix}.

        Equivalently, the individual VJP contributions are

        .. math::

           gₛᵀ \frac{∂σ}{∂A} = gₛ\,uvᵀ,
           \qquad
           gᵤᵀ \frac{∂u}{∂A} = (𝕀ₘ - uuᵀ) p vᵀ,
           \qquad
           gᵥᵀ \frac{∂v}{∂A} = u qᵀ (𝕀ₙ - vvᵀ).

        This formula assumes the dominant singular value is isolated. When the top
        singular value is repeated, the singular vectors are not uniquely defined
        and the full triplet VJP is not unique either.
        """
        A = self.value
        u, sigma, v = self.singular_triplet

        g_sigma_out = g_s * torch.outer(u, v)
        if not (g_u.any() or g_v.any()).item():
            return g_sigma_out

        m, n = A.shape
        zero_u = torch.zeros((m, 1), dtype=A.dtype, device=A.device)
        zero_v = torch.zeros((n, 1), dtype=A.dtype, device=A.device)
        eye_m = torch.eye(m, dtype=A.dtype, device=A.device)
        eye_n = torch.eye(n, dtype=A.dtype, device=A.device)

        k_top = torch.cat((sigma * eye_m, -A, u.unsqueeze(-1), zero_u), dim=1)
        k_bottom = torch.cat((-A.T, sigma * eye_n, zero_v, v.unsqueeze(-1)), dim=1)
        k_mat = torch.cat((k_top, k_bottom), dim=0)
        c_vec = torch.cat((g_u, g_v), dim=0)

        x = torch.linalg.lstsq(k_mat, c_vec).solution
        p = x[:m]
        q = x[m : m + n]

        g_u_out = torch.outer(p - torch.dot(u, p) * u, v)
        g_v_out = torch.outer(u, q - torch.dot(v, q) * v)
        return g_sigma_out + g_u_out + g_v_out

    @staticmethod
    def dyad_loss(g_matrix: Tensor, u, v) -> Tensor:
        r"""Return the gauge-invariant loss induced by the dominant dyad $uvᵀ$."""
        return torch.einsum("mn, mn ->", torch.outer(u, v), g_matrix)

    @classmethod
    def singular_triplet_loss(
        cls, g_sigma: Tensor, g_matrix: Tensor, sigma: Tensor, u: Tensor, v: Tensor
    ) -> Tensor:
        r"""Return the gauge-invariant scalar loss for a singular triplet."""
        return g_sigma * sigma + cls.dyad_loss(g_matrix, u, v)

    def initial_vectors(self, seed: int, /) -> tuple[Tensor, Tensor]:
        r"""Generate the same power-iteration starting vectors on every device."""
        m, n = self.value.shape
        dtype, device = self.value.dtype, self.value.device
        # CPU and CUDA can produce different draws from the same seed. Sampling
        # on CPU before transfer gives every backend the same starting vectors.
        generator = as_torch_generator(seed)
        u0 = torch.randn(m, dtype=dtype, device="cpu", generator=generator)
        v0 = torch.randn(n, dtype=dtype, device="cpu", generator=generator)
        return u0.to(device=device), v0.to(device=device)

    @classmethod
    def quasi_gaussian(
        cls,
        shape: tuple[int, int],
        *,
        dtype: torch.dtype,
        device: str | torch.device,
        rng: int | torch.Generator,
    ) -> ExampleWithKnownSVD:
        r"""Generate a random m×n matrix with known spectral data.

        We sample random singular values from an MP distribution, as well as
        random orthogonal matrices U and V from the Haar distribution. We
        enforce a relative gap at the top of the spectrum so the iterative
        solvers can resolve the dominant vectors within their default budget.

        Values should approximately be sampled from $N(0, 1/n)$.
        """
        m, n = shape
        k = min(m, n)
        gamma = m / n
        seed = as_seed(rng)
        generator = default_rng(seed)

        U_numpy = ortho_group(m).rvs(random_state=generator)[..., :k]
        V_numpy = ortho_group(n).rvs(random_state=generator)[..., :k]
        U = torch.from_numpy(U_numpy).to(dtype=dtype, device=device)
        V = torch.from_numpy(V_numpy).to(dtype=dtype, device=device)
        dist = MarchenkoPastur(gamma=gamma, sigma2=1.0, validate_args=False)
        torch_generator = as_torch_generator(seed, device=dist.gamma.device)
        S = (
            dist
            .sample_positive((k,), rng=torch_generator)
            .to(dtype=dtype, device=device)
            .sqrt()
            .sort(descending=True)
            .values
        )
        # Keep the top singular value at least 5% above the next one so power
        # iteration can resolve the dominant vectors within its default budget.
        if k > 1:
            S[0] = torch.maximum(S[0], 1.05 * S[1])
        return ExampleWithKnownSVD(U=U, S=S, V=V)

    @classmethod
    def rank_one(
        cls,
        shape: tuple[int, int],
        *,
        dtype: torch.dtype,
        device: str | torch.device,
        rng: int | torch.Generator,
    ) -> ExampleWithKnownSVD:
        r"""Generate a rank-one matrix with known SVD."""
        generator = as_torch_generator(rng, device=device)

        m, n = shape
        sigma = 10 * torch.rand((), device=device, dtype=dtype, generator=generator) + 1
        u = torch.randn(m, device=device, dtype=dtype, generator=generator)
        u = u / u.norm()
        U = u.unsqueeze(-1)
        v = torch.randn(n, device=device, dtype=dtype, generator=generator)
        v = v / v.norm()
        V = v.unsqueeze(-1)
        S = sigma.unsqueeze(-1)
        return ExampleWithKnownSVD(U=U, S=S, V=V)

    @classmethod
    def diagonal(
        cls,
        shape: tuple[int, int],
        *,
        dtype: torch.dtype,
        device: str | torch.device,
    ) -> ExampleWithKnownSVD:
        r"""Generate a signed diagonal matrix with an isolated dominant singular value."""
        m, n = shape
        k = min(m, n)
        U = torch.eye(m, device=device, dtype=dtype)[:, :k]
        V = torch.eye(n, device=device, dtype=dtype)[:, :k]
        V[:, 0] = -V[:, 0]
        S = torch.linspace(2.0, 1.0, k, dtype=dtype, device=device)
        # Make 4 the unique largest singular value, with the others at most 2.
        S[0] = 4.0
        return ExampleWithKnownSVD(U=U, S=S, V=V)

    @classmethod
    def repeated_singular_values(
        cls,
        shape: tuple[int, int],
        *,
        dtype: torch.dtype,
        device: str | torch.device,
        rng: int | torch.Generator,
    ) -> ExampleWithKnownSVD:
        r"""Generate an orthogonal matrix with repeated singular values."""
        m, n = shape
        k = min(m, n)
        generator = default_rng(as_seed(rng))
        U_numpy = ortho_group.rvs(m, random_state=generator)[:, :k]
        V_numpy = ortho_group.rvs(n, random_state=generator)[:, :k]
        U = torch.from_numpy(U_numpy).to(dtype=dtype, device=device)
        V = torch.from_numpy(V_numpy).to(dtype=dtype, device=device)
        S = torch.ones(k, device=device, dtype=dtype)
        return ExampleWithKnownSVD(U=U, S=S, V=V)
