#include "linalg.h"

#include <limits>
#include <cmath>
#include <ATen/ATen.h>
#include <ATen/Dispatch.h>

namespace imtskit_special {
using torch::cos, torch::sin, torch::acos, torch::atan2, torch::where;

namespace {
    const double SQRT6 = std::sqrt(6.0);

    void check_matrix_log_args(const Tensor &x) {
        TORCH_CHECK_TYPE(
            x.is_floating_point() || x.is_complex(),
            "matrix_log: x must be a floating point or complex tensor." // trailing comma
        );
        TORCH_CHECK_VALUE(
            x.dim() >= 2 && x.sym_size(-2) == x.sym_size(-1),
            "matrix_log: x must have shape (..., d, d)." // trailing comma
        );
    }

    void check_principal_eigenvector3_args(const Tensor &A) {
        TORCH_CHECK_TYPE(
            A.is_floating_point(),
            "principal_eigenvector3: A must be a floating point tensor." // trailing comma
        );
        TORCH_CHECK_VALUE(
            A.dim() >= 2 && A.sym_size(-2) == 3 && A.sym_size(-1) == 3,
            "principal_eigenvector3: A must have shape (..., 3, 3)." // trailing comma
        );
    }

    // Smallest positive normal number, the counterpart of torch.finfo(dtype).tiny.
    auto smallest_normal(const at::ScalarType dtype) -> double {
        return AT_DISPATCH_FLOATING_TYPES_AND2(
            at::kHalf,
            at::kBFloat16,
            dtype,
            "smallest_normal",
            []() -> double {
                return static_cast<double>(std::numeric_limits<scalar_t>::min());
            });
    }

    // Standalone LibTorch lacks the Python Meta registrations
    // for some of the used operators.
    auto matrix_log_meta(const Tensor &x) -> Tensor {
        check_matrix_log_args(x);
        return torch::empty_like(
            x,
            x.options().dtype(c10::toComplexType(x.scalar_type())));
    }

    auto principal_eigenvector3_meta(const Tensor &A) -> Tensor {
        check_principal_eigenvector3_args(A);
        return A.new_empty_symint(A.sym_sizes().slice(0, A.dim() - 1));
    }
} // namespace

/**
 * Principal matrix logarithm via eigendecomposition.
 *
 * @param x The input tensor of shape (..., d, d). Must be diagonalizable.
 * @return Complex tensor of shape (..., d, d), even if x is real.
 */
auto matrix_log(const Tensor &x) -> Tensor {
    check_matrix_log_args(x);
    const auto [eigenvalues, V] = at::linalg_eig(x);
    // compute X = VDV⁻¹ ⟺ XV = VD
    return at::linalg_solve(V, V * eigenvalues.log().unsqueeze(-2), /*left=*/false);
}

/**
 * Unit eigenvector for the largest eigenvalue of a real symmetric 3×3 matrix.
 *
 * The sign is arbitrary. If the largest eigenvalue is repeated, some unit vector of its
 * eigenspace is returned. There are no data-dependent branches, so this does not
 * synchronize with the GPU. The derivation is given in the docstring of the Python
 * fallback.
 *
 * @param A The input tensor of shape (..., 3, 3). Must be symmetric (unchecked).
 * @return Tensor of shape (..., 3).
 *
 * @note The derivative only exists if the largest eigenvalue is simple. For A = c𝕀, the
 *     gradient is not finite.
 */
auto principal_eigenvector3(const Tensor &A) -> Tensor {
    check_principal_eigenvector3_args(A);
    const Tensor I = torch::eye(3, A.options());
    const double tiny = smallest_normal(A.scalar_type()); // avoids 0/0

    // Remove the mean eigenvalue, so that tr(B) = 0.
    Tensor B = A - A.diagonal(0, -2, -1).mean(-1).unsqueeze(-1).unsqueeze(-1) * I;

    // Normalize such that tr(B²) = 6. Since tr(B) = 0, the characteristic polynomial
    // becomes x³ - 3x - det(B).
    // Rescale to max|B| = 1 first to avoid overflow in the norm.
    B = B / B.abs().amax({-2, -1}, /*keepdim=*/true).clamp_min(tiny);
    const Tensor p = at::linalg_vector_norm(B, 2, {{-2, -1}}, /*keepdim=*/true) / SQRT6;
    B = B / p.clamp_min(tiny);

    // The most isolated eigenvalue is the largest if det(B) ≥ 0, else the smallest.
    // Flip the sign in the latter case, so that it is always the largest one of S.
    const auto rows = B.unbind(-2);
    const Tensor det = at::linalg_vecdot(rows[0], at::linalg_cross(rows[1], rows[2]));
    const Tensor flip = det < 0;
    const Tensor S = where(flip.unsqueeze(-1).unsqueeze(-1), -B, B);
    const Tensor λ =
        2 * cos(acos((0.5 * det).abs().clamp_max(1.0)) / 3.0); // in [√3, 2]

    // Cross products of the rows of M = S - λ𝕀 give adj(M) = g⋅wwᵀ with g ∈ [6, 9].
    // Its largest row has norm ≥ g/√3, so the normalization is always safe.
    const Tensor M = S - λ.unsqueeze(-1).unsqueeze(-1) * I;
    const Tensor C = at::linalg_cross(M.roll(-1, -2), M.roll(-2, -2));
    const Tensor row = C.diagonal(0, -2, -1).argmax(-1, /*keepdim=*/true);
    Tensor w = at::linalg_vecdot(C, I.index({row})); // C⋅eₖ, note C symmetric
    w = w / at::linalg_vector_norm(w, 2, -1, /*keepdim=*/true);

    // Orthonormal basis (u, v) of the complement of w.
    const Tensor axis = w.abs().argmin(-1, /*keepdim=*/true);
    Tensor u = at::linalg_cross(w, I.index({axis}).squeeze(-2));
    u = u / at::linalg_vector_norm(u, 2, -1, /*keepdim=*/true);
    const Tensor v = at::linalg_cross(w, u);

    // If flipped, Bw = -λw, and the answer is the top eigenvector of B restricted to
    // span(u, v), i.e. of [[a, b], [b, λ - a]] (the trace is λ as tr(B) = 0).
    const Tensor Bu = at::linalg_vecdot(B, u.unsqueeze(-2));
    const Tensor a = at::linalg_vecdot(u, Bu);
    const Tensor b = at::linalg_vecdot(v, Bu);
    const Tensor θ = 0.5 * atan2(2 * b, 2 * a - λ).unsqueeze(-1);
    const Tensor x = cos(θ) * u + sin(θ) * v;

    return where(flip.unsqueeze(-1), x, w);
}

TORCH_LIBRARY_FRAGMENT(imtskit_special, m) {
    m.def("matrix_log(Tensor x) -> Tensor");
    m.def("principal_eigenvector3(Tensor A) -> Tensor");
}

TORCH_LIBRARY_IMPL(imtskit_special, CompositeImplicitAutograd, m) {
    m.impl("matrix_log", &matrix_log);
    m.impl("principal_eigenvector3", &principal_eigenvector3);
}

TORCH_LIBRARY_IMPL(imtskit_special, Meta, m) {
    m.impl("matrix_log", &matrix_log_meta);
    m.impl("principal_eigenvector3", &principal_eigenvector3_meta);
}
} // namespace imtskit_special
