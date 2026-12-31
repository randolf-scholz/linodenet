#include "special.h"

#include <ATen/ATen.h>

namespace imtskit_special {
namespace {
    // Standalone LibTorch lacks the Python Meta registration for aten::abs.out.
    auto hard_bend_meta(
        const Tensor &x,
        const Tensor &a,
        const Tensor &c,
        const Tensor &m // trailing comma
    ) -> Tensor {
        TORCH_CHECK_TYPE(x.is_floating_point(), "hard_bend: x must be a floating point tensor.");
        TORCH_CHECK_TYPE(a.is_floating_point(), "hard_bend: a must be a floating point tensor.");
        TORCH_CHECK_TYPE(c.is_floating_point(), "hard_bend: c must be a floating point tensor.");
        TORCH_CHECK_TYPE(m.is_floating_point(), "hard_bend: m must be a floating point tensor.");

        const auto broadcasted = at::broadcast_tensors({x, a, c, m});
        return torch::empty_like(broadcasted[0]);
    }
} // namespace

/**
 * Piecewise linear function (3 regions), close the origin: a*x, outside: mx±c.
 *
 * @param x The input tensor to be activated.
 * @param a The slope of the middle region, defaults to ℯ².
 * @param c The offset of the parallel lines, defaults to 2.0.
 * @param m The slope of the outer regions, defaults to 1.0.
 * @return The transformed tensor after applying the hard bend activation.
 *
 * Note:
 *     An optimal transport from $N(0,1)$ to $½N(μ, σ²) + ½N(-μ, σ²)$ can be
 *     approximated with hard_bend(x, σℯ^{½μ²/σ²}, μ, σ).
 *     The defaults are chosen to approximate the optimal transport from
 *     $N(0,1)$ to $½N(2,1) + ½N(-2,1)$.
 *
 * Inversion formula: y = f(x, a, c, m) ⟺ x = f(y, 1/a, c/m, 1/m)
 */
auto hard_bend(const Tensor &x, const Tensor &a, const Tensor &c, const Tensor &m) -> Tensor {
    const Tensor c_abs = c.abs();
    const Tensor m_signed = at::copysign(m, a);
    const Tensor z = (a - m_signed) * x;
    return torch::where(
        z.abs() <= c_abs,
        a * x,
        at::addcmul(m_signed * x, z.sign(), c_abs) // trailing comma
    );
}

/**
 * Inverse of the softplus function, x + log(1 - e⁻ˣ).
 *
 * This form avoids the overflow in log(expm1(x)) for large x.
 *
 * @param x The input tensor. Positive values are in the inverse's domain.
 * @return Tensor with the same shape as x.
 *     Zero yields -∞ as a limiting value, and negative inputs yield NaN.
 */
auto inverse_softplus(const Tensor &x) -> Tensor {
    return x + (-at::expm1(-x)).log();
}

TORCH_LIBRARY_FRAGMENT(imtskit_special, m) {
    m.def("hard_bend(Tensor x, Tensor a, Tensor c, Tensor m) -> Tensor");
    m.def("inverse_softplus(Tensor x) -> Tensor");
}

TORCH_LIBRARY_IMPL(imtskit_special, CompositeImplicitAutograd, m) {
    m.impl("hard_bend", &hard_bend);
    m.impl("inverse_softplus", &inverse_softplus);
}

TORCH_LIBRARY_IMPL(imtskit_special, Meta, m) {
    m.impl("hard_bend", &hard_bend_meta);
}
} // namespace imtskit_special
