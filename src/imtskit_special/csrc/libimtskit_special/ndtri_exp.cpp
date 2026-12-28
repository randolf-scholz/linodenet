#include "ndtri_exp.h"

#include <ATen/ATen.h>
#include <array>
#include <cstddef>
#include <limits>

namespace imtskit_special {
namespace {
    constexpr double UPPER_CUTOFF = -0.14541345786885906; // log(1-e⁻²)
    constexpr double LOWER_CUTOFF = -2.0;
    constexpr double NEG_INFINITY = -std::numeric_limits<double>::infinity();

    auto horner(const Tensor &x, const Tensor &coeffs) -> Tensor {
        const auto terms = coeffs.unbind();
        Tensor y = terms.front();
        for (std::size_t i = 1; i < terms.size(); ++i) {
            y = at::addcmul(terms[i], x, y);
        }
        return y;
    }

    auto ndtri_exp_small(const Tensor &log_p) -> Tensor {
        // Pack all four polynomials in descending order for a single device transfer.
        // NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers)
        static std::array<double, 36> data = {
            // P1
            4.05544892305962419923,
            3.15251094599893866154e1,
            5.71628192246421288162e1,
            4.40805073893200834700e1,
            1.46849561928858024014e1,
            2.18663306850790267539,
            -1.40256079171354495875e-1,
            -3.50424626827848203418e-2,
            -8.57456785154685413611e-4,
            // Q1
            1.0,
            1.57799883256466749731e1,
            4.53907635128879210584e1,
            4.13172038254672030440e1,
            1.50425385692907503408e1,
            2.50464946208309415979,
            -1.42182922854787788574e-1,
            -3.80806407691578277194e-2,
            -9.33259480895457427372e-4,
            // P2
            3.23774891776946035970,
            6.91522889068984211695,
            3.93881025292474443415,
            1.33303460815807542389,
            2.01485389549179081538e-1,
            1.23716634817820021358e-2,
            3.01581553508235416007e-4,
            2.65806974686737550832e-6,
            6.23974539184983293730e-9,
            // Q2
            1.0,
            6.02427039364742014255,
            3.67983563856160859403,
            1.37702099489081330271,
            2.16236993594496635890e-1,
            1.34204006088543189037e-2,
            3.28014464682127739104e-4,
            2.89247864745380683936e-6,
            6.79019408009981274425e-9,
        };
        // Lift the host constant before conversion so AOT tracing sees the copy.
        const auto host = at::from_blob(data.data(), {4, 9}, at::kDouble);
        const auto coeffs = at::lift_fresh_copy(host).to(log_p.options()).unbind();
        // NOLINTEND(cppcoreguidelines-avoid-magic-numbers)

        const Tensor x = torch::sqrt(-2.0 * log_p);
        const Tensor z = x.reciprocal();
        const Tensor x0 = at::addcmul(x, z, x.log(), -1.0);
        const Tensor x1_small = z * horner(z, coeffs[0]) / horner(z, coeffs[1]);
        const Tensor x1_large = z * horner(z, coeffs[2]) / horner(z, coeffs[3]);
        const Tensor x1 = torch::where(x < 8.0, x1_small, x1_large);
        return x1 - x0;
    }

    auto finfo_min(const at::ScalarType &scalar_type) -> double {
        return AT_DISPATCH_FLOATING_TYPES_AND2(
                at::kHalf, at::kBFloat16, scalar_type, "finfo_min",
                [&] {
                return static_cast<double>(std::numeric_limits<scalar_t>::lowest());
                }
            );
    }

// Standalone LibTorch lacks the Python Meta registration for aten::isnan.
auto ndtri_exp_meta(const Tensor &log_p) -> Tensor {
    TORCH_CHECK_TYPE(log_p.is_floating_point(), "ndtri_exp: log_p must be a floating point tensor.");
    return torch::empty_like(log_p);
}
} // namespace

auto ndtri_exp(const Tensor &log_p) -> Tensor {
    const Tensor invalid_mask = log_p.isnan() | (log_p > 0.0);
    const Tensor neginf_mask = log_p.isneginf();
    const Tensor small_mask = (log_p < LOWER_CUTOFF) & ~(invalid_mask | neginf_mask);
    const Tensor medium_mask = (log_p >= LOWER_CUTOFF) & (log_p <= UPPER_CUTOFF);
    const Tensor large_mask = (log_p > UPPER_CUTOFF) & ~invalid_mask;

    // Mask the unused part of each branch with a safe dummy value.
    // This prevents propagation of spurious NANs through inactive branches.
    const Tensor dummy = torch::scalar_tensor(-1.0, log_p.options());
    const Tensor small_input = torch::where(small_mask, log_p, dummy);
    const Tensor medium_input = torch::where(medium_mask, log_p, dummy);
    const Tensor large_input = torch::where(large_mask, log_p, dummy);

    const Tensor neg_infinity = torch::scalar_tensor(NEG_INFINITY, log_p.options());
    const Tensor invalid = torch::full({}, std::numeric_limits<double>::quiet_NaN(), log_p.options());
    const Tensor small = ndtri_exp_small(small_input);
    const Tensor medium = torch::special::ndtri(medium_input.exp());
    const Tensor large = -torch::special::ndtri(-large_input.expm1());

    return torch::where(
        invalid_mask,
        invalid,
        torch::where(
            neginf_mask,
            neg_infinity,
            torch::where(
                small_mask,
                small,
                torch::where(medium_mask, medium, large)
            )
        )
    );
}

TORCH_LIBRARY_FRAGMENT(imtskit_special, m) {
    m.def("ndtri_exp(Tensor log_p) -> Tensor");
}

TORCH_LIBRARY_IMPL(imtskit_special, CompositeImplicitAutograd, m) {
    m.impl("ndtri_exp", &ndtri_exp);
}

TORCH_LIBRARY_IMPL(imtskit_special, Meta, m) {
    m.impl("ndtri_exp", &ndtri_exp_meta);
}
} // namespace imtskit_special
