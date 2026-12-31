#pragma once

// ReSharper disable once CppUnusedIncludeDirective
#include <cstdint>
#include <optional>
#include <string_view>
#include <tuple>
#include <torch/torch.h>

namespace imtskit_special {
using torch::Tensor;
using torch::optional;

auto singular_triplet(
    const Tensor &A,
    const optional<Tensor> &u0 = std::nullopt,
    const optional<Tensor> &v0 = std::nullopt,
    int64_t maxiter = 2048,              // NOLINT(*-avoid-magic-numbers)
    double atol = 1e-6,                  // NOLINT(*-avoid-magic-numbers)
    double rtol = 1e-6,                  // NOLINT(*-avoid-magic-numbers)
    std::string_view algorithm = "power" // trailing comma
) -> std::tuple<Tensor, Tensor, Tensor>;
} // namespace imtskit_special
