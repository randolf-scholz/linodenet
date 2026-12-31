#pragma once

// ReSharper disable once CppUnusedIncludeDirective
#include <cstdint>
#include <tuple>

#include <torch/torch.h>

namespace imtskit_special {
using torch::Tensor;

auto bimodal_to_gaussian(
    const Tensor &x,
    const Tensor &mu,
    const Tensor &sigma // trailing comma
) -> Tensor;

auto bimodal_to_gaussian_value_and_grad(
    const Tensor &x,
    const Tensor &mu,
    const Tensor &sigma // trailing comma
) -> std::tuple<Tensor, Tensor>;

auto mixture_to_gaussian(
    const Tensor &x,
    const Tensor &weights,
    const Tensor &mus,
    const Tensor &sigmas // trailing comma
) -> Tensor;

auto mixture_to_gaussian_value_and_grad(
    const Tensor &x,
    const Tensor &weights,
    const Tensor &mus,
    const Tensor &sigmas // trailing comma
) -> std::tuple<Tensor, Tensor>;

auto gaussian_to_bimodal(
    const Tensor &y,
    const Tensor &mu,
    const Tensor &sigma,
    int64_t maxiter // trailing comma
) -> Tensor;

auto gaussian_to_bimodal_value_and_grad(
    const Tensor &y,
    const Tensor &mu,
    const Tensor &sigma,
    int64_t maxiter // trailing comma
) -> std::tuple<Tensor, Tensor>;

auto gaussian_to_mixture(
    const Tensor &y,
    const Tensor &weights,
    const Tensor &mus,
    const Tensor &sigmas,
    int64_t maxiter // trailing comma
) -> Tensor;

auto gaussian_to_mixture_value_and_grad(
    const Tensor &y,
    const Tensor &weights,
    const Tensor &mus,
    const Tensor &sigmas,
    int64_t maxiter // trailing comma
) -> std::tuple<Tensor, Tensor>;
} // namespace imtskit_special
