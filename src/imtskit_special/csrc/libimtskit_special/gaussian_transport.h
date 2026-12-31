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
    const Tensor &sigma // comma
) -> Tensor;

auto bimodal_to_gaussian_value_and_grad(
    const Tensor &x,
    const Tensor &mu,
    const Tensor &sigma // comma
) -> std::tuple<Tensor, Tensor>;

auto mixture_to_gaussian(
    const Tensor &x,
    const Tensor &weights,
    const Tensor &mus,
    const Tensor &sigmas // comma
) -> Tensor;

auto mixture_to_gaussian_value_and_grad(
    const Tensor &x,
    const Tensor &weights,
    const Tensor &mus,
    const Tensor &sigmas // comma
) -> std::tuple<Tensor, Tensor>;

auto gaussian_to_bimodal(
    const Tensor &y,
    const Tensor &mu,
    const Tensor &sigma,
    int64_t maxiter // comma
) -> Tensor;

auto gaussian_to_bimodal_value_and_grad(
    const Tensor &y,
    const Tensor &mu,
    const Tensor &sigma,
    int64_t maxiter // comma
) -> std::tuple<Tensor, Tensor>;

auto gaussian_to_mixture(
    const Tensor &y,
    const Tensor &weights,
    const Tensor &mus,
    const Tensor &sigmas,
    int64_t maxiter // comma
) -> Tensor;

auto gaussian_to_mixture_value_and_grad(
    const Tensor &y,
    const Tensor &weights,
    const Tensor &mus,
    const Tensor &sigmas,
    int64_t maxiter // comma
) -> std::tuple<Tensor, Tensor>;
} // namespace imtskit_special
