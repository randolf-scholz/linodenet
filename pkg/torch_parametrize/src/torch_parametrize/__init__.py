r"""Cached PyTorch parametrizations with TorchScript support."""

__all__ = [
    # Protocols
    "Surjection",
    "Parametrized",
    # Functions
    "evaluate_parametrizations",
    "get_parametrizations",
    "register_forward_pre_hook",
    "register_optimizer_hook",
    "update_parametrizations",
    # torch.nn.utils.parametrizations replacements
    "ParametrizationList",
    "is_parametrized",
    "register_parametrization",
    "cached",
]

from .parametrize import (
    ParametrizationList,
    Parametrized,
    Surjection,
    cached,
    evaluate_parametrizations,
    get_parametrizations,
    is_parametrized,
    register_forward_pre_hook,
    register_optimizer_hook,
    register_parametrization,
    update_parametrizations,
)
