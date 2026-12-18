r"""Cached PyTorch parametrizations with TorchScript support."""

__all__ = [
    # Classes
    "ModuleMapping",
    "ModuleSequence",
    # Protocols
    "Surjection",
    "Parametrization",
    "Parametrized",
    "is_parametrization",
    "is_surjection",
    # Functions
    "assert_is_safe_parametrization",
    "get_parametrizations",
    "register_optimizer_hook",
    "update_parametrizations",
    # torch.nn.utils.parametrizations replacements
    "ParametrizationList",
    "is_parametrized",
    "register_parametrization",
    "remove_parametrizations",
    "cached",
]

from .containers import ModuleMapping, ModuleSequence
from .parametrize import (
    Parametrization,
    ParametrizationList,
    Parametrized,
    Surjection,
    assert_is_safe_parametrization,
    cached,
    get_parametrizations,
    is_parametrization,
    is_parametrized,
    is_surjection,
    register_optimizer_hook,
    register_parametrization,
    remove_parametrizations,
    update_parametrizations,
)
