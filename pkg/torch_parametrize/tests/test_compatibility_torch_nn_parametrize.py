r"""Check compatibility with `torch.nn.utils.parametrize`."""

import inspect
from collections.abc import Callable

import pytest
from torch.nn.utils import parametrize as torch_reference

from torch_parametrize import parametrize

FNS = [
    "register_parametrization",
    pytest.param(
        "remove_parametrizations",
        marks=pytest.mark.xfail(
            raises=AssertionError,
            reason="The snapshot's removal stub makes leave_parametrized keyword-only.",
        ),
    ),
    "is_parametrized",
    "cached",
]

CLS = [
    "ParametrizationList",
]

TORCH_INTERFACE = [
    "ParametrizationList",
    "cached",
    "is_parametrized",
    "register_parametrization",
    "remove_parametrizations",
    "transfer_parametrizations_and_params",
    "type_before_parametrizations",
]
r"""List of all functions and classes in `torch.nn.utils.parametrize`."""


def assert_signatures_compatible(func: Callable, reference: Callable) -> None:
    r"""Assert that functions signature is wider than reference."""
    fun_sig = inspect.signature(func)
    ref_sig = inspect.signature(reference)

    for param in ref_sig.parameters:
        if param not in fun_sig.parameters:
            raise AssertionError(f"Parameter {param} not in function signature!")
        ref_kind = ref_sig.parameters[param].kind
        param_kind = fun_sig.parameters[param].kind
        if param_kind != ref_kind:
            raise AssertionError(
                f"Parameter {param!r} has different kind! (expected {ref_kind}, got {param_kind})"
            )


def test_interface_complete() -> None:
    assert set(torch_reference.__all__) == set(TORCH_INTERFACE)


@pytest.mark.parametrize("name", FNS)
def test_signatures_compatibility_torch(name: str) -> None:
    impl = getattr(parametrize, name, None)
    ref = getattr(torch_reference, name, None)

    if ref is None:
        raise NotImplementedError(f"torch.nn.utils.parametrize.{name} not implemented")
    if impl is None:
        pytest.xfail(f"torch_parametrize.parametrize.{name} not implemented")

    assert_signatures_compatible(impl, ref)
