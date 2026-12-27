r"""Checks for testing certain tensor properties."""

__all__ = [
    # ABCs & Protocols
    "TensorTest",
    "TensorTestWithArgs",
    # is_* checks
    "is_boolean_tensor",
    "is_complex_tensor",
    "is_nonzero_tensor",
    "is_one_tensor",
    "is_real_tensor",
    "is_sparse_tensor",
    "is_tensor",
    "is_zero_tensor",
]

import math
from collections.abc import Callable
from typing import Concatenate, Protocol

import torch
from torch import Tensor

from signatures import signature

from .base import Tolerance


class TensorTest(Protocol):
    r"""Protocol for testing certain tensor properties."""

    @signature("(*shape) -> bool[batch]")
    def __call__(
        self,
        x: Tensor,
        /,
        *,
        shape: tuple[int, ...] | None = None,
        rtol: float | None = None,
        atol: float | None = None,
    ) -> Tensor: ...


type TensorTestWithArgs = Callable[Concatenate[Tensor, ...], Tensor]


def _tensor_batch_shape(x: Tensor, shape: tuple[int, ...] | None, /) -> tuple[int, ...]:
    r"""Return the batch shape after removing the trailing tensor axes."""
    if shape is None:
        return ()
    if len(shape) == 0:
        return x.shape
    if x.ndim < len(shape):
        return ()
    return x.shape[: -len(shape)]


def _matches_shape(x: Tensor, shape: tuple[int, ...] | None, /) -> bool:
    r"""Check whether the trailing dimensions match the requested tensor shape."""
    if shape is None:
        return True
    if len(shape) == 0:
        return True
    if x.ndim < len(shape):
        return False
    return x.shape[-len(shape) :] == shape


def _trailing_dims(x: Tensor, shape: tuple[int, ...], /) -> tuple[int, ...]:
    r"""Return the trailing dimensions corresponding to the requested tensor shape."""
    ndim = len(shape)
    return tuple(range(x.ndim - ndim, x.ndim))


@signature("(*shape) -> bool[batch]")
def is_tensor(
    x: Tensor,
    /,
    *,
    shape: tuple[int, ...] | None = None,
    rtol: float = 0.0,  # ruff: ignore[ARG001]
    atol: float = 0.0,  # ruff: ignore[ARG001]
) -> Tensor:
    r"""Check whether the given tensor matches the requested trailing shape."""
    batch_shape = _tensor_batch_shape(x, shape)
    return x.new_full(batch_shape, _matches_shape(x, shape), dtype=torch.bool)


@signature("(*shape) -> bool[batch]")
def is_real_tensor(
    x: Tensor,
    /,
    *,
    shape: tuple[int, ...] | None = None,
    rtol: float = 0.0,  # ruff: ignore[ARG001]
    atol: float = 0.0,  # ruff: ignore[ARG001]
) -> Tensor:
    r"""Check whether all entries of the given tensor are real numbers.

    Complex dtypes are accepted if all imaginary parts are exactly zero.
    """
    shape_ok = is_tensor(x, shape=shape)
    if not x.is_complex() or not _matches_shape(x, shape):
        return shape_ok
    dims = tuple(range(x.ndim)) if shape is None else _trailing_dims(x, shape)
    is_real = x.imag == 0
    return shape_ok & (is_real.all(dim=dims) if dims else is_real)


@signature("(*shape) -> bool[batch]")
def is_complex_tensor(
    x: Tensor,
    /,
    *,
    shape: tuple[int, ...] | None = None,
    rtol: float = 0.0,  # ruff: ignore[ARG001]
    atol: float = 0.0,  # ruff: ignore[ARG001]
) -> Tensor:
    r"""Check whether the given tensor can be interpreted as complex-valued."""
    return is_tensor(x, shape=shape)


@signature("(*shape) -> bool[batch]")
def is_boolean_tensor(
    x: Tensor,
    /,
    *,
    shape: tuple[int, ...] | None = None,
    rtol: float = 0.0,  # ruff: ignore[ARG001]
    atol: float = 0.0,  # ruff: ignore[ARG001]
) -> Tensor:
    r"""Check whether the given tensor contains only zeros and ones."""
    shape_ok = is_tensor(x, shape=shape)
    if shape is None:
        return shape_ok & ((x == 0) | (x == 1)).all()
    if not _matches_shape(x, shape):
        return shape_ok
    dims = _trailing_dims(x, shape)
    if not dims:
        return shape_ok & ((x == 0) | (x == 1))
    return shape_ok & ((x == 0) | (x == 1)).all(dim=dims)


@signature("(*shape) -> bool[batch]")
def is_zero_tensor(
    x: Tensor,
    /,
    *,
    shape: tuple[int, ...] | None = None,
    rtol: float = 0.0,  # ruff: ignore[ARG001]
    atol: float = 0.0,  # ruff: ignore[ARG001]
) -> Tensor:
    r"""Check whether the given tensor contains only zeros."""
    shape_ok = is_tensor(x, shape=shape)
    if shape is None:
        return shape_ok & (x == 0).all()
    if not _matches_shape(x, shape):
        return shape_ok
    dims = _trailing_dims(x, shape)
    if not dims:
        return shape_ok & (x == 0)
    return shape_ok & (x == 0).all(dim=dims)


@signature("(*shape) -> bool[batch]")
def is_one_tensor(
    x: Tensor,
    /,
    *,
    shape: tuple[int, ...] | None = None,
    rtol: float = 0.0,  # ruff: ignore[ARG001]
    atol: float = 0.0,  # ruff: ignore[ARG001]
) -> Tensor:
    r"""Check whether the given tensor contains only ones."""
    shape_ok = is_tensor(x, shape=shape)
    if shape is None:
        return shape_ok & (x == 1).all()
    if not _matches_shape(x, shape):
        return shape_ok
    dims = _trailing_dims(x, shape)
    if not dims:
        return shape_ok & (x == 1)
    return shape_ok & (x == 1).all(dim=dims)


@signature("(*shape) -> bool[batch]")
def is_nonzero_tensor(
    x: Tensor,
    /,
    *,
    shape: tuple[int, ...] | None = None,
    rtol: float | None = None,
    atol: float | None = None,
) -> Tensor:
    r"""Check whether the given tensor is not identically zero."""
    rtol, atol = Tolerance.infer(x, rtol=rtol, atol=atol)
    shape_ok = is_tensor(x, shape=shape)
    nonzero = ~torch.isclose(
        x,
        torch.zeros_like(x),
        rtol=rtol,
        atol=atol,
    )
    if shape is None:
        return shape_ok & nonzero.any()
    if not _matches_shape(x, shape):
        return shape_ok
    dims = _trailing_dims(x, shape)
    if not dims:
        return shape_ok & nonzero
    return shape_ok & nonzero.any(dim=dims)


@signature("(*shape) -> bool[batch]")
def is_sparse_tensor(
    x: Tensor,
    /,
    sparsity: float | None = None,
    *,
    shape: tuple[int, ...] | None = None,
    rtol: float = 0.0,  # ruff: ignore[ARG001]
    atol: float = 0.0,  # ruff: ignore[ARG001]
) -> Tensor:
    r"""Check whether the given tensor contains sufficiently many exact zeros.

    Without an explicit `sparsity`, at least one entry must be zero, unless there is
    only a single entry. An explicit `sparsity` is a lower bound on the fraction of
    zeros, without exceptions.
    """
    shape_ok = is_tensor(x, shape=shape)
    if shape is not None and not _matches_shape(x, shape):
        return shape_ok
    dims = tuple(range(x.ndim)) if shape is None else _trailing_dims(x, shape)
    zero_fraction = (x == 0).to(dtype=torch.float32)
    if dims:
        zero_fraction = zero_fraction.mean(dim=dims)
    if sparsity is None:
        single_entry = math.prod(x.shape[dim] for dim in dims) == 1
        return shape_ok & ((zero_fraction > 0.0) | single_entry)
    return shape_ok & (zero_fraction >= sparsity)
