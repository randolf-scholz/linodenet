__all__ = [
    "TestSuite",
    "assert_jit_compatible",
    "check_jit_scriptable",
    "check_jit_serializable",
]

import tempfile
import warnings
from collections.abc import Callable, Mapping
from typing import Any, Final, Never, overload

import pytest
import torch
from torch import Tensor
from torch.nn import Module

from imtskit.testing import assert_is_trainable, check_backward, check_forward
from imtskit.testing.utils import get_device, get_shapes, to_device
from imtskit.types import Nested, Scalar

type Tree = Nested[Tensor | Scalar]
type Func = Callable[..., Nested[Tensor]]

_EMPTY_MAP: Final[Mapping[Any, Never]] = frozendict()


class TestSuite:
    @staticmethod
    def _worst_index(residual: Tensor) -> tuple[int, ...]:
        flat_index = int(residual.reshape(-1).argmax().item())
        return (
            ()
            if residual.ndim == 0
            else tuple(
                int(index.item())
                for index in torch.unravel_index(
                    torch.tensor(flat_index, device=residual.device),
                    residual.shape,
                )
            )
        )

    @staticmethod
    def _worst_offender(
        residual: Tensor,
        expected: Tensor,
        actual: Tensor,
    ) -> tuple[tuple[int, ...], object, object, float, float]:
        flat_index = int(residual.reshape(-1).argmax().item())
        worst_index = TestSuite._worst_index(residual)
        worst_value = actual.reshape(-1)[flat_index].item()
        worst_expected = expected.reshape(-1)[flat_index].item()
        worst_abs_err = float(residual.reshape(-1)[flat_index].item())
        worst_rel_err = float(
            (residual / expected).abs().reshape(-1)[flat_index].item()
        )
        return worst_index, worst_value, worst_expected, worst_abs_err, worst_rel_err

    def assert_upper_bounded(
        self,
        value: Tensor | float,
        upper: Tensor | float,
        *,
        atol: float = 0.0,
        rtol: float = 0.0,
        warn_loose: bool = False,
    ) -> None:
        r"""Check that value ≤ upper + rtol⋅|upper| + atol."""
        __tracebackhide__ = True

        x_hat = torch.as_tensor(value)
        bound = torch.as_tensor(upper, device=x_hat.device, dtype=x_hat.dtype)
        x_hat, bound = torch.broadcast_tensors(x_hat, bound)
        assert atol >= 0.0, "absolute tolerance must be non-negative"
        assert rtol >= 0.0, "relative tolerance must be non-negative"
        tolerance = atol + rtol * bound.abs()
        upper_bound = bound + tolerance
        ok = x_hat <= upper_bound

        abs_violation = (x_hat - upper_bound).clamp_min(0)
        rel_violation = abs_violation / tolerance.clamp_min(
            torch.finfo(x_hat.dtype).eps
        )

        max_abs_err = abs_violation.max().item()
        mean_abs_err = abs_violation.mean().item()
        median_abs_err = abs_violation.median().item()
        max_rel_err = rel_violation.max().item()
        mean_rel_err = rel_violation.nanmean().item()
        median_rel_err = rel_violation.nanmedian().item()

        if not ok.all():
            (
                worst_index,
                worst_value,
                worst_upper_bound,
                worst_abs_err,
                worst_rel_err,
            ) = self._worst_offender(abs_violation, upper_bound, x_hat)
            msg = (
                f"Values exceed bound! "
                f"\n\tmax    abs violation={max_abs_err:8.2e}  (expected {atol})"
                f"\n\tmean   abs violation={mean_abs_err:8.2e}  (expected {atol})"
                f"\n\tmedian abs violation={median_abs_err:8.2e}  (expected {atol})"
                f"\n\tmax    rel violation={max_rel_err:8.2e}  (expected {rtol})"
                f"\n\tmean   rel violation={mean_rel_err:8.2e}  (expected {rtol})"
                f"\n\tmedian rel violation={median_rel_err:8.2e}  (expected {rtol})"
                f"\n\tworst offender index={worst_index}"
                f"\n\tworst offender value={worst_value!r}"
                f"\n\tworst offender upper bound={worst_upper_bound!r}"
                f"\n\tworst offender abs violation={worst_abs_err:8.2e}"
                f"\n\tworst offender rel violation={worst_rel_err:8.2e}"
            )
            raise AssertionError(msg)

        if warn_loose and (max_abs_err < 1e-3 or max_rel_err < 1e-3):
            warnings.warn(
                f"Bounds are loose:"
                f"\n\tmax    abs violation={max_abs_err:8.2e}  (expected {atol})"
                f"\n\tmean   abs violation={mean_abs_err:8.2e}  (expected {atol})"
                f"\n\tmedian abs violation={median_abs_err:8.2e}  (expected {atol})"
                f"\n\tmax    rel violation={max_rel_err:8.2e}  (expected {rtol})"
                f"\n\tmean   rel violation={mean_rel_err:8.2e}  (expected {rtol})"
                f"\n\tmedian rel violation={median_rel_err:8.2e}  (expected {rtol})",
                stacklevel=2,
            )

    def assert_magnitude_bounded(
        self,
        value: Tensor | float,
        right: Tensor | float,
        *,
        scale: float,
        atol: float = 0.0,
        warn_loose: bool = False,
    ) -> None:
        r"""Check that |value| ≤ scale⋅|right| + atol."""
        __tracebackhide__ = True

        x_hat = torch.as_tensor(value)
        x_ref = torch.as_tensor(right, device=x_hat.device, dtype=x_hat.dtype)
        x_hat, x_ref = torch.broadcast_tensors(x_hat, x_ref)
        assert atol >= 0.0, "absolute tolerance must be non-negative"
        assert scale >= 0.0, "scale must be non-negative"

        magnitude = x_hat.abs()
        reference_magnitude = x_ref.abs()
        allowed_magnitude = scale * reference_magnitude + atol
        ok = magnitude <= allowed_magnitude

        abs_violation = (magnitude - allowed_magnitude).clamp_min(0)
        actual_scale = magnitude / reference_magnitude.clamp_min(
            torch.finfo(x_hat.dtype).eps
        )
        overshoot = magnitude / allowed_magnitude.clamp_min(
            torch.finfo(x_hat.dtype).eps
        )

        max_abs_err = abs_violation.max().item()
        mean_abs_err = abs_violation.mean().item()
        median_abs_err = abs_violation.median().item()
        max_scale = actual_scale.max().item()
        mean_scale = actual_scale.nanmean().item()
        median_scale = actual_scale.nanmedian().item()

        if not ok.all():
            worst_index = self._worst_index(abs_violation)
            flat_index = int(abs_violation.reshape(-1).argmax().item())
            worst_value = x_hat.reshape(-1)[flat_index].item()
            worst_right = x_ref.reshape(-1)[flat_index].item()
            worst_abs_err = float(abs_violation.reshape(-1)[flat_index].item())
            worst_scale = float(actual_scale.reshape(-1)[flat_index].item())
            worst_overshoot = float(overshoot.reshape(-1)[flat_index].item())
            msg = (
                f"Magnitudes exceed bound! "
                f"\n\tmax    abs violation={max_abs_err:8.2e}  (expected {atol})"
                f"\n\tmean   abs violation={mean_abs_err:8.2e}  (expected {atol})"
                f"\n\tmedian abs violation={median_abs_err:8.2e}  (expected {atol})"
                f"\n\tmax    actual scale={max_scale:8.2e}  (expected ≤ {scale:8.2e})"
                f"\n\tmean   actual scale={mean_scale:8.2e}  (expected ≤ {scale:8.2e})"
                f"\n\tmedian actual scale={median_scale:8.2e}  (expected ≤ {scale:8.2e})"
                f"\n\tworst offender index={worst_index}"
                f"\n\tworst offender value={worst_value!r}"
                f"\n\tworst offender right={worst_right!r}"
                f"\n\tworst offender expected scale={scale:8.2e}"
                f"\n\tworst offender actual scale={worst_scale:8.2e}"
                f"\n\tworst offender abs violation={worst_abs_err:8.2e}"
                f"\n\tworst offender overshoot={worst_overshoot:8.2e}"
            )
            raise AssertionError(msg)

        if warn_loose and (max_abs_err < 1e-3 or max_scale <= scale + 1e-3):
            warnings.warn(
                f"Bounds are loose:"
                f"\n\tmax    abs violation={max_abs_err:8.2e}  (expected {atol})"
                f"\n\tmean   abs violation={mean_abs_err:8.2e}  (expected {atol})"
                f"\n\tmedian abs violation={median_abs_err:8.2e}  (expected {atol})"
                f"\n\tmax    actual scale={max_scale:8.2e}  (expected ≤ {scale:8.2e})"
                f"\n\tmean   actual scale={mean_scale:8.2e}  (expected ≤ {scale:8.2e})"
                f"\n\tmedian actual scale={median_scale:8.2e}  (expected ≤ {scale:8.2e})",
                stacklevel=2,
            )

    def assert_lower_bounded(
        self,
        value: Tensor | float,
        lower: Tensor | float,
        *,
        atol: float = 0.0,
        rtol: float = 0.0,
        warn_loose: bool = False,
    ) -> None:
        r"""Check that |left| ≥ (1-rtol) |right| - atol."""
        __tracebackhide__ = True

        x_hat = torch.as_tensor(value)
        bound = torch.as_tensor(lower, device=x_hat.device, dtype=x_hat.dtype)
        x_hat, bound = torch.broadcast_tensors(x_hat, bound)
        lower_bound = (1 - rtol) * bound - atol
        assert (1 - rtol) >= 0.0
        ok = x_hat >= lower_bound

        abs_violation = (lower_bound - x_hat).clamp_min(0)
        rel_violation = abs_violation / lower_bound.abs()

        max_abs_err = abs_violation.max().item()
        mean_abs_err = abs_violation.mean().item()
        median_abs_err = abs_violation.median().item()
        max_rel_err = rel_violation.max().item()
        mean_rel_err = rel_violation.nanmean().item()
        median_rel_err = rel_violation.nanmedian().item()

        if not ok.all():
            (
                worst_index,
                worst_value,
                worst_lower_bound,
                worst_abs_err,
                worst_rel_err,
            ) = self._worst_offender(abs_violation, lower_bound, x_hat)
            msg = (
                f"Values exceed bound! "
                f"\n\tmax    abs violation={max_abs_err:8.2e}  (expected {atol})"
                f"\n\tmean   abs violation={mean_abs_err:8.2e}  (expected {atol})"
                f"\n\tmedian abs violation={median_abs_err:8.2e}  (expected {atol})"
                f"\n\tmax    rel violation={max_rel_err:8.2e}  (expected {rtol})"
                f"\n\tmean   rel violation={mean_rel_err:8.2e}  (expected {rtol})"
                f"\n\tmedian rel violation={median_rel_err:8.2e}  (expected {rtol})"
                f"\n\tworst offender index={worst_index}"
                f"\n\tworst offender value={worst_value!r}"
                f"\n\tworst offender lower bound={worst_lower_bound!r}"
                f"\n\tworst offender abs violation={worst_abs_err:8.2e}"
                f"\n\tworst offender rel violation={worst_rel_err:8.2e}"
            )
            raise AssertionError(msg)

        if warn_loose and (max_abs_err < 1e-3 or max_rel_err < 1e-3):
            warnings.warn(
                f"Bounds are loose:"
                f"\n\tmax    abs violation={max_abs_err:8.2e}  (expected {atol})"
                f"\n\tmean   abs violation={mean_abs_err:8.2e}  (expected {atol})"
                f"\n\tmedian abs violation={median_abs_err:8.2e}  (expected {atol})"
                f"\n\tmax    rel violation={max_rel_err:8.2e}  (expected {rtol})"
                f"\n\tmean   rel violation={mean_rel_err:8.2e}  (expected {rtol})"
                f"\n\tmedian rel violation={median_rel_err:8.2e}  (expected {rtol})",
                stacklevel=2,
            )

    def assert_close(
        self,
        value: Tensor | float,
        expected: Tensor | float,
        *,
        atol: float,
        rtol: float,
    ) -> None:
        r"""Checks that |value - expected| ≤ rtol|expected| + atol."""
        __tracebackhide__ = True

        x_hat = torch.as_tensor(value)
        x_ref = torch.as_tensor(expected, device=x_hat.device, dtype=x_hat.dtype)
        x_hat, x_ref = torch.broadcast_tensors(x_hat, x_ref)
        residual = (x_hat - x_ref).abs()
        magnitude = x_ref.abs()
        ok = residual <= rtol * magnitude + atol

        if not ok.all():
            worst_index, worst_value, worst_expected, worst_abs_err, worst_rel_err = (
                self._worst_offender(residual, x_ref, x_hat)
            )
            max_abs_err = residual.max().item()
            mean_abs_err = residual.mean().item()
            median_abs_err = residual.median().item()
            max_rel_err = (residual / magnitude).max().item()
            mean_rel_err = (residual / magnitude).nanmean().item()
            median_rel_err = (residual / magnitude).nanmedian().item()
            msg = (
                f"Values not close! "
                # f"\n\tleft:  {value.tolist()}"
                # f"\n\tright: {true_value.tolist()}"
                f"\n\tmax    abs error={max_abs_err:8.2e}  (expected {atol})"
                f"\n\tmean   abs error={mean_abs_err:8.2e}  (expected {atol})"
                f"\n\tmedian abs error={median_abs_err:8.2e}  (expected {atol})"
                f"\n\tmax    rel error={max_rel_err:8.2e}  (expected {rtol})"
                f"\n\tmean   rel error={mean_rel_err:8.2e}  (expected {rtol})"
                f"\n\tmedian rel error={median_rel_err:8.2e}  (expected {rtol})"
                f"\n\tworst offender index={worst_index}"
                f"\n\tworst offender value={worst_value!r}"
                f"\n\tworst offender expected={worst_expected!r}"
                f"\n\tworst offender abs error={worst_abs_err:8.2e}"
                f"\n\tworst offender rel error={worst_rel_err:8.2e}"
            )
            raise AssertionError(msg)

    def assert_not_close(
        self,
        value: Tensor | float,
        expected: Tensor | float,
        atol: float,
        rtol: float,
    ) -> None:
        r"""Checks that |value - expected| > rtol|expected| + atol."""
        __tracebackhide__ = True

        value = torch.as_tensor(value)
        expected = torch.as_tensor(expected)
        residual = (value - expected).abs()
        magnitude = expected.abs()
        ok = residual > rtol * magnitude + atol

        if not ok.all():
            max_abs_err = residual.max().item()
            mean_abs_err = residual.mean().item()
            median_abs_err = residual.median().item()
            max_rel_err = (residual / magnitude).max().item()
            mean_rel_err = (residual / magnitude).nanmean().item()
            median_rel_err = (residual / magnitude).nanmedian().item()
            msg = (
                f"Values unexpectedly close! "
                f"\n\tmax    abs error={max_abs_err:8.2e}  (expected > {atol})"
                f"\n\tmean   abs error={mean_abs_err:8.2e}  (expected > {atol})"
                f"\n\tmedian abs error={median_abs_err:8.2e}  (expected > {atol})"
                f"\n\tmax    rel error={max_rel_err:8.2e}  (expected > {rtol})"
                f"\n\tmean   rel error={mean_rel_err:8.2e}  (expected > {rtol})"
                f"\n\tmedian rel error={median_rel_err:8.2e}  (expected > {rtol})"
            )
            raise AssertionError(msg)


@overload
def check_jit_scriptable(arg: Module, /) -> Module: ...
@overload
def check_jit_scriptable(arg: Func, /) -> Func: ...
def check_jit_scriptable(arg: Module | Func, /) -> Module | Func:
    r"""Test JIT compilation.

    Raises:
        AssertionError: If JIT compilation fails.
    """
    jit: Any | None = getattr(torch, "jit", None)
    jit_script = getattr(jit, "script", None)

    if not callable(jit_script):
        pytest.skip("torch.jit.script is unavailable in this PyTorch build")

    try:
        scripted = jit_script(arg)
    except Exception as exc:
        raise AssertionError("Model JIT compilation Failed!") from exc
    return scripted


def check_jit_serializable[M: Module | Func](arg: M, /) -> M:
    r"""Save and reload a JIT-compiled module or function.

    Raises:
        AssertionError: If JIT compilation, saving, or loading fails.
    """
    jit: Any | None = getattr(torch, "jit", None)
    jit_load = getattr(jit, "load", None)
    jit_save = getattr(jit, "save", None)
    jit_function = getattr(jit, "ScriptFunction", None)
    jit_module = getattr(jit, "ScriptModule", None)

    if not (
        callable(jit_save)
        and callable(jit_load)
        and (isinstance(jit_module, type) and issubclass(jit_module, Module))
        and (isinstance(jit_function, type) and issubclass(jit_function, Callable))
    ):
        pytest.skip("requires torch.jit.save and torch.jit.load")

    scripted = (
        arg
        if isinstance(arg, (jit_function, jit_module))  # pyrefly: ignore[invalid-argument]
        else check_jit_scriptable(arg)
    )

    with tempfile.TemporaryFile() as file:
        try:
            jit_save(scripted, file)
            file.seek(0)
        except Exception as exc:
            raise AssertionError("Model saving failed!") from exc

        try:
            loaded = jit_load(file)
        except Exception as exc:
            raise AssertionError("Model loading failed!") from exc

    # move parameters/buffers to the same device
    device = get_device(scripted)
    return to_device(loaded, device=device)


def assert_jit_compatible(
    module_or_function: Module | Func,
    /,
    *,
    call_args: tuple[Any, ...] = (),
    call_kwargs: Mapping[str, Tree] = _EMPTY_MAP,
    # optional arguments
    reference_model: Module | Func | None = None,
    check_is_trainable: bool = True,
) -> None:
    r"""Test if a model is compatible with JIT."""
    # get reference values from forward/backward pass
    ref_obj = module_or_function if reference_model is None else reference_model
    ref_outs = check_forward(
        ref_obj,
        call_args=call_args,
        call_kwargs=call_kwargs,
    )

    ref_grads = check_backward(
        ref_obj,
        call_args=call_args,
        call_kwargs=call_kwargs,
    )

    # script the module
    scripted_obj = check_jit_scriptable(module_or_function)

    # perform forward pass
    check_forward(
        scripted_obj,
        call_args=call_args,
        call_kwargs=call_kwargs,
        reference_values=ref_outs,
        reference_shapes=get_shapes(ref_outs),
    )
    # perform backward pass
    check_backward(
        scripted_obj,
        call_args=call_args,
        call_kwargs=call_kwargs,
        reference_gradients=ref_grads,
        reference_shapes=get_shapes(ref_grads),
    )
    if check_is_trainable and isinstance(scripted_obj, Module):
        assert_is_trainable(
            scripted_obj,
            call_args=call_args,
            call_kwargs=call_kwargs,
        )

    # check serialization
    deserialized_obj = check_jit_serializable(scripted_obj)

    # perform forward pass
    check_forward(
        deserialized_obj,
        call_args=call_args,
        call_kwargs=call_kwargs,
        reference_values=ref_outs,
        reference_shapes=get_shapes(ref_outs),
    )
    # perform backward pass
    check_backward(
        deserialized_obj,
        call_args=call_args,
        call_kwargs=call_kwargs,
        reference_gradients=ref_grads,
        reference_shapes=get_shapes(ref_grads),
    )

    if check_is_trainable and isinstance(deserialized_obj, Module):
        assert_is_trainable(
            deserialized_obj,
            call_args=call_args,
            call_kwargs=call_kwargs,
        )
