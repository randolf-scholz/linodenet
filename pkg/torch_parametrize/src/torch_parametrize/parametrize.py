r"""Cached parametrizations for PyTorch module parameters.

## Cache behavior

Parametrized attributes are buffers backed by `ParametrizationList` caches.
The trainable source remains in `original`. Attribute access reads
the cache rather than recomputing the parametrization.

Call `update_parametrizations` after modifying parameters, or register an
optimizer post-step hook with `register_optimizer_hook`. The `cached` context
manager refreshes the supplied modules and their descendants on exit.
Accumulating gradients in an original parameter marks its cache stale and
fills it with NaNs until it is refreshed. Alternatively,
`register_forward_pre_hook` refreshes stale caches on demand.

Caches are excluded from the `state_dict`. Loading a `state_dict`, copying, and
unpickling rebuild them from the source parameters.

## API

- `Surjection`: Protocol for maps with an optional right inverse.
- `Parametrized`: Protocol for modules exposing a `parametrizations` mapping.
- `ParametrizationList`: Chain of parametrizations sharing one source parameter
    and one cached output tensor.
- `register_parametrization`: Register a map or append it to an existing chain.
- `get_parametrizations`: Read a module's own parametrization mapping.
- `update_parametrizations`: Refresh parametrizations recursively.
- `evaluate_parametrizations`: Compute parametrized tensors for `functional_call`.
- `register_optimizer_hook`: Refresh caches after each optimizer step.
- `register_forward_pre_hook`: Refresh outdated caches before each forward pass.
- `cached`: Context manager and decorator that refreshes caches on exit.

## Tensor invariants

Unless `unsafe=True`, parametrizations and non-`None` right-inverse results
must preserve shape and dtype. The source must be an `nn.Parameter`.
If any module in a chain has no `right_inverse`, or its `right_inverse` returns
`None`, the source parameter is left unchanged. Multiple parametrizations on one
parameter are applied in registration order; right inverses run in reverse.

This API uses explicit cache refreshes rather than the property-based access
provided by `torch.nn.utils.parametrize`.
"""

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
    # torch.nn.utils.parametrize replacements
    "ParametrizationList",
    "cached",
    "is_parametrized",
    "register_parametrization",
    # "remove_parametrizations",
    # "transfer_parametrizations_and_params",
    # "type_before_parametrizations",
]

from abc import abstractmethod
from collections.abc import Iterable, Iterator, Mapping
from contextlib import AbstractContextManager, ContextDecorator
from copy import deepcopy
from functools import partial
from types import TracebackType
from typing import (
    TYPE_CHECKING,
    Any,
    Final,
    Literal,
    Protocol,
    Self,
    overload,
    override,
)

import torch
from torch import Tensor, nn
from torch.func import functional_call
from torch.optim import Optimizer
from torch.utils.hooks import RemovableHandle
from typing_extensions import TypeIs, runtime_checkable

try:
    _jit_export = torch.jit.export
except AttributeError:
    # mock object with jit.export = lambda x: x
    _jit_export = lambda x: x


# TODO: Use IntersectionType
@runtime_checkable
class Surjection[X, Y](Protocol):
    r"""Protocol for parametrization maps with an optional right inverse.

    A surjection $f:X→Y$ admits a right inverse $g:Y→X$ satisfying
    $f(g(y))=y$ for every $y∈Y$.

    For parametrizations, `right_inverse` may return `None` to skip updating the
    original parameter from the parametrized value. This permits maps without
    a right inverse at some parameter values. For example, the scaling map
    $x ↦ εx$ cannot be inverted onto nonzero outputs when $ε=0$.
    """

    @abstractmethod
    def __call__(self, x: X, /) -> Y: ...

    @abstractmethod
    def right_inverse(self, y: Y, /) -> X | None: ...


class _post_init_hook(type):
    r"""Metaclass that calls `__post_init__` after instance initialization."""

    def __post_init__(cls, /) -> None:
        pass

    def __call__[T](cls: type[T], /, *args: Any, **kwargs: Any) -> T:
        instance = super().__call__(*args, **kwargs)  # ty: ignore[invalid-super-argument]
        instance.__post_init__()
        return instance

    def __new__(
        cls,
        name: str,
        bases: tuple[type, ...],
        namespace: dict[str, Any],
        /,
        **kwargs: Any,
    ) -> type:
        new: type[Any] = super().__new__(cls, name, bases, namespace, **kwargs)
        if getattr(new, "__post_init__", None) is None:
            namespace["__post_init__"] = _post_init_hook.__post_init__
            new = super().__new__(cls, name, bases, namespace, **kwargs)
        return new


# TODO: Use Intersection type (Surjection & nn.Module)
class ParametrizationList(nn.ModuleList, metaclass=_post_init_hook):
    r"""Apply a chain of parametrizations to one source parameter.

    Args:
        modules: Modules applied in sequence. If any of them has no
            `right_inverse`, refreshes leave the source parameter unchanged.
        original: Source `nn.Parameter`, stored as `original`.
        unsafe: Whether to skip shape and dtype checks on the transformations
            and their non-`None` right-inverse results.

    Note:
        The output is stored in `cached_parameter`. After an optimizer step or
        another source modification, refresh it with `update_parametrization`.
        Gradient accumulation marks the cache stale and fills it with NaNs.
        This is only tracked if `original` requires gradients on registration.
    """

    original: nn.Parameter
    r"""PARAM: Original parameter from which the cached value is computed."""
    cached_parameter: Tensor
    r"""BUFFER: Holds cached version of the parametrized tensor."""
    is_stale: bool
    r"""FLAG: Whether the cached parameter is stale."""
    unsafe: Final[bool]
    r"""FLAG: Whether to skip shape and dtype checks."""

    if TYPE_CHECKING:
        # Skipped at runtime, so this does not interfere with JIT compilation.
        def __iter__(self) -> Iterator[Surjection[Tensor, Tensor]]: ...  # type: ignore

    def __init__(
        self,
        # TODO: use intersection type.
        modules: Iterable[nn.Module] = (),
        /,
        *,
        original: Tensor,
        unsafe: bool = False,
    ) -> None:
        super().__init__()  # intentionally without arguments!
        if not isinstance(original, nn.Parameter):
            raise TypeError("tensor must be a nn.Parameter")

        # get the tensor to parametrizations
        self.register_parameter("original", original)
        self.register_buffer("cached_parameter", None, persistent=False)
        self.is_stale = True
        self.unsafe = unsafe

        # register the hook that makes the parametrized tensor stale after backward() call
        self._register_stale_hook()

        # NOTE: must come last, since add_module evaluates the chain on original.
        self.extend(modules)

    def __post_init__(self) -> None:
        if not self.unsafe:
            _assert_is_safe_parametrization(self, self.original)

        # initialize the cache
        self.initialize_cache()

    @override
    def __setstate__(self, state: dict[str, Any]) -> None:
        # NOTE: Copies and pickles keep neither tensor hooks nor the autograd graph.
        super().__setstate__(state)
        self._register_stale_hook()
        with torch.enable_grad():
            self.refresh_cache()

    def _register_stale_hook(self) -> None:
        if self.original.requires_grad:
            self.original.register_post_accumulate_grad_hook(self.set_stale)

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        original = self.original
        super()._load_from_state_dict(*args, **kwargs)
        # NOTE: `load_state_dict(..., assign=True)` replaces the parameter.
        if self.original is not original:
            self._register_stale_hook()

    @overload
    def __getitem__(self, idx: slice) -> nn.ModuleList: ...
    @overload
    def __getitem__(self, idx: int) -> nn.Module: ...
    @override
    def __getitem__(self, idx: int | slice) -> nn.Module | nn.ModuleList:
        # NOTE: ModuleList slices via self.__class__(...), but we require `original`.
        if isinstance(idx, slice):
            return nn.ModuleList(list(self._modules.values())[idx])
        return self._modules[self._get_abs_string_index(idx)]

    @override
    def __setitem__(self, idx: int, module: nn.Module) -> None:
        super().__setitem__(idx, _export_right_inverse(module))
        self.initialize_cache()

    def add_module(self, name: str, module: nn.Module | None) -> None:
        super().add_module(name, _export_right_inverse(module))
        self.initialize_cache()

    def insert(self, index: int, module: nn.Module) -> None:
        super().insert(index, _export_right_inverse(module))
        self.initialize_cache()

    def forward(self, x: Tensor) -> Tensor:
        for parametrization in self:
            x = parametrization(x)
        return x

    @_jit_export
    def evaluate(self) -> Tensor:
        return self.forward(self.original)

    @_jit_export
    def right_inverse(self, y: Tensor) -> Tensor | None:
        # NOTE: JIT does not support reversed().
        z: Tensor | None = y
        for parametrization in self[::-1]:
            if z is None:
                return z
            # NOTE: JIT resolves hasattr statically, but can't compare a method to None.
            z = (
                parametrization.right_inverse(z)  # type: ignore
                if hasattr(parametrization, "right_inverse")
                else None
            )
        return z

    @_jit_export
    def initialize_cache(self) -> None:
        with torch.no_grad():
            # first, set the buffer, ensuring cached_parameter has
            # the correct tensor shape, dtype and device
            self.cached_parameter = self.evaluate().clone().detach_()
        self.cached_parameter.copy_(self.evaluate())

    @_jit_export
    def set_stale(self, _: Tensor | None = None) -> None:
        # poison the cached tensor
        self.cached_parameter.fill_(torch.nan)
        self.is_stale = True

    @_jit_export
    def refresh_cache(self) -> None:
        r"""Recompute the cache in-place, leaving the original parameter unchanged.

        The cache is only connected to autograd if gradients are enabled.
        """
        # NOTE: TorchScript lacks `torch.enable_grad`, so callers must enable gradients.
        with torch.no_grad():
            self.cached_parameter.detach_()
        self.cached_parameter.copy_(self.evaluate())
        self.is_stale = False

    @_jit_export
    def _has_right_inverse(self) -> bool:
        # NOTE: JIT does not support generator expressions.
        for parametrization in self:  # ruff: ignore[SIM110]
            if not hasattr(parametrization, "right_inverse"):
                return False
        return True

    @_jit_export
    def update_parametrization(self) -> None:
        r"""Refresh the cache and apply the right-inverse pullback when available.

        Call this after modifying the original parameter, including after an
        `optimizer.step()`. A `None` right-inverse result leaves the original
        parameter unchanged. The cache is then reconnected to autograd and
        marked fresh.

        See Also:
            - `update_parametrizations`: Refresh all parametrizations recursively.
            - `register_optimizer_hook`: Refresh caches after optimizer steps.
        """
        with torch.no_grad():
            # NOTE: this evaluation only serves the pullback, so skip it if there is none.
            if self._has_right_inverse():
                # recompute the parametrization given the modified parameters
                self.cached_parameter.copy_(self.evaluate())

                # update the original parameters based on the new parametrization
                pullback = self.right_inverse(self.cached_parameter)
                if pullback is not None:
                    self.original.copy_(pullback)

        self.refresh_cache()


# TODO: Use intersection type
class Parametrized(Protocol):
    r"""Protocol for `nn.Module` instances exposing a parametrization mapping."""

    parametrizations: nn.ModuleDict


def is_parametrized(
    module: object, tensor_name: str | None = None
) -> TypeIs[Parametrized]:
    r"""Check whether a module has registered parametrizations.

    If `tensor_name` is provided, check that specific parameter. Otherwise,
    require a nonempty parametrization mapping on the module itself.
    """
    return (
        isinstance(module, nn.Module)
        and ((parametrizations := get_parametrizations(module)) is not None)
        and (
            len(parametrizations) > 0
            if tensor_name is None
            else tensor_name in parametrizations
        )
    )


# TODO: use intersection type (Surjection & nn.Module)
@overload
def _export_right_inverse(arg: None, /) -> None: ...
@overload
def _export_right_inverse[M: nn.Module](arg: M, /) -> M: ...
def _export_right_inverse(arg: nn.Module | None, /) -> nn.Module | None:
    if arg is None:
        return None

    if not isinstance(arg, nn.Module):
        raise TypeError(f"Expected a nn.Module, but got {type(arg)}!")

    if hasattr(arg, "right_inverse"):
        if not callable(arg.right_inverse):
            raise TypeError(
                f"Given Module has a non-callable right_inverse attribute: {type(arg.right_inverse)}"
            )

        # Ensure that right_inverse is jit-exported, otherwise we won't be able to call it
        # Note: we assume jit.export is idempotent.
        arg.__class__.right_inverse = _jit_export(arg.__class__.right_inverse)  # type: ignore

    return arg


# region torch replacements  -----------------------------------------------------------
@torch.inference_mode(False)
def _refresh_after_load(module: nn.Module, _incompatible_keys: object, /) -> None:
    r"""Refresh the module's caches, leaving the loaded parameters unchanged."""
    parametrizations = get_parametrizations(module)
    assert parametrizations is not None
    for tensor_name, parametrization in parametrizations.items():
        if isinstance(parametrization, ParametrizationList):
            parametrization.refresh_cache()
            # NOTE: `Module.to` replaces the module's buffer and the cache separately.
            setattr(module, tensor_name, parametrization.cached_parameter)


def _deepcopy_parametrized(module: nn.Module, memo: dict[int, Any], /) -> nn.Module:
    r"""Copy a parametrized module, which `deepcopy` rejects due to non-leaf buffers."""
    parametrizations = get_parametrizations(module)
    assert parametrizations is not None
    for tensor_name, parametrization in parametrizations.items():
        # Substitute detached caches; `ParametrizationList.__setstate__` rebuilds them.
        # NOTE: `Module.to` replaces the module's buffer and the cache separately.
        cache = parametrization.cached_parameter
        assert isinstance(cache, Tensor)
        memo[id(cache)] = memo[id(getattr(module, tensor_name))] = (
            cache.detach().clone()
        )

    new = module.__class__.__new__(module.__class__)
    memo[id(module)] = new
    state = {k: v for k, v in module.__dict__.items() if k != "__deepcopy__"}
    new.__setstate__(deepcopy(state, memo))
    new.__deepcopy__ = partial(_deepcopy_parametrized, new)  # type: ignore
    return new


def register_parametrization[M: nn.Module](
    module: M,
    tensor_name: str,
    parametrization: nn.Module | None,
    *,
    unsafe: bool = False,
) -> M:
    r"""Register a parametrization, chaining multiple registrations via ParametrizationList.

    Returns:
        The given module, which is modified in-place.

    Raises:
        NotImplementedError: If the module already has parametrizations from another
            API, such as `torch.nn.utils.parametrize`.
    """
    match get_parametrizations(module):
        case None:
            parametrizations = nn.ModuleDict()
            module.register_module("parametrizations", parametrizations)
            module.register_load_state_dict_post_hook(_refresh_after_load)
            if not hasattr(module, "__deepcopy__"):
                module.__deepcopy__ = partial(_deepcopy_parametrized, module)  # type: ignore
        case nn.ModuleDict() as parametrizations:
            if not all(
                isinstance(p, ParametrizationList) for p in parametrizations.values()
            ):
                raise NotImplementedError(
                    "The module already has parametrizations from another API, such as"
                    " torch.nn.utils.parametrize. Mixing both APIs is not supported."
                )
        case other:
            raise TypeError(f"Expected a nn.ModuleDict, got {type(other)}")

    params_list: ParametrizationList

    try:
        prior_parametrization = parametrizations[tensor_name]
    except KeyError:
        prior_parametrization = None

    # NOTE: nn.ModuleDict has no `get` method.
    match prior_parametrization:
        case None:
            # The tensor wasn't parametrized before.
            original = getattr(module, tensor_name)
            if not isinstance(original, nn.Parameter):
                raise TypeError(f"{tensor_name} is not a parameter!")

            params_list = ParametrizationList([], original=original, unsafe=unsafe)
            parametrizations[tensor_name] = params_list

            # remove the existing tensor
            delattr(module, tensor_name)

            # re-register as a buffer
            module.register_buffer(
                tensor_name,
                params_list.cached_parameter,
                persistent=False,
            )

        case ParametrizationList() as params_list:
            # The tensor is already parametrized
            original = params_list.original

        case other:
            raise TypeError(
                f"Expected a {ParametrizationList!s}, but got {type(other)}!"
            )

    if isinstance(parametrization, nn.Module):
        if not unsafe:
            _assert_is_safe_parametrization(parametrization, original)

        # append the parametrization to the list
        params_list.append(parametrization)

    with torch.enable_grad():
        params_list.update_parametrization()

    # re-set the buffer
    setattr(module, tensor_name, params_list.cached_parameter)

    assert getattr(module, tensor_name) is params_list.cached_parameter
    return module


def _assert_is_safe_parametrization(module: nn.Module, tensor: Tensor) -> None:
    r"""Check that a parametrization preserves tensor shape and dtype.

    A non-`None` right-inverse result must preserve these properties too.
    A right inverse raising `NotImplementedError` is accepted. Device equality
    and the mathematical right-inverse identity are not checked.
    """
    transform = _export_right_inverse(module)
    Y = tensor
    X = transform(Y)

    if not isinstance(X, Tensor):
        raise TypeError(
            f"A parametrization must return a tensor. Got {type(X).__name__}."
        )
    if X.dtype != Y.dtype:
        raise ValueError(
            "A parametrization may not change the dtype of the tensor,"
            " unless the `unsafe` flag is enabled."
            f"\noriginal dtype:     {Y.dtype}"
            f"\nparametrized dtype: {X.dtype}"
        )
    if X.shape != Y.shape:
        raise ValueError(
            "A parametrization may not change the shape of the tensor,"
            " unless the `unsafe` flag is enabled."
            f"\n original shape:     {Y.shape}"
            f"\n parametrized shape: {X.shape}"
        )

    # check right inverse
    if not hasattr(transform, "right_inverse"):
        return

    try:
        Z = transform.right_inverse(X)  # type: ignore
    except NotImplementedError:
        pass
    else:
        if Z is None:
            return
        if not isinstance(Z, Tensor):
            raise TypeError(
                f"right_inverse must return a tensor. Got: {type(Z).__name__}"
            )
        if Z.dtype != Y.dtype:
            raise ValueError(
                "The tensor returned by right_inverse must have the same dtype,"
                " unless the `unsafe` flag is enabled."
                f"\noriginal dtype: {Y.dtype}"
                f"\nreturned dtype: {Z.dtype}"
            )
        if Z.shape != Y.shape:
            raise ValueError(
                "The tensor returned by right_inverse must have the same shape,"
                " unless the `unsafe` flag is enabled."
                f"\noriginal shape: {Y.shape}"
                f"\nreturned shape: {Z.shape}"
            )


class cached(ContextDecorator, AbstractContextManager):
    r"""Refresh parametrization caches when leaving a context or decorated call.

    At least one module is required. Caches in the supplied modules and their
    descendants are refreshed on exit, including when the body raises an
    exception. The context does not suppress exceptions.
    """

    def __init__(self, *modules: *tuple[nn.Module, *tuple[nn.Module, ...]]) -> None:
        self.modules = modules
        if not self.modules:  # ty: ignore[redundant-condition]
            raise ValueError("At least one module must be provided!")

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
        /,
    ) -> Literal[False]:
        for module in self.modules:
            update_parametrizations(module)

        return False


# endregion torch replacements ---------------------------------------------------------


# region functions for parametrization -------------------------------------------------
def get_parametrizations(module: nn.Module, /) -> nn.ModuleDict | None:
    r"""Return the (top level) parametrizations on a module, if present."""
    match ps := getattr(module, "parametrizations", None):
        case None:
            return None

        case nn.ModuleDict():
            return ps

        case nn.Module() as ps:
            # Needed since JIT may replace ModuleDict with a plain Module.
            return nn.ModuleDict(dict(ps.named_children()))

        case _:
            raise TypeError(
                f"Expected parametrizations to be a nn.ModuleDict"
                f" or nn.Module, but got {type(ps)}!"
            )


def _supports_fallback_interface(parametrization: nn.Module, /) -> bool:
    return (
        isinstance(parametrization, nn.Module)
        and isinstance(getattr(parametrization, "cached_parameter", None), Tensor)
        and isinstance(getattr(parametrization, "original", None), Tensor)
    )


def _update_fallback(module: nn.Module, tensor_name: str, parametrization: nn.Module):
    if not _supports_fallback_interface(parametrization):
        raise TypeError(
            f"Parametrization {type(parametrization)} for {tensor_name} "
            f" does not support the minimal interface for fallback update."
        )

    # for type checker
    assert isinstance(parametrization.cached_parameter, Tensor)
    assert isinstance(parametrization.original, Tensor)

    with torch.no_grad():
        new_tensor = parametrization(parametrization.original)
        parametrization.cached_parameter.copy_(new_tensor)
        parametrization.cached_parameter.detach_()

    new_tensor = parametrization(parametrization.original)
    parametrization.cached_parameter.copy_(new_tensor)
    setattr(module, tensor_name, parametrization.cached_parameter)


# NOTE: This also enables gradients. `enable_grad` has no effect in inference mode.
@torch.inference_mode(False)
def update_parametrizations(module: nn.Module, /) -> None:
    r"""Refresh parametrizations in a module and all its descendants.

    The caches are connected to autograd even if gradients are disabled.
    """
    for submodule in module.modules():
        if parametrizations := get_parametrizations(submodule):
            for tensor_name, parametrization in parametrizations.items():
                if callable(getattr(parametrization, "update_parametrization", None)):
                    # redundant, but needed for type checker
                    assert callable(parametrization.update_parametrization)

                    parametrization.update_parametrization()

                    # repair the buffer on the parent module
                    setattr(submodule, tensor_name, parametrization.cached_parameter)

                else:
                    _update_fallback(submodule, tensor_name, parametrization)


def evaluate_parametrizations(
    module: nn.Module, tensors: Mapping[str, Tensor], /
) -> dict[str, Tensor]:
    r"""Replace original parameters by the parametrized tensors computed from them.

    Use this with `torch.func.functional_call`, which otherwise ignores replacements
    for original parameters, because the forward pass only reads the cache:

    ```python
    functional_call(model, evaluate_parametrizations(model, params), args)
    ```

    Args:
        module: The module that defines the parametrizations. It is not modified.
        tensors: Named parameters and buffers, such as a `state_dict`. Tensors that
            are missing are taken from the module.

    Returns:
        A copy of `tensors`, in which each `parametrizations.<name>.original` is
        replaced by `<name>`. All other entries are kept. If only parameters of a
        transformation are given, `<name>` is added as well.

    Note:
        Transformations that have parameters or buffers must not be shared between
        tensors, since `functional_call` does not handle shared submodules correctly.
    """
    result = dict(tensors)
    for prefix, submodule in module.named_modules():
        root = f"{prefix}." if prefix else ""
        for name, parametrization in (get_parametrizations(submodule) or {}).items():
            path = f"{root}parametrizations.{name}."
            own = {
                key.removeprefix(path): tensor
                for key, tensor in tensors.items()
                if key.startswith(path)
            }
            if own:
                original = own.get("original", parametrization.original)
                result[f"{root}{name}"] = functional_call(
                    parametrization, own, (original,)
                )
                result.pop(f"{path}original", None)
    return result


def register_optimizer_hook(optim: Optimizer, /, *modules: nn.Module) -> None:
    r"""Register an optimizer post-step hook that refreshes the supplied modules."""

    def hook(_opt: Optimizer, /, *_args: Any, **_kwargs: Any) -> None:
        r"""Hook to update the parametrization after each optimizer step."""
        for module in modules:
            update_parametrizations(module)

    optim.register_step_post_hook(hook)


def _refresh_outdated(module: nn.Module, _args: object, /) -> None:
    r"""Forward pre-hook that refreshes the caches if any of them is outdated."""
    if any(
        p.is_stale
        or (
            torch.is_grad_enabled()
            and p.original.requires_grad
            and not p.cached_parameter.requires_grad
        )
        for p in module.modules()
        if isinstance(p, ParametrizationList)
    ):
        update_parametrizations(module)


def register_forward_pre_hook(module: nn.Module, /) -> RemovableHandle:
    r"""Refresh outdated caches in the module whenever it is called.

    A cache is outdated after a backward pass, or if gradients are needed, but it
    is not connected to autograd. This supports gradient accumulation and skipped
    optimizer steps. Reading a weight between the backward pass and the next call
    still yields NaNs.

    Register the hook on the outermost module, after `torch.compile`. It only runs on
    `module(...)`, not on other methods or calls to submodules. Direct changes to
    the original parameters are not detected and need `update_parametrizations`.

    Raises:
        ValueError: If the module contains no `ParametrizationList`. In particular,
            scripted and exported modules are not supported.
    """
    if not any(isinstance(m, ParametrizationList) for m in module.modules()):
        raise ValueError("The module contains no ParametrizationList!")
    return module.register_forward_pre_hook(_refresh_outdated)


# endregion functions for parametrization ----------------------------------------------
