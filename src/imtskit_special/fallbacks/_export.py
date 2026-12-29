r"""Support for exporting fallbacks with a custom backward."""

__all__: list[str] = []

from collections.abc import Callable, Iterator
from inspect import Parameter, signature
from itertools import count
from typing import Any, Final

import torch

_COUNTER: Final[Iterator[int]] = count()


def _register(
    cls: type[torch.autograd.Function],
    meta: Callable[..., Any],
    /,
    *,
    name: str,
    num_inputs: int | None = None,
) -> torch.library.CustomOpDef:
    r"""Register a `torch.autograd.Function` as the operator `imtskit_special::name`.

    Args:
        cls: The function to register. Must define `setup_context`.
        meta: The meta kernel, see `_exportable`.
        name: The name of the operator. Replaces an existing operator of the same name.
        num_inputs: The number of inputs, if `cls.forward` accepts a variable number of
            tensors. In this case, the output must be a tensor. If `None`, the signature
            is inferred from the type hints of `cls.forward`.
    """
    schema = (
        None
        if num_inputs is None
        else f"({', '.join(f'Tensor x{i}' for i in range(num_inputs))}) -> Tensor"
    )
    op: torch.library.CustomOpDef = torch.library.custom_op(
        f"imtskit_special::{name}", cls.forward, mutates_args=(), schema=schema
    )
    op.register_fake(meta)
    op.register_autograd(cls.backward, setup_context=cls.setup_context)
    return op


def _exportable(
    cls: type[torch.autograd.Function], meta: Callable[..., Any]
) -> Callable[..., Any]:
    r"""Return `cls.apply`, but keep the custom backward under `torch.export`.

    `torch.export` inlines the forward pass of a `torch.autograd.Function` and discards
    its backward, so exporting uses an equivalent custom operator instead. Operators are
    opaque to `torch.compile`, so all other calls use the `torch.autograd.Function`.

    If `cls.forward` accepts a variable number of tensors `*args`, then the operator is
    only registered when it is first exported, once per number of inputs, since operators
    have a fixed signature. In this case, all inputs and the output must be tensors. The
    generated name is unique, so `cls` can be a local class that is defined repeatedly.

    Note:
        PyTorch never frees registered operators, so exporting keeps `cls` alive forever.

    Note:
        A saved program can only be loaded if its operators are registered. This is not
        possible for operators with a generated name.

    Args:
        cls: The function to wrap. Must define `setup_context`.
        meta: The meta kernel. Takes the inputs of `cls.forward` and returns empty
            tensors with the same metadata as its outputs.
    """
    parameters = signature(cls.forward).parameters.values()
    if all(p.kind is not Parameter.VAR_POSITIONAL for p in parameters):
        op = _register(cls, meta, name=f"{cls.__name__}_py")
        return lambda *args: (
            op(*args) if torch.compiler.is_exporting() else cls.apply(*args)
        )

    ops: dict[int, torch.library.CustomOpDef] = {}

    # Strict export must not trace the registration. It cannot return the operator, since
    # Dynamo does not support operators as constant results.
    @torch.compiler.assume_constant_result
    def ensure_registered(num_inputs: int, /) -> None:
        if num_inputs not in ops:
            name = f"{cls.__name__}_{next(_COUNTER)}_py"
            ops[num_inputs] = _register(cls, meta, name=name, num_inputs=num_inputs)

    def apply(*args: Any) -> Any:
        if not torch.compiler.is_exporting():
            return cls.apply(*args)
        ensure_registered(len(args))
        return ops[len(args)](*args)

    return apply
