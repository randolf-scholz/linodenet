r"""Support for exporting fallbacks with a custom backward."""

__all__: list[str] = []

from collections.abc import Callable
from typing import Any

import torch


def _exportable(
    cls: type[torch.autograd.Function], meta: Callable[..., Any]
) -> Callable[..., Any]:
    r"""Return `cls.apply`, but keep the custom backward under `torch.export`.

    `torch.export` inlines the forward pass of a `torch.autograd.Function` and discards
    its backward, so exporting uses an equivalent custom operator instead. Operators are
    opaque to `torch.compile`, so all other calls use the `torch.autograd.Function`.

    Args:
        cls: The function to wrap.
        meta: The meta kernel. Takes the inputs of `cls.forward` and returns empty
            tensors with the same metadata as its outputs.
    """
    op: torch.library.CustomOpDef = torch.library.custom_op(
        f"imtskit_special::{cls.__name__}_py", cls.forward, mutates_args=()
    )
    op.register_fake(meta)
    op.register_autograd(cls.backward, setup_context=cls.setup_context)

    def apply(*args: Any) -> Any:
        return op(*args) if torch.compiler.is_exporting() else cls.apply(*args)

    return apply
