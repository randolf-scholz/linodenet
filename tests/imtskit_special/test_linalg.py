r"""Tests for linear algebra utilities."""

import torch

from imtskit_special.linalg import pad


def test_pad_compile_dynamic() -> None:
    compiled = torch.compile(pad, backend="eager", dynamic=True, fullgraph=True)
    for shape, padding_size, dim, prepend in (
        ((2, 3), 1, -1, False),
        ((2, 3), 2, -1, False),
        ((2, 6), 2, -1, False),
        ((5,), 2, -1, False),
        ((4, 3, 2), 2, -1, False),
        ((4, 3, 2), 2, -2, False),
        ((4, 3, 2), 2, -3, True),
    ):
        inputs = torch.randn(shape)
        expected = pad(inputs, torch.nan, padding_size, dim=dim, prepend=prepend)
        actual = compiled(inputs, torch.nan, padding_size, dim=dim, prepend=prepend)
        torch.testing.assert_close(actual, expected, equal_nan=True)
