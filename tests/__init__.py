r"""Tests for imtskit.

Pytest's default `prepend` import mode derives test module names from the chain
of directories containing `__init__.py`. This file gives the mirrored test tree
under `tests/imtskit/` the package name `tests.imtskit`. Removing it would let
pytest put `tests/` on `sys.path` and import that tree as `imtskit`, colliding
with the library package in `src/imtskit/`.

Relative imports such as `from .base import TestTransform` only need their local
subpackage. The top-level `tests/` package keeps the mirrored tree distinct,
while `src/` serves as an import root for the library packages.
"""
