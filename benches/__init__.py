r"""Benchmarks for imtskit.

Pytest's default `prepend` import mode derives module names from the chain of
directories containing `__init__.py`. This file gives the mirrored benchmark
trees the package names `benches.imtskit` and `benches.imtskit_special`.
Removing it would let pytest put `benches/` on `sys.path` and import those
trees as `imtskit` and `imtskit_special`, colliding with the library packages
under `src/`.

From the repository root, pytest discovers `src/` and `tests/` by default.
Select `benches/` explicitly to collect benchmarks.
"""
