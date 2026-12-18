# torch-parametrize

This package preserves the cached parametrization implementation from
`imtskit.nn.parametrize`. It is part of the imtskit uv workspace, with separate
tox environments for testing across Python and PyTorch versions.

Run the standalone parametrization tests from this directory.

```sh
uvx --with tox-uv tox -e py312
```
