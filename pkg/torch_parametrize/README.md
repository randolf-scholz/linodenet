# torch-parametrize

This package preserves the cached parametrization implementation from
`imtskit.nn.parametrize` before its TorchScript migration. It targets Python
3.14 and PyTorch 2.15 and has its own uv environment.

Run the copied parametrization tests from this directory.

```sh
timeout 30s uv run pytest
```
