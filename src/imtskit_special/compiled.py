r"""Custom operators for the imtskit package."""

__all__ = [
    # CONSTANTS
    "RAW_KERNELS",
    "AVAILABLE_KERNELS",
    # Implementations
    "bimodal_to_gaussian",
    "bimodal_to_gaussian_value_and_grad",
    "gaussian_to_bimodal",
    "gaussian_to_bimodal_value_and_grad",
    "gaussian_to_mixture",
    "gaussian_to_mixture_value_and_grad",
    "hard_bend",
    "mixture_to_gaussian",
    "mixture_to_gaussian_value_and_grad",
    "ndtri_exp",
    "singular_triplet",
    "spectral_norm",
]

import logging
import math
import os
import traceback
from collections.abc import Callable as Fn
from importlib.resources import as_file, files
from pathlib import Path
from types import ModuleType
from typing import Any, Final, cast

import torch
from torch import Tensor

from .interfaces import (
    NEWTON_MAXITER,
    POWER_MAXITER,
    KnownFunctions,
)

# constants
_LIB_NAME: Final[str] = "libimtskit_special"
r"""The name of the custom library."""
_LIB: Final[ModuleType] = torch.ops.imtskit_special
r"""The custom library."""
_SOURCE_DIR: Final[Path] = Path(__file__).parent / "csrc" / f"{_LIB_NAME}"
r"""The source directory."""
_DEV_LIB_FILE: Final[Path] = Path(__file__).parent / "build" / f"{_LIB_NAME}.so"
r"""The custom library built in the source tree for local development."""
_COMPILE_ENV_VAR: Final[str] = "IMTSKIT_SPECIAL_COMPILE"
r"""Environment variable that enables JIT compilation as a development fallback."""
_OPERATOR_SOURCE_FILES: Final[dict[str, str]] = {
    "singular_triplet": "singular_triplet.cpp",
    "spectral_norm": "singular_triplet.cpp",
    "ndtri_exp": "ndtri_exp.cpp",
    "hard_bend": "hard_bend.cpp",
    "bimodal_to_gaussian": "gaussian_transport.cpp",
    "bimodal_to_gaussian_value_and_grad": "gaussian_transport.cpp",
    "gaussian_to_bimodal": "gaussian_transport.cpp",
    "gaussian_to_bimodal_value_and_grad": "gaussian_transport.cpp",
    "gaussian_to_mixture": "gaussian_transport.cpp",
    "gaussian_to_mixture_value_and_grad": "gaussian_transport.cpp",
    "mixture_to_gaussian": "gaussian_transport.cpp",
    "mixture_to_gaussian_value_and_grad": "gaussian_transport.cpp",
}
r"""Mapping from exported operator names to their translation units."""

assert _SOURCE_DIR.is_dir(), f"{_SOURCE_DIR} is not a directory!"

logging.basicConfig(level=logging.WARNING)
__logger__ = logging.getLogger(__package__)


def _cache_dir_warning() -> str:
    from torch.utils import cpp_extension  # ruff: ignore[PLC0415]

    cache_dir = Path(
        os.environ.get(
            "TORCH_EXTENSIONS_DIR",
            cpp_extension.get_default_build_root(),
        )
    )
    assert not cache_dir.exists() or cache_dir.is_dir()
    return f"\nConsider clearing the torch_extension cache at {cache_dir!s}"


def _compile_fns() -> KnownFunctions:
    r"""Compile the available custom operators."""
    from torch.utils import cpp_extension  # ruff: ignore[PLC0415]

    cpp_extension.verify_ninja_availability()
    print("\nCompiling custom operators!" + _cache_dir_warning(), flush=True)

    compiled_fns: dict[str, Any] = {}
    exceptions: dict[str, Exception] = {}

    for name in (fn_names := sorted(KnownFunctions.__required_keys__)):
        try:
            print(f"Compiling {name}...", flush=True)
            # A translation unit can register several operators, but only once.
            if not hasattr(_LIB, name):
                cpp_extension.load(
                    name=name,
                    sources=[str(_SOURCE_DIR / _OPERATOR_SOURCE_FILES[name])],
                    extra_cflags=["-O3"],  # "-DPy_LIMITED_API=0x030E0000"],
                    is_python_module=False,
                    verbose=False,
                )
        except Exception as exc:
            exc.add_note(f"Could not compile {name}!")
            exceptions[name] = exc
        else:
            compiled_fns[name] = getattr(_LIB, name)

    if exceptions:
        max_len = max(map(len, fn_names))
        FAILURE = "\033[91m❌️ FAILED\033[0m"
        SUCCESS = "\033[92m✅️ SUCCESS\033[0m"
        exception_details = "\n".join(
            f"\n{name}:\n{''.join(traceback.format_exception(exc)).rstrip()}"
            for name, exc in exceptions.items()
        )
        message = (
            f"\n{'-' * 80}\n"
            f"Exceptions:\n{exception_details}"
            f"\n{'-' * 80}\n"
            + "\n".join(
                f"{name!s:<{max_len}}: {[SUCCESS, FAILURE][name in exceptions]}"
                for name in fn_names
            )
            + f"\nFailed to compile {len(exceptions)}/{len(fn_names)} custom operators!"
            + _cache_dir_warning()
            + f"\n{'-' * 80}\n"
        )
        __logger__.warning("%s", message)

    return cast(
        "KnownFunctions",
        {key: compiled_fns.get(key) for key in KnownFunctions.__required_keys__},
    )


def _loaded_functions() -> KnownFunctions:
    r"""Return the operators registered by a loaded custom library."""
    return cast(
        "KnownFunctions",
        {key: getattr(_LIB, key, None) for key in KnownFunctions.__required_keys__},
    )


def _load_prebuilt() -> KnownFunctions:
    r"""Load the packaged custom library and return its registered operators."""
    resource = files("imtskit_special").joinpath(f"{_LIB_NAME}.so")
    try:  # load pre-compiled binaries
        with as_file(resource) as lib_file:
            torch.ops.load_library(lib_file)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load custom binaries from package resource {resource!s}."
        ) from exc

    return _loaded_functions()


def _compile_lib_imtskit() -> KnownFunctions:
    try:
        return _load_prebuilt()
    except Exception as exc:
        __logger__.warning("Could not load packaged custom binaries: %r", exc)

    if _DEV_LIB_FILE.is_file():
        try:
            torch.ops.load_library(_DEV_LIB_FILE)
        except Exception as exc:
            __logger__.warning(
                "Could not load development custom binaries from %s: %r",
                _DEV_LIB_FILE,
                exc,
            )
        else:
            return _loaded_functions()

    if os.environ.get(_COMPILE_ENV_VAR) == "1":
        return _compile_fns()

    raise RuntimeError(
        "Could not load custom binaries. Reinstall imtskit_special or set "
        f"{_COMPILE_ENV_VAR}=1 to compile them at runtime."
    )


# region wrappers ----------------------------------------------------------------------


def gaussian_to_mixture(
    y: Tensor,
    /,
    weights: Tensor,
    mus: Tensor,
    sigmas: Tensor,
    *,
    maxiter: int | None = None,
) -> Tensor:
    r"""Optimal Transport from $N(0,1)$ to mixture $∑ₖωₖN(μₖ, σₖ²)$."""
    assert _gaussian_to_mixture is not None, "missing kernel"
    maxiter = maxiter if maxiter is not None else NEWTON_MAXITER[y.dtype]
    return _gaussian_to_mixture(y, weights, mus, sigmas, maxiter=maxiter)


def gaussian_to_mixture_value_and_grad(
    y: Tensor,
    /,
    weights: Tensor,
    mus: Tensor,
    sigmas: Tensor,
    *,
    maxiter: int | None = None,
) -> tuple[Tensor, Tensor]:
    r"""Optimal transport from $N(0,1)$ to mixture $∑ₖωₖN(μₖ, σₖ²)$ and its derivative."""
    assert _gaussian_to_mixture_value_and_grad is not None, "missing kernel"
    maxiter = maxiter if maxiter is not None else NEWTON_MAXITER[y.dtype]
    return _gaussian_to_mixture_value_and_grad(y, weights, mus, sigmas, maxiter=maxiter)


def mixture_to_gaussian(
    x: Tensor, /, weights: Tensor, mus: Tensor, sigmas: Tensor
) -> Tensor:
    r"""Optimal Transport from mixture $∑ₖωₖN(μₖ,σₖ²)$ to $N(0,1)$."""
    assert _mixture_to_gaussian is not None, "missing kernel"
    return _mixture_to_gaussian(x, weights, mus, sigmas)


def mixture_to_gaussian_value_and_grad(
    x: Tensor, /, weights: Tensor, mus: Tensor, sigmas: Tensor
) -> tuple[Tensor, Tensor]:
    r"""Optimal transport from mixture $∑ₖωₖN(μₖ,σₖ²)$ to $N(0,1)$ and its derivative."""
    assert _mixture_to_gaussian_value_and_grad is not None, "missing kernel"
    return _mixture_to_gaussian_value_and_grad(x, weights, mus, sigmas)


def gaussian_to_bimodal(
    y: Tensor,
    /,
    mu: Tensor | float = 2.0,
    sigma: Tensor | float = 1.0,
    *,
    maxiter: int | None = None,
) -> Tensor:
    r"""Optimal Transport from $N(0, 1)$ to symmetric mixture $½N(-μ, σ²) + ½N(μ, σ²)$."""
    assert _gaussian_to_bimodal is not None, "missing kernel"
    mu = torch.as_tensor(mu, dtype=y.dtype, device=y.device)
    sigma = torch.as_tensor(sigma, dtype=y.dtype, device=y.device)
    maxiter = maxiter if maxiter is not None else NEWTON_MAXITER[y.dtype]
    return _gaussian_to_bimodal(y, mu, sigma, maxiter=maxiter)


def gaussian_to_bimodal_value_and_grad(
    y: Tensor,
    /,
    mu: Tensor | float = 2.0,
    sigma: Tensor | float = 1.0,
    *,
    maxiter: int | None = None,
) -> tuple[Tensor, Tensor]:
    r"""Optimal transport from $N(0,1)$ to symmetric mixture $½N(-μ, σ²) + ½N(μ, σ²)$ and its derivative."""
    assert _gaussian_to_bimodal_value_and_grad is not None, "missing kernel"
    mu = torch.as_tensor(mu, dtype=y.dtype, device=y.device)
    sigma = torch.as_tensor(sigma, dtype=y.dtype, device=y.device)
    maxiter = maxiter if maxiter is not None else NEWTON_MAXITER[y.dtype]
    return _gaussian_to_bimodal_value_and_grad(y, mu, sigma, maxiter=maxiter)


def bimodal_to_gaussian(
    y: Tensor, /, mu: Tensor | float = 2.0, sigma: Tensor | float = 1.0
) -> Tensor:
    r"""Optimal transport from mixture $½N(-μ, σ²) + ½N(μ, σ²)$ to $N(0, 1)$."""
    assert _bimodal_to_gaussian is not None, "missing kernel"
    mu = torch.as_tensor(mu, dtype=y.dtype, device=y.device)
    sigma = torch.as_tensor(sigma, dtype=y.dtype, device=y.device)
    return _bimodal_to_gaussian(y, mu, sigma)


def bimodal_to_gaussian_value_and_grad(
    y: Tensor, /, mu: Tensor | float = 2.0, sigma: Tensor | float = 1.0
) -> tuple[Tensor, Tensor]:
    r"""Optimal transport from mixture $½N(-μ, σ²) + ½N(μ, σ²)$ to $N(0,1)$ and its derivative."""
    assert _bimodal_to_gaussian_value_and_grad is not None, "missing kernel"
    mu = torch.as_tensor(mu, dtype=y.dtype, device=y.device)
    sigma = torch.as_tensor(sigma, dtype=y.dtype, device=y.device)
    return _bimodal_to_gaussian_value_and_grad(y, mu, sigma)


def ndtri_exp(log_p: Tensor, /) -> Tensor:
    r"""Invert the log CDF of the standard normal distribution with the compiled kernel.

    For log probability $ℓ$ and standard normal CDF $Φ$,

    $$ x = Φ⁻¹(ℯ^{ℓ}) $$

    Args:
        log_p: Log probability in $[-∞, 0]$.

    Returns:
        Standard normal quantiles with the same shape as `log_p`.
        Inputs $-∞$ and $0$ map to $-∞$ and $+∞$, respectively.
        Positive inputs and NaNs produce NaN.

    References:
        - [scipy.special.ndtri_exp](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.ndtri_exp.html)
    """
    assert _ndtri_exp is not None, "missing kernel"
    return _ndtri_exp(log_p)


def spectral_norm(
    A: Tensor,
    /,
    *,
    u0: Tensor | None = None,
    v0: Tensor | None = None,
    maxiter: int | None = None,
    atol: float = 1e-6,
    rtol: float = 1e-6,
) -> Tensor:
    r"""Computes the spectral norm.

    `maxiter` is the maximum number of power iterations. It must be positive and is
    rounded down to a multiple of 8, but at least 8 iterations are always allowed,
    since convergence is only checked every 8 iterations.
    """
    assert _spectral_norm is not None, "missing kernel"
    maxiter = maxiter if maxiter is not None else POWER_MAXITER[A.dtype]
    return _spectral_norm(A, u0=u0, v0=v0, maxiter=maxiter, atol=atol, rtol=rtol)


def hard_bend(
    x: Tensor,
    /,
    a: Tensor | float = math.e**2,
    c: Tensor | float = 2.0,
    m: Tensor | float = 1.0,
) -> Tensor:
    r"""Apply the hard bend activation function."""
    assert _hard_bend is not None, "missing kernel"
    a = torch.as_tensor(a, dtype=x.dtype, device=x.device)
    c = torch.as_tensor(c, dtype=x.dtype, device=x.device)
    m = torch.as_tensor(m, dtype=x.dtype, device=x.device)
    return _hard_bend(x, a, c, m)


def singular_triplet(
    A: Tensor,
    /,
    *,
    u0: Tensor | None = None,
    v0: Tensor | None = None,
    maxiter: int | None = None,
    atol: float = 1e-6,
    rtol: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Return the leading singular triplet (σ, u, v).

    At the zero matrix the singular vectors are not unique. The kernel returns
    the normalized starting vectors, assigns zero to their derivatives with
    respect to A, and uses uvᵀ as the subgradient of σ.

    `maxiter` is the maximum number of power iterations. It must be positive and is
    rounded down to a multiple of 8, but at least 8 iterations are always allowed,
    since convergence is only checked every 8 iterations.
    """
    assert _singular_triplet is not None, "missing kernel"
    maxiter = maxiter if maxiter is not None else POWER_MAXITER[A.dtype]
    return _singular_triplet(A, u0=u0, v0=v0, maxiter=maxiter, atol=atol, rtol=rtol)


# endregion wrappers -------------------------------------------------------------------


RAW_KERNELS: Final[KnownFunctions] = _compile_lib_imtskit()
# fmt: off
_bimodal_to_gaussian: Fn | None = RAW_KERNELS.get("bimodal_to_gaussian")
_bimodal_to_gaussian_value_and_grad: Fn | None = RAW_KERNELS.get("bimodal_to_gaussian_value_and_grad")
_gaussian_to_bimodal: Fn | None = RAW_KERNELS.get("gaussian_to_bimodal")
_gaussian_to_bimodal_value_and_grad: Fn | None = RAW_KERNELS.get("gaussian_to_bimodal_value_and_grad")
_gaussian_to_mixture: Fn | None = RAW_KERNELS.get("gaussian_to_mixture")
_gaussian_to_mixture_value_and_grad: Fn | None = RAW_KERNELS.get("gaussian_to_mixture_value_and_grad")
_mixture_to_gaussian: Fn | None = RAW_KERNELS.get("mixture_to_gaussian")
_mixture_to_gaussian_value_and_grad: Fn | None = RAW_KERNELS.get("mixture_to_gaussian_value_and_grad")
_hard_bend: Fn | None = RAW_KERNELS.get("hard_bend")
_ndtri_exp: Fn | None = RAW_KERNELS.get("ndtri_exp")
_singular_triplet: Fn | None = RAW_KERNELS.get("singular_triplet")
_spectral_norm: Fn | None = RAW_KERNELS.get("spectral_norm")
# fmt: on

AVAILABLE_KERNELS: Final[frozenset[str]] = frozenset({
    name
    for name in KnownFunctions.__required_keys__
    if RAW_KERNELS.get(name) is not None
})
