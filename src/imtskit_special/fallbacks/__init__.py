r"""Pure python implementations of special functions used by imtskit.

Used as fallback when C++ extensions are not available.
"""

__all__ = [
    # classes
    "FixpointSolver",
    # functions
    "bimodal_to_gaussian",
    "bimodal_to_gaussian_value_and_grad",
    "gaussian_to_bimodal",
    "gaussian_to_bimodal_value_and_grad",
    "gaussian_to_mixture",
    "gaussian_to_mixture_value_and_grad",
    "fixpoint_solve",
    "hard_bend",
    "hard_contract",
    "hard_expand",
    "inverse_softplus",
    "matrix_log",
    "mixture_to_gaussian",
    "mixture_to_gaussian_value_and_grad",
    "ndtri_exp",
    "ndtri_exp_naive",
    "singular_triplet",
    "singular_triplet_native",
    "spectral_norm",
    "spectral_norm_native",
]

from .fixpoint_iteration import fixpoint_solve
from .fixpoint_solver import FixpointSolver
from .gaussian_transport import (
    bimodal_to_gaussian,
    bimodal_to_gaussian_value_and_grad,
    gaussian_to_bimodal,
    gaussian_to_bimodal_value_and_grad,
    gaussian_to_mixture,
    gaussian_to_mixture_value_and_grad,
    mixture_to_gaussian,
    mixture_to_gaussian_value_and_grad,
)
from .hard_bend import hard_bend, hard_contract, hard_expand
from .inverse_softplus import inverse_softplus
from .matrix_functions import matrix_log
from .ndtri_exp import ndtri_exp, ndtri_exp_naive
from .singular_triplet import (
    singular_triplet,
    singular_triplet_native,
    spectral_norm,
    spectral_norm_native,
)
