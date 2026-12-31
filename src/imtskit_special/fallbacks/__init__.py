r"""Pure python implementations of special functions used by imtskit.

Used as fallback when C++ extensions are not available.
"""

__all__ = [
    # modules
    "fixpoint_solver",
    "gaussian_transport",
    "special",
    # classes
    # functions
    "matrix_log",
    "ndtri_exp",
    "ndtri_exp_naive",
    "singular_triplet",
    "principal_eigenvector3",
]


from . import fixpoint_solver, gaussian_transport, special
from .fixpoint_solver import *  # ruff: ignore[F403]
from .gaussian_transport import *  # ruff: ignore[F403]
from .matrix_functions import matrix_log
from .ndtri_exp import ndtri_exp, ndtri_exp_naive
from .singular_triplet import principal_eigenvector3, singular_triplet
from .special import *  # ruff: ignore[F403]

__all__ += gaussian_transport.__all__
__all__ += fixpoint_solver.__all__
__all__ += special.__all__
