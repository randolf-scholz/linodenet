r"""Pure python implementations of special functions used by imtskit.

Used as fallback when C++ extensions are not available.
"""

__all__ = [
    # modules
    "gaussian_transport",
    "special",
    "linalg",
    # classes
    # functions
    "ndtri_exp",
    "ndtri_exp_naive",
    "singular_triplet",
]


from . import gaussian_transport, linalg, special
from .gaussian_transport import *  # ruff: ignore[F403]
from .linalg import *  # ruff: ignore[F403]
from .ndtri_exp import ndtri_exp, ndtri_exp_naive
from .singular_triplet import singular_triplet
from .special import *  # ruff: ignore[F403]

__all__ += gaussian_transport.__all__
__all__ += linalg.__all__
__all__ += special.__all__
