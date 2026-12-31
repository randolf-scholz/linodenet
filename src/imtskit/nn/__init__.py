r"""General-purpose neural network building blocks.

This subpackage provides layers, activations, and module containers.
Time-series-specific layers and forecasting models live in other subpackages.
"""

__all__ = [
    # submodules/packages
    "activations",
    "containers",
    # "embeddings",
    # "projections",
    # "surjections",
    # "bijections",
    # base classes & protocols
    "ModuleSequence",
    "ModuleMapping",
    # classes
    "MLP",
    "ResNet",
    "ReZero",
]

from . import activations, containers
from .activations import *  # ruff: ignore[F403]
from .containers import ModuleMapping, ModuleSequence
from .mlp import MLP
from .resnet import ResNet
from .rezero import ReZero

__all__ += activations.__all__
