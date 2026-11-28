"""PerturbTensor: coupled low-rank tensor regression for Perturb-seq.

Main entry point: :class:`PerturbTensor`.
"""

from ._version import __version__
from .anndata_utils import design_from_labels, from_anndata
from .design import combos_to_design, design_to_combos, padded_indices, pseudobulk
from .model import NotFittedError, PerturbTensor
from .simulate import simulate_data, simulate_factors

__all__ = [
    "PerturbTensor",
    "NotFittedError",
    "combos_to_design",
    "design_to_combos",
    "padded_indices",
    "pseudobulk",
    "design_from_labels",
    "from_anndata",
    "simulate_data",
    "simulate_factors",
    "__version__",
]
