"""Small synthetic data sets with known ground truth.

Used by the test-suite and the tutorials.  The generative model is exactly the
model fitted by :class:`perturbtensor.PerturbTensor` plus Gaussian noise.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .design import combos_to_design

__all__ = ["SimulatedData", "all_combos", "simulate_factors", "simulate_data", "evaluate_factors"]


@dataclass
class SimulatedData:
    """Container returned by :func:`simulate_data`.

    Attributes
    ----------
    X : CSR design matrix ``(N, P)``.
    Y : noisy expression ``(N, G)``.
    Y_mean : noiseless expression ``(N, G)``.
    combos : perturbation tuple of each row.
    factors : ground-truth factors in the :meth:`PerturbTensor.get_factors` layout.
    """

    X: sp.csr_matrix
    Y: np.ndarray
    Y_mean: np.ndarray
    combos: list[tuple[int, ...]]
    factors: dict


def all_combos(n_perturbations: int, order: int) -> list[tuple[int, ...]]:
    """All ``order``-subsets of ``range(n_perturbations)`` (``order=0`` -> ``[()]``)."""
    return list(itertools.combinations(range(n_perturbations), order))


def simulate_factors(
    n_genes: int = 20,
    n_perturbations: int = 6,
    rank: int = 2,
    max_order: int = 2,
    shared_gene_factors: bool = True,
    interaction_scale: float = 1.0,
    seed: int | None = 0,
) -> dict:
    """Draw ground-truth factors from standard normal distributions.

    ``interaction_scale`` multiplies the interaction factors ``W_k`` (k >= 2).
    """
    rng = np.random.default_rng(seed)
    u = rng.standard_normal((n_genes, rank))
    gene, pert = {}, {}
    for k in range(1, max_order + 1):
        gene[k] = u if (shared_gene_factors or k == 1) else rng.standard_normal((n_genes, rank))
        scale = 1.0 if k == 1 else interaction_scale
        pert[k] = scale * rng.standard_normal((n_perturbations, rank))
    return {
        "intercept": rng.standard_normal(n_genes),
        "gene": gene,
        "perturbation": pert,
        "shared_gene_factors": bool(shared_gene_factors),
    }


def evaluate_factors(combos: Sequence[Sequence[int]], factors: dict) -> np.ndarray:
    """Noiseless expression of each combination under ``factors`` (explicit loops)."""
    g = factors["intercept"].shape[0]
    out = np.tile(np.asarray(factors["intercept"], dtype=np.float64), (len(combos), 1))
    for row, combo in enumerate(combos):
        for order, w in factors["perturbation"].items():
            u = factors["gene"][order]
            for sub in itertools.combinations(sorted(combo), order):
                out[row] += u @ np.prod(w[list(sub)], axis=0)
    assert out.shape == (len(combos), g)
    return out


def simulate_data(
    n_genes: int = 20,
    n_perturbations: int = 6,
    rank: int = 2,
    max_order: int = 2,
    orders: Sequence[int] = (0, 1, 2),
    combos: Sequence[Sequence[int]] | None = None,
    n_cells_per_combo: int = 10,
    noise: float = 0.1,
    shared_gene_factors: bool = True,
    interaction_scale: float = 1.0,
    factors: dict | None = None,
    seed: int | None = 0,
) -> SimulatedData:
    """Simulate cells from the PerturbTensor model.

    Parameters
    ----------
    orders : which numbers of simultaneous perturbations to include when
        ``combos`` is not given (0 = controls); all combinations of each listed
        size are generated.
    combos : explicit list of perturbation combinations (overrides ``orders``).
    n_cells_per_combo : replicate cells per combination.
    noise : standard deviation of the Gaussian observation noise.
    factors : use these ground-truth factors instead of drawing new ones.
    """
    rng = np.random.default_rng(seed)
    if factors is None:
        factors = simulate_factors(
            n_genes, n_perturbations, rank, max_order, shared_gene_factors,
            interaction_scale, seed=rng.integers(2**31),
        )
    if combos is None:
        combos = [c for k in orders for c in all_combos(n_perturbations, k)]
    combos = [tuple(sorted(int(i) for i in c)) for c in combos]
    cell_combos = [c for c in combos for _ in range(n_cells_per_combo)]
    X = combos_to_design(cell_combos, n_perturbations)
    y_mean = np.repeat(evaluate_factors(combos, factors), n_cells_per_combo, axis=0)
    Y = y_mean + noise * rng.standard_normal(y_mean.shape)
    return SimulatedData(X=X, Y=Y, Y_mean=y_mean, combos=cell_combos, factors=factors)
