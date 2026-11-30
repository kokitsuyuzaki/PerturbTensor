"""External perturbation features for the pairwise interaction factors.

With a feature matrix ``F`` (``P x Q``, one row per perturbation) the pairwise
perturbation factors are restricted to ``W_2 = H B``: ``H`` (``P x d``) holds
the leading ``d`` left singular vectors of ``F`` and stays fixed, ``B``
(``d x R``) is learned.  This module validates ``F``, aligns its rows with the
perturbations of the design and computes ``H``.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

__all__ = ["FeatureBasis", "feature_basis"]


@dataclass
class FeatureBasis:
    """Result of :func:`feature_basis`.

    Attributes
    ----------
    basis : ``(P, d)`` matrix ``H`` with orthonormal columns.
    singular_values : all singular values of the aligned feature matrix
        (length ``min(P, Q)``, descending); the first ``d`` belong to ``basis``.
    numerical_rank : number of singular values above the rank tolerance.
    zero_rows : ``(P,)`` boolean mask of perturbations whose feature row is all
        zero (including missing rows filled with zeros).  Their rows of
        ``basis`` are exactly zero.
    missing : ``(P,)`` boolean mask of perturbations that had no feature row.
    """

    basis: np.ndarray
    singular_values: np.ndarray
    numerical_rank: int
    zero_rows: np.ndarray
    missing: np.ndarray

    @property
    def rank(self) -> int:
        return self.basis.shape[1]


def _as_matrix(features) -> tuple[np.ndarray, list[str] | None]:
    """Dense float64 matrix and, for a pandas ``DataFrame``, its row labels."""
    labels = None
    if hasattr(features, "index") and hasattr(features, "to_numpy"):  # pandas DataFrame
        labels = [str(x) for x in features.index]
        features = features.to_numpy()
    if sp.issparse(features):
        features = features.toarray()
    elif hasattr(features, "detach"):
        features = features.detach().cpu().numpy()
    F = np.asarray(features)
    if F.ndim != 2:
        raise ValueError(f"perturbation_features must be 2-dimensional, got ndim={F.ndim}")
    if F.dtype.kind not in "fiub":
        raise ValueError("perturbation_features must be numeric")
    return F.astype(np.float64), labels


def feature_basis(
    features,
    n_perturbations: int,
    perturbation_names: Sequence[str] | None = None,
    feature_names: Sequence[str] | None = None,
    rank: int | None = None,
    missing: str = "error",
) -> FeatureBasis:
    """Validate a feature matrix and return the basis ``H`` of its leading left singular vectors.

    Parameters
    ----------
    features : array-like, sparse matrix or ``pandas.DataFrame`` of shape ``(n_rows, Q)``
        One row of external features per perturbation.  The matrix is used as
        given: it is neither centred nor scaled.
    n_perturbations : number of perturbations ``P`` of the design.
    perturbation_names : names of the ``P`` perturbations (columns of the design).
    feature_names : names of the rows of ``features`` (default: the index of a
        ``DataFrame``).  When given, rows are matched to ``perturbation_names``
        by name; rows of other genes are ignored.  Without names the rows must
        already be in the order of the design columns.
    rank : number ``d`` of singular vectors to keep; ``None`` keeps all directions
        with a non-zero singular value (the numerical rank).
    missing : ``"error"`` (default) raises if a perturbation has no feature row;
        ``"zero"`` gives it an all-zero row.

    Notes
    -----
    A perturbation whose feature row is all zero has a zero entry in every left
    singular vector with a non-zero singular value, so its row of ``H`` is zero
    and the model predicts no interaction for it.  Singular vectors of zero
    singular values are arbitrary and would invent structure for exactly these
    perturbations; ``rank`` above the numerical rank is therefore an error.
    """
    if missing not in ("error", "zero"):
        raise ValueError(f"missing_features must be 'error' or 'zero', got {missing!r}")
    F, labels = _as_matrix(features)
    if feature_names is not None:
        labels = [str(x) for x in feature_names]
        if len(labels) != F.shape[0]:
            raise ValueError(
                f"feature_names has {len(labels)} entries but perturbation_features has "
                f"{F.shape[0]} rows"
            )
    p = int(n_perturbations)
    absent = np.zeros(p, dtype=bool)
    if labels is not None:
        if perturbation_names is None:
            raise ValueError(
                "named feature rows need perturbation_names to be matched to the design"
            )
        seen: dict[str, int] = {}
        dup = set()
        for row, name in enumerate(labels):
            if name in seen:
                dup.add(name)
            seen[name] = row
        if dup:
            raise ValueError(f"duplicated feature rows: {sorted(dup)[:10]}")
        rows = np.array([seen.get(str(name), -1) for name in perturbation_names])
        absent = rows < 0
        if absent.any() and missing == "error":
            names = [str(n) for n, a in zip(perturbation_names, absent, strict=True) if a]
            raise ValueError(
                f"{len(names)} perturbation(s) have no feature row: {names[:10]}; "
                "pass missing_features='zero' to give them all-zero features "
                "(no interaction is then predicted for them)"
            )
        aligned = np.zeros((p, F.shape[1]))
        aligned[~absent] = F[rows[~absent]]
        F = aligned
    elif F.shape[0] != p:
        raise ValueError(
            f"perturbation_features has {F.shape[0]} rows but the design has {p} "
            "perturbations; pass feature_names to match rows by name"
        )
    if F.shape[1] < 1:
        raise ValueError("perturbation_features has no columns")
    if not np.all(np.isfinite(F)):
        raise ValueError("perturbation_features contains NaN or infinite values")

    zero_rows = ~np.any(F != 0, axis=1)
    if zero_rows.all():
        raise ValueError("perturbation_features is entirely zero")
    u, s, _ = np.linalg.svd(F, full_matrices=False)
    tol = s[0] * max(F.shape) * np.finfo(np.float64).eps
    numerical_rank = int((s > tol).sum())
    if rank is None:
        d = numerical_rank
    else:
        d = int(rank)
        if d < 1:
            raise ValueError("feature_rank must be >= 1")
        if d > numerical_rank:
            raise ValueError(
                f"feature_rank={d} exceeds the numerical rank {numerical_rank} of the "
                f"feature matrix ({F.shape[0]} x {F.shape[1]}); singular vectors of zero "
                "singular values carry no information from the features"
            )
        if d < numerical_rank and s[d - 1] - s[d] <= 1e-8 * s[0]:
            warnings.warn(
                f"singular values {d} and {d + 1} of the feature matrix coincide; the "
                f"rank-{d} basis is not unique",
                UserWarning,
                stacklevel=3,
            )
    H = u[:, :d].copy()
    H[zero_rows] = 0.0  # exact zeros instead of rounding noise
    if zero_rows.any():
        warnings.warn(
            f"{int(zero_rows.sum())} perturbation(s) have all-zero features; their "
            "pairwise interaction factors are fixed at zero",
            UserWarning,
            stacklevel=3,
        )
    return FeatureBasis(basis=H, singular_values=s, numerical_rank=numerical_rank,
                        zero_rows=zero_rows, missing=absent)
