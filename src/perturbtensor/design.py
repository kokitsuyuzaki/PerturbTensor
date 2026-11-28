"""Utilities for binary (multi-hot) perturbation design matrices.

A design matrix ``X`` has one row per cell (or sample) and one column per
candidate perturbation; ``X[n, i] = 1`` iff cell ``n`` received perturbation
``i``.  Unperturbed controls are all-zero rows.

Internally the model never touches the dense ``N x P`` matrix.  It works on a
*padded index* representation: an ``N x L`` integer array listing the
perturbations of each cell, where ``L`` is the largest number of perturbations
in a single cell and unused slots hold the sentinel value ``P``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import scipy.sparse as sp

__all__ = [
    "as_csr_design",
    "combos_to_design",
    "design_to_combos",
    "padded_indices",
    "pseudobulk",
]


def as_csr_design(X, n_perturbations: int | None = None) -> sp.csr_matrix:
    """Validate ``X`` and return it as a canonical binary CSR matrix.

    Accepts dense arrays, SciPy sparse matrices/arrays, torch tensors and
    anything ``numpy.asarray`` understands.  Raises ``ValueError`` if ``X`` is
    not two-dimensional, not binary, or has the wrong number of columns.
    """
    if sp.issparse(X):
        csr = sp.csr_matrix(X, copy=True)
    else:
        if hasattr(X, "detach"):  # torch.Tensor without importing torch here
            X = X.detach().cpu().numpy()
        arr = np.asarray(X)
        if arr.ndim != 2:
            raise ValueError(
                f"X must be 2-dimensional (cells x perturbations), got ndim={arr.ndim}"
            )
        if arr.dtype == object:
            raise ValueError("X must be numeric or boolean")
        if not np.all(np.isfinite(arr.astype(np.float64, copy=False))):
            raise ValueError("X contains NaN or infinite values")
        csr = sp.csr_matrix(arr)
    csr.sum_duplicates()
    csr.eliminate_zeros()
    csr.sort_indices()
    if csr.nnz and not np.all(csr.data == 1):
        raise ValueError(
            "X must be a binary multi-hot design matrix (entries 0 or 1). "
            "Dosage / repeated perturbations are not supported."
        )
    if n_perturbations is not None and csr.shape[1] != n_perturbations:
        raise ValueError(
            f"X has {csr.shape[1]} perturbation columns, expected {n_perturbations}"
        )
    return csr


def padded_indices(X, n_perturbations: int | None = None, min_width: int = 1) -> np.ndarray:
    """Convert a design matrix into the padded index representation.

    Returns an ``int64`` array of shape ``(N, L)`` with
    ``L = max(min_width, max perturbations per cell)``.  Row ``n`` lists the
    (sorted) column indices of the non-zeros of ``X[n]``; remaining slots are
    filled with ``P`` (one past the last valid index).
    """
    csr = as_csr_design(X, n_perturbations)
    n, p = csr.shape
    nnz_per_row = np.diff(csr.indptr)
    width = max(int(min_width), int(nnz_per_row.max()) if n else 0)
    idx = np.full((n, width), p, dtype=np.int64)
    mask = np.arange(width)[None, :] < nnz_per_row[:, None]
    idx[mask] = csr.indices
    return idx


def combos_to_design(
    combos: Iterable[Sequence[int]], n_perturbations: int
) -> sp.csr_matrix:
    """Build a design matrix from an iterable of perturbation index tuples.

    ``combos_to_design([(), (0,), (0, 2)], 3)`` gives a control row, a single
    perturbation row and a double perturbation row.  Indices within a combo
    must be distinct.
    """
    rows, cols = [], []
    n = 0
    for n, combo in enumerate(combos, start=1):
        combo = _normalize_combo(combo, n_perturbations)
        rows.extend([n - 1] * len(combo))
        cols.extend(combo)
    data = np.ones(len(rows), dtype=np.float32)
    return sp.csr_matrix((data, (rows, cols)), shape=(n, n_perturbations))


def design_to_combos(X) -> list[tuple[int, ...]]:
    """Return, for each row of ``X``, the sorted tuple of its perturbation indices."""
    csr = as_csr_design(X)
    return [
        tuple(int(i) for i in csr.indices[csr.indptr[n] : csr.indptr[n + 1]])
        for n in range(csr.shape[0])
    ]


def pseudobulk(X, Y, sample_weight=None):
    """Collapse cells that share the same perturbation combination.

    Returns ``(X_unique, Y_mean, counts)`` where ``X_unique`` is a CSR design
    with one row per distinct combination (in order of first appearance),
    ``Y_mean`` the (weighted) mean expression profile of each combination and
    ``counts`` the total weight of each combination.

    For the Gaussian loss, fitting on ``(X_unique, Y_mean)`` with
    ``sample_weight=counts`` minimises exactly the same objective as fitting on
    the individual cells (the two objectives differ by a constant), at a
    fraction of the cost.
    """
    csr = as_csr_design(X)
    if sp.issparse(Y):
        Y = Y.toarray()
    Y = np.asarray(Y)
    if Y.ndim != 2 or Y.shape[0] != csr.shape[0]:
        raise ValueError("Y must be 2-dimensional with one row per row of X")
    n = csr.shape[0]
    w = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    if w.shape != (n,):
        raise ValueError("sample_weight must have shape (n_samples,)")

    idx = padded_indices(csr)
    _, first, inverse = np.unique(idx, axis=0, return_index=True, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    # Re-label groups by order of first appearance for a predictable output.
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    group = rank[inverse]
    n_groups = order.size

    counts = np.bincount(group, weights=w, minlength=n_groups)
    if np.any(counts <= 0):
        raise ValueError("every perturbation combination needs positive total weight")
    agg = sp.csr_matrix((w, (group, np.arange(n))), shape=(n_groups, n))
    y_mean = (agg @ Y.astype(np.float64, copy=False)) / counts[:, None]
    x_unique = csr[first[order]]
    return x_unique, y_mean.astype(Y.dtype if Y.dtype.kind == "f" else np.float64), counts


def _normalize_combo(combo, n_perturbations: int) -> tuple[int, ...]:
    if isinstance(combo, (int, np.integer)):
        combo = (combo,)
    out = tuple(int(i) for i in combo)
    if len(set(out)) != len(out):
        raise ValueError(f"perturbation combination {out} contains repeated indices")
    for i in out:
        if not 0 <= i < n_perturbations:
            raise ValueError(
                f"perturbation index {i} out of range for {n_perturbations} perturbations"
            )
    return tuple(sorted(out))
