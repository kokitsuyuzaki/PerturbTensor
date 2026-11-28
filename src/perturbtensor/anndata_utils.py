"""Helpers for building model inputs from AnnData objects.

``anndata`` is an optional dependency; nothing here imports it, the functions
only rely on the ``.obs`` / ``.X`` / ``.layers`` / ``.var_names`` attributes.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import scipy.sparse as sp

__all__ = ["design_from_labels", "from_anndata"]

_DEFAULT_CONTROLS = ("control", "ctrl", "non-targeting", "NT", "")


def design_from_labels(
    labels: Iterable[str],
    delimiter: str = "+",
    control_labels: Sequence[str] = _DEFAULT_CONTROLS,
    perturbation_names: Sequence[str] | None = None,
) -> tuple[sp.csr_matrix, list[str]]:
    """Turn per-cell perturbation labels into a multi-hot design matrix.

    Each label is split on ``delimiter``; tokens listed in ``control_labels``
    are dropped, so ``"KLF1+ctrl"`` is a single perturbation of ``KLF1`` and
    ``"ctrl"`` is a control cell.  Repeated tokens within a cell count once.

    Parameters
    ----------
    labels : one string per cell, e.g. ``adata.obs["perturbation"]``.
    delimiter : separator between simultaneous perturbations.
    control_labels : tokens that denote "no perturbation" (after stripping
        whitespace).
    perturbation_names : fixed column order.  If omitted, the sorted set of
        observed perturbations is used; if given, unknown tokens raise.

    Returns
    -------
    X : CSR matrix ``(n_cells, n_perturbations)``
    perturbation_names : list of column names
    """
    controls = {str(c).strip() for c in control_labels}
    tokens_per_cell = []
    for label in labels:
        if label is None or (isinstance(label, float) and np.isnan(label)):
            raise ValueError("perturbation labels contain missing values")
        tokens = {t.strip() for t in str(label).split(delimiter)}
        tokens_per_cell.append(sorted(tokens - controls))

    if perturbation_names is None:
        names = sorted({t for tokens in tokens_per_cell for t in tokens})
    else:
        names = [str(x) for x in perturbation_names]
        if len(set(names)) != len(names):
            raise ValueError("perturbation_names must be unique")
    column = {name: j for j, name in enumerate(names)}

    rows, cols = [], []
    for n, tokens in enumerate(tokens_per_cell):
        for t in tokens:
            if t not in column:
                raise ValueError(f"unknown perturbation {t!r} (not in perturbation_names)")
            rows.append(n)
            cols.append(column[t])
    X = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(len(tokens_per_cell), len(names)),
    )
    return X, names


def from_anndata(
    adata,
    perturbation_key: str = "perturbation",
    delimiter: str = "+",
    control_labels: Sequence[str] = _DEFAULT_CONTROLS,
    layer: str | None = None,
    perturbation_names: Sequence[str] | None = None,
) -> tuple[sp.csr_matrix, np.ndarray, list[str], list[str]]:
    """Extract ``(X, Y, perturbation_names, gene_names)`` from an AnnData object.

    Parameters
    ----------
    adata : ``anndata.AnnData`` with cells in rows.
    perturbation_key : column of ``adata.obs`` holding labels such as
        ``"ctrl"``, ``"KLF1"`` or ``"KLF1+GATA1"``.
    layer : expression layer to use instead of ``adata.X``.  The Gaussian loss
        expects normalised, log-transformed values.

    Returns
    -------
    X : CSR design matrix ``(n_cells, n_perturbations)``
    Y : dense ``float32`` expression matrix ``(n_cells, n_genes)``
    perturbation_names, gene_names : lists of str

    Examples
    --------
    >>> X, Y, perts, genes = from_anndata(adata, "perturbation")   # doctest: +SKIP
    >>> model = PerturbTensor(rank=10).fit(
    ...     X, Y, perturbation_names=perts, gene_names=genes)      # doctest: +SKIP
    """
    if perturbation_key not in adata.obs:
        raise KeyError(f"{perturbation_key!r} not found in adata.obs")
    X, names = design_from_labels(
        adata.obs[perturbation_key].astype(str).tolist(),
        delimiter=delimiter,
        control_labels=control_labels,
        perturbation_names=perturbation_names,
    )
    Y = adata.X if layer is None else adata.layers[layer]
    Y = Y.toarray() if sp.issparse(Y) else np.asarray(Y)
    return X, Y.astype(np.float32, copy=False), names, [str(g) for g in adata.var_names]
