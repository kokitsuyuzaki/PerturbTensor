"""Naive reference implementation that materialises coefficient tensors.

Everything here is deliberately simple and slow: the order-``k`` coefficient
tensor ``T_k`` of shape ``G x P x ... x P`` is built explicitly from the
factors and contracted with the design matrix.  It exists to validate the
factorised implementation (predictions and gradients) on tiny problems and
must not be used on real data.

Factors are passed in the layout returned by
:meth:`perturbtensor.PerturbTensor.get_factors`::

    {"intercept": (G,), "gene": {k: (G, R_k)}, "perturbation": {k: (P, R_k)},
     "weight": {k: (R_k,)}}

``"weight"`` (the signed component weights ``lambda_k``) is optional; missing
orders use a weight of one.
"""

from __future__ import annotations

import itertools

import numpy as np
import torch

__all__ = [
    "coefficient_tensor",
    "naive_predict",
    "naive_components",
    "naive_predict_loops",
]

_LETTERS = "abcdefhijklmopqstuvwxyz"  # index letters, avoiding g/r/n


def coefficient_tensor(
    gene_factor: torch.Tensor,
    pert_factor: torch.Tensor,
    order: int,
    zero_repeated: bool = True,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dense order-``order`` coefficient tensor of shape ``(G, P, ..., P)``.

    ``T[g, i1, ..., ik] = sum_r lambda[r] * U[g, r] * W[i1, r] * ... * W[ik, r]``
    (``lambda = 1`` when ``weight`` is omitted).

    The tensor is symmetric in its perturbation indices.  With
    ``zero_repeated`` (default) entries with a repeated perturbation index are
    set to zero: they never contribute to the model because a perturbation
    cannot interact with itself.
    """
    if order < 1 or order > len(_LETTERS):
        raise ValueError(f"unsupported order {order}")
    letters = _LETTERS[:order]
    spec = "gr," + ",".join(f"{c}r" for c in letters) + "->g" + letters
    if weight is not None:
        gene_factor = gene_factor * weight
    tensor = torch.einsum(spec, gene_factor, *([pert_factor] * order))
    if zero_repeated and order > 1:
        tensor = tensor * _distinct_mask(pert_factor.shape[0], order, tensor.device)
    return tensor


def _index_grids(p: int, order: int, device) -> list[torch.Tensor]:
    ar = torch.arange(p, device=device)
    return [ar.reshape([-1 if d == q else 1 for d in range(order)]) for q in range(order)]


def _distinct_mask(p: int, order: int, device) -> torch.Tensor:
    grids = _index_grids(p, order, device)
    mask = torch.ones([p] * order, dtype=torch.bool, device=device)
    for a, b in itertools.combinations(range(order), 2):
        mask = mask & (grids[a] != grids[b])
    return mask


def _increasing_mask(p: int, order: int, device) -> torch.Tensor:
    grids = _index_grids(p, order, device)
    mask = torch.ones([p] * order, dtype=torch.bool, device=device)
    for q in range(order - 1):
        mask = mask & (grids[q] < grids[q + 1])
    return mask


def naive_components(X: torch.Tensor, factors: dict) -> dict[int, torch.Tensor]:
    """Per-order prediction components from explicit coefficient tensors.

    ``X`` is a dense ``(N, P)`` design.  The order-``k`` component is
    ``sum_{i1<...<ik} X[n,i1] ... X[n,ik] T_k[g,i1,...,ik]``.
    """
    out = {}
    p = X.shape[1]
    for order in sorted(factors["perturbation"]):
        u = factors["gene"][order]
        w = factors["perturbation"][order]
        tensor = coefficient_tensor(
            u, w, order, zero_repeated=False, weight=_weight(factors, order)
        )
        if order > 1:
            tensor = tensor * _increasing_mask(p, order, tensor.device)
        letters = _LETTERS[:order]
        spec = ",".join(f"n{c}" for c in letters) + f",g{letters}->ng"
        out[order] = torch.einsum(spec, *([X.to(tensor.dtype)] * order), tensor)
    return out


def _weight(factors: dict, order: int):
    return (factors.get("weight") or {}).get(order)


def naive_predict(X: torch.Tensor, factors: dict) -> torch.Tensor:
    """Prediction ``mu + sum_k component_k`` using explicit coefficient tensors."""
    comps = naive_components(X, factors)
    total = sum(comps.values())
    return total + factors["intercept"]


def naive_predict_loops(X, factors) -> np.ndarray:
    """Pure-Python triple-checked prediction: loops over cells and combinations.

    Independent of both the einsum reference and the factorised kernels.
    Accepts NumPy arrays (or tensors convertible with ``numpy.asarray``).
    """
    X = np.asarray(X)
    mu = np.asarray(factors["intercept"], dtype=np.float64)
    n, _ = X.shape
    out = np.tile(mu, (n, 1))
    for order in sorted(factors["perturbation"]):
        u = np.asarray(factors["gene"][order], dtype=np.float64)
        w = np.asarray(factors["perturbation"][order], dtype=np.float64)
        lam = _weight(factors, order)
        if lam is not None:
            u = u * np.asarray(lam, dtype=np.float64)
        for row in range(n):
            active = np.flatnonzero(X[row])
            for combo in itertools.combinations(active, order):
                out[row] += u @ np.prod(w[list(combo)], axis=0)
    return out
