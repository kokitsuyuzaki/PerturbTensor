"""The factorised linear predictor as a small ``torch.nn.Module``.

This module contains only the parameters and the forward computation.  The
user-facing estimator (fitting, prediction, I/O) lives in
:mod:`perturbtensor.model`.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from .kernels import ESP_METHODS, esp

__all__ = ["FactorModule"]


class FactorModule(nn.Module):
    """Coupled low-rank main-effect / interaction model.

    ``eta[n, g] = mu[g] + sum_k sum_r lambda_k[r] * U_k[g, r] * e_k({W_k[i, r] : i in S_n})``

    where ``S_n`` is the set of perturbations of cell ``n``, ``e_k`` the
    elementary symmetric polynomial of degree ``k``, ``W_1 = V`` the main-effect
    perturbation factors and ``U_k = U`` for all ``k`` when gene factors are
    shared.  ``lambda_k`` are signed per-component weights, learned for even
    orders and fixed at one for odd orders (where ``W_k -> -W_k`` already
    changes the sign of a component).

    Parameters
    ----------
    n_genes, n_perturbations : problem sizes ``G`` and ``P``.
    ranks : mapping ``order -> rank`` for orders ``1..max_order``.  All ranks
        must be equal when ``shared_gene_factors`` is true.
    shared_gene_factors : share one ``U`` across orders (the proposed model) or
        give every order its own ``U_k`` (ablation).
    signed_weights : learn the weights ``lambda_k`` of the even orders.  For even
        ``k`` the product ``prod_q W_k[i_q, r]`` is invariant to ``w -> -w``, so
        without them the sign of an interaction component is tied to the sign
        of the gene program ``U[:, r]``, which the main effects also use.  If
        false, all weights are fixed at one.
    fit_intercept : learn ``mu``; otherwise it is fixed at zero.
    esp_method : algorithm for orders >= 2, see :func:`perturbtensor.kernels.esp`.
    """

    def __init__(
        self,
        n_genes: int,
        n_perturbations: int,
        ranks: Mapping[int, int],
        shared_gene_factors: bool = True,
        fit_intercept: bool = True,
        signed_weights: bool = True,
        esp_method: str = "auto",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        orders = sorted(int(k) for k in ranks)
        if orders != list(range(1, len(orders) + 1)):
            raise ValueError("ranks must be given for consecutive orders 1..max_order")
        if shared_gene_factors and len({ranks[k] for k in orders}) != 1:
            raise ValueError("shared gene factors require the same rank for every order")
        if esp_method not in ESP_METHODS:
            raise ValueError(f"esp_method must be one of {ESP_METHODS}")
        self.n_genes = int(n_genes)
        self.n_perturbations = int(n_perturbations)
        self.orders = tuple(orders)
        self.ranks = {k: int(ranks[k]) for k in orders}
        self.shared_gene_factors = bool(shared_gene_factors)
        self.fit_intercept = bool(fit_intercept)
        self.signed_weights = bool(signed_weights)
        self.esp_method = esp_method

        mu = torch.zeros(self.n_genes, dtype=dtype)
        if self.fit_intercept:
            self.intercept = nn.Parameter(mu)
        else:
            self.register_buffer("intercept", mu)

        gene_keys = ["shared"] if self.shared_gene_factors else [str(k) for k in orders]
        self.gene = nn.ParameterDict(
            {
                key: nn.Parameter(
                    torch.zeros(self.n_genes, self.ranks[orders[i]], dtype=dtype)
                )
                for i, key in enumerate(gene_keys)
            }
        )
        self.pert = nn.ParameterDict(
            {
                str(k): nn.Parameter(
                    torch.zeros(self.n_perturbations, self.ranks[k], dtype=dtype)
                )
                for k in orders
            }
        )

        self.weight = nn.ParameterDict(
            {
                str(k): nn.Parameter(torch.ones(self.ranks[k], dtype=dtype))
                for k in orders[1:]
                if self.signed_weights and k % 2 == 0
            }
        )

    # ------------------------------------------------------------------ access
    @property
    def max_order(self) -> int:
        return self.orders[-1]

    def gene_factor(self, order: int) -> torch.Tensor:
        """Gene factor matrix ``U_k`` (``G x R_k``) used by ``order``."""
        return self.gene["shared" if self.shared_gene_factors else str(order)]

    def pert_factor(self, order: int) -> torch.Tensor:
        """Perturbation factor matrix of ``order`` (``V`` for 1, ``W_k`` above)."""
        return self.pert[str(order)]

    def order_weight(self, order: int) -> torch.Tensor | None:
        """Signed component weights ``lambda_k`` (``R_k``), or ``None`` if fixed at one."""
        key = str(order)
        return self.weight[key] if key in self.weight else None

    # ----------------------------------------------------------------- forward
    def features(self, idx: torch.Tensor, order: int) -> torch.Tensor:
        """Latent interaction features ``lambda_k * phi_k`` of shape ``(N, R_k)``.

        ``idx`` is the padded index representation, see
        :func:`perturbtensor.design.padded_indices`.
        """
        w = self.pert_factor(order)
        if idx.shape[1] < order:
            return w.new_zeros((idx.shape[0], w.shape[1]))
        # Append a zero row so that the padding index P contributes nothing.
        w_pad = torch.cat([w, w.new_zeros((1, w.shape[1]))], dim=0)
        z = w_pad[idx]  # (N, L, R)
        phi = esp(z, order, method=self.esp_method)
        lam = self.order_weight(order)
        return phi if lam is None else phi * lam

    def components(self, idx: torch.Tensor) -> dict[int, torch.Tensor]:
        """Per-order contributions to the linear predictor, each ``(N, G)``."""
        return {
            k: self.features(idx, k) @ self.gene_factor(k).T for k in self.orders
        }

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        if self.shared_gene_factors:
            phi = self.features(idx, 1)
            for k in self.orders[1:]:
                phi = phi + self.features(idx, k)
            eta = phi @ self.gene["shared"].T
        else:
            eta = self.features(idx, 1) @ self.gene["1"].T
            for k in self.orders[1:]:
                eta = eta + self.features(idx, k) @ self.gene[str(k)].T
        return eta + self.intercept

    # ----------------------------------------------------------------- penalty
    def penalty(self, l2_gene: float, l2_orders: Mapping[int, float]) -> torch.Tensor:
        """``0.5 * (l2_gene * sum ||U||^2 + sum_k l2_k * (||W_k||^2 + ||lambda_k||^2))``.

        The weights must be penalised together with ``W_k``: otherwise the
        penalty on ``W_k`` could be evaded by growing ``lambda_k``.
        """
        total = self.intercept.new_zeros(())
        if l2_gene:
            for u in self.gene.values():
                total = total + 0.5 * l2_gene * (u * u).sum()
        for k in self.orders:
            lam = l2_orders.get(k, 0.0)
            if lam:
                w = self.pert_factor(k)
                total = total + 0.5 * lam * (w * w).sum()
                weight = self.order_weight(k)
                if weight is not None:
                    total = total + 0.5 * lam * (weight * weight).sum()
        return total
