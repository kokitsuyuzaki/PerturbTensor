"""Elementary symmetric polynomial (ANOVA) kernels.

For a cell ``n`` and a latent component ``r`` define ``z[n, l, r]`` as the factor
rows of the perturbations the cell received.  The order-``k`` interaction feature

    phi_k[n, r] = sum_{l1 < ... < lk} z[n, l1, r] * ... * z[n, lk, r]

is the elementary symmetric polynomial ``e_k`` of ``z[n, :, r]``.  Multiplying
``phi_k`` by the gene factors gives the order-``k`` part of the prediction without
ever materialising the ``G x P^k`` coefficient tensor.

All functions take ``z`` of shape ``(N, L, R)`` (``L`` = slots per cell; padded
slots must be exactly zero) and return ``(N, R)``.  They are differentiable.
"""

from __future__ import annotations

import torch

__all__ = ["esp", "esp_dp", "esp_newton", "esp_order2", "ESP_METHODS"]

ESP_METHODS = ("auto", "dp", "newton")


def esp_order2(z: torch.Tensor) -> torch.Tensor:
    """Second-order kernel via the Factorization Machines identity.

    ``sum_{i<j} z_i z_j = ((sum_i z_i)^2 - sum_i z_i^2) / 2``
    """
    s = z.sum(dim=1)
    return 0.5 * (s * s - (z * z).sum(dim=1))


def esp_dp(z: torch.Tensor, order: int) -> torch.Tensor:
    """Order-``order`` kernel by dynamic programming over the slots.

    Uses the recursion ``e_j <- e_j + z_l * e_{j-1}``, which costs
    ``O(L * order)`` operations on ``(N, R)`` arrays and involves no
    subtractions, so it is numerically stable for any order.
    """
    _check_order(order)
    n, n_slots, r = z.shape
    if n_slots < order:
        return z.new_zeros((n, r))
    # e[j] holds e_j of the slots processed so far; e[0] == 1.
    e: list[torch.Tensor | None] = [None] * (order + 1)
    e[0] = z.new_ones((n, r))
    for slot in range(n_slots):
        zl = z[:, slot, :]
        # Only e_j with j <= slot + 1 can be non-zero, and e_j with
        # j < order - (remaining slots) can no longer reach e_order.
        lo = max(1, order - (n_slots - slot - 1))
        hi = min(order, slot + 1)
        for j in range(hi, lo - 1, -1):
            inc = zl * e[j - 1]
            e[j] = inc if e[j] is None else e[j] + inc
    return e[order]


def esp_newton(z: torch.Tensor, order: int) -> torch.Tensor:
    """Order-``order`` kernel from power sums via Newton's identities.

    ``k * e_k = sum_{m=1..k} (-1)^(m-1) * e_{k-m} * p_m`` with
    ``p_m = sum_l z_l^m``.  Only needs the power sums, but suffers from
    cancellation for large orders; prefer :func:`esp_dp` beyond order ~4.
    """
    _check_order(order)
    n, n_slots, r = z.shape
    if n_slots < order:
        return z.new_zeros((n, r))
    power_sums = []
    zm = z
    for m in range(1, order + 1):
        if m > 1:
            zm = zm * z
        power_sums.append(zm.sum(dim=1))
    e = [z.new_ones((n, r))]
    for k in range(1, order + 1):
        acc = 0.0
        for m in range(1, k + 1):
            term = e[k - m] * power_sums[m - 1]
            acc = acc + term if m % 2 == 1 else acc - term
        e.append(acc / k)
    return e[order]


def esp(z: torch.Tensor, order: int, method: str = "auto") -> torch.Tensor:
    """Order-``order`` elementary symmetric polynomial of ``z`` along dim 1.

    Parameters
    ----------
    z : tensor of shape ``(N, L, R)``
    order : interaction order (>= 1)
    method : ``"auto"`` (sum for order 1, FM identity for order 2, DP above),
        ``"dp"`` or ``"newton"``.
    """
    if method not in ESP_METHODS:
        raise ValueError(f"method must be one of {ESP_METHODS}, got {method!r}")
    _check_order(order)
    if order == 1:
        return z.sum(dim=1)
    if method == "newton":
        return esp_newton(z, order)
    if method == "auto" and order == 2:
        return esp_order2(z)
    return esp_dp(z, order)


def _check_order(order: int) -> None:
    if not isinstance(order, int) or order < 1:
        raise ValueError(f"order must be a positive integer, got {order!r}")
