"""Observation models (likelihoods).

The factor model produces a *linear predictor* ``eta`` of shape ``(N, G)``.  A
:class:`Loss` turns it into a per-sample negative log-likelihood and into a
prediction on the data scale.  Only the Gaussian loss is implemented for now;
count likelihoods (e.g. negative binomial with a log link and size factors) can
be added by subclassing :class:`Loss` and registering the class in ``LOSSES``.
"""

from __future__ import annotations

import torch

__all__ = ["Loss", "GaussianLoss", "LOSSES", "get_loss"]


class Loss:
    """Base class for observation models."""

    name: str = "base"

    def per_sample(self, eta: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Negative log-likelihood (up to constants) summed over genes; shape ``(N,)``."""
        raise NotImplementedError

    def mean(self, eta: torch.Tensor) -> torch.Tensor:
        """Inverse link: expected value on the data scale."""
        raise NotImplementedError


class GaussianLoss(Loss):
    """Squared error with identity link: ``0.5 * sum_g (y - eta)^2``."""

    name = "gaussian"

    def per_sample(self, eta: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        diff = eta - y
        return 0.5 * (diff * diff).sum(dim=1)

    def mean(self, eta: torch.Tensor) -> torch.Tensor:
        return eta


LOSSES: dict[str, type[Loss]] = {GaussianLoss.name: GaussianLoss}


def get_loss(loss: str | Loss) -> Loss:
    if isinstance(loss, Loss):
        return loss
    try:
        return LOSSES[loss]()
    except KeyError:
        raise ValueError(f"unknown loss {loss!r}; available: {sorted(LOSSES)}") from None
