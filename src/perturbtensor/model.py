"""The :class:`PerturbTensor` estimator."""

from __future__ import annotations

import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch

from ._init import initialize_factors
from ._two_stage import two_stage_estimate
from ._version import __version__
from .design import _normalize_combo, as_csr_design, combos_to_design, padded_indices
from .factors import FactorModule
from .features import feature_basis
from .kernels import ESP_METHODS
from .losses import Loss, get_loss
from .reference import coefficient_tensor as _dense_coefficient_tensor

__all__ = ["PerturbTensor", "NotFittedError"]

_FORMAT_VERSION = 3
_OPTIMIZERS = ("auto", "adam", "lbfgs")
_ESTIMATIONS = ("joint", "two_stage", "two_stage_refine")
_DTYPES = {"float32": torch.float32, "float64": torch.float64}
_PREDICT_CHUNK = 8192


@dataclass
class _TrainingData:
    csr: sp.csr_matrix
    Y: np.ndarray
    weights: np.ndarray | None
    idx: torch.Tensor
    y: torch.Tensor
    w: torch.Tensor | None


class NotFittedError(RuntimeError):
    """Raised when a fitted attribute is requested before :meth:`PerturbTensor.fit`."""


class PerturbTensor:
    r"""Coupled low-rank regression of expression on single and combinatorial perturbations.

    The model for cell :math:`n` with perturbation set :math:`S_n` is

    .. math::

        \hat y_{ng} = \mu_g + \sum_{i \in S_n} A_{gi}
                    + \sum_{k \ge 2} \sum_{\{i_1 < \dots < i_k\} \subseteq S_n}
                      T^{(k)}_{g i_1 \dots i_k},

    with :math:`A = U V^\top` and
    :math:`T^{(k)}_{g i_1 \dots i_k} = \sum_r \lambda^{(k)}_r U_{gr} \prod_q W^{(k)}_{i_q r}`.
    The gene factors ``U`` are shared between the main effects and all
    interaction orders (or kept separate per order for ablations).  Coefficient
    tensors are never materialised.

    Parameters
    ----------
    rank : int or sequence of int
        Number of latent components ``R``.  A sequence of length ``max_order``
        gives one rank per order and requires ``shared_gene_factors=False``.
    max_order : int
        Highest interaction order.  ``1`` is a purely additive low-rank model,
        ``2`` adds pairwise interactions, and so on.
    shared_gene_factors : bool
        Share ``U`` across orders (default) or learn an independent ``U_k`` for
        every order.
    signed_weights : bool
        Learn a signed weight ``lambda_k[r]`` for every interaction component
        of even order (default).  There the product of perturbation factors
        cannot change sign, so without the weights the sign of an interaction
        component is tied to the gene program shared with the main effects,
        which creates poor local minima.  ``False`` fixes all weights at one
        (the model of version 0.1).
    fit_intercept : bool
        Learn the baseline expression ``mu`` (the control profile).
    loss : str
        Observation model.  Only ``"gaussian"`` is available.
    l2 : float
        L2 penalty applied to every factor matrix unless overridden.
    l2_gene : float, optional
        L2 penalty for the gene factors (defaults to ``l2``).
    l2_orders : mapping or sequence, optional
        Per-order L2 penalties for the perturbation factors, either a mapping
        ``{order: value}`` or a sequence indexed by ``order - 1``.  Orders that
        are not listed use ``l2``.
    optimizer : {"auto", "adam", "lbfgs"}
        ``"adam"`` supports mini-batches; ``"lbfgs"`` is full-batch with a
        strong-Wolfe line search and converges in far fewer epochs.
        ``"auto"`` (default) uses L-BFGS for full-batch training and Adam when
        ``batch_size`` is set.
    lr : float, optional
        Learning rate.  Defaults to ``0.01`` for Adam and ``1.0`` for L-BFGS.
    max_epochs : int
        Maximum number of passes over the data (Adam) or of L-BFGS epochs
        (one epoch = up to ``lbfgs_max_iter`` quasi-Newton iterations).
    batch_size : int, optional
        Mini-batch size for Adam.  ``None`` uses the full data set in each step.
    tol : float
        Convergence tolerance on the relative change of the objective between
        consecutive epochs.
    patience : int
        Number of consecutive epochs below ``tol`` required to stop.
    init : {"svd", "random"}
        ``"svd"`` initialises ``U`` and ``V`` from an SVD of the main-effect
        matrix estimated from single-perturbation cells; ``"random"`` uses
        Gaussian noise for everything.  Interaction factors are random (never
        zero) in both cases.
    init_scale : float
        Standard deviation of the random initial values (relative to the scale
        of ``V`` for ``init="svd"``).
    n_init : int
        Number of restarts with different random initial values; the run with
        the lowest objective is kept.  With ``init="svd"`` restarts rotate
        the SVD basis and redraw the random interaction factors.  Low-rank
        fits are non-convex; restarts guard against poor local minima.  The
        cost of a fit is proportional to ``n_init``.
    estimation : {"joint", "two_stage", "two_stage_refine"}
        ``"joint"`` (default) optimises all factors together.  ``"two_stage"``
        first estimates the intercept and the main effects from controls and
        single perturbations (least squares, rank-``R`` truncated SVD), then
        fits the pairwise interaction factors in that gene space from many
        starting points (see ``gene_basis`` and ``refit_main_effects``).
        ``"two_stage_refine"`` additionally refines all factors jointly from
        that solution.  The model is the same in all cases.  The two-stage
        variants require ``max_order=2``, shared gene factors, the Gaussian
        loss and full-batch training.
    gene_basis : {"subspace", "fixed"}
        Two-stage estimation only.  ``"subspace"`` keeps only the *span* of the
        stage-1 gene factors and estimates the basis within it, ``U = B Q``
        (the SVD basis of the main effects is arbitrary up to rotation, whereas
        the interaction components are not).  ``"fixed"`` keeps the SVD basis
        itself and estimates only ``W_2`` and ``lambda_2``.
    refit_main_effects : bool
        Two-stage estimation only.  If true (default), stage 2 re-estimates
        the intercept and the main effects inside the stage-1 gene space
        together with the interaction factors (they enter linearly and are
        eliminated exactly).  If false, the stage-1 intercept and main effects
        are held fixed and only the pair residuals are fitted; errors of the
        stage-1 estimates then propagate into the interactions.
    n_init_stage2 : int
        Number of starting points of the (small) stage-2 problem.
    feature_rank : int, optional
        Only with ``perturbation_features`` in :meth:`fit`: number ``d`` of
        leading left singular vectors of the feature matrix that span the
        pairwise perturbation factors, ``W_2 = H B``.  ``None`` keeps every
        direction with a non-zero singular value.  A value above the numerical
        rank of the feature matrix is an error.
    feature_l2 : float, optional
        Only with ``perturbation_features``: L2 penalty on the coefficients
        ``B`` (and on ``lambda_2``).  Defaults to the order-2 penalty
        (``l2_orders[2]`` or ``l2``).  ``H`` has orthonormal columns, so
        ``||B||_F = ||W_2||_F`` and the same value gives the same penalty as
        in the model without features.
    missing_features : {"error", "zero"}
        Only with named feature rows: what to do with a perturbation that has
        no feature row.  ``"zero"`` gives it all-zero features, hence no
        pairwise interaction.
    esp_method : {"auto", "dp", "newton"}
        Algorithm for the elementary symmetric polynomials of order >= 2.
    lbfgs_max_iter : int
        Inner iterations per L-BFGS epoch.
    device : str
        ``"cpu"``, ``"cuda"``, ``"cuda:0"``, ... or ``"auto"`` (CUDA if
        available).
    dtype : {"float32", "float64"}
    random_state : int, optional
        Seed for initialisation and mini-batch shuffling.
    verbose : int
        Print the objective every ``verbose`` epochs (0 = silent).

    Attributes
    ----------
    history_ : dict of lists
        ``epoch``, ``loss`` (objective = data term + penalty), ``data_loss``,
        ``penalty`` and cumulative wall-clock ``time``.  For full-batch
        training ``loss[t]`` is the objective *before* the update of epoch
        ``t``; for mini-batch training it is the average over the epoch.
    objective_ : float
        Full-data objective at the returned solution.
    restart_objectives_ : list of float
        Final objective of every restart (length ``n_init``); ``inf`` for a
        restart that diverged (such restarts are skipped with a warning, and
        an error is raised only if all of them diverge).  For two-stage
        estimation: the stage-2 objective of every stage-2 starting point.
    stage2_objective_ : float
        Two-stage estimation only: best stage-2 objective (a different function
        from ``objective_``, which is always the joint objective).
    n_epochs_ : int
    converged_ : bool
    n_genes_, n_perturbations_ : int
    perturbation_names_, gene_names_ : list of str or None
    intercept_ : ndarray of shape ``(G,)``
    feature_basis_ : ndarray of shape ``(P, d)`` or None
        The fixed basis ``H`` (orthonormal columns) when the model was fitted
        with ``perturbation_features``, else ``None``.
    feature_coefficients_ : ndarray of shape ``(d, R)`` or None
        The learned coefficients ``B``; ``W_2 = feature_basis_ @ feature_coefficients_``.
    feature_singular_values_ : ndarray
        All singular values of the (row-aligned) feature matrix; the first
        ``d`` belong to ``feature_basis_``.
    feature_numerical_rank_ : int
    feature_zero_rows_ : ndarray of bool, shape ``(P,)``
        Perturbations with all-zero (or missing) features.

    Notes
    -----
    The objective is

    .. math::

        \frac{1}{2 \sum_n w_n} \sum_n w_n \lVert y_n - \hat y_n \rVert^2
        + \frac{\lambda_U}{2} \lVert U \rVert_F^2
        + \sum_k \frac{\lambda_k}{2} \lVert W^{(k)} \rVert_F^2 .
    """

    def __init__(
        self,
        rank: int | Sequence[int] = 10,
        max_order: int = 2,
        shared_gene_factors: bool = True,
        signed_weights: bool = True,
        fit_intercept: bool = True,
        loss: str = "gaussian",
        l2: float = 1e-3,
        l2_gene: float | None = None,
        l2_orders: Mapping[int, float] | Sequence[float] | None = None,
        optimizer: str = "auto",
        lr: float | None = None,
        max_epochs: int = 1000,
        batch_size: int | None = None,
        tol: float = 1e-6,
        patience: int = 10,
        init: str = "svd",
        init_scale: float = 0.1,
        n_init: int = 5,
        estimation: str = "joint",
        gene_basis: str = "subspace",
        refit_main_effects: bool = True,
        n_init_stage2: int = 100,
        feature_rank: int | None = None,
        feature_l2: float | None = None,
        missing_features: str = "error",
        esp_method: str = "auto",
        lbfgs_max_iter: int = 20,
        device: str = "cpu",
        dtype: str = "float32",
        random_state: int | None = None,
        verbose: int = 0,
    ) -> None:
        self.rank = rank
        self.max_order = max_order
        self.shared_gene_factors = shared_gene_factors
        self.signed_weights = signed_weights
        self.fit_intercept = fit_intercept
        self.loss = loss
        self.l2 = l2
        self.l2_gene = l2_gene
        self.l2_orders = l2_orders
        self.optimizer = optimizer
        self.lr = lr
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.tol = tol
        self.patience = patience
        self.init = init
        self.init_scale = init_scale
        self.n_init = n_init
        self.estimation = estimation
        self.gene_basis = gene_basis
        self.refit_main_effects = refit_main_effects
        self.n_init_stage2 = n_init_stage2
        self.feature_rank = feature_rank
        self.feature_l2 = feature_l2
        self.missing_features = missing_features
        self.esp_method = esp_method
        self.lbfgs_max_iter = lbfgs_max_iter
        self.device = device
        self.dtype = dtype
        self.random_state = random_state
        self.verbose = verbose

    # ------------------------------------------------------------ sklearn API
    _PARAM_NAMES = (
        "rank",
        "max_order",
        "shared_gene_factors",
        "signed_weights",
        "fit_intercept",
        "loss",
        "l2",
        "l2_gene",
        "l2_orders",
        "optimizer",
        "lr",
        "max_epochs",
        "batch_size",
        "tol",
        "patience",
        "init",
        "init_scale",
        "n_init",
        "estimation",
        "gene_basis",
        "refit_main_effects",
        "n_init_stage2",
        "feature_rank",
        "feature_l2",
        "missing_features",
        "esp_method",
        "lbfgs_max_iter",
        "device",
        "dtype",
        "random_state",
        "verbose",
    )

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Constructor parameters as a dict (scikit-learn convention)."""
        return {name: getattr(self, name) for name in self._PARAM_NAMES}

    def set_params(self, **params: Any) -> PerturbTensor:
        """Set constructor parameters; returns ``self``."""
        for name, value in params.items():
            if name not in self._PARAM_NAMES:
                raise ValueError(f"invalid parameter {name!r} for PerturbTensor")
            setattr(self, name, value)
        return self

    def __repr__(self) -> str:
        defaults = PerturbTensor().get_params()
        changed = {k: v for k, v in self.get_params().items() if v != defaults[k]}
        args = ", ".join(f"{k}={v!r}" for k, v in changed.items())
        return f"PerturbTensor({args})"

    # ------------------------------------------------------------- validation
    def _resolve_ranks(self) -> dict[int, int]:
        max_order = self.max_order
        if not isinstance(max_order, (int, np.integer)) or max_order < 1:
            raise ValueError(f"max_order must be a positive integer, got {max_order!r}")
        if isinstance(self.rank, (int, np.integer)):
            ranks = [int(self.rank)] * max_order
        else:
            ranks = [int(r) for r in self.rank]
            if len(ranks) != max_order:
                raise ValueError("rank sequence must have one entry per order (max_order)")
            if self.shared_gene_factors and len(set(ranks)) != 1:
                raise ValueError(
                    "per-order ranks require shared_gene_factors=False "
                    "(shared gene factors have a single rank)"
                )
        if any(r < 1 for r in ranks):
            raise ValueError("rank must be >= 1")
        return {k + 1: r for k, r in enumerate(ranks)}

    def _resolve_l2(self) -> tuple[float, dict[int, float]]:
        base = float(self.l2)
        gene = base if self.l2_gene is None else float(self.l2_gene)
        orders = {k: base for k in range(1, self.max_order + 1)}
        if self.l2_orders is not None:
            if isinstance(self.l2_orders, Mapping):
                items = self.l2_orders.items()
            else:
                items = ((k + 1, v) for k, v in enumerate(self.l2_orders))
            for k, v in items:
                k = int(k)
                if k not in orders:
                    raise ValueError(
                        f"l2_orders refers to order {k}, but max_order={self.max_order}"
                    )
                orders[k] = float(v)
        if gene < 0 or any(v < 0 for v in orders.values()):
            raise ValueError("L2 penalties must be non-negative")
        return gene, orders

    def _resolve_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def _resolve_dtype(self) -> torch.dtype:
        try:
            return _DTYPES[self.dtype]
        except KeyError:
            raise ValueError(f"dtype must be one of {sorted(_DTYPES)}") from None

    def _check_fitted(self) -> FactorModule:
        module = getattr(self, "module_", None)
        if module is None:
            raise NotFittedError("this PerturbTensor instance is not fitted yet; call fit() first")
        return module

    # -------------------------------------------------------------------- fit
    def fit(
        self,
        X,
        Y,
        sample_weight=None,
        perturbation_names: Sequence[str] | None = None,
        gene_names: Sequence[str] | None = None,
        perturbation_features=None,
        feature_names: Sequence[str] | None = None,
    ) -> PerturbTensor:
        """Fit the model.

        Parameters
        ----------
        X : array-like or sparse matrix of shape ``(N, P)``
            Binary multi-hot perturbation design.  All-zero rows are controls.
            Single, double and higher-order perturbed cells are simply stacked.
        Y : array-like or sparse matrix of shape ``(N, G)``
            Expression matrix (normalised / log-transformed for the Gaussian
            loss).  Sparse input is densified.
        sample_weight : array-like of shape ``(N,)``, optional
            Non-negative weights, e.g. cell counts when the rows are
            pseudo-bulk profiles (see :func:`perturbtensor.pseudobulk`).
        perturbation_names, gene_names : sequence of str, optional
            Labels stored on the model; perturbation names can then be used
            instead of integer indices in the effect accessors.
        perturbation_features : array-like, sparse or DataFrame ``(n_rows, Q)``, optional
            External features of the perturbations (any source: regulatory
            weights, embeddings, annotations).  The pairwise perturbation
            factors are then restricted to ``W_2 = H B`` with ``H`` the leading
            ``feature_rank`` left singular vectors of this matrix (fixed) and
            ``B`` learned.  The matrix is used as given (no centring or
            scaling).  ``None`` (default) fits the unrestricted model.
        feature_names : sequence of str, optional
            Row labels of ``perturbation_features`` (default: the index of a
            ``DataFrame``).  Rows are then matched to ``perturbation_names``
            by name and rows of other genes are ignored; without labels the
            rows must be in the order of the columns of ``X``.
        """
        ranks = self._resolve_ranks()
        l2_gene, l2_orders = self._resolve_l2()
        device = self._resolve_device()
        dtype = self._resolve_dtype()
        loss = get_loss(self.loss)
        if self.optimizer not in _OPTIMIZERS:
            raise ValueError(f"optimizer must be one of {_OPTIMIZERS}, got {self.optimizer!r}")
        if self.esp_method not in ESP_METHODS:
            raise ValueError(f"esp_method must be one of {ESP_METHODS}")
        if self.max_epochs < 1:
            raise ValueError("max_epochs must be >= 1")
        if self.n_init < 1:
            raise ValueError("n_init must be >= 1")

        csr = as_csr_design(X)
        Y_np = _as_dense_2d(Y, "Y")
        n, p = csr.shape
        if Y_np.shape[0] != n:
            raise ValueError(f"X has {n} rows but Y has {Y_np.shape[0]}")
        if not np.all(np.isfinite(Y_np)):
            raise ValueError("Y contains NaN or infinite values")
        g = Y_np.shape[1]
        weights = _check_weights(sample_weight, n)
        perturbation_names = _check_names(perturbation_names, p, "perturbation_names")
        gene_names = _check_names(gene_names, g, "gene_names")

        batch_size = self.batch_size
        if batch_size is not None:
            if batch_size < 1:
                raise ValueError("batch_size must be >= 1")
            if batch_size >= n:
                batch_size = None
        optimizer = self.optimizer
        if optimizer == "auto":
            optimizer = "lbfgs" if batch_size is None else "adam"
        if batch_size is not None and optimizer == "lbfgs":
            raise ValueError("optimizer='lbfgs' is full-batch; use batch_size=None or 'adam'")
        if self.estimation not in _ESTIMATIONS:
            raise ValueError(f"estimation must be one of {_ESTIMATIONS}, got {self.estimation!r}")
        two_stage = self.estimation != "joint"
        if two_stage:
            if self.gene_basis not in ("subspace", "fixed"):
                raise ValueError("gene_basis must be 'subspace' or 'fixed'")
            if self.n_init_stage2 < 1:
                raise ValueError("n_init_stage2 must be >= 1")
            if (self.max_order != 2 or not self.shared_gene_factors or loss.name != "gaussian"
                    or optimizer != "lbfgs"):
                raise ValueError(
                    "two-stage estimation requires max_order=2, shared_gene_factors=True, "
                    "loss='gaussian' and full-batch L-BFGS"
                )

        features = None
        if perturbation_features is None:
            if feature_names is not None:
                raise ValueError("feature_names was given without perturbation_features")
        else:
            if self.max_order < 2:
                raise ValueError("perturbation_features needs max_order >= 2")
            features = feature_basis(
                perturbation_features, p, perturbation_names, feature_names,
                rank=self.feature_rank, missing=self.missing_features,
            )
            if self.feature_l2 is not None:
                if float(self.feature_l2) < 0:
                    raise ValueError("L2 penalties must be non-negative")
                l2_orders[2] = float(self.feature_l2)
        pert_basis = None if features is None else {2: features.basis}

        max_cells_order = int(np.diff(csr.indptr).max()) if n else 0
        if max_cells_order < self.max_order:
            warnings.warn(
                f"max_order={self.max_order} but no cell carries more than "
                f"{max_cells_order} perturbation(s); interaction orders above "
                f"{max_cells_order} are not informed by the data and will shrink to zero.",
                UserWarning,
                stacklevel=2,
            )

        generator = torch.Generator(device="cpu")
        if self.random_state is not None:
            generator.manual_seed(int(self.random_state))
        else:
            generator.seed()

        data = _TrainingData(
            csr=csr,
            Y=Y_np,
            weights=weights,
            idx=torch.from_numpy(padded_indices(csr)).to(device),
            y=torch.as_tensor(Y_np, dtype=dtype).to(device),
            w=None if weights is None else torch.as_tensor(weights, dtype=dtype).to(device),
        )
        best = None
        restart_objectives = []
        if two_stage:
            best, restart_objectives = self._fit_two_stage(
                data, ranks, loss, l2_gene, l2_orders, generator, dtype, device, pert_basis
            )
        for restart in range(0 if two_stage else int(self.n_init)):
            module = FactorModule(
                n_genes=g,
                n_perturbations=p,
                ranks=ranks,
                shared_gene_factors=self.shared_gene_factors,
                signed_weights=self.signed_weights,
                fit_intercept=self.fit_intercept,
                esp_method=self.esp_method,
                dtype=dtype,
                pert_basis=pert_basis,
            )
            initialize_factors(
                module, csr, Y_np, weights, init=self.init, init_scale=self.init_scale,
                generator=generator, rotate=restart > 0,
            )
            module.to(device)
            try:
                final, history, epoch, converged = self._optimize(
                    module, data, loss, l2_gene, l2_orders, optimizer, batch_size, generator
                )
            except FloatingPointError as err:
                # A diverged restart must not discard the others.
                failure = err
                restart_objectives.append(float("inf"))
                warnings.warn(
                    f"restart {restart + 1}/{self.n_init} diverged and is ignored ({err})",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            restart_objectives.append(final)
            if self.verbose and self.n_init > 1:
                print(f"[PerturbTensor] init {restart + 1}/{self.n_init}  objective {final:.6g}")
            if best is None or final < best[0]:
                best = (final, module, history, epoch, converged)
        if best is None:
            raise FloatingPointError(f"all {self.n_init} restarts diverged: {failure}")
        final, module, history, epoch, converged = best
        module.eval()
        self.module_ = module
        self.loss_ = loss
        self.history_ = history
        self.objective_ = final
        self.optimizer_ = optimizer
        self.restart_objectives_ = restart_objectives
        self.n_epochs_ = epoch
        self.converged_ = converged
        self.n_genes_ = g
        self.n_perturbations_ = p
        self.perturbation_names_ = perturbation_names
        self.gene_names_ = gene_names
        self._features = None if features is None else {
            "singular_values": features.singular_values,
            "numerical_rank": features.numerical_rank,
            "zero_rows": features.zero_rows,
            "missing": features.missing,
        }
        return self

    def _fit_two_stage(self, data, ranks, loss, l2_gene, l2_orders, generator, dtype, device,
                       pert_basis=None):
        """Stages 1-2 (see :mod:`perturbtensor._two_stage`) and the optional joint refinement."""
        seed = int(torch.randint(0, 2**31 - 1, (1,), generator=generator))
        est = two_stage_estimate(
            data.csr, data.Y, data.weights, ranks[1], l2_gene, l2_orders[2],
            basis=self.gene_basis, refit_main=bool(self.refit_main_effects),
            fit_intercept=self.fit_intercept,
            n_init=int(self.n_init_stage2), seed=seed,
            pert_basis=None if pert_basis is None else pert_basis[2],
        )
        module = FactorModule(
            n_genes=data.Y.shape[1],
            n_perturbations=data.csr.shape[1],
            ranks=ranks,
            shared_gene_factors=True,
            signed_weights=self.signed_weights,
            fit_intercept=self.fit_intercept,
            esp_method=self.esp_method,
            dtype=dtype,
            pert_basis=pert_basis,
        )
        U, V, signs = est["U"], est["V"], est["weight"]
        if module.order_weight(2) is None:
            # No weights: flipping (u_r, v_r) together keeps the main effects.
            U, V = U * signs, V * signs
        with torch.no_grad():
            if self.fit_intercept:
                module.intercept.copy_(torch.as_tensor(est["intercept"], dtype=dtype))
            module.gene_factor(1).copy_(torch.as_tensor(U, dtype=dtype))
            module.pert_factor(1).copy_(torch.as_tensor(V, dtype=dtype))
            # est["W"] lies in the span of the basis, so nothing is lost here.
            module.set_pert_factor(2, torch.as_tensor(est["W"], dtype=dtype))
            if module.order_weight(2) is not None:
                module.order_weight(2).copy_(torch.as_tensor(signs, dtype=dtype))
        module.to(device)
        self.stage2_objective_ = est["objective"]

        def joint_objective() -> float:
            with torch.no_grad():
                per_sample = loss.per_sample(module(data.idx), data.y)
                term = (per_sample.mean() if data.w is None
                        else (data.w * per_sample).sum() / data.w.sum())
                return float(term + module.penalty(l2_gene, l2_orders))

        final = joint_objective()
        history: dict[str, list] = {
            "epoch": [], "loss": [], "data_loss": [], "penalty": [], "time": []
        }
        epoch, converged = 0, True
        if self.estimation == "two_stage_refine":
            state = {k: v.detach().clone() for k, v in module.state_dict().items()}
            try:
                final, history, epoch, converged = self._optimize(
                    module, data, loss, l2_gene, l2_orders, "lbfgs", None, generator
                )
            except FloatingPointError as err:
                module.load_state_dict(state)
                warnings.warn(
                    f"joint refinement diverged; keeping the stage-2 solution ({err})",
                    RuntimeWarning,
                    stacklevel=3,
                )
        if not np.isfinite(final):
            raise FloatingPointError("two-stage estimation produced a non-finite objective")
        return (final, module, history, epoch, converged), est["objectives"]

    def _optimize(
        self,
        module: FactorModule,
        data: _TrainingData,
        loss: Loss,
        l2_gene: float,
        l2_orders: dict[int, float],
        optimizer: str,
        batch_size: int | None,
        generator: torch.Generator,
    ) -> tuple[float, dict[str, list], int, bool]:
        """Run one optimisation from the current state of ``module``."""
        idx, y, w = data.idx, data.y, data.w
        n = idx.shape[0]
        device = idx.device

        def objective(rows: torch.Tensor | None = None):
            if rows is None:
                eta, yy, ww = module(idx), y, w
            else:
                eta, yy = module(idx[rows]), y[rows]
                ww = None if w is None else w[rows]
            per_sample = loss.per_sample(eta, yy)
            data_term = per_sample.mean() if ww is None else (ww * per_sample).sum() / ww.sum()
            return data_term, module.penalty(l2_gene, l2_orders)

        history: dict[str, list] = {
            "epoch": [], "loss": [], "data_loss": [], "penalty": [], "time": []
        }
        params = [q for q in module.parameters() if q.requires_grad]
        if optimizer == "adam":
            opt = torch.optim.Adam(params, lr=0.01 if self.lr is None else self.lr)
        else:
            opt = torch.optim.LBFGS(
                params,
                lr=1.0 if self.lr is None else self.lr,
                max_iter=int(self.lbfgs_max_iter),
                history_size=20,
                tolerance_grad=0.0,
                tolerance_change=0.0,
                line_search_fn="strong_wolfe",
            )

        first: dict[str, float] = {}

        def closure():
            opt.zero_grad()
            data_term, pen = objective()
            total = data_term + pen
            total.backward()
            if not first:
                first["data"], first["pen"] = data_term.item(), pen.item()
            return total

        start = time.perf_counter()
        prev = None
        calm = 0
        converged = False
        epoch = 0
        for epoch in range(1, self.max_epochs + 1):
            if optimizer == "lbfgs":
                first.clear()
                opt.step(closure)
                data_val, pen_val = first["data"], first["pen"]
            elif batch_size is None:
                opt.zero_grad()
                data_term, pen = objective()
                (data_term + pen).backward()
                opt.step()
                data_val, pen_val = data_term.item(), pen.item()
            else:
                perm = torch.randperm(n, generator=generator).to(device)
                data_sum = pen_sum = weight_sum = 0.0
                for lo in range(0, n, batch_size):
                    rows = perm[lo : lo + batch_size]
                    opt.zero_grad()
                    data_term, pen = objective(rows)
                    (data_term + pen).backward()
                    opt.step()
                    bw = float(rows.numel()) if w is None else float(w[rows].sum())
                    data_sum += data_term.item() * bw
                    pen_sum += pen.item() * bw
                    weight_sum += bw
                data_val, pen_val = data_sum / weight_sum, pen_sum / weight_sum

            cur = data_val + pen_val
            history["epoch"].append(epoch)
            history["loss"].append(cur)
            history["data_loss"].append(data_val)
            history["penalty"].append(pen_val)
            history["time"].append(time.perf_counter() - start)
            if self.verbose and (epoch == 1 or epoch % int(self.verbose) == 0):
                print(f"[PerturbTensor] epoch {epoch:5d}  loss {cur:.6g}  data {data_val:.6g}")
            if not np.isfinite(cur):
                raise FloatingPointError(
                    f"objective became non-finite at epoch {epoch}; "
                    "try a smaller lr, a larger l2 or a smaller init_scale"
                )
            if prev is not None:
                if abs(prev - cur) <= self.tol * max(abs(prev), abs(cur), 1e-30):
                    calm += 1
                else:
                    calm = 0
                if calm >= self.patience:
                    converged = True
                    break
            prev = cur

        with torch.no_grad():
            data_term, pen = objective()
            final = float(data_term + pen)
        if not np.isfinite(final):
            raise FloatingPointError("objective is non-finite at the end of optimisation")
        return final, history, epoch, converged

    # ---------------------------------------------------------------- predict
    def _index_tensor(self, X, module: FactorModule) -> torch.Tensor:
        idx = padded_indices(X, n_perturbations=module.n_perturbations)
        return torch.from_numpy(idx)

    @torch.no_grad()
    def _run(self, X, fn) -> list:
        module = self._check_fitted()
        device = next(module.parameters()).device
        idx = self._index_tensor(X, module)
        outs = []
        for lo in range(0, max(idx.shape[0], 1), _PREDICT_CHUNK):
            outs.append(fn(module, idx[lo : lo + _PREDICT_CHUNK].to(device)))
        return outs

    def predict(self, X) -> np.ndarray:
        """Predicted expression for each row of the design ``X``; shape ``(N, G)``."""
        loss = self.loss_ if hasattr(self, "loss_") else get_loss(self.loss)
        outs = self._run(X, lambda m, i: loss.mean(m(i)).cpu().numpy())
        return np.concatenate(outs, axis=0)

    def predict_components(self, X) -> dict[Any, np.ndarray]:
        """Decompose the linear predictor by interaction order.

        Returns ``{"intercept": (G,), 1: (N, G), 2: (N, G), ...}``.  The
        order-``k`` entry is the sum of the order-``k`` coefficients over all
        ``k``-subsets of the perturbations in each cell, so the entries add up
        to :meth:`predict` (for the Gaussian loss).
        """
        module = self._check_fitted()
        outs = self._run(X, lambda m, i: {k: v.cpu().numpy() for k, v in m.components(i).items()})
        result: dict[Any, np.ndarray] = {"intercept": self.intercept_}
        for k in module.orders:
            result[k] = np.concatenate([o[k] for o in outs], axis=0)
        return result

    def score(self, X, Y, sample_weight=None) -> float:
        """Pooled coefficient of determination over all genes.

        ``1 - SSE / SST`` where SST uses each gene's (weighted) mean; equivalent
        to the variance-weighted average of per-gene :math:`R^2`.
        """
        Y_np = _as_dense_2d(Y, "Y").astype(np.float64)
        pred = self.predict(X).astype(np.float64)
        if pred.shape != Y_np.shape:
            raise ValueError(f"Y has shape {Y_np.shape}, expected {pred.shape}")
        w = _check_weights(sample_weight, Y_np.shape[0])
        w = np.ones(Y_np.shape[0]) if w is None else w
        mean = (w[:, None] * Y_np).sum(axis=0) / w.sum()
        sse = float((w[:, None] * (Y_np - pred) ** 2).sum())
        sst = float((w[:, None] * (Y_np - mean) ** 2).sum())
        return 1.0 - sse / sst if sst > 0 else float("nan")

    # ---------------------------------------------------------------- effects
    @property
    def intercept_(self) -> np.ndarray:
        return self._check_fitted().intercept.detach().cpu().numpy().copy()

    # ---------------------------------------------------------------- features
    @property
    def feature_basis_(self) -> np.ndarray | None:
        basis = self._check_fitted().pert_basis(2)
        return None if basis is None else basis.detach().cpu().numpy().copy()

    @property
    def feature_coefficients_(self) -> np.ndarray | None:
        module = self._check_fitted()
        if module.pert_basis(2) is None:
            return None
        return module.pert_parameter(2).detach().cpu().numpy().copy()

    def _feature_info(self, key):
        self._check_fitted()
        info = getattr(self, "_features", None)
        return None if info is None else info[key]

    @property
    def feature_singular_values_(self) -> np.ndarray | None:
        return self._feature_info("singular_values")

    @property
    def feature_numerical_rank_(self) -> int | None:
        return self._feature_info("numerical_rank")

    @property
    def feature_zero_rows_(self) -> np.ndarray | None:
        return self._feature_info("zero_rows")

    def get_feature_factors(self) -> dict[str, Any] | None:
        """Everything about the feature-restricted pairwise factors, or ``None``.

        Returns a dict with ``"basis"`` (``H``, ``P x d``), ``"singular_values"``
        (all of them; the first ``d`` belong to ``H``), ``"numerical_rank"``,
        ``"coefficients"`` (``B``, ``d x R``), ``"perturbation"`` (the
        reconstructed ``W_2 = H B``, ``P x R``), ``"zero_rows"`` and
        ``"missing"`` (boolean masks over the perturbations).
        """
        module = self._check_fitted()
        if module.pert_basis(2) is None:
            return None
        info = self._features
        return {
            "basis": self.feature_basis_,
            "singular_values": np.array(info["singular_values"], copy=True),
            "numerical_rank": int(info["numerical_rank"]),
            "coefficients": self.feature_coefficients_,
            "perturbation": module.pert_factor(2).detach().cpu().numpy().copy(),
            "zero_rows": np.array(info["zero_rows"], copy=True),
            "missing": np.array(info["missing"], copy=True),
        }

    def _resolve_perturbation(self, item) -> int:
        module = self._check_fitted()
        if isinstance(item, str):
            names = self.perturbation_names_
            if names is None:
                raise ValueError(
                    "perturbation names were not provided to fit(); use integer indices"
                )
            try:
                return names.index(item)
            except ValueError:
                raise KeyError(f"unknown perturbation {item!r}") from None
        index = int(item)
        if not 0 <= index < module.n_perturbations:
            raise IndexError(
                f"perturbation index {index} out of range for "
                f"{module.n_perturbations} perturbations"
            )
        return index

    def _resolve_combos(self, combos) -> tuple[list[tuple[int, ...]], bool]:
        module = self._check_fitted()
        single = _is_single_combo(combos)
        raw = [combos] if single else list(combos)
        resolved = []
        for combo in raw:
            if isinstance(combo, (str, int, np.integer)):
                combo = (combo,)
            idx = tuple(self._resolve_perturbation(i) for i in combo)
            resolved.append(_normalize_combo(idx, module.n_perturbations))
        return resolved, single

    def main_effects(self, perturbations=None) -> np.ndarray:
        """Main-effect coefficients ``A = U V^T``.

        Returns an array of shape ``(G, P)`` or ``(G, len(perturbations))``
        when a subset (indices or names) is requested.
        """
        module = self._check_fitted()
        with torch.no_grad():
            v = module.pert_factor(1)
            if perturbations is not None:
                cols = [self._resolve_perturbation(i) for i in _as_list(perturbations)]
                v = v[torch.as_tensor(cols, dtype=torch.long, device=v.device)]
            return (module.gene_factor(1) @ v.T).cpu().numpy()

    def interaction_effect(self, combos) -> np.ndarray:
        """Pure interaction coefficient(s) for specific perturbation combinations.

        For a combination ``(i1, ..., ik)`` this is the single coefficient
        vector ``T_k[:, i1, ..., ik]``, i.e. the part of the joint effect that
        cannot be explained by any lower-order term.  The order is the length of
        the combination (a length-1 combination returns its main effect).

        Parameters
        ----------
        combos : tuple or list of tuples
            Perturbation indices or names, e.g. ``(0, 3)`` or
            ``[("KLF1", "GATA1"), ("KLF1", "TAL1")]``.

        Returns
        -------
        ndarray of shape ``(G,)`` for a single combination, else ``(n_combos, G)``.
        """
        module = self._check_fitted()
        resolved, single = self._resolve_combos(combos)
        rows = []
        with torch.no_grad():
            for combo in resolved:
                k = len(combo)
                if k == 0:
                    raise ValueError("an interaction needs at least one perturbation")
                if k > module.max_order:
                    raise ValueError(
                        f"combination {combo} has order {k} but the model has "
                        f"max_order={module.max_order}"
                    )
                w = module.pert_factor(k)
                sel = w[torch.as_tensor(combo, dtype=torch.long, device=w.device)]
                phi = sel.prod(dim=0)
                lam = module.order_weight(k)
                if lam is not None:
                    phi = phi * lam
                rows.append((module.gene_factor(k) @ phi).cpu().numpy())
        out = np.stack(rows, axis=0)
        return out[0] if single else out

    def nonadditive_effect(self, combos) -> np.ndarray:
        """Total deviation from additivity for cells carrying each combination.

        Sum of all interaction terms of order >= 2 among the perturbations of
        the combination, i.e. ``predict(combo) - mu - sum of main effects``.
        For a triple this includes the three pairwise terms and the three-way
        term.  Same return shape convention as :meth:`interaction_effect`.
        """
        module = self._check_fitted()
        resolved, single = self._resolve_combos(combos)
        comps = self.predict_components(combos_to_design(resolved, module.n_perturbations))
        out = np.zeros((len(resolved), module.n_genes), dtype=comps[1].dtype)
        for k in module.orders[1:]:
            out += comps[k]
        return out[0] if single else out

    def coefficient_tensor(self, order: int, max_elements: int = 10_000_000) -> np.ndarray:
        """Explicit coefficient tensor ``(G, P, ..., P)`` of one order.

        Intended for inspection of small models only.  The size grows as
        ``G * P**order`` and a ``MemoryError`` is raised above
        ``max_elements`` entries.  Entries with a repeated perturbation index
        are zero.
        """
        module = self._check_fitted()
        if order not in module.orders:
            raise ValueError(f"order must be in {module.orders}")
        size = module.n_genes * module.n_perturbations**order
        if size > max_elements:
            raise MemoryError(
                f"the order-{order} coefficient tensor has {size:,} entries "
                f"(> max_elements={max_elements:,}); use interaction_effect() for "
                "specific combinations instead"
            )
        with torch.no_grad():
            tensor = _dense_coefficient_tensor(
                module.gene_factor(order), module.pert_factor(order), order,
                weight=module.order_weight(order),
            )
        return tensor.cpu().numpy()

    def get_factors(self) -> dict[str, Any]:
        """Latent factors as NumPy arrays.

        Returns
        -------
        dict with keys

        ``"intercept"``
            ``(G,)`` baseline expression.
        ``"gene"``
            ``{order: (G, R)}`` gene factors.  With shared gene factors every
            order maps to the same matrix ``U``.
        ``"perturbation"``
            ``{order: (P, R)}``; order 1 is ``V``, order ``k >= 2`` is ``W_k``
            (with perturbation features ``W_2`` is the product ``H B``; see
            :meth:`get_feature_factors` for ``H`` and ``B``).
        ``"weight"``
            ``{order: (R,)}`` signed component weights ``lambda_k`` (all ones
            for odd orders and when ``signed_weights=False``).
        ``"shared_gene_factors"``
            bool.

        Factors are only identified up to sign/scale/permutation of the
        components; compare models through reconstructed effects, not through
        raw factors.
        """
        module = self._check_fitted()

        def to_np(t):
            return t.detach().cpu().numpy().copy()

        return {
            "intercept": self.intercept_,
            "gene": {k: to_np(module.gene_factor(k)) for k in module.orders},
            "perturbation": {k: to_np(module.pert_factor(k)) for k in module.orders},
            "weight": {
                k: (
                    np.ones(module.ranks[k], dtype=self.intercept_.dtype)
                    if module.order_weight(k) is None
                    else to_np(module.order_weight(k))
                )
                for k in module.orders
            },
            "shared_gene_factors": module.shared_gene_factors,
        }

    # -------------------------------------------------------------------- I/O
    def save(self, path) -> None:
        """Save hyper-parameters, fitted factors and training history to ``path``."""
        module = self._check_fitted()
        params = self.get_params()
        if isinstance(params["loss"], Loss):
            params["loss"] = params["loss"].name
        if params["rank"] is not None and not isinstance(params["rank"], (int, np.integer)):
            params["rank"] = [int(r) for r in params["rank"]]
        else:
            params["rank"] = int(params["rank"])
        if params["l2_orders"] is not None:
            if isinstance(params["l2_orders"], Mapping):
                params["l2_orders"] = {int(k): float(v) for k, v in params["l2_orders"].items()}
            else:
                params["l2_orders"] = [float(v) for v in params["l2_orders"]]
        payload = {
            "format_version": _FORMAT_VERSION,
            "package_version": __version__,
            "params": params,
            "ranks": dict(module.ranks),
            "state_dict": {k: v.detach().cpu() for k, v in module.state_dict().items()},
            "fitted": {
                "history": self.history_,
                "objective": self.objective_,
                "restart_objectives": self.restart_objectives_,
                "stage2_objective": getattr(self, "stage2_objective_", None),
                "n_epochs": self.n_epochs_,
                "converged": self.converged_,
                "n_genes": self.n_genes_,
                "n_perturbations": self.n_perturbations_,
                "perturbation_names": self.perturbation_names_,
                "gene_names": self.gene_names_,
            },
        }
        info = getattr(self, "_features", None)
        if info is not None:
            payload["features"] = {
                "singular_values": torch.as_tensor(np.asarray(info["singular_values"])),
                "numerical_rank": int(info["numerical_rank"]),
                "zero_rows": torch.as_tensor(np.asarray(info["zero_rows"])),
                "missing": torch.as_tensor(np.asarray(info["missing"])),
            }
        torch.save(payload, path)

    @classmethod
    def load(cls, path, device: str | None = None) -> PerturbTensor:
        """Load a model written by :meth:`save`.

        ``device`` overrides the device stored in the file (useful to load a
        GPU-trained model on a CPU-only machine).
        """
        payload = torch.load(path, map_location="cpu", weights_only=True)
        version = payload.get("format_version")
        if version not in (1, 2, _FORMAT_VERSION):
            raise ValueError(f"unsupported model file format {version!r}")
        params = dict(payload["params"])
        if version == 1:  # written before signed weights existed
            params["signed_weights"] = False
        model = cls(**params)
        if device is not None:
            model.device = device
        fitted = payload["fitted"]
        state = payload["state_dict"]
        dtype = state["pert.1"].dtype
        module = FactorModule(
            n_genes=fitted["n_genes"],
            n_perturbations=fitted["n_perturbations"],
            ranks=payload["ranks"],
            shared_gene_factors=model.shared_gene_factors,
            signed_weights=model.signed_weights,
            fit_intercept=model.fit_intercept,
            esp_method=model.esp_method,
            dtype=dtype,
            pert_basis={
                int(k[len("basis_"):]): v for k, v in state.items() if k.startswith("basis_")
            },
        )
        module.load_state_dict(state)
        module.to(model._resolve_device()).eval()
        model.module_ = module
        model.loss_ = get_loss(model.loss)
        model.history_ = fitted["history"]
        model.objective_ = fitted["objective"]
        model.restart_objectives_ = fitted["restart_objectives"]
        if fitted.get("stage2_objective") is not None:
            model.stage2_objective_ = fitted["stage2_objective"]
        model.n_epochs_ = fitted["n_epochs"]
        model.converged_ = fitted["converged"]
        model.n_genes_ = fitted["n_genes"]
        model.n_perturbations_ = fitted["n_perturbations"]
        model.perturbation_names_ = fitted["perturbation_names"]
        model.gene_names_ = fitted["gene_names"]
        info = payload.get("features")
        model._features = None if info is None else {
            "singular_values": info["singular_values"].numpy(),
            "numerical_rank": int(info["numerical_rank"]),
            "zero_rows": info["zero_rows"].numpy(),
            "missing": info["missing"].numpy(),
        }
        return model


# ------------------------------------------------------------------- helpers
def _as_dense_2d(Y, name: str) -> np.ndarray:
    if sp.issparse(Y):
        Y = Y.toarray()
    elif hasattr(Y, "detach"):
        Y = Y.detach().cpu().numpy()
    Y = np.asarray(Y)
    if Y.ndim != 2:
        raise ValueError(f"{name} must be 2-dimensional, got ndim={Y.ndim}")
    if Y.dtype.kind not in "fiub":
        raise ValueError(f"{name} must be numeric")
    return Y


def _check_weights(sample_weight, n: int) -> np.ndarray | None:
    if sample_weight is None:
        return None
    w = np.asarray(sample_weight, dtype=np.float64)
    if w.shape != (n,):
        raise ValueError(f"sample_weight must have shape ({n},), got {w.shape}")
    if not np.all(np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("sample_weight must be finite, non-negative and not all zero")
    return w


def _check_names(names, size: int, label: str) -> list[str] | None:
    if names is None:
        return None
    names = [str(x) for x in names]
    if len(names) != size:
        raise ValueError(f"{label} has {len(names)} entries, expected {size}")
    if len(set(names)) != len(names):
        raise ValueError(f"{label} must be unique")
    return names


def _as_list(x) -> list:
    if isinstance(x, (str, int, np.integer)):
        return [x]
    return list(x)


def _is_single_combo(combos) -> bool:
    """True if ``combos`` is one combination rather than a collection of them."""
    if isinstance(combos, (str, int, np.integer)):
        return True
    combos = list(combos)
    return all(isinstance(c, (str, int, np.integer)) for c in combos) and len(combos) > 0
