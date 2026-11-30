"""Factor initialisation."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch

from .factors import FactorModule

__all__ = ["estimate_additive_effects", "initialize_factors"]


def estimate_additive_effects(
    X: sp.csr_matrix,
    Y: np.ndarray,
    sample_weight: np.ndarray | None = None,
    fit_intercept: bool = True,
    ridge: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares estimate of the intercept and the main-effect matrix.

    Fits ``Y ~ mu + X A^T`` on control and single-perturbation cells.  With
    balanced data this is simply "mean of the perturbed cells minus mean of the
    controls".  If some perturbation never occurs alone, all cells are used
    instead (an additive approximation that ignores interactions).

    Returns ``(mu, A)`` with shapes ``(G,)`` and ``(G, P)``.  Perturbations
    that never occur get a zero column.
    """
    n, p = X.shape
    nnz = np.diff(X.indptr)
    w = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)

    seen = np.asarray(X.sum(axis=0)).ravel() > 0
    low = nnz <= 1
    seen_alone = np.asarray(X[low].sum(axis=0)).ravel() > 0
    rows = low if np.array_equal(seen, seen_alone) else np.ones(n, dtype=bool)

    Xr = X[rows].astype(np.float64)
    Yr = np.asarray(Y[rows], dtype=np.float64)
    wr = w[rows]
    if fit_intercept:
        D = sp.hstack([sp.csr_matrix(np.ones((Xr.shape[0], 1))), Xr], format="csr")
    else:
        D = Xr
    DW = D.multiply(wr[:, None]).tocsr()
    gram = np.asarray((DW.T @ D).todense())
    rhs = np.asarray(DW.T @ Yr)
    scale = max(float(np.trace(gram)) / max(gram.shape[0], 1), 1e-12)
    reg = np.full(gram.shape[0], ridge * scale)
    gram[np.diag_indices_from(gram)] += reg
    try:
        coef = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        coef = np.linalg.lstsq(gram, rhs, rcond=None)[0]
    if fit_intercept:
        mu, A = coef[0], coef[1:].T
    else:
        mu, A = np.zeros(Y.shape[1]), coef.T
    A = A * seen[None, :]
    return mu, A


def _default_intercept(X: sp.csr_matrix, Y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted mean of the control cells, or of all cells if there are none."""
    control = np.diff(X.indptr) == 0
    rows = control if control.any() else np.ones(X.shape[0], dtype=bool)
    wr = w[rows]
    return (wr[:, None] * np.asarray(Y[rows], dtype=np.float64)).sum(axis=0) / wr.sum()


@torch.no_grad()
def initialize_factors(
    module: FactorModule,
    X: sp.csr_matrix,
    Y: np.ndarray,
    sample_weight: np.ndarray | None,
    init: str,
    init_scale: float,
    generator: torch.Generator,
    rotate: bool = False,
) -> None:
    """Initialise ``module`` in place.

    ``init="svd"``
        The intercept and main-effect matrix ``A`` are estimated by least
        squares from single-perturbation data and ``A`` is factorised by a
        truncated SVD, ``U = U_A sqrt(S)``, ``V = V_A sqrt(S)``.  Interaction
        factors ``W_k`` are drawn from ``N(0, (init_scale * rms(V))^2)``.  If
        cells with exactly two perturbations exist, the sign of every pairwise
        interaction component and a spectral estimate of ``W_2`` are
        additionally derived from the pair residuals (see
        ``_pairwise_spectral_init``).  The sign goes into the weight
        ``lambda_2`` when the module has signed weights and into the gene
        program otherwise.  All other weights start at one, except that
        restarts (``rotate=True``) draw the weights of even orders >= 4, for
        which no data-driven sign is available, as random signs.
    ``init="random"``
        All factors are drawn from ``N(0, init_scale^2)``; the intercept is the
        mean of the control cells.

    With ``rotate=True`` (used for restarts) the SVD factors are multiplied by
    a random orthogonal matrix, ``U <- U Q``, ``V <- V Q``.  This leaves the
    main effects ``U V^T`` unchanged but changes which gene programs the
    components represent, which matters once interactions share them.

    Interaction factors are never initialised at zero: zero is a stationary
    point of the objective for every order >= 2.

    All random numbers come from ``generator`` (a CPU generator), so the
    initial state is identical across devices.
    """
    if init not in ("svd", "random"):
        raise ValueError(f"init must be 'svd' or 'random', got {init!r}")
    if init_scale <= 0:
        raise ValueError("init_scale must be positive")
    w = (
        np.ones(X.shape[0])
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64)
    )

    def randn(shape, std):
        return torch.randn(shape, generator=generator, dtype=torch.float64) * std

    def assign(param, value):
        param.copy_(torch.as_tensor(value).to(dtype=param.dtype, device=param.device))

    orders = module.orders
    if init == "random":
        if module.fit_intercept:
            assign(module.intercept, _default_intercept(X, Y, w))
        for u in module.gene.values():
            assign(u, randn(u.shape, init_scale))
        for k in orders:
            v = module.pert_parameter(k)  # coefficients B_k when the order has a basis
            assign(v, randn(v.shape, init_scale))
        return  # weights stay at one: the random gene factors already have random signs

    mu, A = estimate_additive_effects(X, Y, w, fit_intercept=module.fit_intercept)
    if module.fit_intercept:
        assign(module.intercept, mu)

    r1 = module.ranks[1]
    g, p = A.shape
    us, s, vt = np.linalg.svd(A, full_matrices=False)
    tol = s[0] * max(g, p) * np.finfo(np.float64).eps if s.size else 0.0
    r0 = min(r1, int((s > tol).sum()))
    root = np.sqrt(s[:r0])
    u1 = torch.zeros((g, r1), dtype=torch.float64)
    v1 = torch.zeros((p, r1), dtype=torch.float64)
    u1[:, :r0] = torch.from_numpy(us[:, :r0] * root)
    v1[:, :r0] = torch.from_numpy(vt[:r0].T * root)
    if rotate and r0 > 1:
        q, _ = torch.linalg.qr(randn((r0, r0), 1.0))
        u1[:, :r0] = u1[:, :r0] @ q
        v1[:, :r0] = v1[:, :r0] @ q
    u_scale = float(u1[:, :r0].pow(2).mean().sqrt()) if r0 else 1.0
    v_scale = float(v1[:, :r0].pow(2).mean().sqrt()) if r0 else 1.0
    if r0 < r1:  # rank larger than the SVD supports: fill with small noise
        u1[:, r0:] = randn((g, r1 - r0), init_scale * u_scale)
        v1[:, r0:] = randn((p, r1 - r0), init_scale * v_scale)

    # Gene factors of every order start from the main-effect programs.
    gene = {1: u1}
    for k in orders[1:]:
        if module.shared_gene_factors:
            gene[k] = u1
        elif module.ranks[k] == r1:
            gene[k] = u1.clone()  # free to diverge during optimisation
        else:
            gene[k] = randn((g, module.ranks[k]), u_scale)

    pert = {1: v1}
    for k in orders[1:]:
        pert[k] = randn((p, module.ranks[k]), init_scale * v_scale)

    weight = {}
    for k in orders[1:]:
        if module.order_weight(k) is not None:
            n_comp = module.ranks[k]
            random_sign = rotate and k % 2 == 0 and k > 2
            weight[k] = (_random_signs(n_comp, generator) if random_sign
                         else torch.ones(n_comp, dtype=torch.float64))

    if 2 in gene:
        # Pairwise interactions cannot absorb the sign of a gene program
        # (w_i * w_j is unchanged by w -> -w), so pick it from the data.
        signs, w2 = _pairwise_spectral_init(X, Y, w, mu, A, gene[2].numpy())
        if signs is not None:
            signs_t = torch.from_numpy(signs)
            if 2 in weight:
                weight[2] = signs_t
            elif module.shared_gene_factors:
                # Flipping (u_r, v_r) together leaves the main effects unchanged.
                u1 *= signs_t
                v1 *= signs_t
            else:
                gene[2] *= signs_t
            pert[2] = pert[2] + torch.from_numpy(w2)

    for k in orders:
        # With a feature basis the start is projected on it, B = H^T W.  The
        # projection of the Gaussian part is again Gaussian, so B is never zero.
        module.set_pert_factor(k, pert[k])
        if k == 1 or not module.shared_gene_factors:
            assign(module.gene_factor(k), gene[k])
        if k in weight:
            assign(module.order_weight(k), weight[k])


def _random_signs(n: int, generator: torch.Generator) -> torch.Tensor:
    draws = torch.rand(n, generator=generator, dtype=torch.float64)
    return torch.where(draws < 0.5, -1.0, 1.0).to(torch.float64)


def _pairwise_spectral_init(
    X: sp.csr_matrix,
    Y: np.ndarray,
    w: np.ndarray,
    mu: np.ndarray,
    A: np.ndarray,
    U: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Signs for the gene programs and a spectral start for ``W_2``.

    The mean residual of every observed pair ``(i, j)`` after removing the
    additive fit, ``d_ij = mean(Y_ij) - mu - A_i - A_j``, is expressed in the
    gene programs, ``d_ij ~ U c_ij``.  For program ``r`` the coefficients form
    a symmetric ``P x P`` matrix ``M_r`` (zero on the diagonal and for
    unobserved pairs) which the model approximates by ``w_r w_r^T``.  Only a
    positive eigen-direction can be represented, so if the dominant eigenvalue
    of ``M_r`` is negative the program's sign is flipped.  ``w_r`` starts at the
    leading eigenvector scaled by the square root of its eigenvalue.

    Returns ``(None, None)`` when there are no cells with exactly two
    perturbations.
    """
    i, j, mean, _ = _pair_means(X, Y, w)
    if i is None:
        return None, None
    p = X.shape[1]
    delta = mean - mu[None, :] - A[:, i].T - A[:, j].T  # (n_pairs, G)
    coef = np.linalg.lstsq(U, delta.T, rcond=None)[0].T  # (n_pairs, R)

    r = U.shape[1]
    signs = np.ones(r)
    w2 = np.zeros((p, r))
    for comp in range(r):
        m = np.zeros((p, p))
        m[i, j] = coef[:, comp]
        m[j, i] = coef[:, comp]
        evals, evecs = np.linalg.eigh(m)
        if -evals[0] > evals[-1]:
            signs[comp] = -1.0
            lam, vec = -evals[0], evecs[:, 0]
        else:
            lam, vec = evals[-1], evecs[:, -1]
        w2[:, comp] = np.sqrt(max(lam, 0.0)) * vec
    return signs, w2


def _pair_means(X: sp.csr_matrix, Y: np.ndarray, w: np.ndarray):
    """Weighted mean profile of every pair observed in rows with exactly two perturbations.

    Returns ``(i, j, mean, weight)`` with ``i < j`` (index arrays), ``mean`` of shape
    ``(n_pairs, G)`` and the total weight of each pair, or four ``None`` if there are
    no such rows.
    """
    nnz = np.diff(X.indptr)
    rows = np.flatnonzero(nnz == 2)
    if rows.size == 0:
        return None, None, None, None
    p = X.shape[1]
    pairs = np.sort(X.indices.reshape(-1)[
        (X.indptr[rows][:, None] + np.arange(2)[None, :]).reshape(-1)
    ].reshape(-1, 2), axis=1)
    code = pairs[:, 0] * p + pairs[:, 1]
    uniq, inverse = np.unique(code, return_inverse=True)
    wr = w[rows]
    weight = np.bincount(inverse, weights=wr, minlength=uniq.size)
    keep = weight > 0
    agg = sp.csr_matrix((wr, (inverse, np.arange(rows.size))), shape=(uniq.size, rows.size))
    mean = (agg @ np.asarray(Y[rows], dtype=np.float64))[keep] / weight[keep, None]
    return uniq[keep] // p, uniq[keep] % p, mean, weight[keep]
