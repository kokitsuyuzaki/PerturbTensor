"""Two-stage estimation of the pairwise model (``estimation="two_stage"``).

The model is unchanged::

    Y_c = mu + sum_{i in c} A[:, i] + T2[:, i, j]            (c = {i, j})
    A = U V^T,    T2[:, i, j] = U (lambda * W[i] * W[j])

Stage 1
    ``mu_ls`` and the full-rank main effects ``A_ls`` are estimated by least
    squares from controls and single perturbations.  The gene space is the
    span of the leading ``R`` left singular vectors of ``A_ls``, with
    orthonormal basis ``B`` (``G x K``, ``K <= R``).  The only regularisation
    is the rank truncation.
Stage 2
    The condition means (controls, singles, pairs) are centred by ``mu_ls``
    and projected on the basis, ``Z_c = B^T (mean(Y_c) - mu_ls)``.  With
    ``U = B M`` the model in these coordinates is::

        Z_c ~ m + sum_{i in c} C[:, i] + M (lambda * W[i] * W[j])

    ``refit_main=True`` (default): the latent intercept ``m`` and main effects
    ``C`` (``K x P``, unpenalised) are re-estimated together with the
    interaction factors.  They enter linearly, so they are eliminated exactly
    (variable projection): with the design ``D = [1, X]``, weights ``N`` and
    ``H = I - D (D^T N D)^+ D^T N``, the objective is::

        1/(2 n) || N^(1/2) H (Z - Phi M^T) ||_F^2 + penalty,
        Phi_c = lambda * W[i_c] * W[j_c]  (zero for controls and singles).

    Every ``K x P`` matrix ``C`` gives main effects ``B C`` of rank ``<= R``, so
    this is the joint model restricted to ``span(U) = span(B)``.

    ``refit_main=False``: ``m = 0`` and ``C = B^T A_ls`` are held fixed and only
    the pair residuals ``Z_c - C_i - C_j`` are fitted.  Errors of the stage-1
    main effects then propagate into the interaction estimate.

    ``basis="subspace"``: ``M`` (``K x R``) is free, ``lambda = 1``; penalty
    ``l2_gene/2 ||M||^2 + l2_pert/2 ||W||^2``.  Only the span of ``U`` is taken
    from stage 1, and ``V^T = pinv(M) C`` keeps the main effects.  Because ``M``
    acts on the shared ``U`` (hence on both orders), this is a
    reparametrisation of the shared model, not an order-specific mixing matrix.

    ``basis="fixed"``: ``M`` is fixed (identity for the SVD basis), ``W`` and
    ``lambda`` are free; penalty ``l2_pert/2 (||W||^2 + ||lambda||^2)``.  The SVD
    basis of the main effects is arbitrary up to rotation, whereas the
    interaction components are not, so this variant generally cannot represent
    the truth even when ``span(B)`` is exact.

    Projection.  For an orthonormal ``B`` and any coefficient vector ``q``,
    ``||D - B q||^2 = ||B^T D - q||^2 + ||(I - B B^T) D||^2``; the last term does
    not depend on the parameters, and ``||B M||_F = ||M||_F``.  The projected
    problem therefore has the same minimisers as the problem in gene space,
    with or without the L2 penalties.  For a gene matrix ``U0`` that is *not*
    orthonormal this is false with ``pinv(U0) D`` as the target (the metric
    ``U0^T U0`` appears); the thin QR decomposition ``U0 = B R_u`` is used
    instead and ``R_u`` takes the place of ``M``.

    The stage-2 penalty omits ``||V||^2`` (``V`` is a function of ``M`` and
    ``C``), so stage 2 is not exactly the joint objective on the subspace.

    The problem is small (``K`` numbers per condition) but non-convex, so it
    is solved from many starting points; the lowest objective wins.
Stage 3 (optional, done by the caller)
    Joint L-BFGS refinement of all factors from the stage-2 solution.

Rows with more than two perturbations are ignored in stages 1-2.

Feature basis.  With a fixed ``H`` (``P x d``, orthonormal columns) the
perturbation factors are ``W = H Bc`` and stage 2 optimises the coefficients
``Bc`` (``d x R``) instead of ``W``.  The objective is the same function of
``W``; its gradient follows from the chain rule, ``dF/dBc = H^T dF/dW``, and
``||W||_F = ||Bc||_F``.  Starting points are the usual ones projected on the
basis, ``Bc = H^T W``.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize

from ._init import estimate_additive_effects

__all__ = ["condition_means", "latent_objective", "fit_latent", "two_stage_estimate"]


def condition_means(X, Y, w):
    """Weighted means of the distinct conditions with at most two perturbations.

    Returns ``(combos, mean, weight)``: ``combos`` is an ``(n_cond, 2)`` integer
    array with ``-1`` for "no perturbation" (controls ``[-1, -1]``, singles
    ``[-1, i]``, pairs ``[i, j]`` with ``i < j``).
    """
    X = sp.csr_matrix(X)
    p = X.shape[1]
    nnz = np.diff(X.indptr)
    rows = np.flatnonzero((nnz <= 2) & (w > 0))
    combo = np.full((rows.size, 2), -1, dtype=np.int64)
    for size in (1, 2):
        sel = np.flatnonzero(nnz[rows] == size)
        idx = X.indices[X.indptr[rows[sel]][:, None] + np.arange(size)[None, :]]
        combo[sel, 2 - size:] = np.sort(idx, axis=1)
    code = (combo[:, 0] + 1) * (p + 1) + combo[:, 1] + 1
    uniq, inverse = np.unique(code, return_inverse=True)
    wr = np.asarray(w, dtype=np.float64)[rows]
    weight = np.bincount(inverse, weights=wr, minlength=uniq.size)
    agg = sp.csr_matrix((wr, (inverse, np.arange(rows.size))), shape=(uniq.size, rows.size))
    mean = (agg @ np.asarray(Y[rows], dtype=np.float64)) / weight[:, None]
    combos = np.stack([uniq // (p + 1) - 1, uniq % (p + 1) - 1], axis=1)
    return combos, mean, weight


def _unpack(theta, n_pert, rank, k, free_gene):
    pos = n_pert * rank
    W = theta[:pos].reshape(n_pert, rank)
    if free_gene:
        return W, theta[pos:].reshape(k, rank), None
    return W, None, theta[pos:]


def latent_objective(theta, Z, i, j, wt, denom, n_pert, rank, l2_gene, l2_pert, M_fixed=None,
                     H=None, incidence=None):
    """Stage-2 objective and gradient.

    ``theta`` is ``[W.ravel(), M.ravel()]`` when ``M_fixed`` is None (subspace
    mode, lambda = 1) and ``[W.ravel(), lambda]`` otherwise (fixed mode).

    Without ``H``: ``Z`` holds the targets of the pairs ``(i, j)`` and ``wt``
    their weights.  With ``H`` (``n_rows x n_pairs``, the pair columns of the
    projector that eliminates intercept and main effects): ``Z`` is the
    projected target of all rows and ``wt`` the weights of all rows.
    ``incidence`` optionally holds the two sparse ``P x n_pairs`` indicator
    matrices of ``i`` and ``j`` (a faster scatter-add).
    """
    k = Z.shape[1]
    free_gene = M_fixed is None
    W, M, lam = _unpack(theta, n_pert, rank, k, free_gene)
    if not free_gene:
        M = M_fixed
    prod = W[i] * W[j]
    phi = prod if lam is None else prod * lam
    fitted = phi @ M.T
    err = (fitted if H is None else H @ fitted) - Z
    werr = wt[:, None] * err / denom
    value = 0.5 * float((werr * err).sum()) + 0.5 * l2_pert * float((W * W).sum())
    back = werr if H is None else H.T @ werr  # d value / d fitted
    g_phi = back @ M  # (n_pairs, R)
    g_prod = g_phi if lam is None else g_phi * lam
    if incidence is None:
        gW = l2_pert * W
        np.add.at(gW, i, g_prod * W[j])
        np.add.at(gW, j, g_prod * W[i])
    else:
        gW = l2_pert * W + incidence[0] @ (g_prod * W[j]) + incidence[1] @ (g_prod * W[i])
    if free_gene:
        value += 0.5 * l2_gene * float((M * M).sum())
        tail = back.T @ phi + l2_gene * M
    else:
        value += 0.5 * l2_pert * float((lam * lam).sum())
        tail = (g_phi * prod).sum(axis=0) + l2_pert * lam
    return value, np.concatenate([gW.ravel(), tail.ravel()])


def latent_objective_basis(theta, basis, *args):
    """:func:`latent_objective` as a function of ``[Bc.ravel(), tail]`` with ``W = basis @ Bc``.

    ``args`` are the arguments of :func:`latent_objective` after ``theta``.
    """
    d = basis.shape[1]
    rank = args[6]
    pos = d * rank
    W = basis @ theta[:pos].reshape(d, rank)
    value, grad = latent_objective(np.concatenate([W.ravel(), theta[pos:]]), *args)
    n_w = W.size
    gB = basis.T @ grad[:n_w].reshape(W.shape)
    return value, np.concatenate([gB.ravel(), grad[n_w:]])


def _project_start(theta, basis, n_pert, rank, rng):
    """Starting point in coefficients: ``Bc = H^T W`` (never exactly zero)."""
    pos = n_pert * rank
    W = theta[:pos].reshape(n_pert, rank)
    Bc = basis.T @ W
    size = float(np.sqrt((W * W).mean()))
    weak = np.linalg.norm(Bc, axis=0) <= 1e-8 * max(size, 1e-300) * np.sqrt(n_pert)
    if weak.any():  # the start is orthogonal to the basis: zero is a stationary point
        Bc[:, weak] = max(size, 1e-3) * rng.standard_normal((basis.shape[1], int(weak.sum())))
    return np.concatenate([Bc.ravel(), theta[pos:]])


def _spectral(coef, i, j, n_pert):
    """Per-component sign and rank-one symmetric start: coef[:, r] ~ s_r w_i w_j."""
    rank = coef.shape[1]
    signs = np.ones(rank)
    W = np.zeros((n_pert, rank))
    for r in range(rank):
        m = np.zeros((n_pert, n_pert))
        m[i, j] = coef[:, r]
        m[j, i] = coef[:, r]
        evals, evecs = np.linalg.eigh(m)
        if -evals[0] > evals[-1]:
            signs[r] = -1.0
            val, vec = -evals[0], evecs[:, 0]
        else:
            val, vec = evals[-1], evecs[:, -1]
        W[:, r] = np.sqrt(max(val, 0.0)) * vec
    return signs, W


def _start(restart, Zp, i, j, n_pert, rank, M_fixed, rng):
    """Starting point of one restart (``Zp``: pair residuals in the basis).

    Restart 0 is the spectral start in the stage-1 basis.  Odd restarts use a
    random orthogonal change of basis followed by a perturbed spectral start
    (subspace mode) or a perturbed spectral start (fixed mode); the other
    restarts are random.
    """
    k = Zp.shape[1]
    scale = max(float(np.sqrt((Zp * Zp).mean())), 1e-12)
    free_gene = M_fixed is None
    if free_gene:
        M = np.eye(k, rank)
        if restart > 0:
            q, _ = np.linalg.qr(rng.standard_normal((rank, rank)))
            M = M @ q
            if rank > k:  # fill the null directions so that every component can move
                M = M + 0.1 * rng.standard_normal((k, rank))
    else:
        M = M_fixed
    if restart > 0 and restart % 2 == 0:
        amp = scale ** (1.0 / 3.0) if free_gene else np.sqrt(scale)
        W = amp * rng.standard_normal((n_pert, rank))
        signs = rng.choice([-1.0, 1.0], size=rank)
        if free_gene:
            M = amp * M * signs
    else:
        coef = np.linalg.lstsq(M, Zp.T, rcond=None)[0].T
        signs, W = _spectral(coef, i, j, n_pert)
        if restart > 0:
            W = W + 0.3 * float(np.sqrt((W * W).mean()) + 1e-12) * rng.standard_normal(W.shape)
        if free_gene:
            M = M * signs
    tail = M if free_gene else signs
    return np.concatenate([W.ravel(), np.asarray(tail, dtype=np.float64).ravel()])


def fit_latent(Z, i, j, wt, denom, n_pert, rank, l2_gene, l2_pert, M_fixed=None, H=None,
               Z_start=None, n_init=100, rng=None, max_iter=2000, start=None, pert_basis=None):
    """Solve stage 2 from ``n_init`` starting points (or from ``start`` only).

    ``Z_start`` (pair residuals, ``n_pairs x K``) is used to build the starting
    points; it defaults to ``Z`` (only valid without ``H``).

    ``pert_basis`` (``P x d``, orthonormal columns) restricts ``W`` to
    ``pert_basis @ Bc``; ``start`` is then still given in terms of ``W``.

    Returns a dict with ``W`` (P x R), ``M`` (K x R), ``weight`` (R,),
    ``objective`` (best) and ``objectives`` (one per start).
    """
    rng = np.random.default_rng() if rng is None else rng
    k = Z.shape[1]
    free_gene = M_fixed is None
    cols = np.arange(len(i))
    incidence = tuple(
        sp.csr_matrix((np.ones(len(i)), (idx, cols)), shape=(n_pert, len(i))) for idx in (i, j)
    )
    args = (Z, i, j, wt, denom, n_pert, rank, l2_gene, l2_pert, M_fixed, H, incidence)
    Zs = Z if Z_start is None else Z_start
    starts = [start] if start is not None else (
        _start(r, Zs, i, j, n_pert, rank, M_fixed, rng) for r in range(int(n_init))
    )
    best, objectives = None, []
    fun = latent_objective
    if pert_basis is not None:
        pert_basis = np.asarray(pert_basis, dtype=np.float64)
        fun, args = latent_objective_basis, (pert_basis, *args)
    for theta0 in starts:
        if pert_basis is not None:
            theta0 = _project_start(np.asarray(theta0, dtype=np.float64), pert_basis, n_pert,
                                    rank, rng)
        res = minimize(fun, theta0, args=args, jac=True, method="L-BFGS-B",
                       options=dict(maxiter=max_iter, maxfun=4 * max_iter, ftol=1e-12,
                                    gtol=1e-8))
        value = float(res.fun) if np.isfinite(res.fun) else float("inf")
        objectives.append(value)
        if best is None or value < best[0]:
            best = (value, res.x)
    x = best[1].copy()
    if pert_basis is not None:
        pos = pert_basis.shape[1] * rank
        x = np.concatenate([(pert_basis @ x[:pos].reshape(-1, rank)).ravel(), x[pos:]])
    W, M, lam = _unpack(x, n_pert, rank, k, free_gene)
    return dict(W=W, M=M_fixed if M is None else M, weight=np.ones(rank) if lam is None else lam,
                objective=best[0], objectives=objectives)


def two_stage_estimate(X, Y, sample_weight, rank, l2_gene, l2_pert, basis="subspace",
                       refit_main=True, fit_intercept=True, n_init=100, seed=None, gene=None,
                       start=None, pert_basis=None):
    """Stages 1 and 2.  Returns the factors of the shared pairwise model.

    ``gene`` (G x R) replaces the stage-1 gene matrix and ``start`` (a dict with
    ``U``, ``W``, ``weight``) replaces the starting points; both exist for
    oracle experiments and are not used by :class:`PerturbTensor`.
    ``pert_basis`` (``P x d``, orthonormal columns) restricts the interaction
    factors to ``W = pert_basis @ Bc``; the returned ``W`` satisfies it exactly
    (the final rescaling acts on whole columns of ``W``).

    Returns a dict with ``intercept``, ``U``, ``V``, ``W``, ``weight`` (signs
    +-1; magnitudes are absorbed into ``W``) and diagnostics (``basis``,
    ``objective``, ``objectives``, ``condition``).
    """
    if basis not in ("subspace", "fixed"):
        raise ValueError(f"gene_basis must be 'subspace' or 'fixed', got {basis!r}")
    X = sp.csr_matrix(X)
    n_rows, n_pert = X.shape
    w = np.ones(n_rows) if sample_weight is None else np.asarray(sample_weight, np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    rank = int(rank)
    mu, A_ls = estimate_additive_effects(X, Y, w, fit_intercept=fit_intercept)

    if gene is None:
        us, s, _ = np.linalg.svd(A_ls, full_matrices=False)
        tol = s[0] * max(A_ls.shape) * np.finfo(np.float64).eps if s.size else 0.0
        k = max(1, min(rank, int((s > tol).sum())))
        B, Ru = us[:, :k], np.eye(k, rank)
    else:
        gene = np.asarray(gene, dtype=np.float64)
        if gene.shape != (Y.shape[1], rank):
            raise ValueError("gene must have shape (n_genes, rank)")
        B, Ru = np.linalg.qr(gene)
    k = B.shape[1]
    C1 = B.T @ A_ls  # (K, P): stage-1 main effects in the basis

    combos, mean, wt = condition_means(X, Y, w)
    is_pair = combos[:, 0] >= 0
    if not is_pair.any():
        raise ValueError("two-stage estimation needs rows with exactly two perturbations")
    i, j = combos[is_pair, 0], combos[is_pair, 1]
    Z = (mean - mu[None, :]) @ B
    Zp = Z[is_pair] - C1[:, i].T - C1[:, j].T  # pair residuals after the stage-1 fit
    denom = float(w.sum())
    M_fixed = None if basis == "subspace" else Ru
    theta0 = None
    if start is not None:
        Ms = B.T @ np.asarray(start["U"], dtype=np.float64)
        lam0 = np.asarray(start["weight"], dtype=np.float64)
        tail = (Ms * lam0) if M_fixed is None else lam0
        theta0 = np.concatenate([np.asarray(start["W"], np.float64).ravel(), tail.ravel()])
    rng = np.random.default_rng(seed)
    if refit_main:
        cols = np.concatenate([np.flatnonzero(combos[:, c] >= 0) for c in (0, 1)])
        rows_ = combos[:, [0, 1]].T[combos.T >= 0]
        D = np.zeros((len(combos), n_pert + 1))
        D[:, 0] = 1.0 if fit_intercept else 0.0
        D[cols, rows_ + 1] = 1.0
        pinv = np.linalg.pinv(D.T @ (wt[:, None] * D)) @ (D.T * wt[None, :])
        Hfull = np.eye(len(combos)) - D @ pinv
        fit = fit_latent(Hfull @ Z, i, j, wt, denom, n_pert, rank, l2_gene, l2_pert,
                         M_fixed=M_fixed, H=Hfull[:, is_pair], Z_start=Zp, n_init=n_init,
                         rng=rng, start=theta0, pert_basis=pert_basis)
        phi = np.zeros((len(combos), rank))
        phi[is_pair] = fit["weight"] * fit["W"][i] * fit["W"][j]
        coef = pinv @ (Z - phi @ fit["M"].T)  # (1 + P, K)
        mu = mu + B @ coef[0]
        C = coef[1:].T
    else:
        fit = fit_latent(Zp, i, j, wt[is_pair], denom, n_pert, rank, l2_gene, l2_pert,
                         M_fixed=M_fixed, n_init=n_init, rng=rng, start=theta0,
                         pert_basis=pert_basis)
        C = C1
    lam = fit["weight"]
    W = fit["W"] * np.sqrt(np.abs(lam))
    M, V, W, condition = _assemble(fit["M"], C, W, l2_gene, l2_pert,
                                   rescale=basis == "subspace", rng=rng)
    return dict(intercept=mu, U=B @ M, V=V, W=W,
                weight=np.where(lam < 0, -1.0, 1.0), basis=B, objective=fit["objective"],
                objectives=fit["objectives"], condition=condition)


def _assemble(M, C, W, l2_gene, l2_pert, rescale, rng):
    """Main-effect factors ``V`` with ``M V^T = C`` and a balanced scale of the components.

    The interaction is invariant to ``m_r -> a m_r, w_r -> w_r / sqrt(a)`` and the
    main effects to ``m_r -> a m_r, v_r -> v_r / a``.  The stage-2 penalty leaves
    this scale wherever ``||M||^2`` and ``||W||^2`` balance, without regard to
    ``V``; a component the penalty has switched off even has ``m_r ~ 0``, which
    would make ``V`` explode.  With ``rescale`` the scale ``a`` of every component
    is therefore chosen to minimise the joint penalty
    ``l2_gene a^2 ||m_r||^2 + l2_pert (||v_r||^2 / a^2 + ||w_r||^2 / a)``, and the
    direction of a switched-off component is replaced by one that keeps ``M``
    well conditioned.  Predictions are unchanged (a switched-off component has
    ``w_r ~ 0``).  Returns ``(M, V, W, condition number of the unit-norm M)``.
    """
    if not rescale:
        sv = np.linalg.svd(M, compute_uv=False)
        return M, (np.linalg.pinv(M, rcond=1e-10) @ C).T, W, float(sv[0] / max(sv[-1], 1e-300))
    M, W = M.copy(), W.copy()
    norms = np.linalg.norm(M, axis=0)
    dead = norms <= 1e-6 * max(float(norms.max()), 1e-300)
    live = np.flatnonzero(~dead)
    Mh = np.zeros_like(M)
    Mh[:, live] = M[:, live] / norms[live]
    W[:, live] *= np.sqrt(norms[live])
    for r in np.flatnonzero(dead):  # direction outside the span of the other columns
        W[:, r] = 0.0
        q, _ = np.linalg.qr(np.column_stack([Mh[:, np.arange(M.shape[1]) != r],
                                             rng.standard_normal(M.shape[0])]))
        Mh[:, r] = q[:, -1]
    sv = np.linalg.svd(Mh, compute_uv=False)
    V = (np.linalg.pinv(Mh, rcond=1e-8) @ C).T
    v2, w2 = (V * V).sum(axis=0), (W * W).sum(axis=0)
    if l2_gene > 0 and l2_pert > 0:
        # stationarity in t = log a of  l2_gene e^{2t} + l2_pert (v2 e^{-2t} + w2 e^{-t})
        t = 0.25 * np.log(np.maximum(l2_pert * v2, 1e-300) / l2_gene)
        for _ in range(50):
            g = 2 * l2_gene * np.exp(2 * t) - l2_pert * (2 * v2 * np.exp(-2 * t) + w2 * np.exp(-t))
            h = 4 * l2_gene * np.exp(2 * t) + l2_pert * (4 * v2 * np.exp(-2 * t) + w2 * np.exp(-t))
            t = t - np.clip(g / h, -1.0, 1.0)
        a = np.exp(t)
    else:
        a = np.sqrt(np.sqrt(np.maximum(v2, 1e-300)))
    return Mh * a, V / a, W / np.sqrt(a), float(sv[0] / max(sv[-1], 1e-300))
