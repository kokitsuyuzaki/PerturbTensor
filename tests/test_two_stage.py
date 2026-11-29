"""Two-stage estimation: mathematical checks of stage 2 and behaviour of the estimator."""

import numpy as np
import pytest
import torch
from scipy.optimize import approx_fprime

from perturbtensor import PerturbTensor, combos_to_design
from perturbtensor._init import estimate_additive_effects
from perturbtensor._two_stage import (
    _assemble,
    condition_means,
    latent_objective,
    two_stage_estimate,
)
from perturbtensor.reference import naive_predict
from perturbtensor.simulate import all_combos

G, P, R = 60, 8, 3


def truth(seed=0, lam=(1.0, -1.0, 1.0)):
    rng = np.random.default_rng(seed)
    return dict(mu=rng.standard_normal(G), U=rng.standard_normal((G, R)),
                V=rng.standard_normal((P, R)), W=0.7 * rng.standard_normal((P, R)),
                lam=np.asarray(lam))


def means(f, combos):
    out = np.tile(f["mu"], (len(combos), 1))
    for row, c in enumerate(combos):
        for i in c:
            out[row] += f["U"] @ f["V"][i]
        if len(c) == 2:
            out[row] += f["U"] @ (f["lam"] * f["W"][c[0]] * f["W"][c[1]])
    return out


def dataset(seed=0, noise=0.0, drop=0):
    """Control, all singles and all pairs but the last ``drop``."""
    f = truth(seed)
    pairs = all_combos(P, 2)
    rng = np.random.default_rng(seed + 1)
    perm = rng.permutation(len(pairs))
    train = [pairs[k] for k in perm[: len(pairs) - drop]]
    test = [pairs[k] for k in perm[len(pairs) - drop:]]
    combos = [()] + all_combos(P, 1) + train
    Y = means(f, combos) + noise * rng.standard_normal((len(combos), G))
    return f, combos, combos_to_design(combos, P), Y, test


def interaction(f, pairs):
    i, j = np.asarray(pairs).T
    return (f["lam"] * f["W"][i] * f["W"][j]) @ f["U"].T


def rel(est, ref):
    return float(((est - ref) ** 2).sum() / (ref ** 2).sum())


# ----------------------------------------------------------------- stage-2 mathematics
def latent_problem(seed=0, n_pairs=14, n_rows=None, k=R):
    rng = np.random.default_rng(seed)
    pairs = [all_combos(P, 2)[q] for q in rng.permutation(P * (P - 1) // 2)[:n_pairs]]
    i, j = np.asarray(pairs).T
    n = n_pairs if n_rows is None else n_rows
    return dict(i=i, j=j, Z=rng.standard_normal((n, k)), wt=rng.uniform(0.5, 2.0, n),
                H=None if n_rows is None else rng.standard_normal((n_rows, n_pairs)), rng=rng)


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("with_h", [False, True])
def test_stage2_gradient_matches_finite_differences(fixed, with_h):
    q = latent_problem(n_rows=20 if with_h else None)
    M_fixed = q["rng"].standard_normal((R, R)) if fixed else None
    theta = q["rng"].standard_normal(P * R + (R if fixed else R * R))
    args = (q["Z"], q["i"], q["j"], q["wt"], 30.0, P, R, 0.1, 0.2, M_fixed, q["H"])
    value, grad = latent_objective(theta, *args)
    numeric = approx_fprime(theta, lambda t: latent_objective(t, *args)[0], 1e-7)
    np.testing.assert_allclose(grad, numeric, rtol=1e-4, atol=1e-5)
    # with and without the sparse scatter-add
    import scipy.sparse as sp
    inc = tuple(sp.csr_matrix((np.ones(len(q["i"])), (idx, np.arange(len(q["i"])))),
                              shape=(P, len(q["i"]))) for idx in (q["i"], q["j"]))
    value2, grad2 = latent_objective(theta, *args, inc)
    assert value2 == pytest.approx(value)
    np.testing.assert_allclose(grad2, grad, rtol=1e-12, atol=1e-12)


def test_stage2_objective_matches_torch_autograd():
    q = latent_problem(n_rows=20)
    theta = torch.tensor(q["rng"].standard_normal(P * R + R * R), requires_grad=True)
    W, M = theta[: P * R].reshape(P, R), theta[P * R:].reshape(R, R)
    err = torch.as_tensor(q["H"]) @ ((W[q["i"]] * W[q["j"]]) @ M.T) - torch.as_tensor(q["Z"])
    value = (0.5 * (torch.as_tensor(q["wt"])[:, None] * err * err).sum() / 30.0
             + 0.05 * (M * M).sum() + 0.1 * (W * W).sum())
    value.backward()
    ours, grad = latent_objective(theta.detach().numpy(), q["Z"], q["i"], q["j"], q["wt"], 30.0,
                                  P, R, 0.1, 0.2, None, q["H"])
    assert ours == pytest.approx(float(value.detach()), rel=1e-12)
    np.testing.assert_allclose(grad, theta.grad.numpy(), rtol=1e-10, atol=1e-12)


def gene_space_value(D, wt, denom, U, phi):
    err = phi @ U.T - D
    return 0.5 * float((wt[:, None] * err * err).sum()) / denom


def test_projection_is_exact_for_orthonormal_basis_only():
    """||D - B q||^2 = ||B^T D - q||^2 + const holds for orthonormal B; with a
    non-orthonormal U0 and pinv(U0) D as the target the difference is not constant."""
    rng = np.random.default_rng(3)
    n = 12
    D, wt = rng.standard_normal((n, G)), rng.uniform(0.5, 2.0, n)
    B, _ = np.linalg.qr(rng.standard_normal((G, R)))
    U0 = B @ rng.standard_normal((R, R))  # same span, not orthonormal
    gaps = {"orth": [], "pinv": [], "qr": []}
    Bq, Ru = np.linalg.qr(U0)
    for _ in range(3):
        phi, M = rng.standard_normal((n, R)), rng.standard_normal((R, R))
        gaps["orth"].append(gene_space_value(D, wt, 1.0, B @ M, phi)
                            - gene_space_value(D @ B, wt, 1.0, M, phi))
        gaps["pinv"].append(gene_space_value(D, wt, 1.0, U0, phi)
                            - gene_space_value(D @ np.linalg.pinv(U0).T, wt, 1.0, np.eye(R), phi))
        gaps["qr"].append(gene_space_value(D, wt, 1.0, U0, phi)
                          - gene_space_value(D @ Bq, wt, 1.0, Ru, phi))
    assert np.ptp(gaps["orth"]) < 1e-9 * abs(gaps["orth"][0])
    assert np.ptp(gaps["qr"]) < 1e-9 * abs(gaps["qr"][0])
    assert np.ptp(gaps["pinv"]) > 1e-3 * abs(gaps["pinv"][0])
    # the penalty on U = B M equals the penalty on M
    M = rng.standard_normal((R, R))
    assert np.linalg.norm(B @ M) == pytest.approx(np.linalg.norm(M))


def test_variable_projection_equals_explicit_minimum_over_main_effects():
    """The H-projected objective is the minimum of the explicit latent objective over
    the intercept and the main effects."""
    f, combos, X, Y, _ = dataset(noise=0.3, drop=10)
    rng = np.random.default_rng(5)
    w = rng.uniform(0.5, 2.0, len(combos))
    cmb, mean, wt = condition_means(X, Y, w)
    Z = mean @ np.linalg.qr(rng.standard_normal((G, R)))[0]
    is_pair = cmb[:, 0] >= 0
    i, j = cmb[is_pair, 0], cmb[is_pair, 1]
    D = np.zeros((len(cmb), P + 1))
    D[:, 0] = 1
    for c in (0, 1):
        sel = cmb[:, c] >= 0
        D[np.flatnonzero(sel), cmb[sel, c] + 1] = 1
    pinv = np.linalg.pinv(D.T @ (wt[:, None] * D)) @ (D.T * wt[None, :])
    H = np.eye(len(cmb)) - D @ pinv
    W, M = rng.standard_normal((P, R)), rng.standard_normal((R, R))
    theta = np.concatenate([W.ravel(), M.ravel()])
    profiled, _ = latent_objective(theta, H @ Z, i, j, wt, 7.0, P, R, 0.0, 0.0, None,
                                   H[:, is_pair])
    phi = np.zeros((len(cmb), R))
    phi[is_pair] = W[i] * W[j]
    target = Z - phi @ M.T
    sw = np.sqrt(wt)[:, None]
    coef = np.linalg.lstsq(sw * D, sw * target, rcond=None)[0]
    explicit = 0.5 * float((wt[:, None] * (target - D @ coef) ** 2).sum()) / 7.0
    assert profiled == pytest.approx(explicit, rel=1e-10)
    worse = coef + 0.01 * rng.standard_normal(coef.shape)
    assert 0.5 * float((wt[:, None] * (target - D @ worse) ** 2).sum()) / 7.0 > explicit


def test_condition_means_and_pair_residuals():
    f, combos, X, Y, _ = dataset(noise=0.2)
    rng = np.random.default_rng(1)
    rep = rng.integers(0, len(combos), 3 * len(combos))  # cells, some conditions repeated
    rows = np.concatenate([np.arange(len(combos)), rep])
    Yc = Y[rows] + 0.1 * rng.standard_normal((len(rows), G))
    w = rng.uniform(0.5, 2.0, len(rows))
    cmb, mean, wt = condition_means(X[rows], Yc, w)
    assert len(cmb) == len(combos)
    for c, m, total in zip(cmb, mean, wt, strict=False):
        key = tuple(int(v) for v in c if v >= 0)
        sel = np.array([combos[r] == key for r in rows])
        assert total == pytest.approx(w[sel].sum())
        np.testing.assert_allclose(m, (w[sel, None] * Yc[sel]).sum(0) / w[sel].sum(), atol=1e-12)
    # residuals of the pairs: mean - mu - A_i - A_j, by hand
    mu, A = estimate_additive_effects(X[rows], Yc, w)
    pair = cmb[cmb[:, 0] >= 0][0]
    sel = np.array([combos[r] == tuple(pair) for r in rows])
    by_hand = (w[sel, None] * Yc[sel]).sum(0) / w[sel].sum() - mu - A[:, pair[0]] - A[:, pair[1]]
    np.testing.assert_allclose(mean[cmb[:, 0] >= 0][0] - mu - A[:, pair[0]] - A[:, pair[1]],
                               by_hand, atol=1e-12)


def test_assemble_keeps_effects_and_handles_switched_off_components():
    rng = np.random.default_rng(0)
    M, C, W = rng.standard_normal((R, R)), rng.standard_normal((R, P)), rng.standard_normal((P, R))
    M[:, 1] = 1e-14
    W[:, 1] = 1e-9
    M2, V2, W2, cond = _assemble(M, C, W, 0.1, 0.1, True, rng)
    np.testing.assert_allclose(M2 @ V2.T, C, atol=1e-8)
    i, j = np.asarray(all_combos(P, 2)).T
    live = [0, 2]
    np.testing.assert_allclose((W2[i] * W2[j]) @ M2.T,
                               (W[i][:, live] * W[j][:, live]) @ M[:, live].T, atol=1e-8)
    assert np.isfinite(V2).all() and np.abs(V2).max() < 1e3 and cond < 1e6


# ---------------------------------------------------------------------- the estimator
KW = dict(rank=R, l2=1e-7, dtype="float64", random_state=0, n_init_stage2=40)


@pytest.mark.parametrize("estimation", ["two_stage", "two_stage_refine"])
@pytest.mark.parametrize("refit", [True, False])
def test_noise_free_recovery_with_all_pairs(estimation, refit):
    f, combos, X, Y, _ = dataset()
    m = PerturbTensor(estimation=estimation, refit_main_effects=refit, **KW).fit(X, Y)
    pairs = all_combos(P, 2)
    assert rel(m.interaction_effect(pairs), interaction(f, pairs)) < 1e-6
    np.testing.assert_allclose(m.main_effects(), f["U"] @ f["V"].T, atol=1e-3)
    np.testing.assert_allclose(m.predict(X), Y, atol=1e-3)


def test_noise_free_recovery_of_held_out_pairs():
    f, combos, X, Y, test = dataset(drop=8)
    m = PerturbTensor(estimation="two_stage", **KW).fit(X, Y)
    assert rel(m.interaction_effect(test), interaction(f, test)) < 1e-5


def test_fixed_svd_basis_cannot_represent_a_generic_truth_but_the_true_basis_can():
    """The SVD basis of the main effects is a rotation of the true gene factors; the
    interaction components are not rotation invariant."""
    f, combos, X, Y, _ = dataset()
    pairs = all_combos(P, 2)
    i, j = np.asarray(pairs).T
    fixed = PerturbTensor(estimation="two_stage", gene_basis="fixed", **KW).fit(X, Y)
    assert rel(fixed.interaction_effect(pairs), interaction(f, pairs)) > 1e-2
    oracle = two_stage_estimate(X, Y, None, R, 1e-7, 1e-7, basis="fixed", gene=f["U"],
                                n_init=40, seed=0)
    est = (oracle["weight"] * oracle["W"][i] * oracle["W"][j]) @ oracle["U"].T
    assert rel(est, interaction(f, pairs)) < 1e-6
    np.testing.assert_allclose(oracle["U"], f["U"], atol=1e-10)


def test_start_at_the_truth_stays_at_the_truth_and_restarts_reach_it():
    f, combos, X, Y, test = dataset(noise=0.05, drop=6)
    start = dict(U=f["U"], W=f["W"], weight=f["lam"])
    at_truth = two_stage_estimate(X, Y, None, R, 1e-4, 1e-4, start=start)
    i, j = np.asarray(test).T
    est = (at_truth["weight"] * at_truth["W"][i] * at_truth["W"][j]) @ at_truth["U"].T
    assert rel(est, interaction(f, test)) < 0.05
    restarts = two_stage_estimate(X, Y, None, R, 1e-4, 1e-4, n_init=60, seed=0)
    assert restarts["objective"] <= at_truth["objective"] * (1 + 1e-6)
    assert len(restarts["objectives"]) == 60


def test_predictions_agree_with_naive_reference_and_factors_layout():
    f, combos, X, Y, _ = dataset(noise=0.1, drop=6)
    for kw in (dict(), dict(signed_weights=False), dict(gene_basis="fixed")):
        m = PerturbTensor(estimation="two_stage", rank=R, l2=1e-3, dtype="float64",
                          random_state=0, n_init_stage2=10, **kw).fit(X, Y)
        factors = m.get_factors()
        dense = torch.as_tensor(X.toarray(), dtype=torch.float64)
        tf = {
            "intercept": torch.as_tensor(factors["intercept"]),
            "gene": {k: torch.as_tensor(v) for k, v in factors["gene"].items()},
            "perturbation": {k: torch.as_tensor(v) for k, v in factors["perturbation"].items()},
            "weight": {k: torch.as_tensor(v) for k, v in factors["weight"].items()},
            "shared_gene_factors": True,
        }
        np.testing.assert_allclose(m.predict(X), naive_predict(dense, tf).numpy(), atol=1e-9)
        assert factors["gene"][1] is not None and factors["gene"][1].shape == (G, R)
        assert set(np.unique(factors["weight"][2])) <= {-1.0, 1.0}


def test_refinement_does_not_increase_the_joint_objective():
    f, combos, X, Y, _ = dataset(noise=0.3, drop=10)
    kw = dict(rank=R, l2=1e-2, dtype="float64", random_state=0, n_init_stage2=20)
    two = PerturbTensor(estimation="two_stage", **kw).fit(X, Y)
    ref = PerturbTensor(estimation="two_stage_refine", **kw).fit(X, Y)
    assert ref.objective_ <= two.objective_ * (1 + 1e-9)
    assert two.n_epochs_ == 0 and ref.n_epochs_ > 0
    assert two.stage2_objective_ == pytest.approx(min(two.restart_objectives_))
    assert len(two.restart_objectives_) == 20


def test_cells_and_pseudobulk_give_the_same_fit():
    f, combos, X, Y, _ = dataset(noise=0.2, drop=8)
    rng = np.random.default_rng(2)
    counts = rng.integers(1, 4, len(combos))
    rows = np.repeat(np.arange(len(combos)), counts)
    Yc = Y[rows] + 0.2 * rng.standard_normal((len(rows), G))
    Xb = combos_to_design(combos, P)
    Yb = np.stack([Yc[rows == c].mean(0) for c in range(len(combos))])
    kw = dict(estimation="two_stage", rank=R, l2=1e-3, dtype="float64", random_state=0,
              n_init_stage2=10)
    cells = PerturbTensor(**kw).fit(X[rows], Yc)
    bulk = PerturbTensor(**kw).fit(Xb, Yb, sample_weight=counts.astype(float))
    # equal up to the optimiser tolerance and the tiny ridge of the stage-1 least squares
    np.testing.assert_allclose(cells.predict(Xb), bulk.predict(Xb), atol=1e-4)


def test_default_is_joint_and_two_stage_is_reproducible(tmp_path):
    f, combos, X, Y, _ = dataset(noise=0.1, drop=6)
    assert PerturbTensor().estimation == "joint"
    kw = dict(estimation="two_stage_refine", rank=R, l2=1e-3, random_state=3, n_init_stage2=10)
    a, b = PerturbTensor(**kw).fit(X, Y), PerturbTensor(**kw).fit(X, Y)
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
    a.save(tmp_path / "m.pt")
    c = PerturbTensor.load(tmp_path / "m.pt")
    np.testing.assert_array_equal(a.predict(X), c.predict(X))
    assert c.estimation == "two_stage_refine" and c.stage2_objective_ == a.stage2_objective_
    assert "estimation='two_stage_refine'" in repr(a)


@pytest.mark.parametrize("kwargs", [
    dict(max_order=3), dict(shared_gene_factors=False), dict(batch_size=4, optimizer="adam"),
    dict(gene_basis="rotated"), dict(n_init_stage2=0), dict(estimation="three_stage"),
])
def test_invalid_two_stage_settings(kwargs):
    f, combos, X, Y, _ = dataset()
    kw = dict(estimation="two_stage", rank=R)
    kw.update(kwargs)
    with pytest.raises(ValueError):
        PerturbTensor(**kw).fit(X, Y)


def test_two_stage_needs_pairs():
    f = truth()
    combos = [()] + all_combos(P, 1)
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="two perturbations"):
        PerturbTensor(estimation="two_stage", rank=R).fit(combos_to_design(combos, P),
                                                          means(f, combos))
