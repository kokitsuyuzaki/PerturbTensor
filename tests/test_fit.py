"""Recovery of known ground truth, generalisation to held-out combinations,
optimiser / initialisation behaviour and CPU-GPU agreement.

Factors are only identified up to sign / scale / permutation, so every
comparison is made on reconstructed coefficients or predictions.
"""

import numpy as np
import pytest
import torch

from perturbtensor import PerturbTensor, combos_to_design, simulate_data
from perturbtensor.simulate import all_combos, evaluate_factors

G, P, R = 20, 6, 2


def rel_err(estimate, truth):
    return float(np.linalg.norm(estimate - truth) / np.linalg.norm(truth))


def true_coefficients(factors, combos):
    k = len(combos[0])
    u, w = factors["gene"][k], factors["perturbation"][k]
    if k in factors.get("weight", {}):
        u = u * factors["weight"][k]
    return np.stack([u @ np.prod(w[list(c)], axis=0) for c in combos])


def holdout_split(n_perturbations, fraction, seed):
    rng = np.random.default_rng(seed)
    pairs = all_combos(n_perturbations, 2)
    order = rng.permutation(len(pairs))
    n_test = int(fraction * len(pairs))
    test = [pairs[i] for i in order[:n_test]]
    train = [pairs[i] for i in order[n_test:]]
    return train, test


# ----------------------------------------------------------- 6. known truth
@pytest.mark.parametrize("signed_weights", [True, False])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_recovers_truth_with_mixed_interaction_signs(signed_weights, seed):
    """Interaction components of either sign relative to their gene program."""
    d = simulate_data(G, P, R, noise=0.01, seed=seed, signed_weights=True)
    assert set(np.sign(d.factors["weight"][2])) <= {-1.0, 1.0}
    m = PerturbTensor(
        rank=R, signed_weights=signed_weights, l2=1e-4, n_init=3, dtype="float64",
        random_state=0,
    ).fit(d.X, d.Y)
    pairs = all_combos(P, 2)
    assert rel_err(m.interaction_effect(pairs), true_coefficients(d.factors, pairs)) < 0.03
    assert rel_err(m.main_effects(), d.factors["gene"][1] @ d.factors["perturbation"][1].T) < 0.02


def test_signed_weights_escape_a_wrong_sign_start():
    """Start at the truth with the sign of one pairwise component reversed.

    With learnable weights the optimiser flips ``lambda_2[0]`` back; with fixed
    weights the same error sits in ``(u_0, v_0)`` and cannot be undone without
    destroying the main effects, so the fit stays in a poor local minimum.
    """
    from perturbtensor import pseudobulk
    from perturbtensor.design import padded_indices
    from perturbtensor.factors import FactorModule
    from perturbtensor.losses import get_loss
    from perturbtensor.model import _TrainingData

    p, r, seed = 8, 2, 0
    d = simulate_data(G, p, r, noise=0.1, seed=seed, signed_weights=True)
    X, Y, n = pseudobulk(d.X, d.Y)
    f, pairs = d.factors, all_combos(p, 2)
    data = _TrainingData(
        csr=X, Y=Y, weights=n, idx=torch.from_numpy(padded_indices(X)),
        y=torch.as_tensor(Y), w=torch.as_tensor(n, dtype=torch.float64),
    )
    errors = {}
    for signed in (True, False):
        flip = np.asarray(f["weight"][2]).copy()
        flip[0] *= -1
        mod = FactorModule(G, p, {1: r, 2: r}, signed_weights=signed, dtype=torch.float64)
        u, v = np.array(f["gene"][1]), np.array(f["perturbation"][1])
        with torch.no_grad():
            if signed:
                mod.order_weight(2).copy_(torch.as_tensor(flip))
            else:
                u, v = u * flip, v * flip
            mod.intercept.copy_(torch.as_tensor(f["intercept"]))
            mod.gene_factor(1).copy_(torch.as_tensor(u))
            mod.pert_factor(1).copy_(torch.as_tensor(v))
            mod.pert_factor(2).copy_(torch.as_tensor(f["perturbation"][2]))
        est = PerturbTensor(rank=r, signed_weights=signed)
        est._optimize(mod, data, get_loss("gaussian"), 1e-3, {1: 1e-3, 2: 1e-3}, "lbfgs",
                      None, torch.Generator().manual_seed(0))
        with torch.no_grad():
            uk, w = mod.gene_factor(2), mod.pert_factor(2)
            if signed:
                uk = uk * mod.order_weight(2)
            est_t2 = np.stack([(uk @ (w[i] * w[j])).numpy() for i, j in pairs])
        errors[signed] = rel_err(est_t2, true_coefficients(f, pairs))
    assert errors[True] < 0.05
    assert errors[False] > 0.2


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("seed", [0, 1])
def test_recovers_second_order_truth(shared, seed):
    d = simulate_data(G, P, R, noise=0.01, shared_gene_factors=shared, seed=seed)
    m = PerturbTensor(
        rank=R, shared_gene_factors=shared, l2=1e-4, n_init=3, dtype="float64", random_state=0
    ).fit(d.X, d.Y)
    f = d.factors
    assert rel_err(m.predict(d.X), d.Y_mean) < 0.01
    assert rel_err(m.intercept_, f["intercept"]) < 0.02
    assert rel_err(m.main_effects(), f["gene"][1] @ f["perturbation"][1].T) < 0.02
    pairs = all_combos(P, 2)
    assert rel_err(m.interaction_effect(pairs), true_coefficients(f, pairs)) < 0.03
    # noise floor of the data term: 0.5 * G * sigma^2
    assert m.history_["data_loss"][-1] < 2 * 0.5 * G * 0.01**2


def test_recovers_third_order_truth():
    d = simulate_data(G, P, R, max_order=3, orders=(0, 1, 2, 3), noise=0.01, seed=2)
    m = PerturbTensor(rank=6, max_order=3, l2=1e-4, n_init=1, dtype="float64", random_state=0).fit(
        d.X, d.Y
    )
    f = d.factors
    assert rel_err(m.predict(d.X), d.Y_mean) < 0.01
    assert rel_err(m.main_effects(), f["gene"][1] @ f["perturbation"][1].T) < 0.02
    for k, tol in ((2, 0.08), (3, 0.15)):
        combos = all_combos(P, k)
        assert rel_err(m.interaction_effect(combos), true_coefficients(f, combos)) < tol
    # per-order decomposition of the triples matches the truth as well
    triples = all_combos(P, 3)
    comps = m.predict_components(combos_to_design(triples, P))
    np.testing.assert_allclose(
        comps["intercept"] + comps[1] + comps[2] + comps[3],
        evaluate_factors(triples, f),
        atol=0.1,
    )


def test_additive_model_cannot_fit_interactions():
    """Sanity check of the decomposition: order 1 alone leaves the pair signal unexplained."""
    d = simulate_data(G, P, R, noise=0.01, seed=0)
    additive = PerturbTensor(rank=R, max_order=1, l2=1e-4, dtype="float64", random_state=0)
    full = PerturbTensor(rank=R, max_order=2, l2=1e-4, n_init=3, dtype="float64", random_state=0)
    assert additive.fit(d.X, d.Y).score(d.X, d.Y_mean) < 0.9
    assert full.fit(d.X, d.Y).score(d.X, d.Y_mean) > 0.999


# ---------------------------------------------------- 7. held-out combinations
@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_predicts_held_out_pairs(shared, seed):
    n_pert = 10
    train, test = holdout_split(n_pert, 0.25, seed)
    d = simulate_data(
        G, n_pert, R, combos=[()] + all_combos(n_pert, 1) + train,
        n_cells_per_combo=5, noise=0.05, seed=seed,
    )
    m = PerturbTensor(
        rank=3, shared_gene_factors=shared, l2=1e-3, dtype="float64", random_state=0
    ).fit(d.X, d.Y)

    X_test = combos_to_design(test, n_pert)
    truth = evaluate_factors(test, d.factors)
    comps = m.predict_components(X_test)
    additive = comps["intercept"] + comps[1]
    err_full = ((m.predict(X_test) - truth) ** 2).sum()
    err_additive = ((additive - truth) ** 2).sum()
    assert err_full < 0.01 * err_additive
    # the never-observed interaction coefficients themselves are recovered
    assert rel_err(m.interaction_effect(test), true_coefficients(d.factors, test)) < 0.1


def test_held_out_triple_from_pairwise_model():
    """A model with max_order=2 extrapolates to triples made of pairwise effects."""
    truth = simulate_data(G, P, R, max_order=2, seed=3).factors
    d = simulate_data(G, P, R, orders=(0, 1, 2), noise=0.01, factors=truth, seed=3)
    m = PerturbTensor(rank=R, l2=1e-4, n_init=3, dtype="float64", random_state=0).fit(d.X, d.Y)
    triples = all_combos(P, 3)
    pred = m.predict(combos_to_design(triples, P))
    assert rel_err(pred, evaluate_factors(triples, truth)) < 0.03


def test_perturbation_without_pair_data_falls_back_to_additive():
    """Interactions of a perturbation never seen in a pair are not identifiable;
    the penalty shrinks them to zero, i.e. the prediction is additive."""
    pairs = [c for c in all_combos(P, 2) if 5 not in c]
    d = simulate_data(G, P, R, combos=[()] + all_combos(P, 1) + pairs, noise=0.05, seed=4)
    m = PerturbTensor(rank=3, l2=1e-2, dtype="float64", random_state=0).fit(d.X, d.Y)
    unseen = [(i, 5) for i in range(5)]
    assert np.abs(m.interaction_effect(unseen)).max() < 1e-4
    assert np.abs(m.interaction_effect(pairs)).max() > 0.1


# ------------------------------------------------- optimisers / initialisation
def test_svd_init_matches_single_perturbation_regression():
    """Before any optimisation step the SVD initialisation reproduces the
    control and single-perturbation means (rank is not truncating here)."""
    d = simulate_data(G, P, R, noise=0.0, seed=5)
    m = PerturbTensor(rank=R, max_epochs=1, lr=1e-12, optimizer="adam", dtype="float64",
                      random_state=0).fit(d.X, d.Y)
    f = d.factors
    np.testing.assert_allclose(m.intercept_, f["intercept"], atol=1e-5)
    np.testing.assert_allclose(
        m.main_effects(), f["gene"][1] @ f["perturbation"][1].T, atol=1e-4
    )


@pytest.mark.parametrize("init", ["svd", "random"])
def test_interaction_factors_are_never_initialised_at_zero(init):
    d = simulate_data(G, P, R, max_order=3, orders=(0, 1, 2, 3), seed=6)
    m = PerturbTensor(rank=4, max_order=3, init=init, max_epochs=1, lr=1e-12, optimizer="adam",
                      random_state=0).fit(d.X, d.Y)
    f = m.get_factors()
    for k in (2, 3):
        assert np.all(np.abs(f["perturbation"][k]).max(axis=1) > 0)


def test_svd_init_starts_lower_and_is_more_reliable_than_random():
    wins = 0
    for seed in range(4):
        train, _ = holdout_split(10, 0.25, seed)
        d = simulate_data(G, 10, R, combos=[()] + all_combos(10, 1) + train, noise=0.05, seed=seed)
        kw = dict(n_init=1, rank=3, l2=1e-3, dtype="float64", random_state=0)
        svd = PerturbTensor(init="svd", **kw).fit(d.X, d.Y)
        rnd = PerturbTensor(init="random", **kw).fit(d.X, d.Y)
        assert svd.history_["loss"][0] < rnd.history_["loss"][0]
        wins += svd.objective_ <= rnd.objective_ * (1 + 1e-6)
    assert wins >= 3


def test_diverged_restart_is_skipped(monkeypatch):
    """One diverging restart must not make the whole fit fail."""
    d = simulate_data(G, P, R, noise=0.1, seed=0)
    original = PerturbTensor._optimize
    calls = {"n": 0}

    def flaky(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise FloatingPointError("objective became non-finite at epoch 4")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(PerturbTensor, "_optimize", flaky)
    m = PerturbTensor(rank=R, n_init=3, max_epochs=5, random_state=0)
    with pytest.warns(RuntimeWarning, match="diverged"):
        m.fit(d.X, d.Y)
    assert m.restart_objectives_[1] == float("inf")
    assert m.objective_ == min(m.restart_objectives_) < float("inf")

    monkeypatch.setattr(
        PerturbTensor, "_optimize",
        lambda self, *a, **k: (_ for _ in ()).throw(FloatingPointError("non-finite")),
    )
    with pytest.warns(RuntimeWarning), pytest.raises(FloatingPointError, match="all 2"):
        PerturbTensor(rank=R, n_init=2, random_state=0).fit(d.X, d.Y)


def test_restarts_keep_the_best_run():
    d = simulate_data(G, P, R, noise=0.05, seed=7)
    m = PerturbTensor(rank=R, init="random", n_init=4, dtype="float64", random_state=0)
    m.fit(d.X, d.Y)
    assert len(m.restart_objectives_) == 4
    assert m.objective_ == min(m.restart_objectives_)
    assert len(set(np.round(m.restart_objectives_, 12))) > 1 or m.objective_ < 0.1


@pytest.mark.parametrize("batch_size", [None, 64])
def test_adam_decreases_the_objective(batch_size):
    d = simulate_data(G, P, R, noise=0.1, seed=8)
    m = PerturbTensor(rank=4, optimizer="adam", lr=0.02, batch_size=batch_size, max_epochs=150,
                      random_state=0).fit(d.X, d.Y)
    loss = m.history_["loss"]
    assert m.optimizer_ == "adam"
    assert loss[-1] < 0.5 * loss[0]
    assert m.score(d.X, d.Y_mean) > 0.95


def test_adam_and_lbfgs_reach_the_same_objective():
    d = simulate_data(G, P, R, noise=0.1, seed=9)
    kw = dict(n_init=1, rank=4, l2=1e-2, dtype="float64", random_state=0)
    lbfgs = PerturbTensor(optimizer="lbfgs", tol=1e-10, **kw).fit(d.X, d.Y)
    adam = PerturbTensor(optimizer="adam", lr=0.02, max_epochs=6000, tol=1e-10, **kw).fit(d.X, d.Y)
    assert adam.objective_ == pytest.approx(lbfgs.objective_, rel=2e-2)
    np.testing.assert_allclose(adam.predict(d.X), lbfgs.predict(d.X), atol=0.1)


def test_convergence_flag_and_early_stop():
    d = simulate_data(G, P, R, noise=0.1, seed=10)
    loose = PerturbTensor(rank=3, tol=1e-2, patience=2, random_state=0).fit(d.X, d.Y)
    assert loose.converged_ and loose.n_epochs_ < 1000
    short = PerturbTensor(rank=3, tol=0.0, max_epochs=3, random_state=0).fit(d.X, d.Y)
    assert not short.converged_ and short.n_epochs_ == 3


def test_per_order_regularisation():
    d = simulate_data(G, P, R, noise=0.05, seed=11)
    kw = dict(n_init=1, rank=3, l2=1e-4, dtype="float64", random_state=0, max_epochs=100)
    free = PerturbTensor(**kw).fit(d.X, d.Y)
    damped = PerturbTensor(l2_orders={2: 1e3}, **kw).fit(d.X, d.Y)
    listed = PerturbTensor(l2_orders=[1e-4, 1e3], **kw).fit(d.X, d.Y)
    pairs = all_combos(P, 2)
    assert np.abs(free.interaction_effect(pairs)).max() > 0.5
    assert np.abs(damped.interaction_effect(pairs)).max() < 1e-2
    np.testing.assert_allclose(listed.predict(d.X), damped.predict(d.X), atol=1e-10)
    # the main effects are still fitted
    assert np.abs(damped.main_effects()).max() > 0.5
    strong_gene = PerturbTensor(l2_gene=1e3, **kw).fit(d.X, d.Y)
    assert np.abs(strong_gene.get_factors()["gene"][1]).max() < 0.2


def test_independent_gene_factors_can_have_different_ranks():
    d = simulate_data(G, P, R, noise=0.05, seed=12)
    m = PerturbTensor(rank=[4, 2], shared_gene_factors=False, n_init=3, dtype="float64",
                      random_state=0).fit(d.X, d.Y)
    f = m.get_factors()
    assert f["gene"][1].shape == (G, 4) and f["perturbation"][1].shape == (P, 4)
    assert f["gene"][2].shape == (G, 2) and f["perturbation"][2].shape == (P, 2)
    assert m.score(d.X, d.Y_mean) > 0.99


def test_sample_weight_equals_row_duplication():
    d = simulate_data(G, P, R, n_cells_per_combo=2, noise=0.2, seed=13)
    weights = np.where(np.arange(d.X.shape[0]) % 2 == 0, 3.0, 1.0)
    rep = np.repeat(np.arange(d.X.shape[0]), weights.astype(int))
    kw = dict(n_init=1, rank=3, l2=1e-2, dtype="float64", random_state=0, tol=1e-12, max_epochs=300)
    weighted = PerturbTensor(**kw).fit(d.X, d.Y, sample_weight=weights)
    duplicated = PerturbTensor(**kw).fit(d.X[rep], d.Y[rep])
    np.testing.assert_allclose(weighted.predict(d.X), duplicated.predict(d.X), atol=1e-4)


# ------------------------------------------------------------ 8. CPU vs. GPU
@pytest.mark.gpu
@pytest.mark.parametrize("optimizer, epochs", [("adam", 100), ("lbfgs", 3)])
def test_cpu_and_gpu_agree(optimizer, epochs):
    d = simulate_data(G, P, R, max_order=3, orders=(0, 1, 2, 3), noise=0.1, seed=14)
    kw = dict(n_init=1, rank=4, max_order=3, optimizer=optimizer, max_epochs=epochs, tol=0.0,
              dtype="float64", random_state=0)
    cpu = PerturbTensor(device="cpu", **kw).fit(d.X, d.Y)
    gpu = PerturbTensor(device="cuda", **kw).fit(d.X, d.Y)
    assert next(gpu.module_.parameters()).is_cuda
    np.testing.assert_allclose(gpu.history_["loss"][0], cpu.history_["loss"][0], rtol=1e-10)
    np.testing.assert_allclose(gpu.history_["loss"], cpu.history_["loss"], rtol=1e-5)
    np.testing.assert_allclose(gpu.predict(d.X), cpu.predict(d.X), atol=1e-4)
    np.testing.assert_allclose(
        gpu.interaction_effect((0, 1, 2)), cpu.interaction_effect((0, 1, 2)), atol=1e-4
    )


@pytest.mark.gpu
def test_cpu_and_gpu_forward_pass_identical_factors(tmp_path):
    d = simulate_data(G, P, R, max_order=3, orders=(0, 1, 2, 3), seed=15)
    cpu = PerturbTensor(rank=4, max_order=3, max_epochs=5, random_state=0).fit(d.X, d.Y)
    cpu.save(tmp_path / "m.pt")
    gpu = PerturbTensor.load(tmp_path / "m.pt", device="cuda")
    assert next(gpu.module_.parameters()).is_cuda
    np.testing.assert_allclose(gpu.predict(d.X), cpu.predict(d.X), rtol=1e-5, atol=1e-5)
    comps_c, comps_g = cpu.predict_components(d.X), gpu.predict_components(d.X)
    for k in (1, 2, 3):
        np.testing.assert_allclose(comps_g[k], comps_c[k], rtol=1e-5, atol=1e-5)


def test_auto_device():
    d = simulate_data(G, P, R, seed=16)
    m = PerturbTensor(rank=2, max_epochs=2, device="auto", random_state=0).fit(d.X, d.Y)
    assert next(m.module_.parameters()).is_cuda == torch.cuda.is_available()
