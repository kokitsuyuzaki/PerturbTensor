"""Pairwise interaction factors restricted by external perturbation features, W_2 = H B.

Correctness is judged on reconstructed coefficients and predictions, never on
raw factors.
"""

import itertools
import warnings

import numpy as np
import pytest
import torch
from scipy.optimize import check_grad

from perturbtensor import PerturbTensor
from perturbtensor._two_stage import latent_objective, latent_objective_basis
from perturbtensor.design import combos_to_design, padded_indices
from perturbtensor.factors import FactorModule
from perturbtensor.features import feature_basis
from perturbtensor.reference import naive_predict, naive_predict_loops
from perturbtensor.simulate import all_combos, evaluate_factors, simulate_factors

G, P, R, D = 20, 6, 2, 3
ESTIMATIONS = ("joint", "two_stage", "two_stage_refine")


def make_features(seed=0, q=8, d=D, p=P):
    """Feature matrix of exact rank ``d`` with distinct singular values."""
    rng = np.random.default_rng(seed)
    left, _ = np.linalg.qr(rng.standard_normal((p, d)))
    right, _ = np.linalg.qr(rng.standard_normal((q, d)))
    return (left * np.linspace(3.0, 1.0, d)) @ right.T


def truth_in_span(F, seed=0, scale=1.0):
    """Ground-truth factors whose W_2 lies in the column space of the features."""
    H = feature_basis(F, P).basis
    f = simulate_factors(G, P, R, max_order=2, seed=seed, signed_weights=True)
    rng = np.random.default_rng(100 + seed)
    f["perturbation"][2] = scale * H @ rng.standard_normal((H.shape[1], R))
    return f, H


def make_data(f, pairs, n_rep=3, noise=0.01, seed=0):
    combos = [()] + [(i,) for i in range(P)] + list(pairs)
    combos = [c for c in combos for _ in range(n_rep)]
    rng = np.random.default_rng(seed)
    Y = evaluate_factors(combos, f)
    return combos_to_design(combos, P), Y + noise * rng.standard_normal(Y.shape)


def interaction_truth(f, pairs):
    u = f["gene"][2] * f["weight"][2]
    w = f["perturbation"][2]
    return np.stack([u @ (w[i] * w[j]) for i, j in pairs])


def rel_err(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def fit(est, X, Y, F=None, **kw):
    args = dict(rank=R, max_order=2, l2=1e-6, dtype="float64", random_state=0,
                estimation=est, n_init=8, n_init_stage2=30, max_epochs=400)
    args.update(kw)
    return PerturbTensor(**args).fit(X, Y, perturbation_features=F)


def basis_module(H, seed=0):
    torch.manual_seed(seed)
    module = FactorModule(G, P, {1: R, 2: R}, dtype=torch.float64, pert_basis={2: H})
    with torch.no_grad():
        for q in module.parameters():
            q.copy_(torch.randn(q.shape, dtype=torch.float64))
    return module


@pytest.fixture
def idx_all():
    combos = [c for k in range(3) for c in all_combos(P, k)]
    return combos, torch.from_numpy(padded_indices(combos_to_design(combos, P)))


# ------------------------------------------------- 1. explicit tensor reference
def test_prediction_matches_explicit_tensor(idx_all):
    combos, idx = idx_all
    H = feature_basis(make_features(), P).basis
    module = basis_module(H)
    B = module.pert_parameter(2).detach()
    assert B.shape == (D, R)
    W = torch.from_numpy(H) @ B
    U, lam = module.gene_factor(2).detach(), module.order_weight(2).detach()
    # T[g, i, j] = sum_r lambda_r U_gr W_ir W_jr, built explicitly
    T = torch.einsum("r,gr,ir,jr->gij", lam, U, W, W)
    X = torch.from_numpy(combos_to_design(combos, P).toarray()).double()
    upper = torch.triu(torch.ones(P, P, dtype=torch.float64), diagonal=1)
    explicit = (module.intercept.detach()
                + X @ (U @ module.pert_factor(1).detach().T).T
                + torch.einsum("ni,nj,ij,gij->ng", X, X, upper, T))
    with torch.no_grad():
        pred = module(idx)
    assert torch.allclose(pred, explicit, atol=1e-10)
    assert torch.allclose(T, T.transpose(1, 2))  # symmetric in the two perturbations

    factors = {"intercept": module.intercept.detach(),
               "gene": {1: U, 2: U},
               "perturbation": {1: module.pert_factor(1).detach(), 2: W},
               "weight": {2: lam}}
    assert torch.allclose(pred, naive_predict(X, factors), atol=1e-10)
    assert np.allclose(pred.numpy(), naive_predict_loops(X.numpy(), factors), atol=1e-10)


# ------------------------------------------------------------- 2. gradients of B
def test_gradient_of_coefficients_autograd_vs_finite_differences(idx_all):
    _, idx = idx_all
    H = feature_basis(make_features(), P).basis
    module = basis_module(H)
    y = torch.randn(idx.shape[0], G, dtype=torch.float64)

    def objective():
        return 0.5 * ((module(idx) - y) ** 2).sum(1).mean() + module.penalty(0.1, {1: 0.2, 2: 0.3})

    B = module.pert_parameter(2)
    grad = torch.autograd.grad(objective(), B)[0].numpy()
    fd = np.zeros_like(grad)
    eps = 1e-6
    with torch.no_grad():
        for a, r in itertools.product(range(D), range(R)):
            old = B[a, r].item()
            B[a, r] = old + eps
            up = objective().item()
            B[a, r] = old - eps
            down = objective().item()
            B[a, r] = old
            fd[a, r] = (up - down) / (2 * eps)
    assert np.allclose(grad, fd, rtol=1e-6, atol=1e-8)

    # chain rule: dF/dB = H^T dF/dW of the unrestricted module at W = H B
    free = FactorModule(G, P, {1: R, 2: R}, dtype=torch.float64)
    with torch.no_grad():
        free.intercept.copy_(module.intercept)
        free.gene["shared"].copy_(module.gene["shared"])
        free.pert["1"].copy_(module.pert["1"])
        free.pert["2"].copy_(module.pert_factor(2))
        free.weight["2"].copy_(module.weight["2"])
    loss = 0.5 * ((free(idx) - y) ** 2).sum(1).mean() + free.penalty(0.1, {1: 0.2, 2: 0.3})
    gW = torch.autograd.grad(loss, free.pert["2"])[0].numpy()
    assert np.allclose(grad, H.T @ gW, atol=1e-10)


@pytest.mark.parametrize("free_gene", [True, False])
@pytest.mark.parametrize("projector", [False, True])
def test_stage2_gradient_finite_differences_and_autograd(free_gene, projector):
    rng = np.random.default_rng(0)
    H = feature_basis(make_features(), P).basis
    pairs = np.array(all_combos(P, 2))
    i, j = pairs[:, 0], pairs[:, 1]
    k = R
    M_fixed = None if free_gene else rng.standard_normal((k, R))
    if projector:
        n_rows = len(pairs) + 4
        Hp = rng.standard_normal((n_rows, len(pairs)))
        Z, wt = rng.standard_normal((n_rows, k)), rng.uniform(0.5, 2.0, n_rows)
    else:
        Hp = None
        Z, wt = rng.standard_normal((len(pairs), k)), rng.uniform(0.5, 2.0, len(pairs))
    args = (Z, i, j, wt, float(wt.sum()), P, R, 0.3, 0.2, M_fixed, Hp, None)
    theta = rng.standard_normal(D * R + (k * R if free_gene else R))

    def value(t):
        return latent_objective_basis(t, H, *args)[0]

    def grad(t):
        return latent_objective_basis(t, H, *args)[1]

    assert check_grad(value, grad, theta) < 1e-5

    # the same function of B written in torch, differentiated automatically
    t = torch.tensor(theta, requires_grad=True)
    Bc = t[: D * R].reshape(D, R)
    W = torch.from_numpy(H) @ Bc
    tail = t[D * R:]
    M = tail.reshape(k, R) if free_gene else torch.from_numpy(M_fixed)
    phi = W[i] * W[j] if free_gene else W[i] * W[j] * tail
    fitted = phi @ M.T
    err = (fitted if Hp is None else torch.from_numpy(Hp) @ fitted) - torch.from_numpy(Z)
    val = 0.5 * (torch.from_numpy(wt)[:, None] * err**2).sum() / wt.sum()
    val = val + 0.5 * 0.2 * (Bc**2).sum()
    val = val + (0.5 * 0.3 * (M**2).sum() if free_gene else 0.5 * 0.2 * (tail**2).sum())
    val.backward()
    assert np.isclose(val.item(), value(theta), rtol=1e-12)
    assert np.allclose(t.grad.numpy(), grad(theta), atol=1e-10)

    # and the value agrees with the unrestricted objective at W = H B
    Wn = H @ theta[: D * R].reshape(D, R)
    assert np.isclose(value(theta),
                      latent_objective(np.concatenate([Wn.ravel(), theta[D * R:]]), *args)[0])


# --------------------------------------------- 3. identity basis = previous model
def test_identity_basis_equals_unrestricted_module(idx_all):
    _, idx = idx_all
    module = basis_module(np.eye(P))
    free = FactorModule(G, P, {1: R, 2: R}, dtype=torch.float64)
    free.load_state_dict({k: v for k, v in module.state_dict().items() if k != "basis_2"})
    y = torch.randn(idx.shape[0], G, dtype=torch.float64)
    l2 = {1: 0.2, 2: 0.3}
    out = []
    for m in (module, free):
        pred = m(idx)
        obj = 0.5 * ((pred - y) ** 2).sum(1).mean() + m.penalty(0.1, l2)
        grads = torch.autograd.grad(obj, [m.pert["2"], m.pert["1"], m.gene["shared"],
                                          m.weight["2"], m.intercept])
        out.append((pred.detach(), obj.item(), grads))
    assert torch.allclose(out[0][0], out[1][0], atol=1e-12)
    assert np.isclose(out[0][1], out[1][1], rtol=1e-13)
    for a, b in zip(out[0][2], out[1][2], strict=True):
        assert torch.allclose(a, b, atol=1e-12)


def test_identity_features_equal_unrestricted_two_stage():
    f = simulate_factors(G, P, R, max_order=2, seed=3, signed_weights=True)
    pairs = all_combos(P, 2)
    X, Y = make_data(f, pairs)
    # Stage 2 draws its starts in terms of W and maps them to B = H^T W; with an
    # orthogonal H and L-BFGS this is the same optimisation in other coordinates.
    a = fit("two_stage", X, Y, np.eye(P))
    b = fit("two_stage", X, Y)
    assert a.feature_basis_.shape == (P, P)
    assert np.isclose(a.stage2_objective_, b.stage2_objective_, rtol=1e-5)
    assert np.isclose(a.objective_, b.objective_, rtol=1e-4)
    Xall = combos_to_design(all_combos(P, 2), P)
    assert rel_err(a.predict(Xall), b.predict(Xall)) < 1e-3


def test_without_features_nothing_changes():
    f = simulate_factors(G, P, R, max_order=2, seed=3, signed_weights=True)
    X, Y = make_data(f, all_combos(P, 2))
    model = fit("joint", X, Y, n_init=2)
    assert model.feature_basis_ is None and model.feature_coefficients_ is None
    assert model.get_feature_factors() is None
    assert model.feature_singular_values_ is None
    assert "basis_2" not in model.module_.state_dict()
    assert model.module_.pert["2"].shape == (P, R)
    params = PerturbTensor().get_params()
    assert params["feature_rank"] is None and params["feature_l2"] is None


# ---------------------------------------------------------- 4. orthonormal basis
@pytest.mark.parametrize("d", [1, 2, 3])
def test_basis_is_orthonormal_and_spans_leading_directions(d):
    F = make_features()
    fb = feature_basis(F, P, rank=d)
    H = fb.basis
    assert H.shape == (P, d)
    assert np.allclose(H.T @ H, np.eye(d), atol=1e-12)
    assert fb.numerical_rank == D
    assert np.allclose(fb.singular_values[:D], [3.0, 2.0, 1.0])
    u = np.linalg.svd(F)[0][:, :d]
    assert np.allclose(H @ H.T, u @ u.T, atol=1e-10)


# ------------------------------------------- 5. recovery when W is in the span
@pytest.mark.parametrize("est", ESTIMATIONS)
def test_recovers_interactions_when_truth_is_in_span(est):
    F = make_features()
    f, _ = truth_in_span(F, seed=1)
    pairs = all_combos(P, 2)
    X, Y = make_data(f, pairs)
    model = fit(est, X, Y, F)
    truth = interaction_truth(f, pairs)
    assert rel_err(model.interaction_effect(pairs), truth) < 0.05
    clean = evaluate_factors(pairs, f)
    assert rel_err(model.predict(combos_to_design(pairs, P)), clean) < 0.01


# ------------------------------------ 6. gene absent from all training pairs
@pytest.mark.parametrize("est", ESTIMATIONS)
def test_predicts_interactions_of_gene_never_seen_in_a_pair(est):
    F = make_features()
    f, _ = truth_in_span(F, seed=1)
    train = [c for c in all_combos(P, 2) if P - 1 not in c]  # gene P-1 only as a single
    held = [c for c in all_combos(P, 2) if P - 1 in c]
    X, Y = make_data(f, train)
    truth = interaction_truth(f, held)

    with_features = fit(est, X, Y, F)
    pred = with_features.interaction_effect(held)
    assert np.linalg.norm(pred) > 0.5 * np.linalg.norm(truth)
    assert rel_err(pred, truth) < 0.1

    # the unrestricted model has no information on that gene's interaction factors
    without = fit(est, X, Y)
    assert rel_err(without.interaction_effect(held), truth) > 0.5


# ------------------------------------------------------ 7. constraint is kept
@pytest.mark.parametrize("est", ESTIMATIONS)
@pytest.mark.parametrize("d", [2, 3])
def test_constraint_holds_for_every_estimation(est, d):
    F = make_features()
    f = simulate_factors(G, P, R, max_order=2, seed=5, signed_weights=True)  # W not in span
    X, Y = make_data(f, all_combos(P, 2), noise=0.1)
    model = fit(est, X, Y, F, feature_rank=d, n_init=2, n_init_stage2=5, max_epochs=50)
    info = model.get_feature_factors()
    H, B, W = info["basis"], info["coefficients"], info["perturbation"]
    assert H.shape == (P, d) and B.shape == (d, R)
    assert np.allclose(H.T @ H, np.eye(d), atol=1e-12)
    assert np.allclose(W, H @ B, atol=1e-12)
    assert np.allclose(W, model.get_factors()["perturbation"][2])
    assert np.allclose(H @ (H.T @ W), W, atol=1e-10)  # inside the span
    assert np.abs(B).max() > 0
    assert np.allclose(H, feature_basis(F, P, rank=d).basis)  # H was not updated
    pairs = all_combos(P, 2)
    lam = model.get_factors()["weight"][2]
    U = model.get_factors()["gene"][2]
    explicit = np.stack([(U * lam) @ (W[i] * W[j]) for i, j in pairs])
    assert np.allclose(model.interaction_effect(pairs), explicit, atol=1e-10)


def test_feature_l2_matches_order_penalty():
    F = make_features()
    f, _ = truth_in_span(F, seed=1)
    X, Y = make_data(f, all_combos(P, 2))
    a = fit("joint", X, Y, F, n_init=1, l2=1e-3, feature_l2=0.05, max_epochs=30)
    b = fit("joint", X, Y, F, n_init=1, l2=1e-3, l2_orders={2: 0.05}, max_epochs=30)
    assert np.isclose(a.objective_, b.objective_, rtol=1e-12)
    # ||B|| = ||W||: the penalty of the restricted model is the penalty on W
    info = a.get_feature_factors()
    assert np.isclose((info["coefficients"] ** 2).sum(), (info["perturbation"] ** 2).sum())
    with pytest.raises(ValueError, match="non-negative"):
        fit("joint", X, Y, F, feature_l2=-1.0)


# --------------------------------------------------------------- 8. save / load
@pytest.mark.parametrize("est", ["joint", "two_stage"])
def test_save_load_roundtrip(tmp_path, est):
    F = make_features()
    f, _ = truth_in_span(F, seed=1)
    X, Y = make_data(f, all_combos(P, 2))
    names = [f"g{i}" for i in range(P)]
    model = PerturbTensor(rank=R, dtype="float64", random_state=0, estimation=est, n_init=2,
                          n_init_stage2=5, feature_rank=2, feature_l2=1e-4, max_epochs=30)
    model.fit(X, Y, perturbation_names=names, perturbation_features=F, feature_names=names)
    path = tmp_path / "model.pt"
    model.save(path)
    loaded = PerturbTensor.load(path)
    Xall = combos_to_design([c for k in range(3) for c in all_combos(P, k)], P)
    assert np.array_equal(model.predict(Xall), loaded.predict(Xall))
    a, b = model.get_feature_factors(), loaded.get_feature_factors()
    assert a.keys() == b.keys()
    for key in a:
        assert np.array_equal(a[key], b[key]), key
    assert loaded.feature_rank == 2 and loaded.feature_l2 == 1e-4
    assert loaded.feature_numerical_rank_ == D
    assert np.array_equal(loaded.interaction_effect(("g0", "g3")),
                          model.interaction_effect(("g0", "g3")))


# -------------------------------------------- 9. genes without features, checks
@pytest.mark.parametrize("est", ESTIMATIONS)
def test_gene_without_features_gets_no_interaction(est):
    F = make_features(p=P - 1)  # rank 3, five rows
    names = [f"g{i}" for i in range(P)]
    f = simulate_factors(G, P, R, max_order=2, seed=2, signed_weights=True)
    X, Y = make_data(f, all_combos(P, 2), noise=0.05)  # g5 does interact in the data
    kw = dict(rank=R, dtype="float64", random_state=0, estimation=est, n_init=2,
              n_init_stage2=5, max_epochs=40)
    with pytest.raises(ValueError, match="no feature row"):
        PerturbTensor(**kw).fit(X, Y, perturbation_names=names, perturbation_features=F,
                                feature_names=names[:-1])
    with pytest.warns(UserWarning, match="all-zero features"):
        model = PerturbTensor(missing_features="zero", **kw).fit(
            X, Y, perturbation_names=names, perturbation_features=F, feature_names=names[:-1])
    assert model.feature_zero_rows_.tolist() == [False] * (P - 1) + [True]
    assert model.get_feature_factors()["missing"].tolist() == [False] * (P - 1) + [True]
    assert np.all(model.feature_basis_[-1] == 0)
    with_g5 = [(i, P - 1) for i in range(P - 1)]
    assert np.all(model.interaction_effect(with_g5) == 0)
    assert np.all(model.nonadditive_effect(with_g5) == 0)
    assert np.abs(model.interaction_effect((0, 1))).max() > 0


def test_all_zero_feature_row_is_not_given_an_arbitrary_direction():
    F = make_features(p=P - 1)
    F = np.vstack([F, np.zeros((1, F.shape[1]))])
    with pytest.warns(UserWarning, match="all-zero features"):
        fb = feature_basis(F, P)
    assert fb.numerical_rank == D and fb.rank == D
    assert np.all(fb.basis[-1] == 0)
    assert np.allclose(fb.basis.T @ fb.basis, np.eye(D))
    # asking for more directions than the features carry would need vectors of
    # zero singular values, which can be non-zero exactly on the zero row
    with pytest.raises(ValueError, match="numerical rank"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        feature_basis(F, P, rank=D + 1)


def test_rows_are_matched_by_name():
    F = make_features()
    names = [f"g{i}" for i in range(P)]
    order = [3, 0, 5, 1, 4, 2]
    extra = np.vstack([F[order], np.ones((1, F.shape[1]))])  # one gene that is not perturbed
    fb = feature_basis(extra, P, names, [names[i] for i in order] + ["other"])
    ref = feature_basis(F, P)
    assert np.allclose(fb.basis @ fb.basis.T, ref.basis @ ref.basis.T, atol=1e-10)

    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(F[order], index=[names[i] for i in order])
    fb2 = feature_basis(frame, P, names)
    assert np.allclose(fb2.basis @ fb2.basis.T, ref.basis @ ref.basis.T, atol=1e-10)


def test_feature_validation():
    F = make_features()
    names = [f"g{i}" for i in range(P)]
    with pytest.raises(ValueError, match="rows but the design has"):
        feature_basis(F[:-1], P)
    with pytest.raises(ValueError, match="2-dimensional"):
        feature_basis(F[:, 0], P)
    bad = F.copy()
    bad[1, 2] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        feature_basis(bad, P)
    bad[1, 2] = np.inf
    with pytest.raises(ValueError, match="NaN or infinite"):
        feature_basis(bad, P)
    with pytest.raises(ValueError, match="duplicated feature rows"):
        feature_basis(F, P, names, ["g0", "g0", "g2", "g3", "g4", "g5"])
    with pytest.raises(ValueError, match="feature_names has"):
        feature_basis(F, P, names, names[:-1])
    with pytest.raises(ValueError, match="need perturbation_names"):
        feature_basis(F, P, None, names)
    with pytest.raises(ValueError, match="entirely zero"):
        feature_basis(np.zeros((P, 3)), P)
    with pytest.raises(ValueError, match="numerical rank"):
        feature_basis(F, P, rank=D + 1)
    with pytest.raises(ValueError, match="feature_rank must be"):
        feature_basis(F, P, rank=0)
    with pytest.raises(ValueError, match="missing_features"):
        feature_basis(F, P, missing="ignore")
    with pytest.warns(UserWarning, match="not unique"):
        feature_basis(np.eye(P), P, rank=2)

    f = simulate_factors(G, P, R, max_order=2, seed=2)
    X, Y = make_data(f, all_combos(P, 2))
    with pytest.raises(ValueError, match="max_order >= 2"):
        PerturbTensor(rank=R, max_order=1).fit(X, Y, perturbation_features=F)
    with pytest.raises(ValueError, match="without perturbation_features"):
        PerturbTensor(rank=R).fit(X, Y, feature_names=names)


def test_stage2_start_is_never_zero():
    from perturbtensor._two_stage import _project_start

    H = feature_basis(make_features(), P).basis
    rng = np.random.default_rng(0)
    null = np.linalg.svd(H, full_matrices=True)[0][:, D:]  # orthogonal to the basis
    W = null @ rng.standard_normal((P - D, R))
    theta = _project_start(np.concatenate([W.ravel(), np.ones(R)]), H, P, R, rng)
    Bc = theta[: D * R].reshape(D, R)
    assert np.all(np.linalg.norm(Bc, axis=0) > 1e-3)
