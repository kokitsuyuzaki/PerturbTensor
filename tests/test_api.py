"""Estimator API: accessors, validation, persistence, reproducibility."""

import warnings

import numpy as np
import pytest
import torch

from perturbtensor import NotFittedError, PerturbTensor, combos_to_design, simulate_data
from perturbtensor.reference import naive_predict_loops
from perturbtensor.simulate import all_combos

P = 6
FAST = dict(n_init=1, rank=3, max_epochs=15, random_state=0, dtype="float64")


@pytest.fixture(scope="module")
def data():
    return simulate_data(orders=(0, 1, 2, 3), max_order=3, noise=0.1, seed=0)


@pytest.fixture(scope="module")
def model(data):
    names = [f"p{i}" for i in range(P)]
    genes = [f"g{i}" for i in range(20)]
    return PerturbTensor(max_order=3, **FAST).fit(
        data.X, data.Y, perturbation_names=names, gene_names=genes
    )


def test_fitted_attributes(model):
    assert model.n_genes_ == 20 and model.n_perturbations_ == P
    assert model.optimizer_ == "lbfgs"
    h = model.history_
    assert set(h) == {"epoch", "loss", "data_loss", "penalty", "time"}
    assert len(h["loss"]) == model.n_epochs_ == len(h["epoch"])
    np.testing.assert_allclose(np.add(h["data_loss"], h["penalty"]), h["loss"])
    assert h["loss"][-1] < h["loss"][0]
    assert model.objective_ <= h["loss"][-1] + 1e-12
    assert model.restart_objectives_ == [model.objective_]
    assert isinstance(model.converged_, bool)
    assert model.intercept_.shape == (20,)


def test_predict_shapes_and_components(model, data):
    pred = model.predict(data.X)
    assert pred.shape == data.Y.shape
    comps = model.predict_components(data.X)
    assert set(comps) == {"intercept", 1, 2, 3}
    total = comps["intercept"] + comps[1] + comps[2] + comps[3]
    np.testing.assert_allclose(total, pred, atol=1e-10)


def test_predictions_agree_with_naive_reference(model, data):
    """End-to-end: fitted factors pushed through the explicit-loop reference."""
    X = data.X.toarray()
    np.testing.assert_allclose(
        model.predict(X), naive_predict_loops(X, model.get_factors()), atol=1e-10
    )


def test_control_single_double_triple_decomposition(model):
    mu = model.intercept_
    A = model.main_effects()
    assert A.shape == (20, P)
    X = combos_to_design([(), (1,), (1, 4), (0, 2, 5)], P)
    pred = model.predict(X)
    np.testing.assert_allclose(pred[0], mu, atol=1e-10)
    np.testing.assert_allclose(pred[1], mu + A[:, 1], atol=1e-10)
    t14 = model.interaction_effect((1, 4))
    np.testing.assert_allclose(pred[2], mu + A[:, 1] + A[:, 4] + t14, atol=1e-10)
    pairs = model.interaction_effect([(0, 2), (0, 5), (2, 5)]).sum(axis=0)
    triple = model.interaction_effect((0, 2, 5))
    np.testing.assert_allclose(
        pred[3], mu + A[:, [0, 2, 5]].sum(axis=1) + pairs + triple, atol=1e-10
    )
    np.testing.assert_allclose(model.nonadditive_effect((0, 2, 5)), pairs + triple, atol=1e-10)
    np.testing.assert_allclose(model.nonadditive_effect((3,)), 0, atol=1e-12)


def test_effects_are_symmetric_in_perturbation_order(model):
    np.testing.assert_array_equal(
        model.interaction_effect((1, 4)), model.interaction_effect((4, 1))
    )
    base = model.interaction_effect((0, 2, 5))
    for perm in [(2, 0, 5), (5, 2, 0), (5, 0, 2)]:
        np.testing.assert_array_equal(model.interaction_effect(perm), base)
    X1 = np.zeros((1, P))
    X1[0, [0, 2, 5]] = 1
    np.testing.assert_allclose(
        model.predict(X1), model.predict(combos_to_design([(5, 2, 0)], P)), atol=1e-12
    )


def test_accessors_accept_names(model):
    np.testing.assert_array_equal(
        model.interaction_effect(("p1", "p4")), model.interaction_effect((1, 4))
    )
    np.testing.assert_array_equal(model.main_effects(["p2", "p0"]), model.main_effects([2, 0]))
    assert model.main_effects("p3").shape == (20, 1)
    assert model.interaction_effect([("p0", "p1"), (2, 3)]).shape == (2, 20)
    np.testing.assert_allclose(model.interaction_effect((3,)), model.main_effects(3)[:, 0])
    with pytest.raises(KeyError):
        model.interaction_effect(("p1", "nope"))
    with pytest.raises(IndexError):
        model.main_effects([99])
    with pytest.raises(ValueError, match="max_order"):
        model.interaction_effect((0, 1, 2, 3))
    with pytest.raises(ValueError, match="repeated"):
        model.interaction_effect((1, 1))


def test_coefficient_tensor_matches_accessors_and_is_guarded(model):
    T2 = model.coefficient_tensor(2)
    assert T2.shape == (20, P, P)
    np.testing.assert_allclose(T2[:, 1, 4], model.interaction_effect((1, 4)), atol=1e-12)
    np.testing.assert_allclose(T2, T2.transpose(0, 2, 1), atol=1e-12)
    np.testing.assert_allclose(model.coefficient_tensor(1), model.main_effects(), atol=1e-12)
    T3 = model.coefficient_tensor(3)
    np.testing.assert_allclose(T3[:, 0, 2, 5], model.interaction_effect((0, 2, 5)), atol=1e-12)
    with pytest.raises(MemoryError):
        model.coefficient_tensor(3, max_elements=100)


def test_get_factors_layout(model):
    f = model.get_factors()
    assert f["shared_gene_factors"] is True
    assert set(f["gene"]) == set(f["perturbation"]) == {1, 2, 3}
    for k in (1, 2, 3):
        assert f["gene"][k].shape == (20, 3) and f["perturbation"][k].shape == (P, 3)
        np.testing.assert_array_equal(f["gene"][k], f["gene"][1])
    assert set(f["weight"]) == {1, 2, 3}
    np.testing.assert_array_equal(f["weight"][1], np.ones(3))
    assert f["weight"][2].shape == (3,)
    # returned arrays are copies
    f["perturbation"][2][:] = 0
    assert np.abs(model.get_factors()["perturbation"][2]).max() > 0


def test_save_and_load_roundtrip(model, data, tmp_path):
    path = tmp_path / "model.pt"
    model.save(path)
    loaded = PerturbTensor.load(path)
    np.testing.assert_array_equal(loaded.predict(data.X), model.predict(data.X))
    assert loaded.get_params() == model.get_params()
    assert loaded.history_ == model.history_
    assert loaded.perturbation_names_ == model.perturbation_names_
    assert loaded.gene_names_ == model.gene_names_
    assert loaded.objective_ == model.objective_ and loaded.n_epochs_ == model.n_epochs_
    np.testing.assert_array_equal(
        loaded.interaction_effect(("p0", "p3")), model.interaction_effect((0, 3))
    )


def test_unsigned_model_and_version1_files(data, tmp_path):
    """signed_weights=False is the version-0.1 model; its files (format 1) still load."""
    m = PerturbTensor(rank=3, signed_weights=False, max_epochs=5, random_state=0)
    m.fit(data.X, data.Y)
    assert [n for n, _ in m.module_.named_parameters() if n.startswith("weight")] == []
    f = m.get_factors()
    np.testing.assert_array_equal(f["weight"][2], np.ones(3))
    np.testing.assert_allclose(
        m.interaction_effect((1, 4)),
        f["gene"][2] @ (f["perturbation"][2][1] * f["perturbation"][2][4]),
        rtol=1e-5, atol=1e-6,
    )
    path = tmp_path / "old.pt"
    m.save(path)
    payload = torch.load(path, weights_only=True)
    payload["format_version"] = 1
    del payload["params"]["signed_weights"]
    torch.save(payload, path)
    loaded = PerturbTensor.load(path)
    assert loaded.signed_weights is False
    np.testing.assert_array_equal(loaded.predict(data.X), m.predict(data.X))


def test_save_and_load_independent_ranks(data, tmp_path):
    m = PerturbTensor(
        rank=[3, 2], shared_gene_factors=False, l2_orders={2: 0.1}, max_epochs=5, random_state=0
    ).fit(data.X, data.Y)
    m.save(tmp_path / "m.pt")
    loaded = PerturbTensor.load(tmp_path / "m.pt", device="cpu")
    np.testing.assert_array_equal(loaded.predict(data.X), m.predict(data.X))
    f = loaded.get_factors()
    assert f["gene"][1].shape == (20, 3) and f["gene"][2].shape == (20, 2)
    assert f["shared_gene_factors"] is False


def test_same_seed_is_reproducible_and_seeds_differ(data):
    a = PerturbTensor(**FAST).fit(data.X, data.Y).predict(data.X)
    b = PerturbTensor(**FAST).fit(data.X, data.Y).predict(data.X)
    c = PerturbTensor(**{**FAST, "random_state": 1}).fit(data.X, data.Y).predict(data.X)
    np.testing.assert_array_equal(a, b)
    assert np.abs(a - c).max() > 1e-8


def test_minibatch_seed_reproducible(data):
    kw = dict(n_init=1, rank=3, batch_size=32, max_epochs=3, random_state=5)
    a = PerturbTensor(**kw).fit(data.X, data.Y)
    b = PerturbTensor(**kw).fit(data.X, data.Y)
    assert a.optimizer_ == "adam"
    np.testing.assert_array_equal(a.predict(data.X), b.predict(data.X))


def test_not_fitted():
    m = PerturbTensor()
    for call in (lambda: m.predict(np.zeros((1, 3))), m.main_effects, m.get_factors):
        with pytest.raises(NotFittedError):
            call()


def test_params_and_repr():
    m = PerturbTensor(rank=5, max_order=3)
    assert m.get_params()["rank"] == 5
    assert m.set_params(rank=7) is m and m.rank == 7
    assert repr(m) == "PerturbTensor(rank=7, max_order=3)"
    with pytest.raises(ValueError):
        m.set_params(nope=1)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(rank=0), "rank"),
        (dict(max_order=0), "max_order"),
        (dict(rank=[2, 3]), "shared_gene_factors=False"),
        (dict(rank=[2, 3, 4], shared_gene_factors=False), "one entry per order"),
        (dict(optimizer="sgd"), "optimizer"),
        (dict(optimizer="lbfgs", batch_size=8), "full-batch"),
        (dict(init="zeros"), "init"),
        (dict(loss="poisson"), "unknown loss"),
        (dict(l2=-1.0), "non-negative"),
        (dict(l2_orders={5: 1.0}), "max_order"),
        (dict(dtype="float16"), "dtype"),
        (dict(esp_method="x"), "esp_method"),
        (dict(n_init=0), "n_init"),
    ],
)
def test_invalid_hyperparameters(data, kwargs, match):
    with pytest.raises(ValueError, match=match):
        PerturbTensor(**kwargs).fit(data.X, data.Y)


def test_invalid_data(data):
    m = PerturbTensor(rank=2, max_epochs=2)
    with pytest.raises(ValueError, match="rows"):
        m.fit(data.X, data.Y[:-1])
    bad = data.Y.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        m.fit(data.X, bad)
    with pytest.raises(ValueError, match="sample_weight"):
        m.fit(data.X, data.Y, sample_weight=np.ones(3))
    with pytest.raises(ValueError, match="perturbation_names"):
        m.fit(data.X, data.Y, perturbation_names=["a"])
    m.fit(data.X, data.Y)
    with pytest.raises(ValueError, match="expected 6"):
        m.predict(np.zeros((2, 5)))


def test_warns_when_order_is_not_supported_by_data():
    d = simulate_data(orders=(0, 1), seed=0)
    with pytest.warns(UserWarning, match="no cell carries more than 1"):
        m = PerturbTensor(rank=2, max_order=2, l2=1e-2, dtype="float64").fit(d.X, d.Y)
    # singles alone cannot identify interactions: the penalty shrinks them to zero
    assert np.abs(m.interaction_effect(all_combos(P, 2))).max() < 1e-6


def test_additive_only_model(data):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = PerturbTensor(rank=3, max_order=1, max_epochs=10, random_state=0).fit(data.X, data.Y)
    assert set(m.predict_components(data.X)) == {"intercept", 1}
    with pytest.raises(ValueError, match="max_order"):
        m.interaction_effect((0, 1))


def test_no_intercept(data):
    m = PerturbTensor(rank=3, fit_intercept=False, max_epochs=5).fit(data.X, data.Y)
    assert np.all(m.intercept_ == 0)
    np.testing.assert_array_equal(m.predict(np.zeros((1, P))), np.zeros((1, 20)))


def test_score(model, data):
    r2 = model.score(data.X, data.Y)
    pred = model.predict(data.X)
    expected = 1 - ((data.Y - pred) ** 2).sum() / ((data.Y - data.Y.mean(0)) ** 2).sum()
    assert r2 == pytest.approx(expected)
    assert 0.5 < r2 <= 1.0


def test_float32_default_and_torch_inputs(data):
    m = PerturbTensor(rank=2, max_epochs=3, random_state=0).fit(
        torch.from_numpy(data.X.toarray()), torch.from_numpy(data.Y)
    )
    assert m.predict(data.X).dtype == np.float32
