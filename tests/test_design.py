import numpy as np
import pytest
import scipy.sparse as sp
import torch

from perturbtensor import (
    PerturbTensor,
    combos_to_design,
    design_to_combos,
    padded_indices,
    pseudobulk,
    simulate_data,
)
from perturbtensor.design import as_csr_design

COMBOS = [(), (0,), (2,), (0, 2), (1, 2, 3)]


def test_combos_roundtrip():
    X = combos_to_design(COMBOS, 4)
    assert X.shape == (5, 4)
    assert design_to_combos(X) == COMBOS
    # order inside a combination is irrelevant
    assert design_to_combos(combos_to_design([(3, 1, 2)], 4)) == [(1, 2, 3)]


def test_padded_indices():
    idx = padded_indices(combos_to_design(COMBOS, 4))
    expected = np.array([[4, 4, 4], [0, 4, 4], [2, 4, 4], [0, 2, 4], [1, 2, 3]])
    np.testing.assert_array_equal(idx, expected)
    # all-control design still has one (padding) slot
    assert padded_indices(np.zeros((3, 4))).shape == (3, 1)


@pytest.mark.parametrize(
    "convert",
    [
        lambda X: X,
        lambda X: X.toarray(),
        lambda X: X.toarray().astype(bool),
        lambda X: sp.coo_matrix(X),
        lambda X: torch.from_numpy(X.toarray()),
        lambda X: X.toarray().tolist(),
    ],
)
def test_input_formats_are_equivalent(convert):
    X = combos_to_design(COMBOS, 4)
    np.testing.assert_array_equal(padded_indices(convert(X)), padded_indices(X))


def test_invalid_designs():
    with pytest.raises(ValueError, match="binary"):
        as_csr_design(np.array([[0, 2], [1, 0]]))
    with pytest.raises(ValueError, match="2-dimensional"):
        as_csr_design(np.array([0, 1]))
    with pytest.raises(ValueError, match="expected 3"):
        as_csr_design(np.zeros((2, 4)), n_perturbations=3)
    with pytest.raises(ValueError, match="repeated"):
        combos_to_design([(1, 1)], 4)
    with pytest.raises(ValueError, match="out of range"):
        combos_to_design([(4,)], 4)


def test_pseudobulk_groups_and_means():
    combos = [(0,), (), (0,), (1, 0), (), (0, 1)]
    X = combos_to_design(combos, 3)
    Y = np.arange(12, dtype=np.float64).reshape(6, 2)
    Xu, Ym, counts = pseudobulk(X, Y)
    assert design_to_combos(Xu) == [(0,), (), (0, 1)]  # order of first appearance
    np.testing.assert_array_equal(counts, [2, 2, 2])
    np.testing.assert_allclose(Ym, [Y[[0, 2]].mean(0), Y[[1, 4]].mean(0), Y[[3, 5]].mean(0)])


def test_pseudobulk_fit_is_equivalent_to_cell_level_fit():
    """For the Gaussian loss, weighted pseudo-bulk and cell-level objectives
    differ by a constant, so the fitted models coincide."""
    d = simulate_data(n_cells_per_combo=7, noise=0.3, seed=0)
    kwargs = dict(
        n_init=1, rank=4, l2=1e-2, dtype="float64", random_state=0, tol=1e-12, max_epochs=300
    )
    cell = PerturbTensor(**kwargs).fit(d.X, d.Y)
    Xu, Ym, counts = pseudobulk(d.X, d.Y)
    bulk = PerturbTensor(**kwargs).fit(Xu, Ym, sample_weight=counts)
    np.testing.assert_allclose(bulk.predict(Xu), cell.predict(Xu), atol=1e-4)
    assert cell.history_["penalty"][0] == pytest.approx(bulk.history_["penalty"][0])
