import numpy as np
import pytest
import scipy.sparse as sp

from perturbtensor import PerturbTensor, design_from_labels, design_to_combos, from_anndata


def test_design_from_labels():
    labels = ["ctrl", "KLF1", "GATA1+KLF1", "KLF1+ctrl", " TAL1 + GATA1 ", "KLF1+KLF1"]
    X, names = design_from_labels(labels)
    assert names == ["GATA1", "KLF1", "TAL1"]
    assert design_to_combos(X) == [(), (1,), (0, 1), (1,), (0, 2), (1,)]


def test_design_from_labels_fixed_columns():
    X, names = design_from_labels(["B", "ctrl"], perturbation_names=["A", "B", "C"])
    assert names == ["A", "B", "C"] and X.shape == (2, 3)
    assert design_to_combos(X) == [(1,), ()]
    with pytest.raises(ValueError, match="unknown perturbation"):
        design_from_labels(["Z"], perturbation_names=["A"])


@pytest.mark.parametrize("sparse", [False, True])
def test_from_anndata_end_to_end(sparse):
    ad = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    labels = ["ctrl", "A", "B", "C", "A+B", "A+C", "B+C"] * 6
    expr = rng.standard_normal((len(labels), 12)).astype(np.float32)
    adata = ad.AnnData(
        X=sp.csr_matrix(expr) if sparse else expr,
        obs=pd.DataFrame({"perturbation": labels}, index=[f"c{i}" for i in range(len(labels))]),
        var=pd.DataFrame(index=[f"g{i}" for i in range(12)]),
    )
    adata.layers["scaled"] = expr * 2

    X, Y, perts, genes = from_anndata(adata, "perturbation")
    assert perts == ["A", "B", "C"] and genes[:2] == ["g0", "g1"]
    assert X.shape == (42, 3) and Y.shape == (42, 12) and Y.dtype == np.float32
    np.testing.assert_allclose(Y, expr)
    np.testing.assert_allclose(from_anndata(adata, "perturbation", layer="scaled")[1], expr * 2)
    with pytest.raises(KeyError):
        from_anndata(adata, "missing")

    model = PerturbTensor(rank=3, max_epochs=20, random_state=0)
    model.fit(X, Y, perturbation_names=perts, gene_names=genes)
    assert model.predict(X).shape == (42, 12)
    np.testing.assert_allclose(
        model.interaction_effect(("A", "B")), model.interaction_effect((0, 1))
    )
