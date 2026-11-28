import numpy as np
import pytest
import torch

from perturbtensor.simulate import all_combos, simulate_factors

G, P, R = 20, 6, 2


def pytest_collection_modifyitems(config, items):
    if torch.cuda.is_available():
        return
    skip = pytest.mark.skip(reason="CUDA is not available")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def sizes():
    return G, P, R


@pytest.fixture
def combos_upto3():
    """Control, all singles, all pairs and all triples of P=6 perturbations."""
    return [c for k in range(4) for c in all_combos(P, k)]


def make_factors(max_order=3, shared=True, seed=0, as_torch=True, requires_grad=False):
    f = simulate_factors(G, P, R, max_order=max_order, shared_gene_factors=shared, seed=seed)
    if not as_torch:
        return f

    def leaf(a):
        return torch.tensor(np.asarray(a), dtype=torch.float64, requires_grad=requires_grad)

    gene = {}
    shared_leaf = leaf(f["gene"][1])
    for k in f["gene"]:
        gene[k] = shared_leaf if shared else leaf(f["gene"][k])
    return {
        "intercept": leaf(f["intercept"]),
        "gene": gene,
        "perturbation": {k: leaf(v) for k, v in f["perturbation"].items()},
        "shared_gene_factors": shared,
    }


def module_from_factors(factors, esp_method="auto"):
    """Build a float64 FactorModule holding the given (torch) factors."""
    from perturbtensor.factors import FactorModule

    orders = sorted(factors["perturbation"])
    shared = factors["shared_gene_factors"]
    module = FactorModule(
        n_genes=factors["intercept"].shape[0],
        n_perturbations=factors["perturbation"][1].shape[0],
        ranks={k: factors["perturbation"][k].shape[1] for k in orders},
        shared_gene_factors=shared,
        esp_method=esp_method,
        dtype=torch.float64,
    )
    with torch.no_grad():
        module.intercept.copy_(factors["intercept"])
        for k in orders:
            module.pert_factor(k).copy_(factors["perturbation"][k])
            module.gene_factor(k).copy_(factors["gene"][k])
    return module
