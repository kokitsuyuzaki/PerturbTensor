"""Factorised implementation vs. naive reference (explicit coefficient tensors)."""

import itertools

import numpy as np
import pytest
import torch

from conftest import G, P, make_factors, module_from_factors
from perturbtensor.design import combos_to_design, padded_indices
from perturbtensor.reference import (
    coefficient_tensor,
    naive_components,
    naive_predict,
    naive_predict_loops,
)
from perturbtensor.simulate import all_combos


def design(combos):
    X = combos_to_design(combos, P)
    return torch.from_numpy(X.toarray()).double(), torch.from_numpy(padded_indices(X))


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("max_order", [1, 2, 3, 4])
@pytest.mark.parametrize("esp_method", ["auto", "dp", "newton"])
def test_prediction_matches_naive(shared, max_order, esp_method):
    combos = [c for k in range(5) for c in all_combos(P, k)]
    factors = make_factors(max_order=max_order, shared=shared, seed=3)
    module = module_from_factors(factors, esp_method)
    X, idx = design(combos)
    fast = module(idx)
    torch.testing.assert_close(fast, naive_predict(X, factors), rtol=1e-10, atol=1e-10)
    loops = naive_predict_loops(X.numpy(), {
        "intercept": factors["intercept"].numpy(),
        "gene": {k: v.numpy() for k, v in factors["gene"].items()},
        "perturbation": {k: v.numpy() for k, v in factors["perturbation"].items()},
    })
    np.testing.assert_allclose(fast.detach().numpy(), loops, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("shared", [True, False])
def test_components_match_naive(shared, combos_upto3):
    factors = make_factors(max_order=3, shared=shared, seed=4)
    module = module_from_factors(factors)
    X, idx = design(combos_upto3)
    fast, naive = module.components(idx), naive_components(X, factors)
    assert set(fast) == set(naive) == {1, 2, 3}
    for k in fast:
        torch.testing.assert_close(fast[k], naive[k], rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize(
    "n_perturbed, expected_nonzero",
    [(0, set()), (1, {1}), (2, {1, 2}), (3, {1, 2, 3})],
)
def test_each_perturbation_multiplicity(n_perturbed, expected_nonzero):
    """Controls, singles, doubles and triples activate exactly the right orders."""
    factors = make_factors(max_order=3, seed=5)
    module = module_from_factors(factors)
    combos = all_combos(P, n_perturbed)
    X, idx = design(combos)
    comps = module.components(idx)
    for k, comp in comps.items():
        if k in expected_nonzero:
            assert comp.abs().min() > 0
        else:
            assert torch.count_nonzero(comp) == 0
    torch.testing.assert_close(module(idx), naive_predict(X, factors), rtol=1e-10, atol=1e-10)
    if n_perturbed == 0:
        torch.testing.assert_close(module(idx)[0], factors["intercept"])


def test_single_and_pair_predictions_are_explicit_coefficients():
    """mu + A[:, i] for singles; mu + A_i + A_j + T2[:, i, j] for pairs."""
    f = make_factors(max_order=2, seed=6)
    module = module_from_factors(f)
    A = coefficient_tensor(f["gene"][1], f["perturbation"][1], 1)
    T2 = coefficient_tensor(f["gene"][2], f["perturbation"][2], 2)
    assert A.shape == (G, P) and T2.shape == (G, P, P)
    _, idx = design([(2,), (1, 4)])
    pred = module(idx)
    torch.testing.assert_close(pred[0], f["intercept"] + A[:, 2])
    torch.testing.assert_close(pred[1], f["intercept"] + A[:, 1] + A[:, 4] + T2[:, 1, 4])


@pytest.mark.parametrize("order", [2, 3])
def test_coefficient_tensor_is_partially_symmetric(order):
    f = make_factors(max_order=3, seed=7)
    T = coefficient_tensor(f["gene"][order], f["perturbation"][order], order)
    for perm in itertools.permutations(range(order)):
        torch.testing.assert_close(T, T.permute(0, *[p + 1 for p in perm]))
    # entries with a repeated perturbation index are zeroed
    assert torch.count_nonzero(T[:, 0, 0]) == 0


def test_prediction_is_invariant_to_perturbation_order():
    """Symmetry: relabelling perturbations consistently leaves predictions unchanged,
    and the order in which a cell's perturbations are listed is irrelevant."""
    f = make_factors(max_order=3, seed=8)
    module = module_from_factors(f)
    combos = all_combos(P, 3)
    idx = torch.from_numpy(padded_indices(combos_to_design(combos, P)))
    base = module(idx)
    for perm in ([2, 0, 1], [1, 2, 0], [2, 1, 0]):
        torch.testing.assert_close(module(idx[:, perm]), base, rtol=1e-12, atol=1e-12)
    # padding position must not matter either
    pairs = torch.tensor([[0, 3, P], [P, 3, 0], [3, P, 0]])
    out = module(pairs)
    torch.testing.assert_close(out[0], out[1], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(out[0], out[2], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("esp_method", ["auto", "dp", "newton"])
def test_gradients_match_naive(shared, esp_method, combos_upto3):
    """Autograd gradients of the loss agree between the two implementations."""
    X, idx = design(combos_upto3)
    gen = torch.Generator().manual_seed(0)
    Y = torch.randn((X.shape[0], G), generator=gen, dtype=torch.float64)

    factors = make_factors(max_order=3, shared=shared, seed=9, requires_grad=True)
    loss_naive = 0.5 * ((naive_predict(X, factors) - Y) ** 2).sum(dim=1).mean()
    leaves = [factors["intercept"]]
    leaves += [factors["gene"][1]] if shared else [factors["gene"][k] for k in (1, 2, 3)]
    leaves += [factors["perturbation"][k] for k in (1, 2, 3)]
    grads_naive = torch.autograd.grad(loss_naive, leaves)

    module = module_from_factors(_detach(factors), esp_method)
    loss_fast = 0.5 * ((module(idx) - Y) ** 2).sum(dim=1).mean()
    params = [module.intercept]
    params += [module.gene_factor(1)] if shared else [module.gene_factor(k) for k in (1, 2, 3)]
    params += [module.pert_factor(k) for k in (1, 2, 3)]
    grads_fast = torch.autograd.grad(loss_fast, params)

    torch.testing.assert_close(loss_fast, loss_naive, rtol=1e-12, atol=1e-12)
    for gf, gn in zip(grads_fast, grads_naive, strict=True):
        assert gn.abs().max() > 0
        torch.testing.assert_close(gf, gn, rtol=1e-9, atol=1e-9)


def _detach(factors):
    return {
        "intercept": factors["intercept"].detach(),
        "gene": {k: v.detach() for k, v in factors["gene"].items()},
        "perturbation": {k: v.detach() for k, v in factors["perturbation"].items()},
        "shared_gene_factors": factors["shared_gene_factors"],
    }


def test_module_gradcheck(combos_upto3):
    """Finite-difference check of the factorised forward pass."""
    f = make_factors(max_order=3, seed=10)
    module = module_from_factors(f)
    idx = torch.from_numpy(padded_indices(combos_to_design(combos_upto3[::3], P)))
    names = [n for n, _ in module.named_parameters()]

    def fn(*tensors):
        return torch.func.functional_call(module, dict(zip(names, tensors, strict=True)), (idx,))

    inputs = tuple(p.detach().clone().requires_grad_(True) for p in module.parameters())
    assert torch.autograd.gradcheck(fn, inputs)
