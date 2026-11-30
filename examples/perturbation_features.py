"""Pairwise interactions of perturbations that were never observed in a pair.

The pairwise perturbation factors are restricted to the span of external
features, W_2 = H B.  The example compares, on held-out pairs,

* the unrestricted model,
* the model with the true features,
* the model with row-shuffled features (same rank, wrong assignment).

Run:  python examples/perturbation_features.py
"""

import numpy as np

from perturbtensor import PerturbTensor, combos_to_design
from perturbtensor.features import feature_basis
from perturbtensor.simulate import all_combos, evaluate_factors, simulate_factors

P, G, R, D = 12, 50, 2, 3
rng = np.random.default_rng(0)
F = rng.standard_normal((P, D)) @ rng.standard_normal((D, 30))
H = feature_basis(F, P).basis

truth = simulate_factors(G, P, R, max_order=2, seed=1, signed_weights=True)
truth["perturbation"][2] = H @ rng.standard_normal((D, R))

pairs = all_combos(P, 2)
train = [c for c in pairs if 11 not in c][::2]  # perturbation 11 only occurs alone
held_seen = [c for c in pairs if 11 not in c][1::2]
held_isolated = [c for c in pairs if 11 in c]
combos = [()] + [(i,) for i in range(P)] + train
X = combos_to_design(combos, P)
Y = evaluate_factors(combos, truth) + 0.05 * rng.standard_normal((len(combos), G))


def interaction(factors, combos):
    u = factors["gene"][2] * factors["weight"][2]
    w = factors["perturbation"][2]
    return np.stack([u @ (w[i] * w[j]) for i, j in combos])


def error(model, combos):
    true = interaction(truth, combos)
    return np.linalg.norm(model.interaction_effect(combos) - true) / np.linalg.norm(true)


settings = dict(rank=R, estimation="two_stage_refine", dtype="float64", random_state=0, l2=1e-4)
models = {
    "no features": PerturbTensor(**settings).fit(X, Y),
    "features": PerturbTensor(feature_rank=D, **settings).fit(X, Y, perturbation_features=F),
    "shuffled features": PerturbTensor(feature_rank=D, **settings).fit(
        X, Y, perturbation_features=F[rng.permutation(P)]
    ),
}
print(f"{len(train)} of {len(pairs)} pairs observed; perturbation 11 is in none of them")
print("relative error of the interaction coefficients (1 = as bad as predicting zero)")
print(f"{'':20s}{'other held-out pairs':>22s}{'pairs with 11':>16s}")
for name, model in models.items():
    print(f"{name:20s}{error(model, held_seen):22.3f}{error(model, held_isolated):16.3f}")

info = models["features"].get_feature_factors()
print("H", info["basis"].shape, " B", info["coefficients"].shape,
      " singular values", np.round(info["singular_values"][:D], 2))
