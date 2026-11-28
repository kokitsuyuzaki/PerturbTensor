"""Quickstart: predict held-out double perturbations on synthetic data.

Run with ``python examples/quickstart.py``.
"""

import numpy as np

from perturbtensor import PerturbTensor, combos_to_design, pseudobulk, simulate_data
from perturbtensor.simulate import all_combos, evaluate_factors

P = 12  # candidate perturbations
rng = np.random.default_rng(0)

# --- 1. Design: controls, all singles and 75% of the pairs ------------------
pairs = all_combos(P, 2)
order = rng.permutation(len(pairs))
n_test = len(pairs) // 4
test_pairs = [pairs[i] for i in order[:n_test]]
train_pairs = [pairs[i] for i in order[n_test:]]
train_combos = [()] + all_combos(P, 1) + train_pairs

data = simulate_data(
    n_genes=50, n_perturbations=P, rank=3, combos=train_combos,
    n_cells_per_combo=20, noise=0.3, seed=1,
)
print(f"cells: {data.X.shape[0]}, perturbations: {data.X.shape[1]}, genes: {data.Y.shape[1]}")

# --- 2. Fit ------------------------------------------------------------------
# For the Gaussian loss, cells with the same perturbations can be collapsed
# into weighted pseudo-bulk profiles without changing the solution.
X_pb, Y_pb, counts = pseudobulk(data.X, data.Y)
model = PerturbTensor(rank=3, max_order=2, n_init=5, random_state=0)
model.fit(X_pb, Y_pb, sample_weight=counts)
print(f"epochs: {model.n_epochs_}, converged: {model.converged_}, "
      f"objective: {model.objective_:.4f}")

# --- 3. Predict unseen pairs -------------------------------------------------
X_test = combos_to_design(test_pairs, P)
truth = evaluate_factors(test_pairs, data.factors)  # noiseless ground truth
pred = model.predict(X_test)
parts = model.predict_components(X_test)
additive = parts["intercept"] + parts[1]


def r2(estimate):
    return 1 - ((estimate - truth) ** 2).sum() / ((truth - truth.mean(0)) ** 2).sum()


print(f"held-out pairs: {len(test_pairs)}")
print(f"  R2 additive part only : {r2(additive):.3f}")
print(f"  R2 full model         : {r2(pred):.3f}")

# --- 4. Inspect effects ------------------------------------------------------
i, j = test_pairs[0]
print(f"main effects matrix: {model.main_effects().shape}")
print(f"interaction effect of pair ({i}, {j}): {model.interaction_effect((i, j)).shape}")
true_t2 = data.factors["gene"][2] @ (
    data.factors["perturbation"][2][i] * data.factors["perturbation"][2][j]
)
corr = np.corrcoef(model.interaction_effect((i, j)), true_t2)[0, 1]
print(f"correlation with the true interaction coefficients: {corr:.3f}")
