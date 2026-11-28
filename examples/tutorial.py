"""Code of docs/tutorial.md in one script. Run with ``python examples/tutorial.py``."""

import os
import tempfile

import numpy as np

from perturbtensor import (
    PerturbTensor,
    combos_to_design,
    design_to_combos,
    pseudobulk,
    simulate_data,
)
from perturbtensor.simulate import all_combos, evaluate_factors

# ---------------------------------------------------------------- 1. data
P = 12
rng = np.random.default_rng(0)
pairs = all_combos(P, 2)
order = rng.permutation(len(pairs))
test_pairs = [pairs[i] for i in order[:16]]
train_pairs = [pairs[i] for i in order[16:]]

sim = simulate_data(
    n_genes=50, n_perturbations=P, rank=3,
    combos=[()] + all_combos(P, 1) + train_pairs,
    n_cells_per_combo=20, noise=0.3, seed=1,
)
X, Y = sim.X, sim.Y
print("1.", X.shape, Y.shape, type(X).__name__)
print("   first rows:", design_to_combos(X[[0, 20, 260]]))

# ----------------------------------------------------------------- 2. fit
X_pb, Y_pb, counts = pseudobulk(X, Y)
print("2.", X_pb.shape, counts[:3])
model = PerturbTensor(rank=3, max_order=2, n_init=5, random_state=0)
model.fit(X_pb, Y_pb, sample_weight=counts)
print("   ", model)
print("    epochs", model.n_epochs_, "converged", model.converged_,
      "optimizer", model.optimizer_)
print("    restart objectives", np.round(model.restart_objectives_, 4))
print("    loss first/last", round(model.history_["loss"][0], 4),
      round(model.history_["loss"][-1], 4))

# ------------------------------------------------------- 3. held-out pairs
X_test = combos_to_design(test_pairs, P)
truth = evaluate_factors(test_pairs, sim.factors)
parts = model.predict_components(X_test)


def r2(estimate):
    return 1 - ((estimate - truth) ** 2).sum() / ((truth - truth.mean(0)) ** 2).sum()


print("3. additive R2", round(r2(parts["intercept"] + parts[1]), 3),
      "full R2", round(r2(model.predict(X_test)), 3))

# ----------------------------------------------------------- 4. effects
i, j = test_pairs[0]
print("4.", model.main_effects().shape, model.interaction_effect((i, j)).shape,
      model.interaction_effect(test_pairs[:3]).shape)
factors = model.get_factors()
print("   ", {k: v.shape for k, v in factors["perturbation"].items()},
      factors["gene"][1].shape)

# ------------------------------------------------- 5. shared vs independent
for shared in (True, False):
    for n_cells in (20, 2):
        d = simulate_data(
            n_genes=50, n_perturbations=P, rank=3, factors=sim.factors,
            combos=[()] + all_combos(P, 1) + train_pairs,
            n_cells_per_combo=n_cells, noise=1.0, seed=2,
        )
        m = PerturbTensor(rank=3, shared_gene_factors=shared, n_init=5, random_state=0)
        Xd, Yd, nd = pseudobulk(d.X, d.Y)
        m.fit(Xd, Yd, sample_weight=nd)
        print(f"5. shared={shared!s:5} cells/condition={n_cells:2d} "
              f"held-out R2={r2(m.predict(X_test)):.3f}")

# ------------------------------------------------------ 6. third order
sim3 = simulate_data(
    n_genes=50, n_perturbations=8, rank=3, max_order=3, orders=(0, 1, 2, 3),
    n_cells_per_combo=5, noise=0.3, seed=3,
)
m3 = PerturbTensor(rank=6, max_order=3, l2_orders={3: 1e-2}, random_state=0)
X3, Y3, n3 = pseudobulk(sim3.X, sim3.Y)
m3.fit(X3, Y3, sample_weight=n3)
parts3 = m3.predict_components(combos_to_design([(0, 1, 2)], 8))
print("6.", {k: np.round(np.abs(v).mean(), 3) for k, v in parts3.items()})
print("   R2 vs noiseless truth", round(m3.score(sim3.X, sim3.Y_mean), 4))

# ---------------------------------------------------------- 7. save / load
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "model.pt")
    model.save(path)
    again = PerturbTensor.load(path)
print("7.", np.array_equal(again.predict(X_test), model.predict(X_test)))
