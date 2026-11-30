# Tutorial

A small end-to-end example on synthetic data. All code is collected in
[`examples/tutorial.py`](https://github.com/kokitsuyuzaki/PerturbTensor/blob/main/examples/tutorial.py);
the outputs shown were produced by that script (float32, CPU).

## 1. Data

The model needs two matrices with one row per cell:

* `X` — binary multi-hot design, `X[n, i] = 1` if cell `n` received perturbation `i`.
  Control cells are all-zero rows.
* `Y` — expression (normalised and log-transformed for the Gaussian loss).

Here we simulate 12 perturbations and 50 genes from the model itself (rank 3), measure the
controls, all singles and 50 of the 66 pairs, and keep 16 pairs aside.

```python
import numpy as np
from perturbtensor import (PerturbTensor, combos_to_design, design_to_combos,
                           pseudobulk, simulate_data)
from perturbtensor.simulate import all_combos, evaluate_factors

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
X.shape, Y.shape                       # ((1260, 12), (1260, 50)); X is a scipy CSR matrix
design_to_combos(X[[0, 20, 260]])      # [(), (0,), (1, 11)]
```

`combos_to_design` and `design_to_combos` convert between lists of perturbation tuples and
design matrices. With real data, build `X` from your guide assignments or use
[`from_anndata`](#8-anndata).

## 2. Fit

For the Gaussian loss it is equivalent — and much faster — to fit the mean profile of each
perturbation combination, weighted by its number of cells:

```python
X_pb, Y_pb, counts = pseudobulk(X, Y)     # 63 conditions instead of 1260 cells
model = PerturbTensor(rank=3, max_order=2, n_init=5, random_state=0)
model.fit(X_pb, Y_pb, sample_weight=counts)

model.n_epochs_, model.converged_, model.optimizer_   # (18, True, 'lbfgs')
model.restart_objectives_      # [0.196, 0.196, 0.196, 1.1218, 0.196]
model.history_["loss"][0], model.history_["loss"][-1]  # (5.7482, 0.196)
```

`model.fit(X, Y)` on the individual cells gives the same solution. Use
`optimizer="adam", batch_size=...` when the data do not fit in memory.

One of the five restarts ended in a clearly worse local minimum (1.12 instead of 0.196).
This happens when `rank` equals the true rank, which is why several restarts are the default
(`n_init=5`); see the
[limitations](https://github.com/kokitsuyuzaki/PerturbTensor#limitations).

## 3. Predict combinations that were never measured

```python
X_test = combos_to_design(test_pairs, P)
truth = evaluate_factors(test_pairs, sim.factors)     # noiseless ground truth
parts = model.predict_components(X_test)              # {"intercept", 1, 2}

def r2(estimate):
    return 1 - ((estimate - truth) ** 2).sum() / ((truth - truth.mean(0)) ** 2).sum()

r2(parts["intercept"] + parts[1])   # 0.744  additive prediction
r2(model.predict(X_test))           # 1.000  with the learned interactions
```

`predict_components` splits a prediction into the baseline, the sum of main effects and the
sum of interaction terms of each order.

## 4. Effects and factors

```python
model.main_effects().shape                    # (50, 12)   A = U V^T
i, j = test_pairs[0]
model.interaction_effect((i, j)).shape        # (50,)      T2[:, i, j]
model.interaction_effect(test_pairs[:3]).shape  # (3, 50)
model.nonadditive_effect((i, j))              # all order >= 2 terms of that combination

factors = model.get_factors()
factors["gene"][1].shape                      # (50, 3)  U, shared by all orders
{k: v.shape for k, v in factors["perturbation"].items()}   # {1: (12, 3), 2: (12, 3)}
factors["weight"][2].shape                    # (3,)  signed weights of the pairwise components
```

Pass `perturbation_names=` / `gene_names=` to `fit` to address perturbations by name.
Factors are only defined up to permutation, scale and sign; compare models through effects or
predictions.

## 5. Ablation: independent gene factors

`shared_gene_factors=False` gives the interaction term its own gene factors. Everything else
is unchanged, so the two variants can be compared directly:

```python
for shared in (True, False):
    m = PerturbTensor(rank=3, shared_gene_factors=shared, n_init=5, random_state=0)
    m.fit(X_pb, Y_pb, sample_weight=counts)
    print(shared, r2(m.predict(X_test)))
```

In the tutorial script (noise raised to 1.0) the held-out R² was 0.999 / 0.997
(shared / independent) with 20 cells per condition and 0.984 / 0.971 with 2 cells. This is a
single simulated data set, generated with shared factors; it illustrates the workflow and is
not a benchmark.

## 6. Higher orders

```python
sim3 = simulate_data(n_genes=50, n_perturbations=8, rank=3, max_order=3,
                     orders=(0, 1, 2, 3), n_cells_per_combo=5, noise=0.3, seed=3)
X3, Y3, n3 = pseudobulk(sim3.X, sim3.Y)
m3 = PerturbTensor(rank=6, max_order=3, l2_orders={3: 1e-2}, random_state=0)
m3.fit(X3, Y3, sample_weight=n3)

m3.predict_components(combos_to_design([(0, 1, 2)], 8))   # keys: "intercept", 1, 2, 3
m3.interaction_effect((0, 1, 2))                          # pure three-way coefficient
m3.score(sim3.X, sim3.Y_mean)                             # 0.9996
```

`l2_orders` sets the penalty of each order separately; higher orders are usually supported by
fewer cells and benefit from stronger regularisation.

## 7. Save and load

```python
model.save("model.pt")
model = PerturbTensor.load("model.pt")            # device="cpu" to move a GPU model
```

## 8. AnnData

```python
from perturbtensor import from_anndata

# adata.obs["perturbation"]: "ctrl", "KLF1", "KLF1+GATA1", ...
X, Y, perts, genes = from_anndata(adata, perturbation_key="perturbation",
                                  delimiter="+", control_labels=("ctrl",))
X_pb, Y_pb, counts = pseudobulk(X, Y)
model = PerturbTensor(rank=20, random_state=0)
model.fit(X_pb, Y_pb, sample_weight=counts, perturbation_names=perts, gene_names=genes)

adata.layers["perturbtensor_pred"] = model.predict(X)
adata.varm["perturbtensor_gene_factors"] = model.get_factors()["gene"][1]
model.interaction_effect(("KLF1", "GATA1"))
```

`from_anndata` reads `adata.X` (or `layer=`) and densifies it, so subset to highly variable
genes first. A runnable version is in
[`examples/anndata_example.py`](https://github.com/kokitsuyuzaki/PerturbTensor/blob/main/examples/anndata_example.py).

## 9. External perturbation features

If only some pairs were measured, a perturbation that occurs in none of them has no pairwise
factors and its pairs are predicted additively. External features (one row per perturbation)
can supply them: the pairwise factors are restricted to $W^{(2)} = HB$ with $H$ the leading
left singular vectors of the feature matrix.

```python
import numpy as np
from perturbtensor import PerturbTensor, combos_to_design
from perturbtensor.features import feature_basis
from perturbtensor.simulate import all_combos, evaluate_factors, simulate_factors

P, G, R, d = 12, 50, 2, 3
rng = np.random.default_rng(0)
F = rng.standard_normal((P, d)) @ rng.standard_normal((d, 30))   # features of rank 3
H = feature_basis(F, P).basis                                    # (P, d), orthonormal

truth = simulate_factors(G, P, R, max_order=2, seed=1, signed_weights=True)
truth["perturbation"][2] = H @ rng.standard_normal((d, R))       # W_2 in the span of H

pairs = all_combos(P, 2)
train = [c for c in pairs if 11 not in c][::2]     # perturbation 11 is never in a pair
combos = [()] + [(i,) for i in range(P)] + train
X = combos_to_design(combos, P)
Y = evaluate_factors(combos, truth) + 0.05 * rng.standard_normal((len(combos), G))

model = PerturbTensor(rank=R, feature_rank=d, estimation="two_stage_refine",
                      dtype="float64", random_state=0)
model.fit(X, Y, perturbation_features=F)
model.interaction_effect((0, 11))    # non-zero although 11 was never observed in a pair

info = model.get_feature_factors()   # "basis" H, "singular_values", "coefficients" B,
                                     # "perturbation" W = H B, "zero_rows", "missing"
```

The complete script, including the comparison with the unrestricted model and with shuffled
features, is [`examples/perturbation_features.py`](https://github.com/kokitsuyuzaki/PerturbTensor/blob/main/examples/perturbation_features.py).
Here the truth was generated inside the span of $H$. With real features that is an assumption:
always compare with a row-shuffled feature matrix and a random basis of the same rank.

## 10. GPU

```python
model = PerturbTensor(rank=20, device="cuda")     # or device="auto"
```

Results agree with the CPU up to floating-point error. Use `dtype="float64"` when you need
tight numerical reproducibility.
