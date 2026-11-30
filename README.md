# PerturbTensor

[![CI](https://github.com/kokitsuyuzaki/PerturbTensor/actions/workflows/ci.yml/badge.svg)](https://github.com/kokitsuyuzaki/PerturbTensor/actions/workflows/ci.yml)

Coupled low-rank tensor regression for higher-order genetic interaction analysis in Perturb-seq.

PerturbTensor fits one regression model to **single and combinatorial perturbation data
together**. Main effects and non-additive interactions are factorised with **gene factors
shared across interaction orders**, so gene programs learned from abundant single-perturbation
cells constrain the interaction terms, and the effect of combinations that were never measured
can be predicted. Coefficient tensors are never materialised.

> **Status:** early proof of concept (Gaussian loss). The API may change.

## Model

Let $`N`$ be the number of cells (or samples), $`G`$ genes, $`P`$ candidate perturbations and $`R`$
the latent rank. The inputs are a binary multi-hot design $`X \in \{0,1\}^{N \times P}`$
(all-zero rows are unperturbed controls) and an expression matrix $`Y \in \mathbb{R}^{N \times G}`$.

```math
\hat y_{ng} = \mu_g + \sum_i X_{ni} A_{gi}
            + \sum_{i \lt j} X_{ni} X_{nj}\, T^{(2)}_{gij}
            + \sum_{i \lt j \lt l} X_{ni} X_{nj} X_{nl}\, T^{(3)}_{gijl} + \cdots
```

```math
A_{gi} = \sum_{r=1}^{R} U_{gr} V_{ir}, \qquad
T^{(k)}_{g i_1 \cdots i_k} = \sum_{r=1}^{R} \lambda^{(k)}_r U_{gr} \prod_{q=1}^{k} W^{(k)}_{i_q r}
```

| Symbol | Shape | Meaning |
| --- | --- | --- |
| $`\mu`$ | $`G`$ | baseline (control) expression |
| $`U`$ | $`G \times R`$ | gene factors (expression programs), **shared by all orders** |
| $`V`$ | $`P \times R`$ | perturbation factors of the main effects |
| $`W^{(k)}`$ | $`P \times R`$ | perturbation factors of the order-$`k`$ interaction |
| $`\lambda^{(k)}`$ | $`R`$ | signed component weights; learned for even $`k`$, fixed at 1 for odd $`k`$ |

* Main effects ($`A`$) and non-additive interactions ($`T^{(k)}`$, $`k \ge 2`$) are separate terms.
* $`T^{(k)}`$ is symmetric in its perturbation indices (a partially symmetric CP tensor), so
  the model does not depend on the order in which perturbations are listed.
* Only distinct indices $`i_1 \lt \dots \lt i_k`$ enter: a perturbation does not interact with itself.
* For even $`k`$ the product $`\prod_q W^{(k)}_{i_q r}`$ cannot change sign, so the signed weight
  $`\lambda^{(k)}_r`$ lets an interaction component have either sign relative to the gene
  program it shares with the main effects (`signed_weights=False` fixes all weights at 1).
* `shared_gene_factors=False` gives every order its own $`U^{(k)}`$ (for ablation studies).

The model is a coupled matrix–tensor factorisation and is closely related to partially
symmetric CP decomposition, multi-output tensor regression and higher-order factorization
machines.

### Objective

```math
\min_{\mu, U, V, W}\;
\frac{1}{2\sum_n w_n} \sum_n w_n \lVert y_n - \hat y_n \rVert_2^2
+ \frac{\lambda_U}{2} \lVert U \rVert_F^2
+ \frac{\lambda_1}{2} \lVert V \rVert_F^2
+ \sum_{k \ge 2} \frac{\alpha_k}{2} \big( \lVert W^{(k)} \rVert_F^2 + \lVert \lambda^{(k)} \rVert_2^2 \big)
```

with optional sample weights $`w_n`$ and a separate penalty $`\alpha_k`$ per order (`l2_orders`;
$`\lambda_U`$ is `l2_gene`, $`\lambda_1`$ the order-1 penalty).

### Computation without coefficient tensors

With $`S_n`$ the perturbations of cell $`n`$, the order-$`k`$ part of the prediction is
$`\sum_r U_{gr}\, e_k\big(\{W^{(k)}_{ir} : i \in S_n\}\big)`$, where $`e_k`$ is the elementary
symmetric polynomial of degree $`k`$:

* order 2 uses the factorization-machines identity
  $`e_2(z) = \tfrac12\big[(\sum_i z_i)^2 - \sum_i z_i^2\big]`$;
* higher orders use the dynamic programme $`e_j \leftarrow e_j + z_i\, e_{j-1}`$
  (subtraction-free and stable); Newton's identities are available as an alternative.

The design is stored as an $`N \times L`$ index array ($`L`$ = largest number of perturbations in
one cell). One pass costs $`O(N L R k + N R G)`$ time; memory is $`O((G + kP)R)`$ for the
parameters, never $`O(G P^k)`$.

## Installation

```bash
git clone https://github.com/kokitsuyuzaki/PerturbTensor.git
cd PerturbTensor
pip install -e .                # core: numpy, scipy, torch
pip install -e ".[anndata]"     # + AnnData helpers
pip install -e ".[dev]"         # + tests, docs, linting
```

Python ≥ 3.10 and PyTorch ≥ 2.0. Install a CUDA build of PyTorch first if you want GPU support.
The package is not on PyPI yet.

## Quick start

```python
from perturbtensor import PerturbTensor

model = PerturbTensor(
    rank=10,
    max_order=2,
    shared_gene_factors=True,
    device="cpu",          # "cuda" or "auto"
    random_state=42,
)
model.fit(X_train, Y_train)     # X: (N, P) binary multi-hot, Y: (N, G) expression
Y_pred = model.predict(X_test)  # works for combinations absent from the training data
```

`X` may be a NumPy array, a SciPy sparse matrix or a torch tensor. Controls, single, double
and higher-order perturbed cells are simply stacked in the same matrices.

### Inspecting the model

```python
model.main_effects()                      # (G, P) main-effect coefficients A = U V^T
model.main_effects(["KLF1", "GATA1"])     # subset, by name or index
model.interaction_effect(("KLF1", "GATA1"))        # (G,)  pure pairwise coefficient T2[:, i, j]
model.interaction_effect([(0, 1), (0, 2), (1, 2)]) # (3, G) several combinations
model.interaction_effect((0, 1, 2))                # (G,)  pure three-way coefficient (max_order >= 3)
model.nonadditive_effect((0, 1, 2))       # (G,) all order>=2 terms of a triple combined
model.predict_components(X)               # {"intercept": (G,), 1: (N, G), 2: (N, G), ...}
model.get_factors()                       # {"intercept", "gene": {k: U}, "perturbation": {k: W_k}, "weight": {k: lambda_k}}
model.history_                            # epoch, loss, data_loss, penalty, time
model.save("model.pt"); model = PerturbTensor.load("model.pt")
```

Names can be used once `perturbation_names=` was passed to `fit`. Dense coefficient tensors are
never returned by default; `model.coefficient_tensor(order)` builds one explicitly for small
problems and refuses above a size limit.

### Pseudo-bulk fitting

For the Gaussian loss, cells that received the same perturbations can be replaced by their
mean profile weighted by the cell count. The objective changes only by a constant, the
solution is identical and fitting is far cheaper:

```python
from perturbtensor import pseudobulk

X_pb, Y_pb, counts = pseudobulk(X, Y)
model.fit(X_pb, Y_pb, sample_weight=counts)
```

### AnnData

```python
from perturbtensor import from_anndata

# adata.obs["perturbation"] holds labels such as "ctrl", "KLF1" or "KLF1+GATA1"
X, Y, perts, genes = from_anndata(adata, perturbation_key="perturbation",
                                  delimiter="+", control_labels=("ctrl",))
model = PerturbTensor(rank=20).fit(X, Y, perturbation_names=perts, gene_names=genes)
```

See [`examples/quickstart.py`](examples/quickstart.py),
[`examples/anndata_example.py`](examples/anndata_example.py) and the
[tutorial](docs/tutorial.md).

## Main options

| Parameter | Default | Description |
| --- | --- | --- |
| `rank` | `10` | latent rank $`R`$ (a list gives one rank per order when gene factors are not shared) |
| `max_order` | `2` | highest interaction order (`1` = additive low-rank model) |
| `shared_gene_factors` | `True` | share $`U`$ across orders, or learn one $`U^{(k)}`$ per order |
| `signed_weights` | `True` | learn signed component weights $`\lambda^{(k)}`$ for even orders |
| `l2`, `l2_gene`, `l2_orders` | `1e-3` | L2 penalties; `l2_orders={2: 0.1, 3: 1.0}` sets them per order |
| `optimizer` | `"auto"` | `"lbfgs"` (full batch), `"adam"` (supports `batch_size`), `"auto"` picks by `batch_size` |
| `init` | `"svd"` | SVD of the single-perturbation coefficient matrix, or `"random"` |
| `n_init` | `5` | restarts from different initial values; the run with the lowest objective is kept |
| `estimation` | `"joint"` | `"joint"`, `"two_stage"` or `"two_stage_refine"` (pairwise models only; see below) |
| `gene_basis`, `refit_main_effects`, `n_init_stage2` | `"subspace"`, `True`, `100` | options of the two-stage estimation |
| `feature_rank`, `feature_l2`, `missing_features` | `None`, `None`, `"error"` | used with `fit(..., perturbation_features=F)`: number $`d`$ of singular vectors of $`F`$, L2 penalty on the coefficients $`B`$ (default: the order-2 penalty), and what to do with perturbations that have no feature row (see below) |
| `tol`, `patience`, `max_epochs` | `1e-6`, `10`, `1000` | convergence control |
| `device`, `dtype`, `random_state` | `"cpu"`, `"float32"`, `None` | compute device, precision, seed |

Full details are in the [API reference](docs/api.md) and the docstrings.

### Initialisation

`init="svd"` estimates $`\mu`$ and $`A`$ by least squares from control and single-perturbation
cells and sets $`U = U_A S^{1/2}`$, $`V = V_A S^{1/2}`$ from the truncated SVD of $`A`$.
Interaction factors are never initialised at zero (zero is a stationary point for every order
≥ 2). If cells with exactly two perturbations are present, the sign $`\lambda^{(2)}_r = \pm 1`$ of
each pairwise component and a spectral estimate of $`W^{(2)}`$ are derived from the pair
residuals. Restarts (`n_init`) rotate the SVD basis by a random orthogonal matrix and redraw
the random parts.

### Two-stage estimation

`estimation="two_stage"` is an alternative way to fit the same pairwise model
(`max_order=2`, shared gene factors, Gaussian loss):

1. the gene space is the span of the leading $`R`$ left singular vectors of the main-effect
   matrix estimated by least squares from control and single-perturbation cells;
2. all condition means are projected on that space, and the interaction factors, the basis
   within the space ($`U = BQ`$) and the main effects are fitted there. The problem has only
   $`R`$ numbers per condition, so it is solved from many starting points (`n_init_stage2`).

`estimation="two_stage_refine"` then refines all factors with the joint objective.
`gene_basis="fixed"` keeps the SVD basis itself instead of its span; because the SVD basis is
only defined up to a rotation and interaction components are not rotation invariant, this
variant generally cannot represent the truth and is provided for comparison only. See
[docs/model.md](docs/model.md#two-stage-estimation) for the derivation.

### External perturbation features

In the model above, the pairwise factors $`W^{(2)}_{i\cdot}`$ of a perturbation are learned only
from the observed pairs that contain it. When few pairs were measured, many perturbations occur
in none, and no interaction can be estimated for them. If external features of the
perturbations are available (regulatory weights, embeddings, annotations: any numeric matrix
$`F \in \mathbb{R}^{P\times Q}`$ with one row per perturbation), the pairwise factors can be
restricted to

```math
W^{(2)} = H B, \qquad
T^{(2)}_{g i j} = \sum_{r=1}^{R} \lambda^{(2)}_r\, U_{gr}\,(HB)_{ir}\,(HB)_{jr},
```

where $`H \in \mathbb{R}^{P\times d}`$ holds the leading $`d`$ left singular vectors of $`F`$ and is
fixed, and only $`B \in \mathbb{R}^{d\times R}`$ is learned ($`dR`$ numbers instead of $`PR`$).
The main effects $`A = UV^\top`$, the shared gene factors, the signed weights and the symmetry
in $`(i, j)`$ are unchanged; $`U`$ and $`V`$ do not use the features.

```python
model = PerturbTensor(rank=10, feature_rank=5, estimation="two_stage_refine")
model.fit(X, Y, perturbation_names=perts,
          perturbation_features=F, feature_names=feature_genes)   # rows matched by name

model.interaction_effect(("KLF1", "GATA1"))   # also for genes never observed in a pair
info = model.get_feature_factors()            # H, singular values, B and W = H B
```

* `perturbation_features` is an array, a sparse matrix or a `pandas.DataFrame`. With
  `feature_names` (or a `DataFrame` index) the rows are matched to `perturbation_names` by
  name and rows of other genes are ignored; without names the rows must follow the columns of
  `X`. Duplicated names, missing rows, non-finite values and shape mismatches raise an error.
* $`F`$ is used as given, without centring or scaling. Scale the columns yourself if they are
  not comparable.
* `feature_rank=None` keeps every direction with a non-zero singular value. A value above the
  numerical rank of $`F`$ is an error.
* **Perturbations without features get no interaction.** A perturbation whose feature row is
  all zero (or that has no row and `missing_features="zero"`) has a zero row in $`H`$, so all
  its pairwise interactions are exactly zero and its pairs are predicted additively. Singular
  vectors of zero singular values are never used: they are arbitrary and would be non-zero
  exactly on these perturbations.
* $`H`$ has orthonormal columns, so $`\lVert B\rVert_F = \lVert W^{(2)}\rVert_F`$: `feature_l2`
  (default: the order-2 penalty) penalises $`B`$ exactly as the unrestricted model penalises
  $`W^{(2)}`$.
* All three `estimation` modes keep $`W^{(2)} = HB`$ throughout; starting values are the usual
  ones projected on $`H`$ and are never zero.
* Without `perturbation_features` the model and its results are exactly those of earlier
  versions.

The restriction makes it *possible* to predict the interaction of a pair whose perturbations
were never observed in a pair. It does not make the prediction *correct*: that requires the
true interaction factors to lie close to the span of $`H`$, which the data can only check on
observed pairs. A restriction to an uninformative $`H`$ also removes interactions the
unrestricted model could have fitted. Compare against a row-shuffled $`F`$ and a random
orthonormal $`H`$ of the same rank before attributing a gain to the features, and note that
fewer parameters do not by themselves make unobserved pairs identifiable.

## Limitations

* **Single perturbations cannot identify interactions.** Order-$`k`$ terms are informed only by
  cells with at least $`k`$ perturbations. If the data contain none, the penalty shrinks
  $`W^{(k)}`$ to zero (a warning is raised) and predictions are additive.
* **A perturbation needs to occur in some observed combination.** $`W^{(k)}_{i\cdot}`$ is learned
  from order-$`k`$ combinations containing $`i`$. For a perturbation seen only alone, interactions
  shrink to zero and unseen combinations are predicted additively. External features of the
  perturbations can lift this restriction for pairwise interactions (see
  [External perturbation features](#external-perturbation-features)), at the price of assuming
  that the interaction factors lie in the span of the features.
* **Non-convex objective.** Single fits can end in local minima, most often when `rank` equals
  the true rank exactly; this is why `n_init` defaults to 5. In simulations with pairwise
  interactions at exact rank, about 7% of single starts and none of 480 five-start fits ended
  in a poor solution. Third-order models are much harder: at exact rank most single starts
  fail, and a larger `rank` plus restarts is needed. Too large a rank, however, weakens the
  identifiability of *unobserved* combinations when few combinations were measured.
  `init="svd"` is markedly more reliable than `init="random"`. Check `restart_objectives_`.
  When only a minority of the pairs is observed (about 20–40% in simulations with 20
  perturbations), five restarts still end in local minima whose objective is worse than that
  of a fit started at the true factors, and held-out pairs are then predicted poorly.
  `estimation="two_stage_refine"` removes most of these local minima and reduced the
  interaction error on held-out pairs 3- to 10-fold at low noise in that regime. With one or two observed
  pairs per perturbation, however, unobserved pairs are not determined even when the true gene
  factors are known, and no estimation method helps; see the
  [PoC summary](https://github.com/kokitsuyuzaki/PerturbTensor-experiments/blob/main/docs/PoC_summary.md).
* **One component, one rank-one pattern.** Within one component the pairwise interaction
  pattern on a gene program is $`\lambda_r w_r w_r^\top`$: rank one, of either sign. A general
  symmetric interaction matrix on one program needs several components. The data-driven sign
  initialisation exists for order 2 only; for order 4 and above, restarts draw random signs.
* **Factors are not unique.** Components can be permuted, rescaled and sign-flipped. Compare
  models through predictions or reconstructed coefficients (`main_effects`,
  `interaction_effect`), not raw factors.
* **Features restrict pairwise interactions only.** `perturbation_features` acts on
  $`W^{(2)}`$; orders $`\ge 3`$, $`U`$ and $`V`$ are not affected. $`H`$ is a linear, fixed basis
  (truncated SVD); it is not learned or adapted to the expression data.
* **Gaussian loss only.** Use normalised, log-transformed expression. The loss is pluggable
  (`perturbtensor.losses`) so that count likelihoods such as the negative binomial can be added.
* **Binary design.** No dosage, guide-level efficiency, or repeated perturbations; no cell-level
  covariates (batch, cell cycle) yet.
* **Dense expression.** $`Y`$ is densified in memory; restrict to highly variable genes or use
  pseudo-bulk profiles for large data sets.

## Development

```bash
conda create -n perturbtensor-dev python=3.11 && conda activate perturbtensor-dev
pip install -e ".[dev]"
pytest                          # GPU tests are skipped when CUDA is unavailable
ruff check src tests examples
mkdocs serve                    # documentation
```

The test-suite validates the factorised implementation against a naive reference that builds
the coefficient tensors explicitly (`perturbtensor.reference`): predictions and gradients agree
to numerical precision for orders 1–4.

Large data sets and benchmarks live in the separate repository
[PerturbTensor-experiments](https://github.com/kokitsuyuzaki/PerturbTensor-experiments).

## License

MIT
