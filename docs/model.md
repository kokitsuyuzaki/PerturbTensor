# Model and algorithms

## Model

For cell $n$ with perturbation set $S_n \subseteq \{1,\dots,P\}$ (the non-zeros of row $n$ of
the design $X$):

$$
\hat y_{ng} = \mu_g + \sum_{i \in S_n} A_{gi}
  + \sum_{k=2}^{K} \sum_{\{i_1<\dots<i_k\} \subseteq S_n} T^{(k)}_{g i_1 \cdots i_k},
$$

$$
A = U V^\top, \qquad
T^{(k)}_{g i_1 \cdots i_k} = \sum_{r} \lambda^{(k)}_r U_{gr} \prod_{q=1}^{k} W^{(k)}_{i_q r}.
$$

$\lambda^{(k)}$ are signed component weights. They are learned for even $k$
(`signed_weights=True`) and fixed at one for odd $k$.

### Why signed weights

For even $k$, $\prod_q W^{(k)}_{i_q r}$ is invariant to $W^{(k)}_{\cdot r} \to -W^{(k)}_{\cdot r}$.
Without $\lambda$, the sign of an even-order component can therefore only be changed through
$U_{\cdot r}$, which the main effects also use: $U_{\cdot r}$ and $V_{\cdot r}$ would have to
pass through zero together. The representable set of coefficients is the same with and
without $\lambda$ (the sign of $U_{\cdot r}$ is free as long as $V_{\cdot r}$ follows), but the
optimisation landscape is not. Starting from the true factors with the sign of one pairwise
component reversed, the model without weights stayed in a poor local minimum in 53 of 90
simulated data sets, the model with weights in none. With the default data-driven
initialisation the two variants fail equally often (33 of 480 single starts at exact rank,
0 of 480 with five restarts), i.e. the remaining local minima are not caused by signs.
The weights are penalised together with $W^{(k)}$; otherwise the penalty on $W^{(k)}$ could be
evaded by growing $\lambda^{(k)}$.

$K$ is `max_order`. With `shared_gene_factors=False`, $U$ is replaced by an independent
$U^{(k)}$ for each order (and ranks may differ per order).

A control cell is predicted by $\mu$; a single perturbation $i$ by $\mu + A_{\cdot i}$; a pair
by $\mu + A_{\cdot i} + A_{\cdot j} + T^{(2)}_{\cdot ij}$; a triple additionally contains the
three pairwise terms and one three-way term.

## Evaluating the model without coefficient tensors

Write $z_{ir} = W^{(k)}_{ir}$ for $i \in S_n$. The order-$k$ contribution is

$$
\sum_r \lambda^{(k)}_r U_{gr}\; e_k\big(\{z_{ir}\}_{i \in S_n}\big),
$$

where $e_k$ is the elementary symmetric polynomial of degree $k$ (the "ANOVA kernel" of
higher-order factorization machines). `perturbtensor.kernels` implements

| Function | Method | Notes |
| --- | --- | --- |
| `esp_order2` | $e_2 = \tfrac12[(\sum z)^2 - \sum z^2]$ | factorization-machines identity |
| `esp_dp` | $e_j \leftarrow e_j + z_i e_{j-1}$ over the slots of a cell | no subtractions, stable for any order |
| `esp_newton` | $k e_k = \sum_{m=1}^{k} (-1)^{m-1} e_{k-m} p_m$, $p_m = \sum z^m$ | only needs power sums; cancellation at high order |

`esp_method="auto"` uses the identity for order 2 and the dynamic programme above.

The design is converted once to a padded index array of shape $N \times L$, where $L$ is the
largest number of perturbations in a single cell; unused slots point to an extra all-zero row
of the factor matrix. Since Perturb-seq designs are extremely sparse ($L \ll P$), a forward
pass costs $O(N L R k)$ for the kernels plus $O(N R G)$ for the product with $U$.

## Optimisation

The factors are optimised directly by automatic differentiation:

* `optimizer="lbfgs"` — full-batch L-BFGS with a strong-Wolfe line search. One "epoch" is up
  to `lbfgs_max_iter` quasi-Newton iterations. Recommended whenever the data fit in memory,
  in particular for pseudo-bulk input.
* `optimizer="adam"` — Adam, full-batch or with mini-batches (`batch_size`). It needs many
  more epochs and usually a larger `lr` than the default to reach the regularised optimum.

Training stops when the relative change of the objective stays below `tol` for `patience`
consecutive epochs. `history_` records the objective, its data and penalty parts and the
elapsed time per epoch.

### Pseudo-bulk equivalence

For the Gaussian loss,
$\sum_{n \in c} \lVert y_n - \hat y_c \rVert^2 = n_c \lVert \bar y_c - \hat y_c \rVert^2 + \text{const}$
for the cells of one condition $c$, so fitting the condition means with weights $n_c$
(`pseudobulk` + `sample_weight`) gives the same solution as fitting individual cells.

## Initialisation

`init="svd"`:

1. $\mu$ and $A$ are estimated by (weighted, slightly ridge-stabilised) least squares on control
   and single-perturbation cells. If some perturbation never occurs alone, all cells are used.
2. $A \approx U_A S V_A^\top$ (truncated SVD), $U = U_A S^{1/2}$, $V = V_A S^{1/2}$.
3. $W^{(k)} \sim N(0, (\texttt{init\_scale}\cdot \mathrm{rms}(V))^2)$ — never zero, because
   $W^{(k)} = 0$ is a stationary point for $k \ge 2$.
4. If cells with exactly two perturbations exist: the mean residual of each observed pair after
   the additive fit is projected on the gene programs, giving for each program $r$ a symmetric
   matrix $M_r$ (zero on the diagonal and at unobserved pairs). The model can only represent
   $\pm w_r w_r^\top$ there: $\lambda^{(2)}_r$ starts at the sign of the dominant eigenvalue of
   $M_r$ and $w_r$ at the corresponding eigenvector scaled by the square root of its absolute
   eigenvalue. (With `signed_weights=False` the sign is put into $U_{\cdot r}$ and
   $V_{\cdot r}$ instead, which leaves $A$ unchanged.)

All other weights start at one.

`init="random"` draws all factors from $N(0, \texttt{init\_scale}^2)$.

Restarts (`n_init`, default 5) redraw the random parts and, for `init="svd"`, rotate the SVD
basis by a random orthogonal matrix before step 4; weights of even orders $\ge 4$ get random
signs. The run with the lowest objective is kept.

## Identifiability

* Factors are defined up to permutation of components and per-component rescaling
  (e.g. $U_{\cdot r} \to c\,U_{\cdot r}$, $V_{\cdot r} \to V_{\cdot r}/c$,
  $W^{(2)}_{\cdot r} \to W^{(2)}_{\cdot r}/\sqrt{c}$ for $c>0$). Coefficients and predictions
  are well defined; compare those.
* Interactions of order $k$ are only informed by cells with at least $k$ perturbations.
* An unobserved combination can be predicted only if each of its perturbations occurs in
  observed combinations of the same order. Otherwise the L2 penalty drives the corresponding
  rows of $W^{(k)}$ to zero and the prediction falls back to the lower-order terms.
* With many components relative to the number of observed combinations, the observed data no
  longer determine the unobserved coefficients uniquely; the penalty then selects a
  minimum-norm solution, which need not be the true one.

## Extending the likelihood

`perturbtensor.losses.Loss` defines two methods: `per_sample(eta, y)` (negative log-likelihood
per cell, given the linear predictor `eta`) and `mean(eta)` (inverse link). Registering a new
subclass in `LOSSES` makes it available through the `loss=` argument; the factor model and the
optimisation loop do not depend on the Gaussian form.
