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

## Two-stage estimation

`estimation="two_stage"` fits the same pairwise model ($K = 2$, shared $U$, Gaussian loss) in
two steps. The model and the penalties are not changed.

**Stage 1.** $\hat\mu$ and a full-rank $\hat A$ are estimated by least squares from control and
single-perturbation cells. Let $B \in \mathbb{R}^{G\times R}$ hold the leading $R$ left singular
vectors of $\hat A$ (orthonormal). Rank truncation is the only regularisation.

**Stage 2.** Let $\bar y_c$ be the mean of condition $c$ (control, single or pair), $n_c$ its
weight and $z_c = B^\top(\bar y_c - \hat\mu)$. With $U = BM$ the model reads, in these
coordinates,

$$z_c \approx m + \sum_{i \in c} C_{\cdot i} + M\,(\lambda \odot w_i \odot w_j)\,[c = \{i,j\}],$$

where $C \in \mathbb{R}^{R\times P}$ are the main effects in the basis. Every $C$ gives main
effects $BC$ of rank $\le R$, so this is the joint model restricted to
$\mathrm{span}(U) = \mathrm{span}(B)$. $m$ and $C$ enter linearly and are not penalised; they are
eliminated exactly. With $D = [\mathbf{1}, X]$ (one row per condition), $N = \mathrm{diag}(n_c)$
and $H = I - D (D^\top N D)^{+} D^\top N$, stage 2 minimises

$$\frac{1}{2 n}\,\bigl\lVert N^{1/2} H\,(Z - \Phi M^\top) \bigr\rVert_F^2
+ \frac{\lambda_U}{2}\lVert M\rVert_F^2 + \frac{\lambda_2}{2}\lVert W\rVert_F^2,
\qquad \Phi_c = w_i \odot w_j \text{ for pairs, } 0 \text{ otherwise},$$

from `n_init_stage2` starting points ($n$ = total weight of all training rows). Afterwards
$\mu = \hat\mu + Bm$, $U = BM$ and $V^\top = M^{+} C$. With `refit_main_effects=False`, $m = 0$
and $C = B^\top \hat A$ are held fixed and only the pair residuals
$z_{ij} - C_{\cdot i} - C_{\cdot j}$ are fitted; the errors of the stage-1 main effects then
propagate into the interaction estimate.

*Why the basis is free* (`gene_basis="subspace"`). The SVD determines $U$ only up to an
invertible $R\times R$ matrix, $A = (U Q)(V Q^{-\top})^\top$, but
$\sum_r \lambda_r u_r w_{ir} w_{jr}$ is not invariant to such a change. Even if $B$ spans the
true gene space exactly, the model with $U = B$ fixed (`gene_basis="fixed"`: only $W$ and
$\lambda$ are estimated) generally cannot represent the true interaction. $M$ multiplies the
shared $U$, i.e. both the main effects and the interactions, so it is a reparametrisation of
the shared model and not an order-specific mixing matrix.

*Projection.* For orthonormal $B$ and any $q$,
$\lVert d - Bq\rVert^2 = \lVert B^\top d - q\rVert^2 + \lVert (I - BB^\top) d\rVert^2$; the last
term does not depend on the parameters and $\lVert BM\rVert_F = \lVert M\rVert_F$. The projected
problem therefore has the same minimisers as the problem in gene space, with or without the
penalties. For a non-orthonormal $U_0$ this fails with $U_0^{+} d$ as the target (the metric
$U_0^\top U_0$ appears); the code uses the thin QR decomposition $U_0 = B R_u$ and puts $R_u$ in
the place of $M$.

*Differences from the joint objective.* The stage-2 penalty omits $\lVert V\rVert_F^2$, the gene
space is not updated, and rows with more than two perturbations are ignored. The scale of each
component, which the interaction and the main effects leave free
($m_r \to a\,m_r$, $w_r \to w_r/\sqrt{a}$, $v_r \to v_r/a$), is set after stage 2 to minimise the
joint penalty.

**Stage 3** (`estimation="two_stage_refine"`). All factors are refined with the joint objective
by L-BFGS, starting from the stage-2 solution.

## External perturbation features

`fit(..., perturbation_features=F)` restricts the pairwise perturbation factors to the column
space of a fixed matrix. Let $F \in \mathbb{R}^{P\times Q}$ hold one row of external features
per perturbation, $F = \sum_k s_k a_k b_k^\top$ its singular value decomposition and
$H = [a_1, \dots, a_d] \in \mathbb{R}^{P\times d}$ (`feature_rank` $= d$). Then

$$W^{(2)} = H B, \qquad
T^{(2)}_{g i j} = \sum_{r} \lambda^{(2)}_r\, U_{gr}\,(HB)_{ir}\,(HB)_{jr},$$

with $B \in \mathbb{R}^{d\times R}$ learned and $H$ fixed. Nothing else changes: $A = UV^\top$,
$U$ is shared, $\lambda^{(2)}$ is signed and $T^{(2)}$ is symmetric in $(i, j)$. The number of
free parameters of the pairwise perturbation factors drops from $PR$ to $dR$.

*Penalty.* $H^\top H = I_d$, hence $\lVert HB\rVert_F = \lVert B\rVert_F$. The objective is that
of the unrestricted model with $\frac{\lambda_2}{2}\lVert B\rVert_F^2$ in the place of
$\frac{\lambda_2}{2}\lVert W^{(2)}\rVert_F^2$ (`feature_l2` overrides $\lambda_2$), so equal
penalty values mean equal penalties.

*Joint optimisation.* $B$ is the parameter; $W^{(2)} = HB$ is formed in the forward pass and the
gradient $\partial F/\partial B = H^\top\,\partial F/\partial W^{(2)}$ comes from automatic
differentiation. The initial $W^{(2)}$ (spectral estimate plus Gaussian noise, see
*Initialisation*) is projected, $B_0 = H^\top W^{(2)}_0$. The projection of the Gaussian part is
Gaussian with the same variance, so $B_0 \ne 0$.

*Two-stage estimation.* Stage 1 is unchanged. Stage 2 minimises the same function with
$W = HB$ over $(B, M)$ (or $(B, \lambda)$ for `gene_basis="fixed"`); the gradient is
$H^\top$ times the gradient with respect to $W$, the main effects are eliminated by the same
variable projection, and every starting point is projected on $H$ (a start that is orthogonal
to $H$ is replaced by a random one). The rescaling after stage 2 multiplies whole columns of
$W$ and therefore keeps $W = HB$. Stage 3 is the joint optimisation above.

*Perturbations without features.* If row $i$ of $F$ is zero, then $a_{k,i} = 0$ for every
$k$ with $s_k > 0$ (because $s_k a_k = F b_k$), so row $i$ of $H$ is zero, $W^{(2)}_{i\cdot} = 0$
and every pair containing $i$ is predicted additively. Singular vectors with $s_k = 0$ are an
arbitrary basis of the left null space, which contains the indicator vectors of exactly these
perturbations; using them would give those perturbations interaction factors that no feature
supports. `feature_rank` above the numerical rank of $F$ (singular values above
$s_1 \max(P, Q)\,\epsilon$) is therefore rejected, and the rows of $H$ for zero-feature
perturbations are set to exact zeros.

*What the restriction does and does not give.* A perturbation that occurs in no observed pair
now has $W^{(2)}_{i\cdot} = H_{i\cdot} B \neq 0$, with $B$ estimated from the pairs of the other
perturbations, so its interactions are predicted. Whether they are predicted well depends on
whether the true factors are close to $\mathrm{span}(H)$; this is an assumption about the
features, and the fit on observed pairs is the only check the data offer. With $H = I$ (or
any square orthogonal $H$) the model is the unrestricted one.

## Identifiability

* Factors are defined up to permutation of components and per-component rescaling
  (e.g. $U_{\cdot r} \to c\,U_{\cdot r}$, $V_{\cdot r} \to V_{\cdot r}/c$,
  $W^{(2)}_{\cdot r} \to W^{(2)}_{\cdot r}/\sqrt{c}$ for $c>0$). Coefficients and predictions
  are well defined; compare those.
* Interactions of order $k$ are only informed by cells with at least $k$ perturbations.
* An unobserved combination can be predicted only if each of its perturbations occurs in
  observed combinations of the same order. Otherwise the L2 penalty drives the corresponding
  rows of $W^{(k)}$ to zero and the prediction falls back to the lower-order terms. With
  perturbation features this holds for $B$ instead of $W^{(2)}$: a perturbation needs a
  non-zero feature row, not an observed pair.
* Restricting $W^{(2)} = HB$ reduces the number of parameters but does not by itself make the
  unobserved pairwise coefficients unique: that depends on $d$, $R$ and on which pairs were
  observed. A full-rank Jacobian of the observed coefficients with respect to $(B, \ldots)$ is
  a local statement only.
* With many components relative to the number of observed combinations, the observed data no
  longer determine the unobserved coefficients uniquely; the penalty then selects a
  minimum-norm solution, which need not be the true one.

## Extending the likelihood

`perturbtensor.losses.Loss` defines two methods: `per_sample(eta, y)` (negative log-likelihood
per cell, given the linear predictor `eta`) and `mean(eta)` (inverse link). Registering a new
subclass in `LOSSES` makes it available through the `loss=` argument; the factor model and the
optimisation loop do not depend on the Gaussian form.
