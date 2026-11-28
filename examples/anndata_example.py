"""AnnData integration example (requires ``pip install perturbtensor[anndata]``).

Builds a small synthetic AnnData object with a ``perturbation`` column such as
``"ctrl"``, ``"P3"`` or ``"P3+P7"``, fits the model and stores results back.
"""

import anndata as ad
import numpy as np
import pandas as pd

from perturbtensor import PerturbTensor, from_anndata, pseudobulk, simulate_data

# --- a toy AnnData ------------------------------------------------------------
sim = simulate_data(n_genes=40, n_perturbations=8, rank=3, noise=0.3, seed=0)
labels = ["+".join(f"P{i}" for i in combo) or "ctrl" for combo in sim.combos]
adata = ad.AnnData(
    X=sim.Y.astype(np.float32),
    obs=pd.DataFrame({"perturbation": labels}, index=[f"cell{i}" for i in range(len(labels))]),
    var=pd.DataFrame(index=[f"gene{i}" for i in range(sim.Y.shape[1])]),
)
print(adata)

# --- AnnData -> model inputs --------------------------------------------------
# `X` is a sparse multi-hot design; `Y` should be normalised, log-transformed
# expression (use `layer=` to pick a layer), ideally restricted to HVGs.
X, Y, perts, genes = from_anndata(
    adata, perturbation_key="perturbation", delimiter="+", control_labels=("ctrl",)
)
print(f"design: {X.shape}, expression: {Y.shape}, perturbations: {perts}")

# --- fit on pseudo-bulk profiles ---------------------------------------------
X_pb, Y_pb, counts = pseudobulk(X, Y)
model = PerturbTensor(rank=6, max_order=2, random_state=0)
model.fit(X_pb, Y_pb, sample_weight=counts, perturbation_names=perts, gene_names=genes)

# --- results back into AnnData -----------------------------------------------
adata.layers["perturbtensor_pred"] = model.predict(X)
factors = model.get_factors()
adata.varm["perturbtensor_gene_factors"] = factors["gene"][1]
adata.uns["perturbtensor"] = {
    "perturbation_names": perts,
    "main_factors": factors["perturbation"][1],
    "interaction_factors": factors["perturbation"][2],
}

effect = pd.Series(model.interaction_effect(("P1", "P4")), index=genes)
print("genes with the strongest P1 x P4 interaction:")
print(effect.abs().sort_values(ascending=False).head(5))
print(f"R2 on all cells: {model.score(X, Y):.3f}")
