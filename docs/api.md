# API reference

Generated from the docstrings. Build the site with `mkdocs serve` (needs
`pip install -e ".[docs]"`); the same text is available through `help()`.

## Estimator

::: perturbtensor.PerturbTensor

::: perturbtensor.NotFittedError

## Design matrices

::: perturbtensor.design
    options:
      members: [as_csr_design, padded_indices, combos_to_design, design_to_combos, pseudobulk]

## Perturbation features

::: perturbtensor.features
    options:
      members: [feature_basis, FeatureBasis]

## AnnData helpers

::: perturbtensor.anndata_utils
    options:
      members: [from_anndata, design_from_labels]

## Simulation

::: perturbtensor.simulate
    options:
      members: [simulate_data, simulate_factors, evaluate_factors, all_combos, SimulatedData]

## Kernels

::: perturbtensor.kernels
    options:
      members: [esp, esp_order2, esp_dp, esp_newton]

## Low-level module

::: perturbtensor.factors.FactorModule

## Losses

::: perturbtensor.losses
    options:
      members: [Loss, GaussianLoss, get_loss]

## Naive reference implementation

::: perturbtensor.reference
    options:
      members: [coefficient_tensor, naive_predict, naive_components, naive_predict_loops]
