# PerturbTensor

Coupled low-rank tensor regression for higher-order genetic interaction analysis in
Perturb-seq.

PerturbTensor regresses gene expression on single and combinatorial perturbations at once.
The main-effect matrix and the interaction tensors are factorised with gene factors shared
across interaction orders, and are never built explicitly.

```python
from perturbtensor import PerturbTensor

model = PerturbTensor(rank=10, max_order=2, random_state=42)
model.fit(X_train, Y_train)       # X: binary multi-hot design, Y: expression
Y_pred = model.predict(X_test)
```

* [Tutorial](tutorial.md) — a complete worked example on synthetic data, including AnnData.
* [Model and algorithms](model.md) — formulas, the kernels that avoid coefficient tensors,
  initialisation, two-stage estimation, external perturbation features, identifiability.
* [API reference](api.md) — every public class and function.

Installation, the list of options and the limitations are summarised in the
[README](https://github.com/kokitsuyuzaki/PerturbTensor#readme).
