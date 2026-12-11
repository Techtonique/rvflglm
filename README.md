# rvflglm

Interpretable nonlinear GLMs for insurance pricing: a **fixed random hidden layer** (Random Vector Functional Link) feeding a **penalised GLM head**, written in JAX, with exact autodiff explanations.

```
z(x) = standardised x          H(x) = tanh(z W + b)    # W, b random, frozen
eta  = [z, H(x), 1] · beta     mu   = exp(eta)         # only beta is trained
```

| Estimator | Family | Typical target | `sample_weight` |
|---|---|---|---|
| `RVFLPoissonRegressor` | Poisson | `ClaimNb / Exposure` | `Exposure` |
| `RVFLGammaRegressor` | Gamma | `ClaimAmount / ClaimNb` (claimants) | `ClaimNb` |
| `RVFLTweedieRegressor(power=1.5)` | Tweedie | `ClaimAmount / Exposure` | `Exposure` |

## Install

```bash
pip install -e .            # jax, numpy, scipy, scikit-learn
pip install -e ".[plot]"    # + matplotlib for plots
```

GPU: install a CUDA build of JAX; no code change needed.

## Quick start

```python
from rvflglm import RVFLPoissonRegressor

model = RVFLPoissonRegressor(n_hidden=200, alpha=1e-2, n_steps=1500, learning_rate=0.05)
model.fit(X_train, claim_rate, sample_weight=exposure)

model.predict(X_test)                                    # expected claim rate
model.score(X_test, claim_rate_test, exposure_test)      # deviance D²
model.mean_deviance(X_test, claim_rate_test, exposure_test)

model.sensitivities(X_test)                              # exact d mu / d x_ij
model.summary(X_test[:5000])                             # KRLS-style table: mean, std, t, p
attributions, gap = model.integrated_gradients(X_test[:10])  # gap ≈ 0 (completeness)
model.plot_importance(X_test[:5000], top_k=20)
model.plot_waterfall(X_test.iloc[0])
model.local_effects(X_test[:5000])                       # discrete-aware per-policy effects
model.plot_sensitivity_distribution(X_test[:5000], order_by="heterogeneity")
```

All estimators are scikit-learn `BaseEstimator`s: `clone`, `GridSearchCV`, `Pipeline` work out of the box.

## Design notes

- **Fitting.** Adam over `beta` only, compiled into one `jax.lax.scan`. Data are passed as runtime arguments rather than closed over, so large design matrices are not baked into the compiled program. The bias starts at log(weighted mean y), i.e. the null model.
- **Penalty.** The objective is the *weighted mean* negative log-likelihood + `alpha * ||beta_without_bias||²`, so `alpha` does not depend on sample size (paper Eq. 4 uses a sum: `alpha_paper = alpha * sum(weights)`).
- **Explanations** are with respect to the *original* inputs even when `scale_inputs=True`. Sensitivities are therefore per raw unit: a one-hot dummy (range 0–1) and `BonusMalus` (range 50–230) are not on the same scale. Integrated Gradients (`(x - baseline) * average gradient`) are expressed in prediction units and are the right comparison across features.
- **Discrete variables.** A raw gradient with respect to a 0/1 dummy measures a slope in a direction the data never takes, and nudging one dummy alone breaks the one-hot constraint. `local_effects` therefore uses exact counterfactual switches for discrete variables: `mu(x_j=1) - mu(x_j=0)` for a standalone binary, and `mu(level k) - mu(reference level)` for a one-hot block, with the block kept valid. Blocks are inferred from `prefix_level` column names (or passed as `feature_groups`); the reference is the implicit level for `drop_first` encodings, otherwise the most frequent one. Continuous effects are gradient × training std, so every row of `plot_sensitivity_distribution` is in `mu` units.
- **Integrated Gradients** use Gauss–Legendre quadrature of exact gradients on the `mu` scale (any activation); completeness gaps are ~1e-7 in float32.

## Sparse hidden layers

The paper's RVFL mixes every input (one-hot dummies included) in every hidden
unit, with small weights. On a realistic simulated portfolio this layer adds
almost nothing over a plain GLM. Letting each unit see only 1–2 continuous
factors, with wider weights, gives a random basis of univariate shapes and
pairwise interactions:

```python
RVFLPoissonRegressor(hidden_inputs="continuous", max_inputs_per_unit=2,
                     weight_scale=2.0, alpha=1e-3)
```

See `benchmarks/nonlinearity_sweep.py` (simulator: `rvflglm.datasets.simulate_motor_portfolio`).

## Layout

```
rvflglm/families.py   Poisson / Gamma / Tweedie losses and deviances
rvflglm/optim.py      Adam as a single lax.scan
rvflglm/base.py       RVFLGLMRegressor: fit / predict / score / explain / plot
rvflglm/glms.py       concrete heads + combined_pure_premium
rvflglm/explain.py    model-agnostic sensitivities, KRLS summary, IG, local effects
rvflglm/datasets.py   realistic motor portfolio simulator with a nonlinearity knob
examples/fremtpl_pricing.py   frequency × severity vs Tweedie on freMTPL2
benchmarks/                   sklearn GLM / binned GLM / HGB comparisons, nonlinearity sweep
tests/                pytest suite
```

## Reference

Moudiki, T. *Interpretable Nonlinear GLMs for Motor Insurance Pricing: A Random Vector Functional Link Approach with Exact Gradient-Based Explanations.*
