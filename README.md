# rvflglm

[![PyPI](https://img.shields.io/pypi/v/rvflglm)](https://pypi.org/project/rvflglm/)
[![PyPI - License](https://img.shields.io/pypi/l/rvflglm)](https://github.com/Techtonique/rvflglm/blob/main/LICENSE)
[![Downloads](https://pepy.tech/badge/rvflglm)](https://pepy.tech/project/rvflglm)
[![Documentation](https://img.shields.io/badge/documentation-is_here-green)](https://Techtonique.github.io/rvflglm/)

Interpretable nonlinear GLMs: a **fixed random hidden layer** (Random Vector Functional Link) feeding a **penalised GLM head**, written in JAX, with exact autodiff explanations. Built with insurance pricing in mind, usable on any tabular regression or binary classification task.

```
z(x) = standardised x          H(x) = tanh(z W + b)    # W, b random, frozen
eta  = [z, H(x), 1] · beta     mu   = g⁻¹(eta)         # only beta is trained
```

| Estimator | Family, link | Typical target | `sample_weight` |
|---|---|---|---|
| `RVFLGaussianRegressor` | Gaussian, identity | any real response (`score` = R²) | optional |
| `RVFLPoissonRegressor` | Poisson, log | `ClaimNb / Exposure` | `Exposure` |
| `RVFLGammaRegressor` | Gamma, log | `ClaimAmount / ClaimNb` (claimants) | `ClaimNb` |
| `RVFLInverseGaussianRegressor` | Inverse Gaussian, log | heavy-tailed positive amounts | optional |
| `RVFLTweedieRegressor(power=p)` | Tweedie (`p ≥ 1`), log | `ClaimAmount / Exposure` with `1 < p < 2` | `Exposure` |
| `RVFLLogisticClassifier` | binomial, logit | binary labels of any type | optional |

Every family is fitted through one formula: with link derivative `mu'(eta)` and variance function `V(mu)`, the score is `(mu - y) mu'(eta) / V(mu)` and the Fisher weight `mu'(eta)² / V(mu)`. A new family needs only its deviance, variance function and link (`rvflglm/families.py`).

The classifier follows scikit-learn conventions: `classes_`, `predict_proba`, `predict` (labels) and `score` (accuracy). `d2_explained` gives McFadden's R² and `mean_deviance` twice the log loss; explanations are on the probability scale. Multiclass is not supported yet.

`beta` is not a set of marginal effects: `eta` is linear in `beta` but nonlinear in `x`. Read effects through `summary`, `local_effects` and `integrated_gradients`, not through `coef_`.

## Install

### After cloning

```bash
pip install uv
uv venv venv 
source venv/bin/activate
uv pip install -e .
```

### From GitHub

```bash
pip install git+https://github.com/Techtonique/rvflglm.git
```

### From PyPI

```bash
pip install rvflglm
```

GPU: install a CUDA build of JAX and use `solver="adam"`.

## Quick start

See also [https://thierrymoudiki.github.io/blog/2026/12/19/r/python/sklearn-glm-vs-rvflglm-pricing](https://thierrymoudiki.github.io/blog/2026/12/19/r/python/sklearn-glm-vs-rvflglm-pricing)

```python
from rvflglm import RVFLPoissonRegressor

model = RVFLPoissonRegressor(hidden_inputs="continuous", max_inputs_per_unit=2,
                             weight_scale=2.0, alpha=1e-3)
model.fit(X_train, claim_rate, sample_weight=exposure)
model.converged_, model.n_iter_, model.gradient_norm_    # solver diagnostics

model.predict(X_test)                                    # expected claim rate (float64)
model.score(X_test, claim_rate_test, exposure_test)      # deviance D² (not R²)

model.summary(X_test[:5000])                  # average effects, delta-method SE / p / CI, heterogeneity
model.local_effects(X_test[:5000])            # per-policy, discrete-aware effects on mu
model.local_effects(X_test[:5000], scale="link")   # ... on eta: spread = interactions only
attributions, gap = model.integrated_gradients(X_test[:10])   # gap ≈ 0 (completeness)
model.plot_sensitivity_distribution(X_test[:5000])
model.plot_waterfall(X_test.iloc[0])
```

Estimators are scikit-learn `BaseEstimator`s (`clone`, `Pipeline`, `GridSearchCV`). `GridSearchCV` does not pass exposure to `score` by default: enable metadata routing (`sklearn.set_config(enable_metadata_routing=True)`, then `model.set_fit_request(sample_weight=True).set_score_request(sample_weight=True)`) so cross-validated D² is exposure-weighted.
