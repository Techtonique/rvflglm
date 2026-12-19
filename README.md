# rvflglm

[![PyPI](https://img.shields.io/pypi/v/rvflglm)](https://pypi.org/project/rvflglm/)
[![PyPI - License](https://img.shields.io/pypi/l/rvflglm)](https://github.com/thierrymoudiki/rvflglm/blob/main/LICENSE)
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

## Fitting

- **Solver.** The loss is convex in `beta`. The default `solver="newton"` runs Fisher scoring with a backtracking line search in float64 (rows processed in chunks), stopping when the max-abs gradient of the mean-scale objective is below `tol` (1e-6) — in 3–6 iterations in the tests and benchmarks here. `solver="adam"` runs `n_steps` of Adam in float32 as a single compiled `lax.scan` for accelerators or very large data; its final gradient is checked and a `ConvergenceWarning` is raised above `tol`.
- **Compilation.** Families are hashable by value and prediction functions are cached per architecture, so refits (grid searches, tuning loops) and repeated explanation calls reuse compiled programs.
- **Penalty.** Weighted *mean* negative log-likelihood + `alpha * ||beta_without_bias||²`, so `alpha` does not depend on sample size (paper Eq. 4: `alpha_paper = alpha * sum(weights)`). With `scale_inputs=False`, the penalty on direct-link coefficients depends on each feature's units.
- **Clipping.** With log and logit links, predictions and explanations clip `eta` to ±30 (float32 safety). `clipped_fraction_` reports how many training rows hit the bound, with a warning if any do; `predict_linear` returns the unclipped `eta`.
- **Validation.** Hyperparameters, responses (finite, family support) and `sample_weight` (shape, finite, non-negative, positive sum) are checked in `fit`, `score`, `d2_explained` and `mean_deviance`.
- **Loss.** Every family minimises half the unit deviance, which equals the negative log-likelihood up to terms free of `mu`.

## Inference: what `summary` does and does not tell you

`summary` reports, for each continuous input (per +1 sd), binary input (0 → 1) and one-hot level (vs its reference):

- `average_effect` with `standard_error`, `z`, `p_value` and a confidence interval from the **delta method**: the average effect is a smooth function of `beta`, its Jacobian is computed exactly by autodiff, and `Cov(beta)` is the sandwich `H⁻¹ J H⁻¹` (penalised Fisher information, squared score contributions), robust to over-dispersion;
- `std_across_policies`: how much the effect *varies* between policies — heterogeneity, not uncertainty.

On 100 simulated datasets with a known truth, 95% intervals covered the true average effect 86–97% of the time (z-score spread 0.94–1.16); the lowest coverage was for a strongly nonlinear effect, where the ridge penalty and the random basis bias the estimate. The standard errors are **conditional on the random hidden layer, the hyperparameters and the rows averaged over**, and ignore dependence between policies. For pricing decisions, add a bootstrap over refits (and hidden-layer seeds).

## Bayesian layer

The ridge penalty is a Gaussian prior, `beta ~ N(0, lambda⁻¹ I)` with `lambda = 2 alpha sum(w) / phi` (bias flat, `phi` the dispersion). At the fitted coefficients, the Newton solver already holds the penalised Fisher information `H`, so the Laplace approximation of the posterior, `N(beta_hat, phi H⁻¹)`, costs nothing extra.

```python
model = RVFLGammaRegressor(alpha="evidence", prior_blocks="direct_hidden")   # prior precisions by evidence
model.fit(X, severity, sample_weight=claim_counts)
model.alpha_, model.dispersion_, model.effective_degrees_of_freedom_, model.log_evidence_

model.predict_interval(X_new, 0.95)                                   # credible interval for mu(x)
model.predict_interval(X_new, 0.90, kind="observation", sample_weight=claim_counts_new)  # predictive, for y
model.sample_posterior_predictive(X_new, n_samples=1000)              # draws of y: parameters + family noise
model.summary(X_new[:5000], covariance="posterior")                   # credible intervals for average effects
```

- **Evidence.** `alpha="evidence"` maximises the Laplace approximation of the marginal likelihood with MacKay's fixed-point updates, alternated with the dispersion estimate; one precision for all coefficients, or one each for the direct-link and hidden blocks. For the Gaussian family this reproduces scikit-learn's `BayesianRidge` on the same features (checked in the tests).
- **Dispersion.** `"auto"`: 1 for Poisson and binomial, Pearson otherwise (`sum w (y - mu)² / V(mu) / (n - edf)`, with `edf = tr(F H⁻¹)`); `"pearson"` estimates it for every family; a number fixes it. Poisson draws with `phi > 1` use the gamma–Poisson mixture with the same mean and variance.
- **Coverage** (`benchmarks/bayesian_coverage.py`):

| Setting | Interval | Nominal | Empirical |
|---|---|---|---|
| Well-specified Poisson (truth: RVFL-GLM, coefficients from the prior), 30 datasets | credible, true `mu` | 95% | 95.0% |
| Well-specified Gamma, 30 datasets | credible, true `mu` | 95% | 95.8% |
| Motor simulator, frequency, nonlinearity 0.5 | credible, true `mu` | 95% | 90.6% (84.4% youngest decile, 81.2% riskiest decile) |
| Motor simulator, severity (1% large claims) | credible, true `mu` | 95% | 82.9% |
| Motor simulator, severity | predictive, observed `y` | 90% | 97.6% |

When the model is right the Laplace posterior is calibrated; under misspecification it is not, in both directions: credible intervals miss where the fitted shape is wrong, and a heavy-tail mixture inflates the Pearson dispersion so predictive intervals for typical claims are too wide. These intervals are conditional on the random hidden layer and the architecture.

## Discrete variables

A gradient with respect to a 0/1 dummy is a slope in a direction the data never takes, and moving one dummy alone breaks the one-hot constraint. Effects therefore use exact counterfactual switches: `mu(x_j=1) - mu(x_j=0)` for binaries and `mu(level k) - mu(reference level)` within one-hot blocks, block kept valid.

The encoding is **fixed at fit time** (`binary_columns_`, `feature_groups_`, `reference_levels_`), so explaining any subset of rows treats columns identically. Without `feature_groups`, only *full* one-hot blocks are inferred (same prefix before the last `_`, exactly one active level in every training row); independent flags such as `is_diesel` / `is_new` are never merged. Declare `drop_first` blocks and level names containing `_` explicitly:

```python
RVFLPoissonRegressor(feature_groups={"Region": ["Region_R24", "Region_R43", "Region_R53"]})
```

## Sparse hidden layers

The paper's RVFL mixes every input (one-hot dummies included) in every hidden unit, with small weights; on the simulated portfolios of the benchmark below it behaved like a plain GLM. Letting each unit see only 1–2 continuous factors, with wider weights, gives a random basis of univariate shapes and pairwise interactions: `hidden_inputs="continuous", max_inputs_per_unit=2, weight_scale=2.0`. These values were picked by hand and are hyperparameters to tune, not recommended defaults.

## Benchmark: how far from GLM-shaped must the data be?

`benchmarks/nonlinearity_sweep.py` simulates realistic French-style motor portfolios (`rvflglm.datasets.simulate_motor_portfolio`: geographic clustering, bonus–malus tied to driver age, partial exposure, 1% large claims) whose risk moves from a log-linear tariff (nonlinearity 0) to fully nonlinear (1) at constant signal strength. 20 independent portfolios of 150,000 policies per level; every model tuned on the same validation split. Share of the oracle's test D² attained, mean ± 95% interval:

| Task | Nonlinearity | GLM | GLM binned | Spline GLM | HGB | RVFL (paper) | RVFL sparse |
|---|---|---|---|---|---|---|---|
| Frequency | 0 | **98.5** ± 0.4 | 87.6 ± 0.9 | 97.0 ± 0.7 | 93.8 ± 1.0 | **98.4** ± 0.4 | 97.5 ± 0.5 |
| | 0.5 | 94.6 ± 0.8 | 82.3 ± 1.1 | **96.7** ± 0.4 | 93.5 ± 1.0 | 94.5 ± 0.8 | **96.4** ± 0.5 |
| | 1 | 86.7 ± 1.0 | 74.9 ± 1.4 | **95.7** ± 0.6 | 92.0 ± 0.8 | 86.9 ± 1.0 | 94.5 ± 0.8 |
| Severity | 0 | **91.6** ± 3.0 | 79.0 ± 3.6 | 79.6 ± 5.8 | 76.0 ± 7.8 | **92.3** ± 3.1 | **89.5** ± 3.2 |
| | 0.5 | 63.9 ± 5.3 | 81.0 ± 6.2 | **83.0** ± 5.5 | 76.6 ± 4.7 | 63.0 ± 4.7 | **83.4** ± 4.3 |
| | 1 | 28.7 ± 6.5 | 73.0 ± 4.2 | **79.1** ± 4.3 | **83.4** ± 2.6 | 29.2 ± 5.8 | **77.8** ± 4.5 |

How to read this table:

- It comes from one simulator, designed by the author, and no real data.
- Tuning budgets were unequal and small. HGB was tuned over 4 settings (learning rate × leaf count); both RVFL variants over 3 values of `alpha`, with `n_hidden`, `weight_scale` (fixed at 2 after inspecting one portfolio) and `max_inputs_per_unit` left fixed. The flexible models are therefore likely under-tuned relative to the GLM-type baselines, whose search spaces are small.
- Scores are D²-based only; ranking (Gini) and calibration by risk band are not reported.

Within those limits: the paper's dense RVFL-GLM tracks the plain GLM; the sparse variant is close to the spline GLM on most cells, slightly behind on frequency at the highest nonlinearity and ahead on severity under a log-linear truth. A rerun with an equal GPopt budget per model, and with Gini and calibration metrics, is needed before drawing comparative conclusions. Rerun with `python benchmarks/nonlinearity_sweep.py` then `python benchmarks/plot_sweep.py`.

## Layout

```
rvflglm/families.py   families (link, variance, deviance, score, Fisher weight, sampling)
rvflglm/optim.py      Newton (Fisher scoring, float64) and Adam (lax.scan) solvers
rvflglm/base.py       fit / predict / score, evidence and Laplace posterior, intervals, explain, plot
rvflglm/glms.py       concrete heads + combined_pure_premium
rvflglm/explain.py    sensitivities, IG, fit-time effect plan, local effects, delta-method summary
rvflglm/datasets.py   realistic motor portfolio simulator with a nonlinearity knob
examples/             frequency × severity vs Tweedie on freMTPL2 (synthetic fallback offline)
benchmarks/           model comparisons, nonlinearity sweep, Bayesian interval coverage
tests/                pytest suite
```

## Reference

Moudiki, T. *Interpretable Nonlinear GLMs for Motor Insurance Pricing: A Random Vector Functional Link Approach with Exact Gradient-Based Explanations.*
