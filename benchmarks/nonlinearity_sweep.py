"""How far from GLM-shaped must the data be before the RVFL-GLM pays off?

Sweeps the ``nonlinearity`` knob of :func:`rvflglm.datasets.simulate_motor_portfolio`
(0 = pure log-linear tariff, 1 = fully nonlinear; signal strength held fixed)
over many independent portfolios, and compares on held-out policies:

- ``GLM``           : sklearn Poisson/GammaRegressor on standardised inputs;
- ``GLM binned``    : continuous factors (coordinates included) cut into
  quantile bins — the usual actuarial workaround;
- ``spline GLM``    : cubic B-splines of every continuous factor, i.e. an
  additive GAM fitted as a penalised GLM — the strongest classical baseline;
- ``HGB``           : HistGradientBoostingRegressor (Poisson / gamma loss);
- ``RVFL-GLM``      : the paper's dense random hidden layer;
- ``RVFL-GLM sparse``: hidden units see 1–2 continuous inputs
  (``hidden_inputs="continuous", max_inputs_per_unit=2, weight_scale=2``).

Every model is tuned on the same validation split (20% of the training
policies) and evaluated as fitted on the other 80%, so all models see the same
data. Metrics: share of the oracle's test D² attained, portfolio calibration,
and (frequency) heterogeneity recovery — the correlation between estimated and
true per-policy sensitivities d mu / d x_j.

Results are appended to CSV after each portfolio; rerunning resumes where it
stopped. Usage: ``python benchmarks/nonlinearity_sweep.py``
"""

import itertools
import time
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import GammaRegressor, PoissonRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, SplineTransformer, StandardScaler

from rvflglm import RVFLGammaRegressor, RVFLPoissonRegressor, gamma_family, poisson_family
from rvflglm.datasets import simulate_motor_portfolio

NONLINEARITY_GRID = [0.0, 0.5, 1.0]
SEEDS = range(1, 21)  # seed 0 was used while designing the sparse variant: kept out
N_POLICIES = 150_000
CONTINUOUS_COLUMNS = ["DrivAge", "VehAge", "VehPower", "BonusMalus", "LogDensity", "Latitude", "Longitude"]
OUTPUT_DIRECTORY = Path(__file__).resolve().parent
PERFORMANCE_FILE = OUTPUT_DIRECTORY / "nonlinearity_sweep_performance.csv"
HETEROGENEITY_FILE = OUTPUT_DIRECTORY / "nonlinearity_sweep_heterogeneity.csv"


def weighted_d2(family, response, prediction, weights):
    """Deviance pseudo-R² against the weighted-mean model."""
    deviance = lambda mu: np.average(family.unit_deviance(response, mu), weights=weights)
    return 1 - deviance(prediction) / deviance(np.full(len(response), np.average(response, weights=weights)))


def fit_weighted(model, features, response, weights):
    """Fit plain estimators and Pipelines alike with observation weights."""
    weight_argument = f"{model.steps[-1][0]}__sample_weight" if hasattr(model, "steps") else "sample_weight"
    return model.fit(features, response, **{weight_argument: weights})


def candidate_models(task, column_names):
    """Model name -> list of unfitted candidates (one per hyperparameter setting)."""
    glm_class, hgb_loss = (PoissonRegressor, "poisson") if task == "frequency" else (GammaRegressor, "gamma")
    rvfl_class = RVFLPoissonRegressor if task == "frequency" else RVFLGammaRegressor
    continuous_positions = [column_names.index(name) for name in CONTINUOUS_COLUMNS]

    def on_continuous(transformer):
        return ColumnTransformer([("continuous", transformer, continuous_positions)], remainder="passthrough")

    return {
        "GLM": [make_pipeline(StandardScaler(), glm_class(alpha=alpha, max_iter=1000)) for alpha in (1e-5, 1e-4, 1e-3)],
        "GLM binned": [make_pipeline(on_continuous(KBinsDiscretizer(n_bins, encode="onehot-dense", strategy="quantile")),
                                     glm_class(alpha=alpha, max_iter=1000))
                       for n_bins, alpha in itertools.product((5, 10, 20), (1e-4, 1e-3))],
        "spline GLM": [make_pipeline(on_continuous(SplineTransformer(n_knots=n_knots, degree=3, knots="quantile",
                                                                     extrapolation="linear")),
                                     StandardScaler(), glm_class(alpha=alpha, max_iter=1000))
                       for n_knots, alpha in itertools.product((5, 8), (1e-4, 1e-3))],
        "HGB": [HistGradientBoostingRegressor(loss=hgb_loss, learning_rate=learning_rate, max_leaf_nodes=leaves,
                                              min_samples_leaf=100, max_iter=500, early_stopping=True, random_state=0)
                for learning_rate, leaves in itertools.product((0.05, 0.1), (7, 31))],
        "RVFL-GLM": [rvfl_class(alpha=alpha) for alpha in (1e-3, 1e-2, 1e-1)],
        "RVFL-GLM sparse": [rvfl_class(alpha=alpha, hidden_inputs="continuous", max_inputs_per_unit=2, weight_scale=2.0)
                            for alpha in (1e-3, 1e-2, 1e-1)],
    }


def describe(model):
    """Short string of the hyperparameters that were tuned."""
    final = model.steps[-1][1] if hasattr(model, "steps") else model
    keys = ("learning_rate", "max_leaf_nodes") if isinstance(final, HistGradientBoostingRegressor) else ("alpha",)
    transformer = model.steps[0][1] if hasattr(model, "steps") and isinstance(model.steps[0][1], ColumnTransformer) else None
    extra = {}
    if transformer is not None:
        inner = transformer.transformers[0][1]
        extra = {"n_bins": getattr(inner, "n_bins", None), "n_knots": getattr(inner, "n_knots", None)}
    settings = {key: final.get_params().get(key) for key in keys if key in final.get_params()}
    return str({key: value for key, value in {**settings, **extra}.items() if value is not None})


def finite_difference_sensitivities(model, features, column_positions, feature_std):
    """Central differences of predict, for models without exact gradients."""
    sensitivities = np.zeros((len(features), features.shape[1]))
    for column in column_positions:
        step = 1e-3 * feature_std[column]
        up, down = features.copy(), features.copy()
        up[:, column] += step
        down[:, column] -= step
        sensitivities[:, column] = (model.predict(up) - model.predict(down)) / (2 * step)
    return sensitivities


def run_task(task, portfolio, train_rows, test_rows, seed, nonlinearity, column_names):
    features = portfolio.features.to_numpy()
    if task == "frequency":
        response, weights = portfolio.claim_counts / portfolio.exposure, portfolio.exposure
        true_mean, family = portfolio.true_frequency, poisson_family()
    else:
        with_claims = portfolio.claim_counts > 0
        train_rows, test_rows = train_rows[with_claims[train_rows]], test_rows[with_claims[test_rows]]
        response = np.where(with_claims, portfolio.claim_amounts / np.maximum(portfolio.claim_counts, 1), 1.0)
        weights, true_mean, family = portfolio.claim_counts.astype(float), portfolio.true_severity, gamma_family()
    fit_rows, validation_rows = train_test_split(train_rows, test_size=0.2, random_state=seed)
    oracle_d2 = weighted_d2(family, response[test_rows], true_mean[test_rows], weights[test_rows])

    performance_rows, selected_models = [], {}
    for model_name, candidates in candidate_models(task, column_names).items():
        start, best_score = time.perf_counter(), -np.inf
        for candidate in candidates:
            fit_weighted(candidate, features[fit_rows], response[fit_rows], weights[fit_rows])
            validation_score = weighted_d2(family, response[validation_rows], candidate.predict(features[validation_rows]),
                                           weights[validation_rows])
            if validation_score > best_score:
                best_score, selected_models[model_name] = validation_score, candidate
        model = selected_models[model_name]
        prediction = model.predict(features[test_rows])
        test_d2 = weighted_d2(family, response[test_rows], prediction, weights[test_rows])
        performance_rows.append({
            "seed": seed, "nonlinearity": nonlinearity, "task": task, "model": model_name,
            "test_D2": test_d2, "oracle_D2": oracle_d2, "share_of_oracle_D2": test_d2 / oracle_d2,
            "predicted_over_observed": np.sum(prediction * weights[test_rows]) / np.sum(response[test_rows] * weights[test_rows]),
            "tuning_seconds": time.perf_counter() - start, "selected": describe(model),
        })

    heterogeneity_rows = []
    if task == "frequency":
        explained = features[test_rows[:2000]]
        true_sensitivities = np.asarray(jax.vmap(jax.grad(portfolio.true_frequency_function))(jnp.asarray(explained, jnp.float32)))
        feature_std = features[fit_rows].std(axis=0)
        positions = [column_names.index(name) for name in CONTINUOUS_COLUMNS]
        glm = selected_models["GLM"]
        estimated = {
            "GLM": glm.predict(explained)[:, None] * (glm.steps[-1][1].coef_ / glm.steps[0][1].scale_)[None, :],
            "spline GLM": finite_difference_sensitivities(selected_models["spline GLM"], explained, positions, feature_std),
            "RVFL-GLM": selected_models["RVFL-GLM"].sensitivities(explained),
            "RVFL-GLM sparse": selected_models["RVFL-GLM sparse"].sensitivities(explained),
        }
        for model_name, sensitivities in estimated.items():
            correlations = {name: np.corrcoef(sensitivities[:, column_names.index(name)],
                                              true_sensitivities[:, column_names.index(name)])[0, 1]
                            for name in CONTINUOUS_COLUMNS}
            heterogeneity_rows.append({"seed": seed, "nonlinearity": nonlinearity, "model": model_name, **correlations})
    return performance_rows, heterogeneity_rows


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    done = (set(map(tuple, pd.read_csv(PERFORMANCE_FILE)[["seed", "nonlinearity"]].drop_duplicates().to_numpy()))
            if PERFORMANCE_FILE.exists() else set())
    for seed, nonlinearity in itertools.product(SEEDS, NONLINEARITY_GRID):
        if (seed, nonlinearity) in done:
            continue
        start = time.perf_counter()
        portfolio = simulate_motor_portfolio(n_policies=N_POLICIES, nonlinearity=nonlinearity, seed=seed)
        column_names = list(portfolio.features.columns)
        train_rows, test_rows = train_test_split(np.arange(N_POLICIES), test_size=0.2, random_state=seed)
        performance, heterogeneity = [], []
        for task in ("frequency", "severity"):
            task_performance, task_heterogeneity = run_task(task, portfolio, train_rows, test_rows, seed, nonlinearity, column_names)
            performance += task_performance
            heterogeneity += task_heterogeneity
        for rows, path in ((performance, PERFORMANCE_FILE), (heterogeneity, HETEROGENEITY_FILE)):
            pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
        print(f"seed={seed:>2} nonlinearity={nonlinearity:.1f} ({time.perf_counter() - start:4.0f}s) "
              + " | ".join(f"{row['task'][:4]} {row['model']}: {row['share_of_oracle_D2']:.0%}" for row in performance),
              flush=True)
