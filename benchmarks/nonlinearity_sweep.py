"""How far from GLM-shaped must the data be before the RVFL-GLM pays off?

Sweeps the ``nonlinearity`` knob of :func:`rvflglm.datasets.simulate_motor_portfolio`
(0 = pure log-linear tariff, 1 = fully nonlinear; signal strength held fixed)
and compares, on held-out policies:

- ``GLM``          : sklearn Poisson/GammaRegressor on standardised inputs;
- ``GLM binned``   : the same with every continuous factor (coordinates
  included) cut into 10 quantile bins — the usual actuarial workaround;
- ``RVFL-GLM``     : the paper's dense hidden layer, alpha picked on a
  validation split;
- ``RVFL-GLM sparse``: each hidden unit sees 1–2 continuous inputs
  (``hidden_inputs="continuous", max_inputs_per_unit=2``); alpha and
  ``weight_scale`` picked on the validation split;
- ``HGB``          : HistGradientBoostingRegressor (Poisson / gamma loss).

Metrics: test D², share of the oracle's D² attained, portfolio calibration,
and (frequency only) heterogeneity recovery — the correlation between each
model's per-policy sensitivities d mu / d x_j and the true ones.

Usage: ``python benchmarks/nonlinearity_sweep.py``  (≈ 20–30 min on CPU)
"""

import itertools
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import GammaRegressor, PoissonRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler

from rvflglm import RVFLGammaRegressor, RVFLPoissonRegressor, gamma_family, poisson_family
from rvflglm.datasets import simulate_motor_portfolio

NONLINEARITY_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
SEEDS = [1, 2]  # seed 0 was used while designing the sparse variant: kept out of the evaluation
BINNED_COLUMNS = ["DrivAge", "VehAge", "VehPower", "BonusMalus", "LogDensity", "Latitude", "Longitude"]
SENSITIVITY_COLUMNS = ["DrivAge", "BonusMalus", "VehPower", "VehAge", "LogDensity", "Latitude", "Longitude"]
RVFL_GRIDS = {
    "RVFL-GLM": [dict(alpha=alpha) for alpha in (1e-4, 1e-3, 1e-2, 1e-1)],
    "RVFL-GLM sparse": [dict(alpha=alpha, weight_scale=scale, hidden_inputs="continuous", max_inputs_per_unit=2)
                        for alpha, scale in itertools.product((1e-3, 1e-2, 1e-1), (2.0, 3.0))],
}
OUTPUT_DIRECTORY = Path(__file__).resolve().parent


def weighted_d2(family, response, prediction, weights):
    """Deviance pseudo-R² against the weighted-mean model."""
    deviance = lambda mu: np.average(np.asarray(family.unit_deviance(
        jnp.asarray(response, jnp.float32), jnp.asarray(mu, jnp.float32))), weights=weights)
    return 1 - deviance(prediction) / deviance(np.full(len(response), np.average(response, weights=weights)))


def fit_weighted(model, features, response, weights):
    """Fit plain estimators and Pipelines alike with observation weights."""
    weight_argument = f"{model.steps[-1][0]}__sample_weight" if hasattr(model, "steps") else "sample_weight"
    return model.fit(features, response, **{weight_argument: weights})


def baseline_models(glm_class, hgb_loss, column_names):
    binned_positions = [column_names.index(name) for name in BINNED_COLUMNS]
    binning = ColumnTransformer(
        [("bins", KBinsDiscretizer(n_bins=10, encode="onehot-dense", strategy="quantile"), binned_positions)],
        remainder="passthrough")
    return {
        "GLM": make_pipeline(StandardScaler(), glm_class(alpha=1e-4, max_iter=1000)),
        "GLM binned": make_pipeline(binning, glm_class(alpha=1e-4, max_iter=1000)),
        "HGB": HistGradientBoostingRegressor(loss=hgb_loss, random_state=0),
    }


def tuned_rvfl(rvfl_class, candidate_settings, features, response, weights, seed=0):
    """Pick the best setting on a 20% validation split; return an unfitted model."""
    fit_rows, validation_rows = train_test_split(np.arange(len(response)), test_size=0.2, random_state=seed)
    validation_scores = [
        rvfl_class(n_hidden=200, n_steps=1500, learning_rate=0.05, **settings)
        .fit(features[fit_rows], response[fit_rows], sample_weight=weights[fit_rows])
        .score(features[validation_rows], response[validation_rows], weights[validation_rows])
        for settings in candidate_settings
    ]
    best_settings = candidate_settings[int(np.argmax(validation_scores))]
    return rvfl_class(n_hidden=200, n_steps=1500, learning_rate=0.05, **best_settings), best_settings


def glm_sensitivities(glm_pipeline, features):
    """Exact d mu / d x for a log-link GLM on standardised inputs: mu * beta / scale."""
    scaler, glm = glm_pipeline.steps[0][1], glm_pipeline.steps[-1][1]
    return glm_pipeline.predict(features)[:, None] * (glm.coef_ / scaler.scale_)[None, :]


def heterogeneity_recovery(model_sensitivities, true_sensitivities, column_names):
    """Pearson correlation, per feature, between estimated and true sensitivities."""
    return {name: np.corrcoef(model_sensitivities[:, column_names.index(name)],
                              true_sensitivities[:, column_names.index(name)])[0, 1]
            for name in SENSITIVITY_COLUMNS}


def run_task(task, portfolio, train_rows, test_rows, nonlinearity, column_names):
    features = portfolio.features.to_numpy()
    if task == "frequency":
        response, weights = portfolio.claim_counts / portfolio.exposure, portfolio.exposure
        true_mean, family = portfolio.true_frequency, poisson_family()
        glm_class, hgb_loss, rvfl_class = PoissonRegressor, "poisson", RVFLPoissonRegressor
    else:
        with_claims = portfolio.claim_counts > 0
        train_rows, test_rows = train_rows[with_claims[train_rows]], test_rows[with_claims[test_rows]]
        response = np.where(with_claims, portfolio.claim_amounts / np.maximum(portfolio.claim_counts, 1), 1.0)
        weights, true_mean, family = portfolio.claim_counts.astype(float), portfolio.true_severity, gamma_family()
        glm_class, hgb_loss, rvfl_class = GammaRegressor, "gamma", RVFLGammaRegressor

    models = baseline_models(glm_class, hgb_loss, column_names)
    chosen_settings = {}
    for variant, candidate_settings in RVFL_GRIDS.items():
        models[variant], chosen_settings[variant] = tuned_rvfl(
            rvfl_class, candidate_settings, features[train_rows], response[train_rows], weights[train_rows])
    oracle_d2 = weighted_d2(family, response[test_rows], true_mean[test_rows], weights[test_rows])

    performance_rows, recovery_rows = [], []
    for model_name, model in models.items():
        start = time.perf_counter()
        fit_weighted(model, features[train_rows], response[train_rows], weights[train_rows])
        prediction = model.predict(features[test_rows])
        test_d2 = weighted_d2(family, response[test_rows], prediction, weights[test_rows])
        performance_rows.append({
            "task": task, "nonlinearity": nonlinearity, "model": model_name, "test_D2": test_d2,
            "share_of_oracle_D2": test_d2 / oracle_d2, "oracle_D2": oracle_d2,
            "predicted_over_observed": np.sum(prediction * weights[test_rows]) / np.sum(response[test_rows] * weights[test_rows]),
            "fit_seconds": time.perf_counter() - start,
            "chosen_settings": str(chosen_settings.get(model_name, "")),
        })

    if task == "frequency":  # heterogeneity recovery on a test sample
        explained_rows = test_rows[:3000]
        true_sensitivities = np.asarray(jax.vmap(jax.grad(portfolio.true_frequency_function))(
            jnp.asarray(features[explained_rows], jnp.float32)))
        for model_name, estimated in [
            ("GLM", glm_sensitivities(models["GLM"], features[explained_rows])),
            ("RVFL-GLM", models["RVFL-GLM"].sensitivities(features[explained_rows])),
            ("RVFL-GLM sparse", models["RVFL-GLM sparse"].sensitivities(features[explained_rows])),
        ]:
            recovery = heterogeneity_recovery(estimated, true_sensitivities, column_names)
            recovery_rows.append({"nonlinearity": nonlinearity, "model": model_name, **recovery,
                                  "mean": np.mean(list(recovery.values()))})
    return performance_rows, recovery_rows, models


if __name__ == "__main__":
    performance, recovery = [], []
    for seed, nonlinearity in itertools.product(SEEDS, NONLINEARITY_GRID):
        portfolio = simulate_motor_portfolio(n_policies=150_000, nonlinearity=nonlinearity, seed=seed)
        column_names = list(portfolio.features.columns)
        train_rows, test_rows = train_test_split(np.arange(len(portfolio.exposure)), test_size=0.2, random_state=seed)
        for task in ("frequency", "severity"):
            start = time.perf_counter()
            task_performance, task_recovery, models = run_task(
                task, portfolio, train_rows, test_rows, nonlinearity, column_names)
            performance += [{**row, "seed": seed} for row in task_performance]
            recovery += [{**row, "seed": seed} for row in task_recovery]
            print(f"seed={seed} nonlinearity={nonlinearity:.2f} {task:<9} done in {time.perf_counter() - start:5.0f}s: "
                  + ", ".join(f"{row['model']} {row['share_of_oracle_D2']:.0%}" for row in task_performance), flush=True)
            if nonlinearity == 1.0 and task == "frequency" and seed == SEEDS[0]:
                import matplotlib
                matplotlib.use("Agg")
                axis = models["RVFL-GLM sparse"].plot_sensitivity_distribution(
                    portfolio.features.iloc[test_rows[:5000]].to_numpy(), feature_names=column_names, top_k=15)
                axis.figure.tight_layout()
                axis.figure.savefig(OUTPUT_DIRECTORY / "sweep_heterogeneity_nonlinearity_1.png", dpi=120)

    pd.DataFrame(performance).to_csv(OUTPUT_DIRECTORY / "nonlinearity_sweep_performance.csv", index=False)
    pd.DataFrame(recovery).to_csv(OUTPUT_DIRECTORY / "nonlinearity_sweep_heterogeneity.csv", index=False)
    print(pd.DataFrame(performance).pivot_table(index=["task", "nonlinearity"], columns="model",
                                                values="share_of_oracle_D2").round(3))
    print(pd.DataFrame(recovery).groupby(["nonlinearity", "model"]).mean(numeric_only=True).drop(columns="seed").round(2))
