"""RVFL-GLMs vs scikit-learn GLMs, with and without GPopt tuning.

For frequency (Poisson) and severity (Gamma), on one train/test split:

- ``sklearn``      : PoissonRegressor / GammaRegressor on standardised inputs;
- ``rvfl default`` : the paper's settings (m=200, alpha=1e-2, 1500 steps);
- ``rvfl + GPopt`` : (alpha, n_hidden, learning_rate) chosen by Bayesian
  optimisation (GPopt) of 3-fold cross-validated D² on the training set;
- ``hgb``          : HistGradientBoostingRegressor with the matching loss
  (a GBM reference point);
- ``oracle``       : the true data-generating mean (the ceiling).

Uses the synthetic freMTPL2-like portfolio from ``examples/fremtpl_pricing.py``
(frequency: log-linear BonusMalus and Region R43 + a nonlinear young-driver
bump; severity: log-linear in VehPower, i.e. a correctly specified GLM).

Usage: ``python benchmarks/compare_glms.py``
"""

import sys
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd
from GPopt import GPOpt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import GammaRegressor, PoissonRegressor
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from fremtpl_pricing import design_matrix, synthetic_portfolio  # noqa: E402

from rvflglm import RVFLGammaRegressor, RVFLPoissonRegressor, gamma_family, poisson_family  # noqa: E402


def weighted_d2(family, response, prediction, weights):
    """Deviance pseudo-R² against the weighted-mean model."""
    deviance = lambda mu: np.average(
        np.asarray(family.unit_deviance(jnp.asarray(response, jnp.float32), jnp.asarray(mu, jnp.float32))),
        weights=weights,
    )
    return 1 - deviance(prediction) / deviance(np.full(len(response), np.average(response, weights=weights)))


def tune_with_gpopt(estimator_class, features, response, weights, n_init=10, n_iter=15, seed=123):
    """Maximise 3-fold CV D² over (log10 alpha, n_hidden, log10 learning_rate)."""
    folds = list(KFold(3, shuffle=True, random_state=seed).split(features))

    def negative_cv_d2(hyperparameters):
        log_alpha, n_hidden, log_learning_rate = hyperparameters
        scores = []
        for train_rows, validation_rows in folds:
            model = estimator_class(
                alpha=10**log_alpha, n_hidden=int(round(n_hidden)),
                learning_rate=10**log_learning_rate, n_steps=1000,
            ).fit(features[train_rows], response[train_rows], sample_weight=weights[train_rows])
            scores.append(model.score(features[validation_rows], response[validation_rows], weights[validation_rows]))
        return -float(np.mean(scores))

    optimizer = GPOpt(
        lower_bound=np.array([-5.0, 10.0, -2.5]), upper_bound=np.array([0.0, 400.0, -0.5]),
        objective_func=negative_cv_d2, n_init=n_init, n_iter=n_iter, seed=seed,
        params_names=["log10_alpha", "n_hidden", "log10_learning_rate"],
    )
    optimizer.optimize(verbose=0)
    log_alpha, n_hidden, log_learning_rate = optimizer.x_min
    best_negative_d2 = optimizer.y_min
    return dict(alpha=10**log_alpha, n_hidden=int(round(n_hidden)), learning_rate=10**log_learning_rate,
                n_steps=1000), -best_negative_d2


def evaluate(task_name, family, models, data, true_mean_test):
    """Fit every model, report test D², portfolio calibration and fit time."""
    features_train, response_train, weights_train, features_test, response_test, weights_test = data
    rows = []
    for model_name, model in models.items():
        start = time.perf_counter()
        weight_argument = f"{model.steps[-1][0]}__sample_weight" if hasattr(model, "steps") else "sample_weight"
        model.fit(features_train, response_train, **{weight_argument: weights_train})
        fit_seconds = time.perf_counter() - start
        prediction = model.predict(features_test)
        rows.append({
            "task": task_name, "model": model_name,
            "test_D2": weighted_d2(family, response_test, prediction, weights_test),
            "predicted/observed": np.sum(prediction * weights_test) / np.sum(response_test * weights_test),
            "fit_seconds": fit_seconds,
        })
    rows.append({"task": task_name, "model": "oracle (true mean)",
                 "test_D2": weighted_d2(family, response_test, true_mean_test, weights_test),
                 "predicted/observed": np.sum(true_mean_test * weights_test) / np.sum(response_test * weights_test),
                 "fit_seconds": np.nan})
    return rows


if __name__ == "__main__":
    raw_portfolio = synthetic_portfolio(n_policies=100_000, seed=0)
    true_frequency = np.exp(-2.3 + 0.012 * (raw_portfolio.BonusMalus - 50)
                            + 0.6 * np.exp(-((raw_portfolio.DrivAge - 20) / 6) ** 2)
                            + 0.4 * (raw_portfolio.Region == "R43")).to_numpy()
    true_severity = np.exp(7.3 + 0.02 * raw_portfolio.VehPower).to_numpy()
    features, portfolio = design_matrix(raw_portfolio)
    features = features.to_numpy()
    train_rows, test_rows = train_test_split(np.arange(len(portfolio)), test_size=0.2, random_state=42)
    paper_settings = dict(n_hidden=200, alpha=1e-2, n_steps=1500, learning_rate=0.05)
    results = []

    # ---- Frequency: claim rate, weighted by exposure ----
    claim_rate = (portfolio.ClaimNb / portfolio.Exposure).to_numpy()
    exposure = portfolio.Exposure.to_numpy()
    tuned_frequency, cv_d2 = tune_with_gpopt(RVFLPoissonRegressor, features[train_rows], claim_rate[train_rows], exposure[train_rows])
    print(f"GPopt frequency: {tuned_frequency} (CV D² = {cv_d2:.4f})")
    results += evaluate("frequency", poisson_family(), {
        "sklearn PoissonRegressor": make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-4, max_iter=1000)),
        "rvfl default": RVFLPoissonRegressor(**paper_settings),
        "rvfl + GPopt": RVFLPoissonRegressor(**tuned_frequency),
        "hgb (poisson loss)": HistGradientBoostingRegressor(loss="poisson", random_state=0),
    }, (features[train_rows], claim_rate[train_rows], exposure[train_rows],
        features[test_rows], claim_rate[test_rows], exposure[test_rows]), true_frequency[test_rows])

    # ---- Severity: average claim size on claimants, weighted by claim count ----
    claimants = portfolio.ClaimNb.to_numpy() > 0
    severity_train, severity_test = train_rows[claimants[train_rows]], test_rows[claimants[test_rows]]
    average_severity = np.where(claimants, portfolio.ClaimAmount / np.maximum(portfolio.ClaimNb, 1), np.nan)
    claim_count = portfolio.ClaimNb.to_numpy().astype(float)
    tuned_severity, cv_d2 = tune_with_gpopt(RVFLGammaRegressor, features[severity_train], average_severity[severity_train], claim_count[severity_train])
    print(f"GPopt severity: {tuned_severity} (CV D² = {cv_d2:.4f})")
    results += evaluate("severity", gamma_family(), {
        "sklearn GammaRegressor": make_pipeline(StandardScaler(), GammaRegressor(alpha=1e-4, max_iter=1000)),
        "rvfl default": RVFLGammaRegressor(**paper_settings),
        "rvfl + GPopt": RVFLGammaRegressor(**tuned_severity),
        "hgb (gamma loss)": HistGradientBoostingRegressor(loss="gamma", random_state=0),
    }, (features[severity_train], average_severity[severity_train], claim_count[severity_train],
        features[severity_test], average_severity[severity_test], claim_count[severity_test]), true_severity[severity_test])

    table = pd.DataFrame(results)
    print(f"\nTrain policies: {len(train_rows):,}; claimants (train): {len(severity_train):,}\n")
    print(table.round(4).to_string(index=False))
    table.to_csv(Path(__file__).with_name("compare_glms_results.csv"), index=False)
