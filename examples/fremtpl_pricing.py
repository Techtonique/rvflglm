"""End-to-end frequency–severity vs Tweedie pricing on freMTPL2 (paper, Section 3).

Downloads freMTPL2freq / freMTPL2sev from OpenML when reachable; otherwise
falls back to a synthetic portfolio with the same structure so the workflow
still runs offline.

Usage: ``python examples/fremtpl_pricing.py``
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from rvflglm import (
    RVFLGammaRegressor,
    RVFLPoissonRegressor,
    RVFLTweedieRegressor,
    combined_pure_premium,
)

CATEGORICAL_FACTORS = ["Area", "VehBrand", "VehGas", "Region"]
CONTINUOUS_FACTORS = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]


def load_fremtpl2():
    """Return one row per policy with ``ClaimNb``, ``Exposure``, ``ClaimAmount``."""
    from sklearn.datasets import fetch_openml

    policies = fetch_openml(data_id=41214, as_frame=True).frame
    claims = fetch_openml(data_id=41215, as_frame=True).frame
    policies["IDpol"] = policies["IDpol"].astype(int)
    claim_totals = claims.groupby(claims["IDpol"].astype(int))["ClaimAmount"].sum()
    policies["ClaimAmount"] = policies["IDpol"].map(claim_totals).fillna(0.0)
    policies.loc[policies["ClaimAmount"] == 0, "ClaimNb"] = 0  # counts without amounts
    return policies


def synthetic_portfolio(n_policies=100_000, seed=0):
    """Synthetic freMTPL2-like portfolio (nonlinear BonusMalus × DrivAge effects)."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "VehPower": rng.integers(4, 15, n_policies), "VehAge": rng.integers(0, 20, n_policies),
        "DrivAge": rng.integers(18, 90, n_policies), "BonusMalus": rng.integers(50, 150, n_policies),
        "Density": rng.lognormal(6, 2, n_policies), "Area": rng.choice(list("ABCDEF"), n_policies),
        "VehBrand": rng.choice([f"B{k}" for k in range(1, 8)], n_policies),
        "VehGas": rng.choice(["Diesel", "Regular"], n_policies),
        "Region": rng.choice([f"R{k}" for k in (11, 24, 43, 53, 82)], n_policies),
        "Exposure": rng.uniform(0.05, 1.0, n_policies),
    })
    log_frequency = (-2.3 + 0.012 * (frame.BonusMalus - 50) + 0.6 * np.exp(-((frame.DrivAge - 20) / 6) ** 2)
                     + 0.4 * (frame.Region == "R43"))
    frame["ClaimNb"] = rng.poisson(np.exp(log_frequency) * frame.Exposure)
    mean_severity = np.exp(7.3 + 0.02 * frame.VehPower)
    frame["ClaimAmount"] = np.where(
        frame.ClaimNb > 0, rng.gamma(2.0 * np.maximum(frame.ClaimNb, 1), mean_severity / 2.0), 0.0)
    return frame


def design_matrix(frame):
    """Cap as in the paper and one-hot encode the categorical rating factors."""
    frame = frame.assign(
        ClaimNb=frame.ClaimNb.clip(upper=4), Exposure=frame.Exposure.clip(upper=1),
        ClaimAmount=frame.ClaimAmount.clip(upper=200_000), Density=np.log(frame.Density))
    features = pd.get_dummies(frame[CONTINUOUS_FACTORS + CATEGORICAL_FACTORS],
                              columns=CATEGORICAL_FACTORS, dtype=float)
    return features.astype(float), frame


if __name__ == "__main__":
    try:
        raw_portfolio = load_fremtpl2()
        print(f"freMTPL2 loaded: {len(raw_portfolio):,} policies")
    except Exception as error:  # offline: same workflow, synthetic data
        print(f"OpenML unavailable ({type(error).__name__}); using a synthetic portfolio.")
        raw_portfolio = synthetic_portfolio()

    features, portfolio = design_matrix(raw_portfolio)
    train_index, test_index = train_test_split(portfolio.index, test_size=0.2, random_state=42)
    features_train, features_test = features.loc[train_index], features.loc[test_index]
    train, test = portfolio.loc[train_index], portfolio.loc[test_index]
    hyperparameters = dict(n_hidden=200, alpha=1e-2, n_steps=1500, learning_rate=0.05, seed=42)

    # Frequency: claim rate weighted by exposure (≡ log-exposure offset).
    frequency_model = RVFLPoissonRegressor(**hyperparameters).fit(
        features_train, train.ClaimNb / train.Exposure, sample_weight=train.Exposure)
    print(f"Frequency D² (test): {frequency_model.score(features_test, test.ClaimNb / test.Exposure, test.Exposure):.4f}")
    predicted_claims = (frequency_model.predict(features_test) * test.Exposure).sum()
    print(f"Predicted vs observed claims: {predicted_claims:,.0f} vs {test.ClaimNb.sum():,}")

    # Severity: average claim size on claimants, weighted by claim count.
    with_claims_train, with_claims_test = train.ClaimNb > 0, test.ClaimNb > 0
    severity_model = RVFLGammaRegressor(**hyperparameters).fit(
        features_train[with_claims_train],
        train.ClaimAmount[with_claims_train] / train.ClaimNb[with_claims_train],
        sample_weight=train.ClaimNb[with_claims_train])
    print(f"Severity D² (test): {severity_model.score(features_test[with_claims_test], test.ClaimAmount[with_claims_test] / test.ClaimNb[with_claims_test], test.ClaimNb[with_claims_test]):.4f}")

    # Pure premium: frequency × severity versus a single Tweedie fit.
    tweedie_model = RVFLTweedieRegressor(power=1.5, **hyperparameters).fit(
        features_train, train.ClaimAmount / train.Exposure, sample_weight=train.Exposure)
    observed_total = test.ClaimAmount.sum()
    for label, pure_premium in [
        ("frequency × severity", combined_pure_premium(frequency_model, severity_model, features_test)),
        ("single Tweedie", tweedie_model.predict(features_test)),
    ]:
        predicted_total = (pure_premium * test.Exposure).sum()
        print(f"{label:>22}: predicted {predicted_total:,.0f} vs observed {observed_total:,.0f} "
              f"({predicted_total / observed_total - 1:+.1%})")

    # Exact interpretability.
    explained_sample = features_test.iloc[:5000]
    print(pd.DataFrame(frequency_model.summary(explained_sample)).head(10).round(4).to_string(index=False))
    _, completeness_gap = frequency_model.integrated_gradients(explained_sample.iloc[:200])
    print(f"Max IG completeness gap: {np.abs(completeness_gap).max():.2e}")

    import matplotlib.pyplot as plt

    figure, (importance_axis, waterfall_axis) = plt.subplots(1, 2, figsize=(14, 7))
    frequency_model.plot_importance(explained_sample, top_k=20, ax=importance_axis)
    frequency_model.plot_waterfall(features_test.iloc[0], ax=waterfall_axis)
    figure.tight_layout()
    figure.savefig("fremtpl_interpretability.png", dpi=120)

    # Heterogeneity: per-policy effects, discrete-aware (one-hot levels vs reference).
    heterogeneity_axis = frequency_model.plot_sensitivity_distribution(explained_sample, top_k=20)
    heterogeneity_axis.figure.tight_layout()
    heterogeneity_axis.figure.savefig("fremtpl_heterogeneity.png", dpi=120)
