import numpy as np
import pytest
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV

from rvflglm import RVFLGammaRegressor, RVFLPoissonRegressor, RVFLTweedieRegressor

rng = np.random.default_rng(0)
N_SAMPLES, N_FEATURES = 4000, 5
INPUTS = rng.normal(size=(N_SAMPLES, N_FEATURES))
TRUE_LOG_MEAN = -1.0 + 0.5 * np.sin(INPUTS[:, 0]) + 0.3 * INPUTS[:, 1] * INPUTS[:, 2]
EXPOSURE = rng.uniform(0.2, 1.0, N_SAMPLES)
CLAIM_COUNTS = rng.poisson(np.exp(TRUE_LOG_MEAN) * EXPOSURE)
SEVERITY = rng.gamma(shape=2.0, scale=np.exp(7 + 0.4 * INPUTS[:, 3]) / 2.0)

FAST = dict(n_hidden=50, n_steps=400)


def test_poisson_learns_signal_and_is_calibrated():
    claim_rate = CLAIM_COUNTS / EXPOSURE
    model = RVFLPoissonRegressor(**FAST).fit(INPUTS, claim_rate, sample_weight=EXPOSURE)
    assert model.score(INPUTS, claim_rate, sample_weight=EXPOSURE) > 0.03  # oracle D² ≈ 0.074
    predicted_claims = (model.predict(INPUTS) * EXPOSURE).sum()
    assert abs(predicted_claims / CLAIM_COUNTS.sum() - 1) < 0.05
    assert model.loss_history_[-1] < model.loss_history_[0]


def test_gamma_and_tweedie_fit():
    gamma = RVFLGammaRegressor(**FAST).fit(INPUTS, SEVERITY)
    assert gamma.score(INPUTS, SEVERITY) > 0.05
    loss_cost = np.where(CLAIM_COUNTS > 0, CLAIM_COUNTS * SEVERITY, 0.0) / EXPOSURE
    tweedie = RVFLTweedieRegressor(power=1.5, **FAST).fit(INPUTS, loss_cost, sample_weight=EXPOSURE)
    assert np.isfinite(tweedie.predict(INPUTS)).all()


def test_integrated_gradients_completeness():
    model = RVFLPoissonRegressor(**FAST).fit(INPUTS, CLAIM_COUNTS / EXPOSURE, sample_weight=EXPOSURE)
    attributions, completeness_gap = model.integrated_gradients(INPUTS[:100])
    assert attributions.shape == (100, N_FEATURES)
    assert np.max(np.abs(completeness_gap)) < 1e-4


def test_sensitivities_match_finite_differences():
    model = RVFLPoissonRegressor(**FAST).fit(INPUTS, CLAIM_COUNTS / EXPOSURE, sample_weight=EXPOSURE)
    point, step = INPUTS[:1].copy(), 1e-2
    shifted = point.copy()
    shifted[0, 0] += step
    finite_difference = (model.predict(shifted) - model.predict(point))[0] / step
    assert model.sensitivities(point)[0, 0] == pytest.approx(finite_difference, rel=0.05)
    table = model.summary(INPUTS[:500])
    assert set(table) >= {"feature", "mean_abs", "t_statistic", "p_value"}


def test_sklearn_compatibility():
    model = RVFLPoissonRegressor(**FAST)
    assert clone(model).get_params() == model.get_params()
    search = GridSearchCV(model, {"alpha": [1e-3, 1e-1]}, cv=2).fit(INPUTS, CLAIM_COUNTS / EXPOSURE)
    assert search.best_params_["alpha"] in (1e-3, 1e-1)
    with pytest.raises(ValueError):
        RVFLGammaRegressor().fit(INPUTS, np.zeros(N_SAMPLES))


def test_local_effects_are_discrete_aware():
    import pandas as pd
    from rvflglm import infer_one_hot_groups

    region = rng.choice(["R1", "R2", "R3"], N_SAMPLES, p=[0.5, 0.3, 0.2])
    frame = pd.DataFrame(INPUTS[:, :2], columns=["age", "power"]).assign(diesel=rng.integers(0, 2, N_SAMPLES))
    frame = pd.concat([frame, pd.get_dummies(region, prefix="Region", dtype=float)], axis=1)
    model = RVFLPoissonRegressor(**FAST).fit(frame, CLAIM_COUNTS / EXPOSURE, sample_weight=EXPOSURE)

    assert infer_one_hot_groups(frame.values, frame.columns) == {"Region": [3, 4, 5]}
    table = model.local_effects(frame.iloc[:50])
    assert table["kinds"] == ["continuous", "continuous", "binary", "level", "level"]
    assert table["reference_levels"] == {"Region": "Region_R1"}  # most frequent level

    # A level effect is an exact, valid one-hot counterfactual.
    switched_to_r2 = frame.iloc[:50].assign(Region_R1=0.0, Region_R2=1.0, Region_R3=0.0)
    switched_to_r1 = frame.iloc[:50].assign(Region_R1=1.0, Region_R2=0.0, Region_R3=0.0)
    expected = model.predict(switched_to_r2) - model.predict(switched_to_r1)
    np.testing.assert_allclose(table["effects"][:, 3], expected, atol=1e-6)


def test_plot_sensitivity_distribution_runs():
    import matplotlib

    matplotlib.use("Agg")
    model = RVFLPoissonRegressor(**FAST).fit(INPUTS, CLAIM_COUNTS / EXPOSURE, sample_weight=EXPOSURE)
    ax = model.plot_sensitivity_distribution(INPUTS[:300], top_k=3, order_by="importance")
    assert len(ax.get_yticklabels()) == 3


def test_sparse_continuous_hidden_layer():
    binary_column = rng.integers(0, 2, (N_SAMPLES, 1)).astype(float)
    inputs = np.hstack([INPUTS, binary_column])
    model = RVFLPoissonRegressor(hidden_inputs="continuous", max_inputs_per_unit=2, weight_scale=2.0, **FAST)
    model.fit(inputs, CLAIM_COUNTS / EXPOSURE, sample_weight=EXPOSURE)
    fan_in = (np.asarray(model.network_["hidden_weights"]) != 0).sum(axis=0)
    assert fan_in.min() >= 1 and fan_in.max() <= 2
    assert np.all(np.asarray(model.network_["hidden_weights"])[-1] == 0)  # binary column left out
    assert model.score(inputs, CLAIM_COUNTS / EXPOSURE, sample_weight=EXPOSURE) > 0.03
