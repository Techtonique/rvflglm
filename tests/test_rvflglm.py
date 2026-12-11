import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV

from rvflglm import RVFLGammaRegressor, RVFLPoissonRegressor, RVFLTweedieRegressor, infer_one_hot_groups

rng = np.random.default_rng(0)
N_SAMPLES, N_FEATURES = 4000, 5
INPUTS = rng.normal(size=(N_SAMPLES, N_FEATURES))
TRUE_LOG_MEAN = -1.0 + 0.5 * np.sin(INPUTS[:, 0]) + 0.3 * INPUTS[:, 1] * INPUTS[:, 2]
EXPOSURE = rng.uniform(0.2, 1.0, N_SAMPLES)
CLAIM_COUNTS = rng.poisson(np.exp(TRUE_LOG_MEAN) * EXPOSURE)
CLAIM_RATE = CLAIM_COUNTS / EXPOSURE
SEVERITY = rng.gamma(shape=2.0, scale=np.exp(7 + 0.4 * INPUTS[:, 3]) / 2.0)

FAST = dict(n_hidden=50)


def fitted_poisson(**settings):
    return RVFLPoissonRegressor(**{**FAST, **settings}).fit(INPUTS, CLAIM_RATE, sample_weight=EXPOSURE)


def portfolio_frame():
    region = rng.choice(["R1", "R2", "R3"], N_SAMPLES, p=[0.5, 0.3, 0.2])
    frame = pd.DataFrame(INPUTS[:, :2], columns=["age", "power"]).assign(diesel=rng.integers(0, 2, N_SAMPLES))
    return pd.concat([frame, pd.get_dummies(region, prefix="Region", dtype=float)], axis=1)


# ---------------------------------------------------------------------- #
# Fitting, convergence, prediction
# ---------------------------------------------------------------------- #
def test_newton_converges_and_is_calibrated():
    model = fitted_poisson()
    assert model.converged_ and model.gradient_norm_ < 1e-6 and model.n_iter_ < 20
    assert model.score(INPUTS, CLAIM_RATE, sample_weight=EXPOSURE) > 0.03  # oracle D² ≈ 0.074
    assert abs((model.predict(INPUTS) * EXPOSURE).sum() / CLAIM_COUNTS.sum() - 1) < 1e-6  # GLM balance property
    assert model.predict(INPUTS[:3]).dtype == np.float64


def test_adam_is_flagged_when_not_converged_and_newton_is_better():
    with pytest.warns(ConvergenceWarning):
        adam = fitted_poisson(solver="adam", n_steps=50)
    assert len(adam.loss_history_) == 51  # every iterate, the final one included
    assert fitted_poisson().loss_history_[-1] <= adam.loss_history_[-1]


def test_gamma_and_tweedie_fit():
    gamma = RVFLGammaRegressor(**FAST).fit(INPUTS, SEVERITY)
    assert gamma.converged_ and gamma.score(INPUTS, SEVERITY) > 0.05
    loss_cost = np.where(CLAIM_COUNTS > 0, CLAIM_COUNTS * SEVERITY, 0.0) / EXPOSURE
    tweedie = RVFLTweedieRegressor(power=1.5, **FAST).fit(INPUTS, loss_cost, sample_weight=EXPOSURE)
    assert tweedie.converged_ and np.isfinite(tweedie.predict(INPUTS)).all()


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_refits_and_explanations_do_not_recompile():
    from rvflglm.base import _adam_fit
    from rvflglm.explain import _integrated_gradients

    fitted_poisson(solver="adam", n_steps=20)
    compiled_fits = _adam_fit._cache_size()
    model = fitted_poisson(solver="adam", n_steps=20, alpha=0.5)  # new instance, same shapes
    assert _adam_fit._cache_size() == compiled_fits
    model.integrated_gradients(INPUTS[:10])
    compiled_explanations = _integrated_gradients._cache_size()
    model.integrated_gradients(INPUTS[10:20])
    assert _integrated_gradients._cache_size() == compiled_explanations


def test_pickle_round_trip():
    model = fitted_poisson()
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(INPUTS[:20]), model.predict(INPUTS[:20]))


# ---------------------------------------------------------------------- #
# Validation
# ---------------------------------------------------------------------- #
@pytest.mark.parametrize("bad_weights", [-EXPOSURE, np.zeros(N_SAMPLES), EXPOSURE[:-1],
                                         np.where(np.arange(N_SAMPLES) == 0, np.nan, EXPOSURE)])
def test_invalid_sample_weights_are_rejected(bad_weights):
    with pytest.raises(ValueError):
        RVFLPoissonRegressor(**FAST).fit(INPUTS, CLAIM_RATE, sample_weight=bad_weights)


@pytest.mark.parametrize("settings", [dict(n_hidden=0), dict(alpha=-1.0), dict(solver="sgd"),
                                      dict(weight_scale=0.0), dict(max_inputs_per_unit=0),
                                      dict(activation="swish"), dict(hidden_inputs="binary")])
def test_invalid_hyperparameters_are_rejected(settings):
    with pytest.raises(ValueError):
        RVFLPoissonRegressor(**{**FAST, **settings}).fit(INPUTS, CLAIM_RATE)


def test_invalid_responses_are_rejected():
    with pytest.raises(ValueError):
        RVFLGammaRegressor(**FAST).fit(INPUTS, np.zeros(N_SAMPLES))
    with pytest.raises(ValueError):
        RVFLPoissonRegressor(**FAST).fit(INPUTS, -CLAIM_RATE)
    with pytest.raises(ValueError):
        RVFLGammaRegressor(**FAST).fit(INPUTS, SEVERITY).score(INPUTS, np.zeros(N_SAMPLES))


def test_binary_columns_cannot_be_dropped_silently():
    inputs = np.hstack([INPUTS, rng.integers(0, 2, (N_SAMPLES, 1))])
    with pytest.raises(ValueError):
        RVFLPoissonRegressor(hidden_inputs="continuous", direct_link=False, **FAST).fit(inputs, CLAIM_RATE)
    with pytest.raises(ValueError):  # no continuous column to feed the hidden layer
        RVFLPoissonRegressor(hidden_inputs="continuous", **FAST).fit(inputs[:, -1:], CLAIM_RATE)


# ---------------------------------------------------------------------- #
# Explanations
# ---------------------------------------------------------------------- #
def test_integrated_gradients_completeness_and_sensitivities():
    model = fitted_poisson()
    attributions, completeness_gap = model.integrated_gradients(INPUTS[:100])
    assert attributions.shape == (100, N_FEATURES) and np.max(np.abs(completeness_gap)) < 1e-4
    point, step = INPUTS[:1].copy(), 1e-3
    shifted = point.copy()
    shifted[0, 0] += step
    finite_difference = (model.predict(shifted) - model.predict(point))[0] / step
    assert model.sensitivities(point)[0, 0] == pytest.approx(finite_difference, rel=0.02)


def test_summary_separates_uncertainty_from_heterogeneity():
    table = fitted_poisson(alpha=1e-3).summary(INPUTS[:2000])
    rows = {effect: index for index, effect in enumerate(table["effect"])}
    assert table["p_value"][rows["x0"]] < 1e-3  # real average effect (sin)
    assert table["p_value"][rows["x4"]] > 0.01  # pure noise feature
    # x1 enters only through an interaction: its average effect is ~0, yet it varies across policies.
    assert table["std_across_policies"][rows["x1"]] > 2 * abs(table["average_effect"][rows["x1"]])
    assert np.all(table["ci_lower"] <= table["average_effect"]) and np.all(table["average_effect"] <= table["ci_upper"])


def test_local_effects_encoding_is_fixed_at_fit_time():
    frame = portfolio_frame()
    model = RVFLPoissonRegressor(**FAST).fit(frame, CLAIM_RATE, sample_weight=EXPOSURE)
    assert model.feature_groups_ == {"Region": [3, 4, 5]}
    assert model.reference_levels_ == {"Region": 3}  # most frequent level, R1

    table = model.local_effects(frame.iloc[:50])
    assert table["kinds"] == ["continuous", "continuous", "binary", "level", "level"]
    assert table["references"][3:] == ["Region_R1", "Region_R1"]
    switched_to_r2 = frame.iloc[:50].assign(Region_R1=0.0, Region_R2=1.0, Region_R3=0.0)
    switched_to_r1 = frame.iloc[:50].assign(Region_R1=1.0, Region_R2=0.0, Region_R3=0.0)
    np.testing.assert_allclose(table["effects"][:, 3], model.predict(switched_to_r2) - model.predict(switched_to_r1),
                               atol=1e-5)

    # A slice where a continuous column happens to be 0/1, or only one region occurs, changes nothing.
    odd_slice = frame[frame.Region_R3 == 1].iloc[:3].assign(age=[0.0, 1.0, 0.0])
    odd_table = model.local_effects(odd_slice)
    assert odd_table["kinds"] == table["kinds"] and odd_table["references"] == table["references"]


def test_one_hot_inference_is_conservative_and_declarations_work():
    flags = np.array([[1, 0], [0, 1], [0, 0], [0, 0]], float)
    assert infer_one_hot_groups(flags, ["is_diesel", "is_new"]) == {}
    full_block = np.eye(3)[[0, 1, 2, 0]]
    assert infer_one_hot_groups(full_block, ["Veh_Brand_B1", "Veh_Brand_B2", "Veh_Brand_B3"]) == {"Veh_Brand": [0, 1, 2]}

    frame = portfolio_frame().drop(columns="Region_R1")  # drop_first encoding
    model = RVFLPoissonRegressor(feature_groups={"Region": ["Region_R2", "Region_R3"]}, **FAST)
    model.fit(frame, CLAIM_RATE, sample_weight=EXPOSURE)
    assert model.reference_levels_ == {"Region": None}
    assert model.local_effects(frame.iloc[:5])["references"][-1] == "Region (omitted level)"
    with pytest.raises(ValueError):
        RVFLPoissonRegressor(feature_groups={"Region": ["Region_R9"]}, **FAST).fit(frame, CLAIM_RATE)


# ---------------------------------------------------------------------- #
# Integration
# ---------------------------------------------------------------------- #
def test_sklearn_compatibility():
    model = RVFLPoissonRegressor(**FAST)
    assert clone(model).get_params() == model.get_params()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        search = GridSearchCV(model, {"alpha": [1e-3, 1e-1]}, cv=2).fit(INPUTS, CLAIM_RATE)
    assert search.best_params_["alpha"] in (1e-3, 1e-1)


def test_sparse_continuous_hidden_layer():
    inputs = np.hstack([INPUTS, rng.integers(0, 2, (N_SAMPLES, 1)).astype(float)])
    model = RVFLPoissonRegressor(hidden_inputs="continuous", max_inputs_per_unit=2, weight_scale=2.0, **FAST)
    model.fit(inputs, CLAIM_RATE, sample_weight=EXPOSURE)
    fan_in = (np.asarray(model.network_["hidden_weights"]) != 0).sum(axis=0)
    assert fan_in.min() >= 1 and fan_in.max() <= 2
    assert np.all(np.asarray(model.network_["hidden_weights"])[-1] == 0)  # binary column left out
    assert model.score(inputs, CLAIM_RATE, sample_weight=EXPOSURE) > 0.03


def test_plots_run():
    import matplotlib

    matplotlib.use("Agg")
    model = fitted_poisson()
    assert len(model.plot_sensitivity_distribution(INPUTS[:300], top_k=3).get_yticklabels()) == 3
    model.plot_importance(INPUTS[:300], top_k=3)
    model.plot_waterfall(INPUTS[0])


# ---------------------------------------------------------------------- #
# Families and new estimators
# ---------------------------------------------------------------------- #
from sklearn.base import is_classifier, is_regressor  # noqa: E402
from sklearn.metrics import accuracy_score, log_loss, r2_score  # noqa: E402

from rvflglm import (  # noqa: E402
    RVFLGaussianRegressor,
    RVFLInverseGaussianRegressor,
    RVFLLogisticClassifier,
    binomial_family,
    gamma_family,
    gaussian_family,
    inverse_gaussian_family,
    poisson_family,
    tweedie_family,
)

FAMILY_CASES = [  # family, responses in its support, linear predictors
    (gaussian_family(), np.array([-2.0, 0.0, 3.5]), np.array([-1.0, 0.2, 2.0])),
    (poisson_family(), np.array([0.0, 1.0, 4.0]), np.array([-1.0, 0.2, 1.5])),
    (gamma_family(), np.array([0.5, 1.0, 4.0]), np.array([-1.0, 0.2, 1.5])),
    (inverse_gaussian_family(), np.array([0.5, 1.0, 4.0]), np.array([-1.0, 0.2, 1.5])),
    (tweedie_family(1.5), np.array([0.0, 1.0, 4.0]), np.array([-1.0, 0.2, 1.5])),
    (tweedie_family(2.5), np.array([0.5, 1.0, 4.0]), np.array([-1.0, 0.2, 1.5])),
    (binomial_family(), np.array([0.0, 1.0, 0.3]), np.array([-1.0, 0.2, 1.5])),
]


@pytest.mark.parametrize("family, response, linear_predictor", FAMILY_CASES, ids=lambda case: getattr(case, "name", ""))
def test_family_score_matches_numerical_derivative_and_deviance_is_valid(family, response, linear_predictor):
    step = 1e-6
    loss = lambda eta: family.negative_log_likelihood(response, family.inverse_link(eta))
    numerical_score = (loss(linear_predictor + step) - loss(linear_predictor - step)) / (2 * step)
    score, fisher_weight = family.score_and_fisher_weight(response, linear_predictor)
    np.testing.assert_allclose(score, numerical_score, rtol=1e-5, atol=1e-8)
    assert np.all(fisher_weight > 0)
    mean = family.inverse_link(linear_predictor)
    assert np.all(family.unit_deviance(response, mean) >= -1e-12)
    np.testing.assert_allclose(family.unit_deviance(mean, mean), 0.0, atol=1e-10)
    np.testing.assert_allclose(family.link_function(mean), linear_predictor, atol=1e-10)


def test_tweedie_power_maps_to_named_families_and_is_validated():
    assert tweedie_family(1.0) == poisson_family() and tweedie_family(3.0) == inverse_gaussian_family()
    with pytest.raises(ValueError):
        tweedie_family(0.5)


def test_gaussian_regressor_score_is_r2():
    response = np.sin(INPUTS[:, 0]) + 0.5 * INPUTS[:, 1] + rng.normal(0, 0.5, N_SAMPLES)
    model = RVFLGaussianRegressor(**FAST).fit(INPUTS, response)
    assert is_regressor(model) and model.converged_ and model.n_iter_ <= 2
    assert model.score(INPUTS, response) == pytest.approx(r2_score(response, model.predict(INPUTS)), rel=1e-9)
    assert model.score(INPUTS, response) > 0.5


def test_logistic_classifier_with_string_labels():
    probability = 1 / (1 + np.exp(-(1.5 * np.sin(INPUTS[:, 0]) + INPUTS[:, 1])))
    labels = np.where(rng.uniform(size=N_SAMPLES) < probability, "claim", "no claim")
    model = RVFLLogisticClassifier(**FAST).fit(INPUTS, labels)
    assert is_classifier(model) and model.converged_ and list(model.classes_) == ["claim", "no claim"]
    probabilities = model.predict_proba(INPUTS)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert set(model.predict(INPUTS)) <= {"claim", "no claim"}
    assert model.score(INPUTS, labels) == pytest.approx(accuracy_score(labels, model.predict(INPUTS)))
    assert model.mean_deviance(INPUTS, labels) == pytest.approx(2 * log_loss(labels, probabilities), rel=1e-6)
    assert model.d2_explained(INPUTS, labels) > 0.05
    assert model.local_effects(INPUTS[:20])["effects"].shape == (20, N_FEATURES)
    with pytest.raises(ValueError):
        RVFLLogisticClassifier(**FAST).fit(INPUTS, rng.integers(0, 3, N_SAMPLES))
    with pytest.raises(ValueError):
        model.d2_explained(INPUTS[:3], ["claim", "unknown", "claim"])


def test_positive_heavy_tailed_families_fit():
    severities = rng.wald(mean=np.exp(0.3 * INPUTS[:, 0]), scale=2.0)
    for model in (RVFLInverseGaussianRegressor(**FAST), RVFLTweedieRegressor(power=2.5, **FAST)):
        model.fit(INPUTS, severities)
        assert model.converged_ and model.score(INPUTS, severities) > 0
