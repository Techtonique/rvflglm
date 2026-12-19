"""Concrete RVFL-GLM heads: regression (Gaussian, Poisson, Gamma, Inverse
Gaussian, Tweedie) and binary classification (logistic).

All share the parameters of :class:`~rvflglm.base.RVFLGLMBase`.
"""

from .base import RVFLGLMClassifier, RVFLGLMRegressor
from .families import (
    binomial_family,
    gamma_family,
    gaussian_family,
    inverse_gaussian_family,
    poisson_family,
    tweedie_family,
)


class RVFLGaussianRegressor(RVFLGLMRegressor):
    """Gaussian RVFL-GLM (identity link): penalised least squares on random features.

    Any real-valued response. ``score`` is the usual R² (the Gaussian D²), and
    the Newton solver converges in one step.

    Parameters
    ----------
    See :class:`~rvflglm.base.RVFLGLMBase`.
    """

    def _family(self):
        return gaussian_family()


class RVFLPoissonRegressor(RVFLGLMRegressor):
    """Poisson RVFL-GLM for claim frequency.

    Fit on the claim *rate* ``ClaimNb / Exposure`` with
    ``sample_weight=Exposure``: under the log link this yields the same
    maximum-likelihood fit as a count model with a ``log(Exposure)`` offset.

    Parameters
    ----------
    See :class:`~rvflglm.base.RVFLGLMBase`.

    Examples
    --------
    >>> model = RVFLPoissonRegressor(n_hidden=200, alpha=1e-2)
    >>> model.fit(X_train, claim_rate, sample_weight=exposure)  # doctest: +SKIP
    >>> model.score(X_test, claim_rate_test, sample_weight=exposure_test)  # D²  # doctest: +SKIP
    """

    def _family(self):
        return poisson_family()


class RVFLGammaRegressor(RVFLGLMRegressor):
    """Gamma RVFL-GLM for average claim severity.

    Fit on ``ClaimAmount / ClaimNb`` for policies with at least one claim,
    with ``sample_weight=ClaimNb``. The response must be strictly positive.

    Parameters
    ----------
    See :class:`~rvflglm.base.RVFLGLMBase`.
    """

    def _family(self):
        return gamma_family()


class RVFLInverseGaussianRegressor(RVFLGLMRegressor):
    """Inverse Gaussian RVFL-GLM (log link), ``V(mu) = mu^3``.

    For strictly positive, heavy-tailed responses (e.g. large-claim
    severities), whose variance grows faster than under the Gamma family.

    Parameters
    ----------
    See :class:`~rvflglm.base.RVFLGLMBase`.
    """

    def _family(self):
        return inverse_gaussian_family()


class RVFLLogisticClassifier(RVFLGLMClassifier):
    """Logistic RVFL-GLM (binomial family, logit link) for binary classification.

    ``predict_proba`` returns calibrated-by-likelihood probabilities, ``score``
    is accuracy; use ``d2_explained`` (McFadden's R²) or ``mean_deviance``
    (twice the log loss) for probabilistic evaluation. Local effects and
    Integrated Gradients are on the probability scale.

    Parameters
    ----------
    See :class:`~rvflglm.base.RVFLGLMBase`.
    """

    def _family(self):
        return binomial_family()


class RVFLTweedieRegressor(RVFLGLMRegressor):
    """Tweedie RVFL-GLM (log link), ``V(mu) = mu^power``.

    With ``1 < power < 2`` (compound Poisson–Gamma), fit loss cost
    ``ClaimAmount / Exposure`` with ``sample_weight=Exposure``: zeros are
    allowed, so frequency and severity are modelled jointly. ``power >= 2``
    requires a strictly positive response.

    Parameters
    ----------
    power : float, default=1.5
        Tweedie variance power, ``>= 1`` (1 Poisson, 2 Gamma, 3 Inverse Gaussian).
    **kwargs
        Any parameter of :class:`~rvflglm.base.RVFLGLMBase`.
    """

    def __init__(
        self,
        power=1.5,
        n_hidden=200,
        alpha=1e-2,
        activation="tanh",
        direct_link=True,
        scale_inputs=True,
        solver="newton",
        tol=1e-6,
        max_iter=100,
        n_steps=1500,
        learning_rate=0.05,
        hidden_inputs="all",
        max_inputs_per_unit=None,
        weight_scale=1.0,
        feature_groups=None,
        compute_covariance=True,
        seed=42,
    ):
        super().__init__(
            n_hidden=n_hidden,
            alpha=alpha,
            activation=activation,
            direct_link=direct_link,
            scale_inputs=scale_inputs,
            solver=solver,
            tol=tol,
            max_iter=max_iter,
            n_steps=n_steps,
            learning_rate=learning_rate,
            hidden_inputs=hidden_inputs,
            max_inputs_per_unit=max_inputs_per_unit,
            weight_scale=weight_scale,
            feature_groups=feature_groups,
            compute_covariance=compute_covariance,
            seed=seed,
        )
        self.power = power

    def _family(self):
        return tweedie_family(self.power)


def combined_pure_premium(frequency_model, severity_model, X):
    """Pure premium from a frequency × severity decomposition.

    Parameters
    ----------
    frequency_model : RVFLPoissonRegressor
        Fitted claim-rate model.
    severity_model : RVFLGammaRegressor
        Fitted average-severity model.
    X : array-like of shape (n_samples, n_features)

    Returns
    -------
    np.ndarray of shape (n_samples,)
        Expected loss cost per unit exposure.
    """
    return frequency_model.predict(X) * severity_model.predict(X)
