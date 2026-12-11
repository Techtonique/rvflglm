"""Concrete RVFL-GLM heads for frequency, severity and pure-premium pricing."""

from .base import RVFLGLMRegressor
from .families import gamma_family, poisson_family, tweedie_family


class RVFLPoissonRegressor(RVFLGLMRegressor):
    """Poisson RVFL-GLM for claim frequency.

    Fit on the claim *rate* ``ClaimNb / Exposure`` with
    ``sample_weight=Exposure``: under the log link this yields the same
    maximum-likelihood fit as a count model with a ``log(Exposure)`` offset.

    Parameters
    ----------
    See :class:`~rvflglm.base.RVFLGLMRegressor`.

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
    See :class:`~rvflglm.base.RVFLGLMRegressor`.
    """

    def _family(self):
        return gamma_family()


class RVFLTweedieRegressor(RVFLGLMRegressor):
    """Tweedie (compound Poisson–Gamma) RVFL-GLM for loss cost / pure premium.

    Fit on ``ClaimAmount / Exposure`` with ``sample_weight=Exposure``; zeros
    are allowed, so frequency and severity are modelled jointly.

    Parameters
    ----------
    power : float, default=1.5
        Tweedie variance power, in (1, 2).
    **kwargs
        Any parameter of :class:`~rvflglm.base.RVFLGLMRegressor`.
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
            n_hidden=n_hidden, alpha=alpha, activation=activation, direct_link=direct_link,
            scale_inputs=scale_inputs, solver=solver, tol=tol, max_iter=max_iter, n_steps=n_steps,
            learning_rate=learning_rate, hidden_inputs=hidden_inputs, max_inputs_per_unit=max_inputs_per_unit,
            weight_scale=weight_scale, feature_groups=feature_groups, compute_covariance=compute_covariance,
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
