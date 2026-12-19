"""Exponential-family heads for RVFL-GLMs: a variance function and a link.

Every family is fitted through the same two quantities, whatever its link
``g`` (with inverse ``mu = g^-1(eta)`` and derivative ``mu'(eta)``) and
variance function ``V``:

    score          d loss / d eta = (mu - y) * mu'(eta) / V(mu)
    Fisher weight  E[d² loss / d eta²] = mu'(eta)² / V(mu)

where the loss is half the unit deviance (the negative log-likelihood up to
terms free of ``mu``). Adding a family therefore only takes its deviance,
variance function and link.

A :class:`Family` is a frozen dataclass of plain values: it hashes by value,
so it can be a static argument of compiled JAX programs without triggering
recompilation. Its methods work on NumPy arrays (float64, Newton solver) and
on JAX arrays (inside compiled code) alike.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import expit

LINKS = ("identity", "log", "logit")


def _array_namespace(*arrays):
    """``jax.numpy`` if any input is a JAX array or tracer, else ``numpy``."""
    return jnp if any(isinstance(array, jax.Array) for array in arrays) else np


def _y_log_ratio(y, ratio_numerator, ratio_denominator, xp):
    """``y * log(numerator / denominator)`` with the convention ``0 * log(.) = 0``."""
    safe_numerator = xp.where(y > 0, ratio_numerator, 1.0)
    safe_denominator = xp.where(y > 0, ratio_denominator, 1.0)
    return xp.where(y > 0, y * xp.log(safe_numerator / safe_denominator), 0.0)


@dataclass(frozen=True)
class Family:
    """Exponential-family head of a GLM.

    Parameters
    ----------
    name : {"gaussian", "poisson", "gamma", "inverse_gaussian", "tweedie", "binomial"}
        Family name.
    power : float or None
        Tweedie variance power ``p`` (``V(mu) = mu^p``): 0 Gaussian, 1 Poisson,
        2 Gamma, 3 Inverse Gaussian; ``None`` for the binomial family.
    link : {"identity", "log", "logit"}
        Link function ``g`` with ``eta = g(mu)``.
    """

    name: str
    power: float | None
    link: str

    # ---------------------------------------------------------------- link
    def inverse_link(self, eta):
        """``mu = g^-1(eta)``."""
        xp = _array_namespace(eta)
        if self.link == "identity":
            return eta
        if self.link == "log":
            return xp.exp(eta)
        return jax.nn.sigmoid(eta) if xp is jnp else expit(eta)

    def link_function(self, mu):
        """``eta = g(mu)``."""
        xp = _array_namespace(mu)
        if self.link == "identity":
            return mu
        if self.link == "log":
            return xp.log(mu)
        return xp.log(mu) - xp.log1p(-mu)

    def inverse_link_derivative(self, eta):
        """``d mu / d eta``."""
        xp = _array_namespace(eta)
        if self.link == "identity":
            return xp.ones_like(eta)
        if self.link == "log":
            return xp.exp(eta)
        mu = self.inverse_link(eta)
        return mu * (1.0 - mu)

    def linear_predictor_bound(self, bound):
        """Clipping bound on ``eta``: ``bound`` for log/logit links, none for identity."""
        return np.inf if self.link == "identity" else bound

    # ------------------------------------------------------------ variance
    def variance(self, mu):
        """Variance function ``V(mu)``."""
        if self.name == "binomial":
            return mu * (1.0 - mu)
        return (
            mu**self.power
            if self.power != 0
            else _array_namespace(mu).ones_like(mu)
        )

    # ------------------------------------------------------------ deviance
    def unit_deviance(self, y, mu):
        """Per-observation deviance ``2 [loglik(saturated) - loglik(mu)]`` (non-negative).

        Parameters
        ----------
        y, mu : array-like
            Response and mean, broadcastable.

        Returns
        -------
        array-like
        """
        xp = _array_namespace(y, mu)
        if self.name == "binomial":
            epsilon = float(
                np.finfo(np.asarray(mu).dtype if xp is np else np.float32).eps
            )
            mu = xp.clip(mu, epsilon, 1.0 - epsilon)
            return 2.0 * (
                _y_log_ratio(y, y, mu, xp)
                + _y_log_ratio(1.0 - y, 1.0 - y, 1.0 - mu, xp)
            )
        power = self.power
        if power == 0:
            return (y - mu) ** 2
        if power == 1:
            return 2.0 * (_y_log_ratio(y, y, mu, xp) - (y - mu))
        if power == 2:
            return 2.0 * (-xp.log(y / mu) + (y - mu) / mu)
        one_minus_p, two_minus_p = 1.0 - power, 2.0 - power
        saturated_term = xp.maximum(y, 0.0) ** two_minus_p / (
            one_minus_p * two_minus_p
        )
        return 2.0 * (
            saturated_term
            - y * mu**one_minus_p / one_minus_p
            + mu**two_minus_p / two_minus_p
        )

    def negative_log_likelihood(self, y, mu):
        """Training loss: half the unit deviance (NLL up to terms free of ``mu``)."""
        return 0.5 * self.unit_deviance(y, mu)

    def score_and_fisher_weight(self, y, eta):
        """``d loss / d eta`` and its expectation's second derivative, at ``eta``.

        Parameters
        ----------
        y, eta : array-like
            Response and linear predictor.

        Returns
        -------
        score, fisher_weight : array-like
        """
        mu = self.inverse_link(eta)
        mu_derivative = self.inverse_link_derivative(eta)
        variance = self.variance(mu)
        return (mu - y) * mu_derivative / variance, mu_derivative**2 / variance

    # ------------------------------------------------------------ sampling
    def sample(self, mu, dispersion, sample_weight, random_generator):
        """Draw responses with mean ``mu`` and variance ``dispersion * V(mu) / weight``.

        Parameters
        ----------
        mu : np.ndarray
            Means (any shape).
        dispersion : float
            Dispersion ``phi``. For the Poisson family, ``phi > 1`` draws from
            the gamma–Poisson (negative binomial) mixture with the same
            mean and variance; ``phi <= 1`` draws plain Poisson counts.
        sample_weight : np.ndarray
            Weights broadcastable to ``mu`` (exposure, claim counts). The
            Poisson response is a rate (count / exposure); the binomial family
            draws Bernoulli outcomes and ignores weights.
        random_generator : np.random.Generator

        Returns
        -------
        np.ndarray
            Draws with the shape of ``mu``.
        """
        mu = np.asarray(mu, dtype=np.float64)
        weight = np.broadcast_to(
            np.asarray(sample_weight, dtype=np.float64), mu.shape
        )
        scaled_dispersion = dispersion / weight
        if self.name == "binomial":
            return random_generator.binomial(1, np.clip(mu, 0.0, 1.0)).astype(
                np.float64
            )
        if self.name == "gaussian":
            return random_generator.normal(mu, np.sqrt(scaled_dispersion))
        if self.name == "poisson":
            expected_counts = mu * weight
            if dispersion > 1.0 + 1e-8:
                expected_counts = random_generator.gamma(
                    expected_counts / (dispersion - 1.0), dispersion - 1.0
                )
            return random_generator.poisson(expected_counts) / weight
        if self.name == "gamma":
            return random_generator.gamma(
                1.0 / scaled_dispersion, mu * scaled_dispersion
            )
        if self.name == "inverse_gaussian":
            return random_generator.wald(mu, 1.0 / scaled_dispersion)
        power = self.power  # compound Poisson–Gamma, 1 < power < 2
        if not 1.0 < power < 2.0:
            raise NotImplementedError(
                f"Sampling is implemented for Tweedie powers in (1, 2), got {power}."
            )
        claim_counts = random_generator.poisson(
            mu ** (2.0 - power) / (scaled_dispersion * (2.0 - power))
        )
        gamma_scale = scaled_dispersion * (power - 1.0) * mu ** (power - 1.0)
        return random_generator.gamma(
            claim_counts * (2.0 - power) / (power - 1.0), gamma_scale
        )

    # ------------------------------------------------------------- support
    def check_response(self, y):
        """Raise ``ValueError`` if ``y`` is outside the family's support."""
        if not np.all(np.isfinite(y)):
            raise ValueError("The response contains NaN or infinite values.")
        if self.name == "binomial":
            if np.any((y < 0) | (y > 1)):
                raise ValueError(
                    "The binomial family requires a response in [0, 1]."
                )
        elif self.power is not None and self.power >= 2 and np.any(y <= 0):
            raise ValueError(
                f"The {self.name} family requires a strictly positive response."
            )
        elif self.power is not None and 0 < self.power < 2 and np.any(y < 0):
            raise ValueError(
                f"The {self.name} family requires a non-negative response."
            )

    def initial_linear_predictor(self, y, sample_weight):
        """``g`` of the weighted mean response: the null model's linear predictor."""
        weighted_mean = float(np.average(y, weights=sample_weight))
        if self.link == "log":
            weighted_mean = max(weighted_mean, 1e-12)
        if self.link == "logit":
            weighted_mean = float(np.clip(weighted_mean, 1e-12, 1 - 1e-12))
        return float(self.link_function(np.float64(weighted_mean)))


def gaussian_family() -> Family:
    """Gaussian head with identity link (least squares; D² is the usual R²)."""
    return Family("gaussian", 0.0, "identity")


def poisson_family() -> Family:
    """Poisson head with log link, for claim counts or rates (weights = exposure)."""
    return Family("poisson", 1.0, "log")


def gamma_family() -> Family:
    """Gamma head with log link, for strictly positive severities."""
    return Family("gamma", 2.0, "log")


def inverse_gaussian_family() -> Family:
    """Inverse Gaussian head with log link, for heavy-tailed positive responses."""
    return Family("inverse_gaussian", 3.0, "log")


def binomial_family() -> Family:
    """Binomial (Bernoulli) head with logit link: logistic regression."""
    return Family("binomial", None, "logit")


def tweedie_family(power: float = 1.5) -> Family:
    """Tweedie head with log link and variance ``mu^power``.

    Parameters
    ----------
    power : float, default=1.5
        Variance power, ``power >= 1``. 1 is Poisson, 2 Gamma, 3 Inverse
        Gaussian; (1, 2) is the compound Poisson–Gamma used for loss cost.

    Returns
    -------
    Family

    Raises
    ------
    ValueError
        If ``power < 1``.
    """
    if not power >= 1.0:
        raise ValueError(f"Tweedie power must be >= 1, got {power}.")
    named = {
        1.0: poisson_family,
        2.0: gamma_family,
        3.0: inverse_gaussian_family,
    }
    return (
        named[float(power)]()
        if float(power) in named
        else Family("tweedie", float(power), "log")
    )
