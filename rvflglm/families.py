"""Exponential-family heads for RVFL-GLMs (log link throughout).

All three heads are members of the Tweedie class, indexed by the variance
power ``p`` (Poisson ``p = 1``, Tweedie ``1 < p < 2``, Gamma ``p = 2``). Under
the log link this gives one formula for the score and for the Fisher weight:

    d loss / d eta   = mu^(2-p) - y mu^(1-p)
    E[d² loss / d eta²] = mu^(2-p)

A :class:`Family` is a frozen dataclass of plain values, so it hashes by
value: it can be a static argument of a compiled JAX program without
triggering a recompilation for every new instance. Its methods work on NumPy
arrays (float64, used by the Newton solver) and on JAX arrays (used inside
compiled code) alike.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np


def _array_namespace(*arrays):
    """``jax.numpy`` if any input is a JAX array or tracer, else ``numpy``."""
    return jnp if any(isinstance(array, jax.Array) for array in arrays) else np


@dataclass(frozen=True)
class Family:
    """Tweedie-class exponential family with a log link.

    Parameters
    ----------
    name : {"poisson", "gamma", "tweedie"}
        Family name.
    power : float
        Variance power ``p``: 1 for Poisson, 2 for Gamma, in (1, 2) for
        Tweedie.
    """

    name: str
    power: float

    def negative_log_likelihood(self, y, mu):
        """Per-observation loss, up to terms that do not depend on ``mu``.

        Parameters
        ----------
        y, mu : array-like
            Response and mean (``mu > 0``), broadcastable.

        Returns
        -------
        array-like
            ``mu - y log mu`` (Poisson), ``y / mu + log mu`` (Gamma), or
            ``-y mu^(1-p)/(1-p) + mu^(2-p)/(2-p)`` (Tweedie).
        """
        xp = _array_namespace(y, mu)
        if self.name == "poisson":
            return mu - y * xp.log(mu)
        if self.name == "gamma":
            return y / mu + xp.log(mu)
        one_minus_p, two_minus_p = 1.0 - self.power, 2.0 - self.power
        return -y * mu**one_minus_p / one_minus_p + mu**two_minus_p / two_minus_p

    def unit_deviance(self, y, mu):
        """Per-observation deviance ``2 [loglik(saturated) - loglik(mu)]``.

        Parameters
        ----------
        y, mu : array-like
            Response and mean, broadcastable.

        Returns
        -------
        array-like
            Non-negative unit deviances.
        """
        xp = _array_namespace(y, mu)
        if self.name == "poisson":
            positive_y = xp.where(y > 0, y, 1.0)
            y_log_ratio = xp.where(y > 0, y * xp.log(positive_y / mu), 0.0)
            return 2.0 * (y_log_ratio - (y - mu))
        if self.name == "gamma":
            return 2.0 * (-xp.log(y / mu) + (y - mu) / mu)
        one_minus_p, two_minus_p = 1.0 - self.power, 2.0 - self.power
        saturated_term = xp.maximum(y, 0.0) ** two_minus_p / (one_minus_p * two_minus_p)
        return 2.0 * (saturated_term + self.negative_log_likelihood(y, mu))

    def score_and_fisher_weight(self, y, mu):
        """Derivative of the loss w.r.t. ``eta`` and its expected second derivative.

        Parameters
        ----------
        y, mu : array-like
            Response and mean.

        Returns
        -------
        score : array-like
            ``mu^(2-p) - y mu^(1-p)``.
        fisher_weight : array-like
            ``mu^(2-p)`` (expected information under the log link).
        """
        mu_two_minus_p = mu ** (2.0 - self.power)
        return mu_two_minus_p - y * mu ** (1.0 - self.power), mu_two_minus_p

    def check_response(self, y):
        """Raise ``ValueError`` if ``y`` is outside the family's support.

        Parameters
        ----------
        y : np.ndarray
            Response values.
        """
        if not np.all(np.isfinite(y)):
            raise ValueError("The response contains NaN or infinite values.")
        if self.name == "gamma" and np.any(y <= 0):
            raise ValueError("The Gamma family requires a strictly positive response.")
        if self.name != "gamma" and np.any(y < 0):
            raise ValueError(f"The {self.name} family requires a non-negative response.")


def poisson_family() -> Family:
    """Poisson head, for claim counts or claim rates (weights = exposure)."""
    return Family("poisson", 1.0)


def gamma_family() -> Family:
    """Gamma head, for strictly positive average claim severities."""
    return Family("gamma", 2.0)


def tweedie_family(power: float = 1.5) -> Family:
    """Tweedie (compound Poisson–Gamma) head, for pure premium / loss cost.

    Parameters
    ----------
    power : float, default=1.5
        Variance power ``p``, strictly between 1 and 2.

    Returns
    -------
    Family

    Raises
    ------
    ValueError
        If ``power`` is not in the open interval (1, 2).
    """
    if not 1.0 < power < 2.0:
        raise ValueError(f"Tweedie power must lie in (1, 2), got {power}.")
    return Family("tweedie", float(power))
