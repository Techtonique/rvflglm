"""Exponential-family heads for RVFL-GLMs (log link throughout).

Each family exposes two pure JAX functions of ``(y, mu)``:

- ``negative_log_likelihood``: per-observation loss minimised during fitting
  (up to additive constants that do not depend on ``mu``);
- ``unit_deviance``: per-observation deviance used for diagnostics (D², mean
  deviance).

Dispersion parameters cancel out of the arg-min and are therefore omitted.
"""

from dataclasses import dataclass
from typing import Callable

import jax.numpy as jnp

ArrayFunction = Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray]


def _xlogy_ratio(y, mu):
    """Compute ``y * log(y / mu)`` with the convention ``0 * log(0) = 0``."""
    safe_y = jnp.where(y > 0, y, 1.0)
    return jnp.where(y > 0, y * jnp.log(safe_y / mu), 0.0)


@dataclass(frozen=True)
class Family:
    """Container for an exponential-family head with a log link.

    Parameters
    ----------
    name : str
        Human-readable family name.
    negative_log_likelihood : callable
        ``(y, mu) -> loss`` evaluated elementwise.
    unit_deviance : callable
        ``(y, mu) -> deviance`` evaluated elementwise.
    """

    name: str
    negative_log_likelihood: ArrayFunction
    unit_deviance: ArrayFunction


def poisson_family() -> Family:
    """Poisson head, for claim counts or claim rates (weights = exposure).

    Returns
    -------
    Family
        Loss ``mu - y log mu`` and deviance ``2 [y log(y/mu) - (y - mu)]``.
    """
    return Family(
        name="poisson",
        negative_log_likelihood=lambda y, mu: mu - y * jnp.log(mu),
        unit_deviance=lambda y, mu: 2.0 * (_xlogy_ratio(y, mu) - (y - mu)),
    )


def gamma_family() -> Family:
    """Gamma head, for strictly positive average claim severities.

    Returns
    -------
    Family
        Loss ``y/mu + log mu`` and deviance ``2 [-log(y/mu) + (y - mu)/mu]``.
    """
    return Family(
        name="gamma",
        negative_log_likelihood=lambda y, mu: y / mu + jnp.log(mu),
        unit_deviance=lambda y, mu: 2.0 * (-jnp.log(y / mu) + (y - mu) / mu),
    )


def tweedie_family(power: float = 1.5) -> Family:
    """Tweedie (compound Poisson–Gamma) head, for pure premium / loss cost.

    Parameters
    ----------
    power : float, default=1.5
        Variance power ``p``, strictly between 1 and 2.

    Returns
    -------
    Family
        Loss ``-y mu^(1-p)/(1-p) + mu^(2-p)/(2-p)`` and the matching unit
        deviance.

    Raises
    ------
    ValueError
        If ``power`` is not in the open interval (1, 2).
    """
    if not 1.0 < power < 2.0:
        raise ValueError(f"Tweedie power must lie in (1, 2), got {power}.")
    one_minus_p, two_minus_p = 1.0 - power, 2.0 - power

    def negative_log_likelihood(y, mu):
        return -y * mu**one_minus_p / one_minus_p + mu**two_minus_p / two_minus_p

    def unit_deviance(y, mu):
        saturated_term = jnp.maximum(y, 0.0) ** two_minus_p / (one_minus_p * two_minus_p)
        return 2.0 * (saturated_term + negative_log_likelihood(y, mu))

    return Family("tweedie", negative_log_likelihood, unit_deviance)
