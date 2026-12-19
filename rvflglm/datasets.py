"""Realistic synthetic motor portfolios with a tunable departure from GLM structure.

The simulator mimics a French MTPL book: policyholders cluster around cities,
population density follows from geography, bonus–malus is driven by years
licensed and past claims, exposure is mostly full-year. The true log-mean is

    eta(x) = intercept + signal * normalise( sqrt(1 - nonlinearity) * L(x)
                                           + sqrt(nonlinearity)     * N(x) )

where ``L`` is a log-linear tariff a GLM can represent exactly and ``N``
gathers realistic nonlinear effects (young/elderly driver curves, young ×
power interaction, malus kink, urban hotspots in raw coordinates, urban ×
old-vehicle interaction). ``L`` and ``N`` are standardised, and the sum is
renormalised, so ``signal`` (the std of ``eta``) is the same for every value
of ``nonlinearity``: only the *shape* of the risk changes, not its strength.

True mean functions are written in ``jax.numpy`` over the model's own feature
columns, so exact true sensitivities are available by autodiff.
"""

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

CITIES = {  # name: (latitude, longitude, population share, spread in degrees)
    "Paris": (48.86, 2.35, 0.30, 0.6),
    "Lyon": (45.76, 4.84, 0.10, 0.4),
    "Marseille": (43.30, 5.37, 0.10, 0.4),
    "Toulouse": (43.60, 1.44, 0.07, 0.4),
    "Lille": (50.63, 3.06, 0.07, 0.35),
    "Bordeaux": (44.84, -0.58, 0.06, 0.4),
    "Nantes": (47.22, -1.55, 0.05, 0.4),
    "Strasbourg": (48.57, 7.75, 0.05, 0.35),
}
RURAL_SHARE = 0.20
LATITUDE_RANGE, LONGITUDE_RANGE = (42.5, 51.0), (-4.5, 7.5)
N_LATITUDE_BANDS, N_LONGITUDE_BANDS = 3, 4
BRANDS = ["B1", "B2", "B3", "B4", "B5", "B6"]
CONTINUOUS_COLUMNS = [
    "DrivAge",
    "VehAge",
    "VehPower",
    "BonusMalus",
    "LogDensity",
    "Latitude",
    "Longitude",
    "Diesel",
]


@dataclass
class MotorPortfolio:
    """Simulated portfolio with its ground truth.

    Attributes
    ----------
    features : pd.DataFrame
        Model inputs: continuous rating factors, raw coordinates, and one-hot
        ``Region_*`` / ``VehBrand_*`` columns.
    exposure : np.ndarray
        Policy years in (0, 1].
    claim_counts : np.ndarray
        Number of claims per policy.
    claim_amounts : np.ndarray
        Total claim amount per policy (0 without claims).
    true_frequency : np.ndarray
        Expected claims per policy year.
    true_severity : np.ndarray
        Expected average claim size (including the large-claim loading).
    true_frequency_function, true_severity_function : callable
        Pure JAX maps from one feature row (``features`` column order) to the
        true expected frequency / severity.
    """

    features: pd.DataFrame
    exposure: np.ndarray
    claim_counts: np.ndarray
    claim_amounts: np.ndarray
    true_frequency: np.ndarray
    true_severity: np.ndarray
    true_frequency_function: Callable
    true_severity_function: Callable


def _rating_factors(n_policies, random_generator):
    """Draw correlated rating factors (geography, driver, vehicle)."""
    city_names = list(CITIES) + ["rural"]
    city_shares = np.array(
        [share for _, _, share, _ in CITIES.values()] + [RURAL_SHARE]
    )
    home = random_generator.choice(
        len(city_names), n_policies, p=city_shares / city_shares.sum()
    )
    latitude = random_generator.uniform(*LATITUDE_RANGE, n_policies)
    longitude = random_generator.uniform(*LONGITUDE_RANGE, n_policies)
    for city_index, (city_latitude, city_longitude, _, spread) in enumerate(
        CITIES.values()
    ):
        living_there = home == city_index
        latitude[living_there] = random_generator.normal(
            city_latitude, spread, living_there.sum()
        )
        longitude[living_there] = random_generator.normal(
            city_longitude, spread, living_there.sum()
        )
    latitude, longitude = np.clip(latitude, *LATITUDE_RANGE), np.clip(
        longitude, *LONGITUDE_RANGE
    )

    urban_proximity = np.max(
        [
            np.exp(
                -((latitude - lat) ** 2 + (longitude - lon) ** 2) / (2 * 0.3**2)
            )
            for lat, lon, _, _ in CITIES.values()
        ],
        axis=0,
    )
    paris_proximity = np.exp(
        -((latitude - 48.86) ** 2 + (longitude - 2.35) ** 2) / (2 * 0.3**2)
    )
    log_density = (
        3.0
        + 4.0 * urban_proximity
        + 1.5 * paris_proximity
        + random_generator.normal(0, 0.6, n_policies)
    )

    driver_age = np.round(18 + 72 * random_generator.beta(2.0, 3.5, n_policies))
    years_licensed = np.maximum(
        0.0, driver_age - 18 - random_generator.exponential(2.0, n_policies)
    )
    past_claims = random_generator.poisson(
        0.25 + 0.4 * np.exp(-years_licensed / 5), n_policies
    )
    bonus_malus = np.round(
        np.clip(100 * 0.95**years_licensed * 1.25**past_claims, 50, 230)
    )
    vehicle_power = np.clip(
        4 + random_generator.poisson(2.5, n_policies), 4, 15
    )
    vehicle_age = np.clip(
        np.floor(random_generator.exponential(7.0, n_policies)), 0, 30
    )
    diesel = (
        random_generator.uniform(size=n_policies)
        < 0.45 + 0.15 * (vehicle_power > 7)
    ).astype(float)
    brand = random_generator.choice(
        BRANDS, n_policies, p=[0.3, 0.2, 0.15, 0.15, 0.1, 0.1]
    )

    latitude_band = np.digitize(
        latitude, np.linspace(*LATITUDE_RANGE, N_LATITUDE_BANDS + 1)[1:-1]
    )
    longitude_band = np.digitize(
        longitude, np.linspace(*LONGITUDE_RANGE, N_LONGITUDE_BANDS + 1)[1:-1]
    )
    region = np.char.add(
        "R", (latitude_band * N_LONGITUDE_BANDS + longitude_band).astype(str)
    )

    continuous = pd.DataFrame(
        {
            "DrivAge": driver_age,
            "VehAge": vehicle_age,
            "VehPower": vehicle_power,
            "BonusMalus": bonus_malus,
            "LogDensity": log_density,
            "Latitude": latitude,
            "Longitude": longitude,
            "Diesel": diesel,
        }
    )
    regions = [f"R{k}" for k in range(N_LATITUDE_BANDS * N_LONGITUDE_BANDS)]
    region_dummies = pd.get_dummies(
        pd.Categorical(region, categories=regions), prefix="Region", dtype=float
    )
    brand_dummies = pd.get_dummies(
        pd.Categorical(brand, categories=BRANDS), prefix="VehBrand", dtype=float
    )
    return pd.concat([continuous, region_dummies, brand_dummies], axis=1)


def _hotspot(latitude, longitude, center_latitude, center_longitude, radius):
    return jnp.exp(
        -(
            (latitude - center_latitude) ** 2
            + (longitude - center_longitude) ** 2
        )
        / (2 * radius**2)
    )


def _components(columns, region_effects, brand_effects, target):
    """Return ``(linear_part, nonlinear_part)`` functions of one feature row."""
    index = {name: position for position, name in enumerate(columns)}
    region_slice = [
        index[name] for name in columns if name.startswith("Region_")
    ]
    brand_slice = [
        index[name] for name in columns if name.startswith("VehBrand_")
    ]

    def unpack(row):
        return (
            {name: row[index[name]] for name in CONTINUOUS_COLUMNS},
            row[jnp.array(region_slice)],
            row[jnp.array(brand_slice)],
        )

    def linear_part(row):
        x, region, brand = unpack(row)
        if target == "frequency":
            return (
                -0.015 * (x["DrivAge"] - 45)
                + 0.012 * (x["BonusMalus"] - 100)
                + 0.10 * x["LogDensity"]
                + 0.03 * x["VehPower"]
                - 0.012 * x["VehAge"]
                + 0.10 * x["Diesel"]
                + region @ region_effects
                + brand @ brand_effects
            )
        return (
            0.04 * x["VehPower"]
            - 0.02 * x["VehAge"]
            + 0.05 * x["LogDensity"]
            + region @ region_effects
            + brand @ brand_effects
        )

    def nonlinear_part(row):
        x, _, _ = unpack(row)
        age, power, vehicle_age = x["DrivAge"], x["VehPower"], x["VehAge"]
        latitude, longitude = x["Latitude"], x["Longitude"]
        young_driver = jnp.exp(-(age - 18) / 6)
        if target == "frequency":
            return (
                1.5 * young_driver
                + 0.6 * jax.nn.sigmoid((age - 72) / 4)
                + 0.12 * (power - 6) * jnp.exp(-(age - 18) / 10)
                + jax.nn.relu(x["BonusMalus"] - 100) / 50
                - 0.3 * jax.nn.relu(70 - x["BonusMalus"]) / 20
                + 0.6 * _hotspot(latitude, longitude, 48.86, 2.35, 0.5)
                + 0.4 * _hotspot(latitude, longitude, 43.30, 5.37, 0.4)
                - 0.3 * _hotspot(latitude, longitude, 48.2, -3.0, 1.0)
                + 0.3
                * jnp.tanh(x["LogDensity"] - 6)
                * jax.nn.sigmoid((vehicle_age - 10) / 2)
            )
        return (
            0.5 * jnp.exp(-vehicle_age / 2)
            + 0.3 * jax.nn.sigmoid((vehicle_age - 18) / 2)
            + 0.06 * (power - 6) * jnp.exp(-(age - 18) / 10)
            + 0.3 * jax.nn.sigmoid((age - 75) / 4)
            + 0.4 * _hotspot(latitude, longitude, 48.86, 2.35, 0.5)
        )

    return linear_part, nonlinear_part


def _true_mean_function(
    feature_matrix,
    linear_part,
    nonlinear_part,
    nonlinearity,
    signal,
    target_mean,
):
    """Mix, standardise and calibrate the two components into ``x -> mu(x)``."""
    linear_values = np.asarray(jax.vmap(linear_part)(feature_matrix))
    nonlinear_values = np.asarray(jax.vmap(nonlinear_part)(feature_matrix))
    linear_mean, linear_std = linear_values.mean(), linear_values.std()
    nonlinear_mean, nonlinear_std = (
        nonlinear_values.mean(),
        nonlinear_values.std(),
    )
    mixed = (
        np.sqrt(1 - nonlinearity) * (linear_values - linear_mean) / linear_std
        + np.sqrt(nonlinearity)
        * (nonlinear_values - nonlinear_mean)
        / nonlinear_std
    )
    mixed_std = mixed.std()
    intercept = np.log(target_mean) - np.log(
        np.mean(np.exp(signal * mixed / mixed_std))
    )

    def mean_function(row):
        mixed_row = (
            jnp.sqrt(1 - nonlinearity)
            * (linear_part(row) - linear_mean)
            / linear_std
            + jnp.sqrt(nonlinearity)
            * (nonlinear_part(row) - nonlinear_mean)
            / nonlinear_std
        )
        return jnp.exp(intercept + signal * mixed_row / mixed_std)

    return mean_function


def simulate_motor_portfolio(
    n_policies=150_000,
    nonlinearity=0.5,
    frequency_signal=0.5,
    severity_signal=0.3,
    mean_frequency=0.08,
    mean_claim_size=2_000.0,
    severity_shape=1.5,
    large_claim_probability=0.01,
    large_claim_multiplier=10.0,
    seed=0,
):
    """Simulate a motor portfolio whose risk is more or less GLM-shaped.

    Parameters
    ----------
    n_policies : int, default=150_000
        Number of policies.
    nonlinearity : float in [0, 1], default=0.5
        Share of the log-mean variance coming from nonlinear effects and
        interactions; 0 is a pure log-linear tariff.
    frequency_signal, severity_signal : float, default=0.5 and 0.3
        Standard deviation of the true log-frequency / log-severity across
        policies (kept fixed across ``nonlinearity``).
    mean_frequency : float, default=0.08
        Portfolio mean claim frequency per policy year.
    mean_claim_size : float, default=2000
        Portfolio mean of ordinary claim sizes.
    severity_shape : float, default=1.5
        Gamma shape of individual claim sizes (coefficient of variation
        ``1 / sqrt(shape)``).
    large_claim_probability, large_claim_multiplier : float, default=0.01, 10
        Each claim is independently a large claim with this probability, its
        size multiplied by this factor (heavy right tail).
    seed : int, default=0
        Seed for covariates, true-model coefficients and responses.

    Returns
    -------
    MotorPortfolio
    """
    if not 0.0 <= nonlinearity <= 1.0:
        raise ValueError("nonlinearity must lie in [0, 1].")
    random_generator = np.random.default_rng(seed)
    features = _rating_factors(n_policies, random_generator)
    feature_matrix = jnp.asarray(features.to_numpy(), jnp.float32)
    n_regions, n_brands = features.columns.str.startswith("Region_").sum(), len(
        BRANDS
    )

    true_functions = {}
    for target, signal, target_mean in [
        ("frequency", frequency_signal, mean_frequency),
        ("severity", severity_signal, mean_claim_size),
    ]:
        coefficient_generator = np.random.default_rng(
            1_000 + len(target)
        )  # fixed tariff across seeds
        region_effects = jnp.asarray(
            coefficient_generator.normal(0, 0.15, n_regions), jnp.float32
        )
        brand_effects = jnp.asarray(
            coefficient_generator.normal(0, 0.10, n_brands), jnp.float32
        )
        linear_part, nonlinear_part = _components(
            list(features.columns), region_effects, brand_effects, target
        )
        true_functions[target] = _true_mean_function(
            feature_matrix,
            linear_part,
            nonlinear_part,
            nonlinearity,
            signal,
            target_mean,
        )

    true_frequency = np.asarray(
        jax.vmap(true_functions["frequency"])(feature_matrix), float
    )
    ordinary_claim_size = np.asarray(
        jax.vmap(true_functions["severity"])(feature_matrix), float
    )
    large_claim_loading = 1 + large_claim_probability * (
        large_claim_multiplier - 1
    )

    exposure = np.where(
        random_generator.uniform(size=n_policies) < 0.55,
        1.0,
        random_generator.uniform(0.05, 1.0, n_policies),
    )
    claim_counts = random_generator.poisson(true_frequency * exposure)
    policy_of_claim = np.repeat(np.arange(n_policies), claim_counts)
    claim_sizes = random_generator.gamma(
        severity_shape, ordinary_claim_size[policy_of_claim] / severity_shape
    )
    claim_sizes *= np.where(
        random_generator.uniform(size=len(claim_sizes))
        < large_claim_probability,
        large_claim_multiplier,
        1.0,
    )
    claim_amounts = np.bincount(
        policy_of_claim, weights=claim_sizes, minlength=n_policies
    )

    def severity_function(row): return large_claim_loading * true_functions[
        "severity"
    ](row)
    return MotorPortfolio(
        features=features,
        exposure=exposure,
        claim_counts=claim_counts,
        claim_amounts=claim_amounts,
        true_frequency=true_frequency,
        true_severity=ordinary_claim_size * large_claim_loading,
        true_frequency_function=true_functions["frequency"],
        true_severity_function=severity_function,
    )
