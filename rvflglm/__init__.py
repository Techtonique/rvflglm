"""rvflglm — interpretable nonlinear GLMs via Random Vector Functional Links, in JAX.

A fixed random hidden layer feeds a penalised GLM head (Gaussian, Poisson,
Gamma, Inverse Gaussian, Tweedie, binomial). Everything is differentiable end-to-end, so explanations
(sensitivities, Integrated Gradients) are exact autodiff computations.
"""

from .base import RVFLGLMBase, RVFLGLMClassifier, RVFLGLMRegressor
from .explain import (
    EffectPlan,
    build_effect_plan,
    infer_one_hot_groups,
    integrated_gradients,
    local_effects,
    pointwise_sensitivities,
    resolve_feature_groups,
    summarize_effects,
)
from .families import (
    Family,
    binomial_family,
    gamma_family,
    gaussian_family,
    inverse_gaussian_family,
    poisson_family,
    tweedie_family,
)
from .glms import (
    RVFLGammaRegressor,
    RVFLGaussianRegressor,
    RVFLInverseGaussianRegressor,
    RVFLLogisticClassifier,
    RVFLPoissonRegressor,
    RVFLTweedieRegressor,
    combined_pure_premium,
)

__version__ = "0.4.0"
__all__ = [
    "RVFLGLMBase",
    "RVFLGLMRegressor",
    "RVFLGLMClassifier",
    "RVFLGaussianRegressor",
    "RVFLInverseGaussianRegressor",
    "RVFLLogisticClassifier",
    "RVFLPoissonRegressor",
    "RVFLGammaRegressor",
    "RVFLTweedieRegressor",
    "combined_pure_premium",
    "Family",
    "poisson_family",
    "gamma_family",
    "gaussian_family",
    "inverse_gaussian_family",
    "binomial_family",
    "tweedie_family",
    "pointwise_sensitivities",
    "summarize_effects",
    "EffectPlan",
    "build_effect_plan",
    "resolve_feature_groups",
    "integrated_gradients",
    "infer_one_hot_groups",
    "local_effects",
]
