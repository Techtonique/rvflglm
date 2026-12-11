"""rvflglm — interpretable nonlinear GLMs via Random Vector Functional Links, in JAX.

A fixed random hidden layer feeds a penalised GLM head (Poisson, Gamma,
Tweedie). Everything is differentiable end-to-end, so explanations
(sensitivities, Integrated Gradients) are exact autodiff computations.
"""

from .base import RVFLGLMRegressor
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
from .families import Family, gamma_family, poisson_family, tweedie_family
from .glms import (
    RVFLGammaRegressor,
    RVFLPoissonRegressor,
    RVFLTweedieRegressor,
    combined_pure_premium,
)

__version__ = "0.2.0"
__all__ = [
    "RVFLGLMRegressor",
    "RVFLPoissonRegressor",
    "RVFLGammaRegressor",
    "RVFLTweedieRegressor",
    "combined_pure_premium",
    "Family",
    "poisson_family",
    "gamma_family",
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
