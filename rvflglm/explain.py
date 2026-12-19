"""Exact, autodiff-based explanations for a differentiable ``(parameters, x) -> mu``.

Every function takes a ``prediction_function(parameters, row) -> scalar`` and
its ``parameters`` pytree (which must contain a ``"coefficients"`` array for
:func:`summarize_effects`). ``prediction_function`` is a *static* argument of
the compiled programs: pass the same function object across calls (e.g. a
module-level function or a cached factory) and they compile only once.

The encoding of the inputs (which columns are binary, which form one-hot
blocks, and each block's reference level) is decided once, from the
training data, and carried in an :class:`EffectPlan`. Explaining a subset of
rows can therefore never change how a column is treated.
"""

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats


# ---------------------------------------------------------------------- #
# Gradients and Integrated Gradients
# ---------------------------------------------------------------------- #
@partial(jax.jit, static_argnums=0)
def _input_gradients(prediction_function, parameters, input_matrix):
    return jax.vmap(
        jax.grad(prediction_function, argnums=1), in_axes=(None, 0)
    )(parameters, input_matrix)


def pointwise_sensitivities(prediction_function, parameters, input_matrix):
    """Exact gradients ``d mu(x_i) / d x_ij`` for every row and feature.

    Parameters
    ----------
    prediction_function : callable
        ``(parameters, row) -> scalar`` pure JAX function.
    parameters : pytree
        Fitted parameters passed to ``prediction_function``.
    input_matrix : array-like of shape (n_samples, n_features)

    Returns
    -------
    np.ndarray of shape (n_samples, n_features)
    """
    return np.asarray(
        _input_gradients(
            prediction_function,
            parameters,
            jnp.asarray(input_matrix, jnp.float32),
        )
    )


@partial(jax.jit, static_argnums=(0, 4))
def _integrated_gradients(
    prediction_function,
    parameters,
    input_matrix,
    baseline_vector,
    n_quadrature_nodes,
):
    nodes, quadrature_weights = np.polynomial.legendre.leggauss(
        n_quadrature_nodes
    )
    path_positions = jnp.asarray(0.5 * (nodes + 1.0), jnp.float32)
    path_weights = jnp.asarray(0.5 * quadrature_weights, jnp.float32)
    gradient_function = jax.grad(prediction_function, argnums=1)

    def attribute_one(input_vector):
        displacement = input_vector - baseline_vector
        path_points = baseline_vector + path_positions[:, None] * displacement
        path_gradients = jax.vmap(gradient_function, in_axes=(None, 0))(
            parameters, path_points
        )
        attributions = displacement * (path_weights @ path_gradients)
        prediction_gap = prediction_function(
            parameters, input_vector
        ) - prediction_function(parameters, baseline_vector)
        return attributions, attributions.sum() - prediction_gap

    return jax.vmap(attribute_one)(input_matrix)


def integrated_gradients(
    prediction_function,
    parameters,
    input_matrix,
    baseline_vector,
    n_quadrature_nodes=64,
):
    """Integrated Gradients attributions on the natural (``mu``) scale.

    ``IG_j(x) = (x_j - x0_j) * integral_0^1 d mu(x0 + t (x - x0)) / d x_j dt``,
    with the path integral computed by Gauss–Legendre quadrature of exact
    gradients.

    Parameters
    ----------
    prediction_function : callable
        ``(parameters, row) -> scalar`` pure JAX function.
    parameters : pytree
    input_matrix : array-like of shape (n_samples, n_features)
    baseline_vector : array-like of shape (n_features,)
        Reference input ``x0``.
    n_quadrature_nodes : int, default=64

    Returns
    -------
    attributions : np.ndarray of shape (n_samples, n_features)
    completeness_gap : np.ndarray of shape (n_samples,)
        ``sum_j IG_j(x) - (mu(x) - mu(x0))``, ~0 by the completeness axiom.
    """
    attributions, completeness_gap = _integrated_gradients(
        prediction_function,
        parameters,
        jnp.asarray(input_matrix, jnp.float32),
        jnp.asarray(baseline_vector, jnp.float32),
        int(n_quadrature_nodes),
    )
    return np.asarray(attributions), np.asarray(completeness_gap)


# ---------------------------------------------------------------------- #
# Encoding of discrete inputs (decided at fit time)
# ---------------------------------------------------------------------- #
def infer_one_hot_groups(input_matrix, feature_names, separator="_"):
    """Detect *full* one-hot blocks such as ``Region_R11, Region_R24, ...``.

    Conservative by design: a block is the set of binary columns sharing the
    name prefix before the *last* ``separator``, with at least two columns,
    such that **every** row activates exactly one of them. Independent flags
    (``is_diesel``, ``is_new``) are therefore never merged, and ``drop_first``
    encodings (rows with no active level) are not inferred: declare those, or
    any block whose level names contain ``separator``, explicitly through
    ``feature_groups``.

    Parameters
    ----------
    input_matrix : array-like of shape (n_samples, n_features)
        Training inputs.
    feature_names : sequence of str
    separator : str, default="_"

    Returns
    -------
    dict of str to list of int
        Block name -> column indices.
    """
    input_matrix = np.asarray(input_matrix, float)
    is_binary = np.all(np.isin(input_matrix, (0.0, 1.0)), axis=0)
    candidate_groups = {}
    for column_index, name in enumerate(map(str, feature_names)):
        if is_binary[column_index] and separator in name:
            candidate_groups.setdefault(
                name.rsplit(separator, 1)[0], []
            ).append(column_index)
    return {
        group_name: columns
        for group_name, columns in candidate_groups.items()
        if len(columns) >= 2
        and np.all(input_matrix[:, columns].sum(axis=1) == 1)
    }


def resolve_feature_groups(feature_groups, feature_names, input_matrix):
    """Validate declared one-hot blocks and pick each block's reference level.

    Parameters
    ----------
    feature_groups : dict of str to sequence of (int or str)
        Block name -> column indices or column names.
    feature_names : sequence of str
    input_matrix : np.ndarray of shape (n_samples, n_features)
        Training inputs.

    Returns
    -------
    groups : dict of str to list of int
    reference_levels : dict of str to (int or None)
        Column index of the reference level (the most frequent level), or
        ``None`` when some training rows have no active level (``drop_first``
        encoding): the omitted level is then the reference.

    Raises
    ------
    ValueError
        If a block has unknown, non-binary, or overlapping columns, or a row
        activating more than one of its levels.
    """
    name_to_index = {
        str(name): index for index, name in enumerate(feature_names)
    }
    is_binary = np.all(np.isin(input_matrix, (0.0, 1.0)), axis=0)
    groups, reference_levels, used_columns = {}, {}, set()
    for group_name, members in feature_groups.items():
        try:
            columns = [
                (
                    int(member)
                    if isinstance(member, (int, np.integer))
                    else name_to_index[str(member)]
                )
                for member in members
            ]
        except KeyError as error:
            raise ValueError(
                f"feature_groups['{group_name}'] refers to unknown column {error}."
            ) from None
        if len(columns) < 1 or not set(columns) <= set(
            range(input_matrix.shape[1])
        ):
            raise ValueError(
                f"feature_groups['{group_name}'] has invalid columns {columns}."
            )
        if used_columns & set(columns):
            raise ValueError(
                f"feature_groups['{group_name}'] overlaps another block."
            )
        if not np.all(is_binary[columns]):
            raise ValueError(
                f"feature_groups['{group_name}'] contains non-binary columns."
            )
        active_levels = input_matrix[:, columns].sum(axis=1)
        if np.any(active_levels > 1):
            raise ValueError(
                f"Some rows activate several levels of feature_groups['{group_name}']."
            )
        used_columns |= set(columns)
        groups[group_name] = columns
        reference_levels[group_name] = (
            None
            if np.any(active_levels == 0)
            else columns[int(input_matrix[:, columns].sum(axis=0).argmax())]
        )
    return groups, reference_levels


@dataclass
class EffectPlan:
    """How each local effect is computed; built once from the training encoding.

    Attributes
    ----------
    names, kinds, references : list
        Effect label, kind (``"continuous"``, ``"binary"``, ``"level"``) and
        what discrete effects are measured against (``None`` if continuous).
    covariate_columns : np.ndarray of int
        Input column summarised by each effect (used to colour plots).
    arrays : dict of np.ndarray
        ``continuous_columns`` and ``continuous_scale`` (gradient × scale), and
        for discrete effects ``masks``, ``on_values``, ``off_values`` of shape
        (n_discrete, n_features): effect = mu(x with masked columns set to
        ``on_values``) - mu(x with them set to ``off_values``).
    """

    names: list
    kinds: list
    references: list
    covariate_columns: np.ndarray
    arrays: dict


def build_effect_plan(
    feature_names, binary_columns, groups, reference_levels, feature_std
):
    """Assemble the :class:`EffectPlan` from a fitted model's encoding.

    Continuous columns: exact gradient × training std (effect of +1 sd).
    Standalone binaries: exact switch 0 → 1. One-hot levels: exact switch
    from the block's reference level to the level, block kept one-hot.

    Parameters
    ----------
    feature_names : sequence of str
    binary_columns : np.ndarray of bool, shape (n_features,)
    groups : dict of str to list of int
    reference_levels : dict of str to (int or None)
    feature_std : np.ndarray of shape (n_features,)

    Returns
    -------
    EffectPlan
    """
    feature_names = [str(name) for name in feature_names]
    n_features = len(feature_names)
    grouped_columns = {
        column for columns in groups.values() for column in columns
    }
    continuous_columns, discrete = (
        [],
        [],
    )  # discrete: (name, kind, reference, column, mask, on, off)
    for column, name in enumerate(feature_names):
        if column in grouped_columns:
            continue
        if binary_columns[column]:
            mask = np.eye(n_features)[column]
            discrete.append(
                (
                    name,
                    "binary",
                    f"{name} = 0",
                    column,
                    mask,
                    mask,
                    np.zeros(n_features),
                )
            )
        else:
            continuous_columns.append(column)
    for group_name, columns in groups.items():
        reference = reference_levels[group_name]
        mask = np.zeros(n_features)
        mask[columns] = 1.0
        off_values = (
            np.eye(n_features)[reference]
            if reference is not None
            else np.zeros(n_features)
        )
        reference_label = (
            feature_names[reference]
            if reference is not None
            else f"{group_name} (omitted level)"
        )
        for column in columns:
            if column != reference:
                discrete.append(
                    (
                        feature_names[column],
                        "level",
                        reference_label,
                        column,
                        mask,
                        np.eye(n_features)[column],
                        off_values,
                    )
                )
    continuous_columns = np.asarray(continuous_columns, dtype=np.int32)

    def stack(position): return (
        np.stack([entry[position] for entry in discrete])
        if discrete
        else np.zeros((0, n_features))
    )
    return EffectPlan(
        names=[feature_names[column] for column in continuous_columns]
        + [entry[0] for entry in discrete],
        kinds=["continuous"] * len(continuous_columns)
        + [entry[1] for entry in discrete],
        references=[None] * len(continuous_columns)
        + [entry[2] for entry in discrete],
        covariate_columns=np.concatenate(
            [
                continuous_columns,
                np.asarray([entry[3] for entry in discrete], np.int32),
            ]
        ),
        arrays={
            "continuous_columns": continuous_columns,
            "continuous_scale": np.asarray(feature_std, np.float32)[
                continuous_columns
            ],
            "masks": stack(4).astype(np.float32),
            "on_values": stack(5).astype(np.float32),
            "off_values": stack(6).astype(np.float32),
        },
    )


# ---------------------------------------------------------------------- #
# Local effects and their summary
# ---------------------------------------------------------------------- #
def _local_effect_matrix(
    prediction_function, parameters, input_matrix, plan_arrays
):
    """(n_samples, n_effects) matrix of local effects; traceable."""
    blocks = []
    if plan_arrays["continuous_columns"].shape[0] > 0:
        gradients = jax.vmap(
            jax.grad(prediction_function, argnums=1), in_axes=(None, 0)
        )(parameters, input_matrix)
        blocks.append(
            gradients[:, plan_arrays["continuous_columns"]]
            * plan_arrays["continuous_scale"]
        )
    if plan_arrays["masks"].shape[0] > 0:
        batch_prediction = jax.vmap(prediction_function, in_axes=(None, 0))

        def one_switch(mask, on_values, off_values):
            kept = input_matrix * (1.0 - mask)
            return batch_prediction(
                parameters, kept + on_values * mask
            ) - batch_prediction(parameters, kept + off_values * mask)

        blocks.append(
            jax.vmap(one_switch)(
                plan_arrays["masks"],
                plan_arrays["on_values"],
                plan_arrays["off_values"],
            ).T
        )
    return jnp.concatenate(blocks, axis=1)


_local_effect_matrix_jit = jax.jit(_local_effect_matrix, static_argnums=0)


@partial(jax.jit, static_argnums=0)
def _mean_effects_and_jacobian(
    prediction_function, parameters, input_matrix, plan_arrays
):
    """Average effects and their Jacobian w.r.t. the coefficients (one VJP per effect)."""

    def mean_effects(coefficients):
        return _local_effect_matrix(
            prediction_function,
            {**parameters, "coefficients": coefficients},
            input_matrix,
            plan_arrays,
        ).mean(axis=0)

    average_effects, pullback = jax.vjp(
        mean_effects, parameters["coefficients"]
    )
    jacobian = jax.lax.map(
        lambda basis_vector: pullback(basis_vector)[0],
        jnp.eye(average_effects.shape[0]),
    )
    return average_effects, jacobian


def _device_plan(plan):
    return {key: jnp.asarray(value) for key, value in plan.arrays.items()}


def local_effects(prediction_function, parameters, input_matrix, plan):
    """Per-row local effects, discrete-aware, all in units of ``mu``.

    Parameters
    ----------
    prediction_function : callable
        ``(parameters, row) -> scalar`` pure JAX function.
    parameters : pytree
    input_matrix : array-like of shape (n_samples, n_features)
    plan : EffectPlan
        From :func:`build_effect_plan` (fixed at fit time).

    Returns
    -------
    dict
        ``names``, ``kinds``, ``references``, ``effects`` (n_samples,
        n_effects) and ``covariate_values`` (n_samples, n_effects): the
        feature value for continuous effects, the 0/1 "row has this level"
        indicator for discrete ones.
    """
    input_matrix = np.asarray(input_matrix, np.float32)
    effects = _local_effect_matrix_jit(
        prediction_function,
        parameters,
        jnp.asarray(input_matrix),
        _device_plan(plan),
    )
    return {
        "names": list(plan.names),
        "kinds": list(plan.kinds),
        "references": list(plan.references),
        "effects": np.asarray(effects, dtype=np.float64),
        "covariate_values": input_matrix[:, plan.covariate_columns].astype(
            np.float64
        ),
    }


def summarize_effects(
    prediction_function,
    parameters,
    input_matrix,
    plan,
    coefficient_covariance=None,
    confidence_level=0.95,
):
    """Average local effects with delta-method standard errors.

    The average effect ``AME_j(beta) = mean_i effect_ij(beta)`` is a smooth
    function of the coefficients, so its variance is
    ``J Cov(beta) J'`` with ``J = d AME / d beta`` computed exactly by
    autodiff. ``std_across_policies`` is reported separately: it measures how
    much the effect *varies between policies* (heterogeneity), not how
    uncertain its average is.

    Standard errors are conditional on the random hidden layer, the
    hyperparameters and the rows in ``input_matrix``; the ridge penalty
    biases estimates towards zero, which they do not account for. For those
    sources of uncertainty, refit over bootstrap samples or hidden-layer
    seeds.

    Parameters
    ----------
    prediction_function : callable
    parameters : pytree
        Must contain ``"coefficients"``.
    input_matrix : array-like of shape (n_samples, n_features)
    plan : EffectPlan
    coefficient_covariance : np.ndarray of shape (n_coefficients, n_coefficients), optional
        Without it, inferential columns are NaN.
    confidence_level : float, default=0.95

    Returns
    -------
    dict of str to np.ndarray
        ``effect``, ``kind``, ``reference``, ``average_effect``,
        ``standard_error``, ``z``, ``p_value``, ``ci_lower``, ``ci_upper``,
        ``significance`` (``***`` < 0.001, ``**`` < 0.01, ``*`` < 0.05,
        ``.`` < 0.1), ``mean_abs_effect`` and ``std_across_policies``, sorted
        by decreasing ``mean_abs_effect``.
    """
    input_matrix = jnp.asarray(np.asarray(input_matrix, np.float32))
    device_plan = _device_plan(plan)
    effects = np.asarray(
        _local_effect_matrix_jit(
            prediction_function, parameters, input_matrix, device_plan
        ),
        float,
    )
    if coefficient_covariance is None:
        average_effect, standard_error = effects.mean(axis=0), np.full(
            effects.shape[1], np.nan
        )
    else:
        average_effect, jacobian = _mean_effects_and_jacobian(
            prediction_function, parameters, input_matrix, device_plan
        )
        average_effect, jacobian = np.asarray(
            average_effect, float
        ), np.asarray(jacobian, float)
        standard_error = np.sqrt(
            np.maximum(
                np.einsum(
                    "kp,pq,kq->k", jacobian, coefficient_covariance, jacobian
                ),
                0.0,
            )
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        z_value = average_effect / standard_error
    p_value = 2 * stats.norm.sf(np.abs(z_value))
    critical_value = stats.norm.ppf(0.5 + confidence_level / 2)
    significance = np.select(
        [p_value < 1e-3, p_value < 1e-2, p_value < 5e-2, p_value < 1e-1],
        ["***", "**", "*", "."],
        default="",
    )
    mean_abs_effect = np.abs(effects).mean(axis=0)
    ranking = np.argsort(-mean_abs_effect)
    references = np.asarray(
        [
            reference if reference is not None else ""
            for reference in plan.references
        ],
        dtype=object,
    )
    columns = {
        "effect": np.asarray(plan.names, dtype=object),
        "kind": np.asarray(plan.kinds, dtype=object),
        "reference": references,
        "average_effect": average_effect,
        "standard_error": standard_error,
        "z": z_value,
        "p_value": p_value,
        "ci_lower": average_effect - critical_value * standard_error,
        "ci_upper": average_effect + critical_value * standard_error,
        "significance": significance,
        "mean_abs_effect": mean_abs_effect,
        "std_across_policies": effects.std(axis=0, ddof=1),
    }
    return {name: values[ranking] for name, values in columns.items()}
