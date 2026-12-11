"""Exact, autodiff-based explanations for any differentiable ``x -> mu(x)``.

No surrogate model, no finite-difference step: sensitivities are exact
gradients, and Integrated Gradients only involve a deterministic
Gauss–Legendre quadrature of exact gradients along a straight path.
"""

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats


def pointwise_sensitivities(single_prediction_function, input_matrix):
    """Exact gradients ``d mu(x_i) / d x_ij`` for every observation and feature.

    Parameters
    ----------
    single_prediction_function : callable
        Pure JAX function mapping one input vector of shape (n_features,) to a
        scalar prediction.
    input_matrix : array-like of shape (n_samples, n_features)
        Observations at which gradients are evaluated.

    Returns
    -------
    np.ndarray of shape (n_samples, n_features)
        Per-observation, per-feature sensitivities, computed in one compiled
        ``jax.vmap(jax.grad(...))`` call.
    """
    batched_gradient = jax.jit(jax.vmap(jax.grad(single_prediction_function)))
    return np.asarray(batched_gradient(jnp.asarray(input_matrix, dtype=jnp.float32)))


def summarize_sensitivities(sensitivity_matrix, feature_names=None):
    """KRLS-style average-marginal-effect table, ranked by mean |sensitivity|.

    Parameters
    ----------
    sensitivity_matrix : np.ndarray of shape (n_samples, n_features)
        Output of :func:`pointwise_sensitivities`.
    feature_names : sequence of str, optional
        Column labels; defaults to ``x0, x1, ...``.

    Returns
    -------
    dict of str to np.ndarray
        Keys ``feature``, ``mean_abs``, ``mean``, ``std``, ``t_statistic``,
        ``p_value`` and ``significance`` (``***`` < 0.001, ``**`` < 0.01,
        ``*`` < 0.05, ``.`` < 0.1), sorted by decreasing ``mean_abs``. The
        t-test is two-sided, on the mean of the signed sensitivities.
    """
    n_samples, n_features = sensitivity_matrix.shape
    feature_names = np.asarray(
        feature_names if feature_names is not None else [f"x{j}" for j in range(n_features)]
    )
    mean_sensitivity = sensitivity_matrix.mean(axis=0)
    std_sensitivity = sensitivity_matrix.std(axis=0, ddof=1)
    standard_error = std_sensitivity / np.sqrt(n_samples)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_statistic = np.where(standard_error > 0, mean_sensitivity / standard_error, 0.0)
    p_value = 2 * stats.t.sf(np.abs(t_statistic), df=n_samples - 1)
    significance = np.select(
        [p_value < 1e-3, p_value < 1e-2, p_value < 5e-2, p_value < 1e-1],
        ["***", "**", "*", "."],
        default="",
    )
    ranking = np.argsort(-np.abs(sensitivity_matrix).mean(axis=0))
    return {
        "feature": feature_names[ranking],
        "mean_abs": np.abs(sensitivity_matrix).mean(axis=0)[ranking],
        "mean": mean_sensitivity[ranking],
        "std": std_sensitivity[ranking],
        "t_statistic": t_statistic[ranking],
        "p_value": p_value[ranking],
        "significance": significance[ranking],
    }


def integrated_gradients(
    single_prediction_function, input_matrix, baseline_vector, n_quadrature_nodes=64
):
    """Integrated Gradients attributions on the natural (``mu``) scale.

    ``IG_j(x) = (x_j - x0_j) * integral_0^1 d mu(x0 + t (x - x0)) / d x_j dt``,
    with the integral computed by Gauss–Legendre quadrature (exact for
    polynomial integrands up to degree ``2 * n_quadrature_nodes - 1``; for the
    smooth tanh/exp compositions used here the error is at machine precision).

    Parameters
    ----------
    single_prediction_function : callable
        Pure JAX function mapping one input vector to a scalar prediction.
    input_matrix : array-like of shape (n_samples, n_features)
        Observations to explain.
    baseline_vector : array-like of shape (n_features,)
        Reference input ``x0`` (e.g. the average policy).
    n_quadrature_nodes : int, default=64
        Number of Gauss–Legendre nodes on [0, 1].

    Returns
    -------
    attributions : np.ndarray of shape (n_samples, n_features)
        Per-feature contributions.
    completeness_gap : np.ndarray of shape (n_samples,)
        ``sum_j IG_j(x) - (mu(x) - mu(x0))``; should be ~0 (completeness axiom).
    """
    nodes, quadrature_weights = np.polynomial.legendre.leggauss(n_quadrature_nodes)
    path_positions = jnp.asarray(0.5 * (nodes + 1.0), dtype=jnp.float32)
    path_weights = jnp.asarray(0.5 * quadrature_weights, dtype=jnp.float32)
    baseline_vector = jnp.asarray(baseline_vector, dtype=jnp.float32)
    gradient_function = jax.grad(single_prediction_function)

    def attribute_one(input_vector):
        displacement = input_vector - baseline_vector
        path_points = baseline_vector + path_positions[:, None] * displacement
        path_gradients = jax.vmap(gradient_function)(path_points)
        attributions = displacement * (path_weights @ path_gradients)
        prediction_gap = single_prediction_function(input_vector) - single_prediction_function(
            baseline_vector
        )
        return attributions, attributions.sum() - prediction_gap

    attributions, completeness_gap = jax.jit(jax.vmap(attribute_one))(
        jnp.asarray(input_matrix, dtype=jnp.float32)
    )
    return np.asarray(attributions), np.asarray(completeness_gap)


def infer_one_hot_groups(input_matrix, feature_names, separator="_"):
    """Detect one-hot blocks from column names such as ``Region_R11, Region_R24``.

    A block is kept if it has at least two binary (0/1) columns sharing the
    prefix before ``separator`` and every row activates at most one of them
    (exactly one for full encodings; at most one for ``drop_first`` encodings).

    Parameters
    ----------
    input_matrix : array-like of shape (n_samples, n_features)
    feature_names : sequence of str
    separator : str, default="_"

    Returns
    -------
    dict of str to list of int
        Group name -> column indices.
    """
    input_matrix = np.asarray(input_matrix, float)
    is_binary = np.all(np.isin(input_matrix, (0.0, 1.0)), axis=0)
    candidate_groups = {}
    for column_index, name in enumerate(feature_names):
        if is_binary[column_index] and separator in str(name):
            candidate_groups.setdefault(str(name).split(separator, 1)[0], []).append(column_index)
    return {
        group_name: columns
        for group_name, columns in candidate_groups.items()
        if len(columns) >= 2 and input_matrix[:, columns].sum(axis=1).max() <= 1
    }


def local_effects(
    single_prediction_function, input_matrix, feature_std, feature_names, feature_groups=None
):
    """Per-observation local effects that respect each variable's nature.

    - **Continuous** columns: exact gradient times the training standard
      deviation, i.e. the change in ``mu`` per one-standard-deviation move.
    - **Standalone binary** columns: exact counterfactual switch
      ``mu(x, x_j=1) - mu(x, x_j=0)``.
    - **One-hot groups**: for each non-reference level ``k``,
      ``mu(x with level k) - mu(x with reference level)``, keeping the block
      a valid one-hot vector. The reference is the implicit all-zeros level
      for ``drop_first`` encodings, otherwise the most frequent level in
      ``input_matrix``. This is the per-policy analogue of a GLM's
      "relative to reference level" coefficient.

    All effects are on the ``mu`` scale, so a continuous effect (per 1 sd)
    and a discrete one (per switch) can be shown side by side.

    Parameters
    ----------
    single_prediction_function : callable
        Pure JAX function mapping one input vector to a scalar prediction.
    input_matrix : array-like of shape (n_samples, n_features)
    feature_std : array-like of shape (n_features,)
        Scale applied to continuous gradients (training standard deviations).
    feature_names : sequence of str
    feature_groups : dict of str to list of int, optional
        One-hot blocks; defaults to :func:`infer_one_hot_groups`.

    Returns
    -------
    dict
        ``names`` (list of str), ``kinds`` (list of {"continuous", "binary",
        "level"}), ``references`` (what each discrete effect is measured
        against; ``None`` for continuous), ``effects`` (n_samples, n_effects), and ``covariate_values``
        (n_samples, n_effects): the feature value for continuous effects, the
        0/1 "policy currently has this level" indicator for discrete ones,
        and ``reference_levels`` (group name -> reference level label).
    """
    input_matrix = np.asarray(input_matrix, float)
    feature_names = [str(name) for name in feature_names]
    feature_groups = (
        infer_one_hot_groups(input_matrix, feature_names) if feature_groups is None else feature_groups
    )
    batch_prediction = jax.jit(jax.vmap(single_prediction_function))
    predict = lambda matrix: np.asarray(batch_prediction(jnp.asarray(matrix, jnp.float32)))
    gradients = pointwise_sensitivities(single_prediction_function, input_matrix)

    def with_columns(column_values):
        modified = input_matrix.copy()
        for column_index, value in column_values.items():
            modified[:, column_index] = value
        return modified

    names, kinds, references, effects, covariate_values = [], [], [], [], []
    reference_levels = {}
    grouped_columns = {column for columns in feature_groups.values() for column in columns}
    is_binary = np.all(np.isin(input_matrix, (0.0, 1.0)), axis=0)

    for column_index, name in enumerate(feature_names):
        if column_index in grouped_columns:
            continue
        if is_binary[column_index]:
            effect = predict(with_columns({column_index: 1.0})) - predict(with_columns({column_index: 0.0}))
            kinds.append("binary")
            references.append(f"{name} = 0")
        else:
            effect = gradients[:, column_index] * feature_std[column_index]
            kinds.append("continuous")
            references.append(None)
        names.append(name)
        effects.append(effect)
        covariate_values.append(input_matrix[:, column_index])

    for group_name, columns in feature_groups.items():
        block = input_matrix[:, columns]
        has_implicit_reference = np.any(block.sum(axis=1) == 0)
        reference_column = None if has_implicit_reference else columns[int(block.sum(axis=0).argmax())]
        reference_levels[group_name] = (
            "all-zeros level" if reference_column is None else feature_names[reference_column]
        )
        reference_state = {column: float(column == reference_column) for column in columns}
        reference_prediction = predict(with_columns(reference_state))
        for column_index in columns:
            if column_index == reference_column:
                continue
            level_state = {column: float(column == column_index) for column in columns}
            names.append(feature_names[column_index])
            kinds.append("level")
            references.append(reference_levels[group_name])
            effects.append(predict(with_columns(level_state)) - reference_prediction)
            covariate_values.append(input_matrix[:, column_index])

    return {
        "names": names,
        "kinds": kinds,
        "references": references,
        "effects": np.column_stack(effects),
        "covariate_values": np.column_stack(covariate_values),
        "reference_levels": reference_levels,
    }
