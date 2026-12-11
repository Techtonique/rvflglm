"""Base RVFL-GLM estimator: a fixed random hidden layer feeding a GLM head.

Model (log link)::

    z(x)   = (x - input_mean) / input_scale                 # optional scaling
    H(x)   = activation(z(x) @ hidden_weights + hidden_biases)   # fixed, random
    Z(x)   = [z(x), H(x), 1]                                # direct link + bias
    eta(x) = Z(x) @ coefficients
    mu(x)  = exp(eta(x))

Only ``coefficients`` are trained, by L2-penalised maximum likelihood (the
penalty excludes the bias), with Adam compiled into one ``jax.lax.scan``.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from .explain import (
    integrated_gradients,
    local_effects,
    pointwise_sensitivities,
    summarize_sensitivities,
)
from .optim import adam_minimize

ACTIVATIONS = {
    "tanh": jnp.tanh,
    "relu": jax.nn.relu,
    "sigmoid": jax.nn.sigmoid,
    "gelu": jax.nn.gelu,
    "sin": jnp.sin,
}
LINEAR_PREDICTOR_BOUND = 30.0  # keeps exp(eta) finite in float32


def _design_matrix(input_matrix, network, activation_name, direct_link):
    """Build ``Z(x) = [z, H(z), 1]`` for a batch (or a single vector) of inputs."""
    standardized_inputs = (input_matrix - network["input_mean"]) / network["input_scale"]
    hidden_features = ACTIVATIONS[activation_name](
        standardized_inputs @ network["hidden_weights"] + network["hidden_biases"]
    )
    blocks = [standardized_inputs] if direct_link else []
    blocks += [hidden_features, jnp.ones(standardized_inputs.shape[:-1] + (1,))]
    return jnp.concatenate(blocks, axis=-1)


def _mean_response(design_matrix, coefficients):
    """Inverse log link applied to the (bounded) linear predictor."""
    linear_predictor = design_matrix @ coefficients
    return jnp.exp(jnp.clip(linear_predictor, -LINEAR_PREDICTOR_BOUND, LINEAR_PREDICTOR_BOUND))


def _penalized_objective(
    coefficients, design_matrix, response, sample_weight, alpha, negative_log_likelihood
):
    """Weighted mean negative log-likelihood + ``alpha * ||coefficients[:-1]||²``."""
    mean_response = _mean_response(design_matrix, coefficients)
    data_fit = jnp.sum(sample_weight * negative_log_likelihood(response, mean_response))
    return data_fit / jnp.sum(sample_weight) + alpha * jnp.sum(coefficients[:-1] ** 2)


class RVFLGLMRegressor(BaseEstimator, RegressorMixin):
    """Random Vector Functional Link generalized linear model (log link).

    Subclasses choose the exponential-family head by implementing
    :meth:`_family`. Use :class:`~rvflglm.RVFLPoissonRegressor`,
    :class:`~rvflglm.RVFLGammaRegressor` or
    :class:`~rvflglm.RVFLTweedieRegressor` directly.

    Parameters
    ----------
    n_hidden : int, default=200
        Number of fixed random hidden units ``m``.
    alpha : float, default=1e-2
        L2 penalty on all coefficients except the bias. Because the data term
        is a weighted *mean* (not a sum), this is ``alpha / sum(weights)`` in
        the paper's Eq. (4) parametrisation — and does not need rescaling when
        the sample size changes.
    activation : {"tanh", "relu", "sigmoid", "gelu", "sin"}, default="tanh"
        Elementwise hidden-layer activation ``sigma``.
    direct_link : bool, default=True
        Whether the (scaled) inputs are also fed straight to the GLM head.
    scale_inputs : bool, default=True
        Standardise inputs with training means/standard deviations inside the
        model. Gradients and attributions are always reported with respect to
        the *original* inputs.
    n_steps : int, default=1500
        Number of Adam iterations.
    learning_rate : float, default=0.05
        Adam step size.
    hidden_inputs : {"all", "continuous"}, default="all"
        Inputs the random hidden layer sees. ``"continuous"`` leaves binary
        (0/1, e.g. one-hot) columns out of the random projection; they still
        reach the GLM head through the direct link.
    max_inputs_per_unit : int or None, default=None
        ``None``: every hidden unit mixes all eligible inputs (the paper's
        dense RVFL). An integer ``k``: each unit connects to between 1 and
        ``k`` randomly chosen eligible inputs, giving a random basis of
        univariate shapes and low-order interactions — much better at sharp
        single-factor effects (e.g. new-car severity) on small samples.
    weight_scale : float, default=1.0
        Hidden weights and biases of a unit with ``c`` connected inputs are
        drawn from ``Uniform(-weight_scale / sqrt(c), weight_scale / sqrt(c))``.
        The defaults reproduce the paper: ``Uniform(-1/sqrt(d), 1/sqrt(d))``.
        Larger values let tanh bend within the data range; useful with sparse
        units (try 2–3).
    seed : int, default=42
        Seed of the random hidden layer.

    Attributes
    ----------
    coef_ : np.ndarray of shape (n_features + n_hidden,) or (n_hidden,)
        Trained GLM coefficients on ``[z, H]`` (bias excluded).
    intercept_ : float
        Trained bias on the log scale.
    loss_history_ : np.ndarray of shape (n_steps,)
        Penalised objective along the optimisation.
    baseline_ : np.ndarray of shape (n_features,)
        Training mean of the inputs ("average policy"), the default
        Integrated Gradients baseline.
    input_std_ : np.ndarray of shape (n_features,)
        Training standard deviations, used to express continuous local
        effects per standard deviation.
    binary_columns_ : np.ndarray of bool, shape (n_features,)
        Columns taking only the values 0 and 1 in the training data.
    n_features_in_ : int
        Number of input features seen during :meth:`fit`.
    """

    def __init__(
        self,
        n_hidden=200,
        alpha=1e-2,
        activation="tanh",
        direct_link=True,
        scale_inputs=True,
        n_steps=1500,
        learning_rate=0.05,
        hidden_inputs="all",
        max_inputs_per_unit=None,
        weight_scale=1.0,
        seed=42,
    ):
        self.n_hidden = n_hidden
        self.alpha = alpha
        self.activation = activation
        self.direct_link = direct_link
        self.scale_inputs = scale_inputs
        self.n_steps = n_steps
        self.learning_rate = learning_rate
        self.hidden_inputs = hidden_inputs
        self.max_inputs_per_unit = max_inputs_per_unit
        self.weight_scale = weight_scale
        self.seed = seed

    # ------------------------------------------------------------------ #
    # Family hooks
    # ------------------------------------------------------------------ #
    def _family(self):
        """Return the :class:`~rvflglm.families.Family` of this estimator."""
        raise NotImplementedError

    def _check_response(self, response):
        """Validate the support of ``y`` (overridden per family)."""
        if np.any(response < 0):
            raise ValueError(f"{type(self).__name__} requires a non-negative response.")

    # ------------------------------------------------------------------ #
    # Fitting and prediction
    # ------------------------------------------------------------------ #
    def fit(self, X, y, sample_weight=None):
        """Fit the GLM head on the fixed random feature map.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rating factors (numerical; one-hot encode categoricals beforehand).
        y : array-like of shape (n_samples,)
            Response on the family's natural scale: claim rate, average
            severity or loss cost.
        sample_weight : array-like of shape (n_samples,), optional
            Observation weights (exposure for rates, claim counts for
            severities). Defaults to ones.

        Returns
        -------
        self : RVFLGLMRegressor
            Fitted estimator.
        """
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {sorted(ACTIVATIONS)}.")
        input_matrix, response = validate_data(self, X, y, dtype=np.float64, y_numeric=True)
        self._check_response(response)
        sample_weight = (
            np.ones_like(response) if sample_weight is None else np.asarray(sample_weight, float)
        )
        n_features = input_matrix.shape[1]

        self.baseline_ = input_matrix.mean(axis=0)
        self.input_std_ = input_matrix.std(axis=0)
        self.binary_columns_ = np.all(np.isin(input_matrix, (0.0, 1.0)), axis=0)
        input_scale = self.input_std_ if self.scale_inputs else np.ones(n_features)
        hidden_weights, hidden_biases = self._random_hidden_layer(n_features)
        self.network_ = {
            "input_mean": jnp.asarray(self.baseline_ if self.scale_inputs else np.zeros(n_features), jnp.float32),
            "input_scale": jnp.asarray(np.where(input_scale > 0, input_scale, 1.0), jnp.float32),
            "hidden_weights": hidden_weights,
            "hidden_biases": hidden_biases,
        }

        design_matrix = self._design(input_matrix)
        initial_coefficients = jnp.zeros(design_matrix.shape[1]).at[-1].set(
            np.log(np.average(response, weights=sample_weight) + 1e-12)
        )  # start at the weighted-mean ("null") model
        objective = partial(
            _penalized_objective, negative_log_likelihood=self._family().negative_log_likelihood
        )
        coefficients, loss_history = adam_minimize(
            objective,
            initial_coefficients,
            (
                design_matrix,
                jnp.asarray(response, jnp.float32),
                jnp.asarray(sample_weight, jnp.float32),
                jnp.float32(self.alpha),
            ),
            n_steps=self.n_steps,
            learning_rate=self.learning_rate,
        )
        self.coefficients_ = coefficients
        self.coef_ = np.asarray(coefficients[:-1])
        self.intercept_ = float(coefficients[-1])
        self.loss_history_ = np.asarray(loss_history)
        return self

    def _random_hidden_layer(self, n_features):
        """Draw the fixed hidden weights ``W`` (d, m) and biases ``b`` (m,)."""
        if self.hidden_inputs not in ("all", "continuous"):
            raise ValueError("hidden_inputs must be 'all' or 'continuous'.")
        eligible_inputs = (np.arange(n_features) if self.hidden_inputs == "all"
                           else np.flatnonzero(~self.binary_columns_))
        if len(eligible_inputs) == 0:
            raise ValueError("No eligible inputs for the hidden layer (all columns are binary).")
        connection_mask = np.zeros((n_features, self.n_hidden))
        if self.max_inputs_per_unit is None:
            connection_mask[eligible_inputs, :] = 1.0
        else:
            structure_generator = np.random.default_rng(self.seed)
            largest_fan_in = min(int(self.max_inputs_per_unit), len(eligible_inputs))
            for unit in range(self.n_hidden):
                fan_in = structure_generator.integers(1, largest_fan_in + 1)
                connection_mask[structure_generator.choice(eligible_inputs, fan_in, replace=False), unit] = 1.0
        unit_bound = self.weight_scale / np.sqrt(connection_mask.sum(axis=0))
        weights_key, biases_key = jax.random.split(jax.random.PRNGKey(self.seed))
        hidden_weights = jax.random.uniform(weights_key, (n_features, self.n_hidden), minval=-1.0, maxval=1.0)
        hidden_biases = jax.random.uniform(biases_key, (self.n_hidden,), minval=-1.0, maxval=1.0)
        return (hidden_weights * jnp.asarray(connection_mask * unit_bound, jnp.float32),
                hidden_biases * jnp.asarray(unit_bound, jnp.float32))

    def _design(self, input_matrix):
        return _design_matrix(
            jnp.asarray(input_matrix, jnp.float32), self.network_, self.activation, self.direct_link
        )

    def _validated_inputs(self, X):
        check_is_fitted(self, "coefficients_")
        return validate_data(self, X, dtype=np.float64, reset=False)

    def predict_linear(self, X):
        """Linear predictor ``eta(x) = log mu(x)``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples,)
        """
        return np.asarray(self._design(self._validated_inputs(X)) @ self.coefficients_)

    def predict(self, X):
        """Expected response ``mu(x) = exp(eta(x))``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples,)
        """
        return np.asarray(_mean_response(self._design(self._validated_inputs(X)), self.coefficients_))

    # ------------------------------------------------------------------ #
    # GLM diagnostics
    # ------------------------------------------------------------------ #
    def mean_deviance(self, X, y, sample_weight=None):
        """Weighted mean unit deviance of the fitted model on ``(X, y)``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)
        sample_weight : array-like of shape (n_samples,), optional

        Returns
        -------
        float
        """
        response = jnp.asarray(y, jnp.float32)
        weights = np.ones(len(response)) if sample_weight is None else np.asarray(sample_weight, float)
        deviance = self._family().unit_deviance(response, jnp.asarray(self.predict(X)))
        return float(np.average(np.asarray(deviance), weights=weights))

    def score(self, X, y, sample_weight=None):
        """Deviance-based pseudo-R², ``D² = 1 - D_model / D_null``.

        The null model predicts the weighted mean of ``y`` for every row.
        Negative values mean the model is worse than that constant.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)
        sample_weight : array-like of shape (n_samples,), optional

        Returns
        -------
        float
        """
        response = np.asarray(y, float)
        weights = np.ones_like(response) if sample_weight is None else np.asarray(sample_weight, float)
        null_prediction = jnp.full(response.shape, np.average(response, weights=weights), jnp.float32)
        null_deviance = np.average(
            np.asarray(self._family().unit_deviance(jnp.asarray(response, jnp.float32), null_prediction)),
            weights=weights,
        )
        return 1.0 - self.mean_deviance(X, response, weights) / null_deviance

    d2_explained = score  # name used in mlsauce / the paper

    # ------------------------------------------------------------------ #
    # Exact interpretability
    # ------------------------------------------------------------------ #
    def _single_prediction_function(self):
        """Pure ``x -> mu(x)`` closure over the fitted parameters (one row)."""
        network, coefficients = self.network_, self.coefficients_
        activation_name, direct_link = self.activation, self.direct_link
        return lambda input_vector: _mean_response(
            _design_matrix(input_vector, network, activation_name, direct_link), coefficients
        )

    def sensitivities(self, X):
        """Exact pointwise sensitivities ``d mu(x_i) / d x_ij``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples, n_features)
        """
        return pointwise_sensitivities(self._single_prediction_function(), self._validated_inputs(X))

    def summary(self, X, feature_names=None):
        """KRLS-style table of average marginal effects, ranked by mean |d mu/d x_j|.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        feature_names : sequence of str, optional
            Defaults to ``feature_names_in_`` when ``X`` was a DataFrame at fit.

        Returns
        -------
        dict of str to np.ndarray
            See :func:`rvflglm.explain.summarize_sensitivities`. Wrap with
            ``pandas.DataFrame(...)`` for display.
        """
        feature_names = feature_names if feature_names is not None else getattr(self, "feature_names_in_", None)
        return summarize_sensitivities(self.sensitivities(X), feature_names)

    def integrated_gradients(self, X, baseline=None, n_quadrature_nodes=64):
        """Integrated Gradients attributions summing to ``mu(x) - mu(baseline)``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Observations to explain.
        baseline : array-like of shape (n_features,), optional
            Reference input; defaults to ``baseline_`` (training mean).
        n_quadrature_nodes : int, default=64
            Gauss–Legendre nodes for the path integral.

        Returns
        -------
        attributions : np.ndarray of shape (n_samples, n_features)
        completeness_gap : np.ndarray of shape (n_samples,)
            ``sum_j attributions - (mu(x) - mu(baseline))``, ~0 by construction.
        """
        return integrated_gradients(
            self._single_prediction_function(),
            self._validated_inputs(X),
            self.baseline_ if baseline is None else np.asarray(baseline, float),
            n_quadrature_nodes,
        )

    def local_effects(self, X, feature_names=None, feature_groups=None):
        """Per-policy local effects, discrete-aware.

        Continuous features: exact gradient × training std (effect of a
        one-standard-deviation move). Binary features: exact 0 → 1 switch.
        One-hot groups: exact switch from the reference level to each level,
        keeping the block one-hot. See :func:`rvflglm.explain.local_effects`.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        feature_names : sequence of str, optional
            Defaults to ``feature_names_in_`` (DataFrame at fit) or ``x0, x1, ...``.
        feature_groups : dict of str to list of int, optional
            One-hot blocks (column indices). Inferred from ``prefix_level``
            column names when omitted.

        Returns
        -------
        dict
            ``names``, ``kinds``, ``effects``, ``covariate_values``,
            ``reference_levels``. Pass ``effects`` and ``names`` to
            :func:`rvflglm.explain.summarize_sensitivities` for a t-test table.
        """
        input_matrix = self._validated_inputs(X)
        return local_effects(
            self._single_prediction_function(),
            input_matrix,
            self.input_std_,
            self._feature_names(feature_names),
            feature_groups,
        )

    def _feature_names(self, feature_names=None):
        if feature_names is not None:
            return list(feature_names)
        return list(getattr(self, "feature_names_in_", [f"x{j}" for j in range(self.n_features_in_)]))

    # ------------------------------------------------------------------ #
    # Plots (matplotlib imported lazily)
    # ------------------------------------------------------------------ #
    def plot_importance(self, X, feature_names=None, top_k=None, ax=None):
        """Horizontal bar chart of mean |d mu / d x_j|, ranked.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        feature_names : sequence of str, optional
        top_k : int, optional
            Show only the ``top_k`` most important features.
        ax : matplotlib.axes.Axes, optional

        Returns
        -------
        matplotlib.axes.Axes
        """
        import matplotlib.pyplot as plt

        table = self.summary(X, feature_names)
        shown = slice(0, top_k)
        ax = ax or plt.subplots(figsize=(7, 0.25 * len(table["feature"][shown]) + 1.5))[1]
        ax.barh(table["feature"][shown][::-1], table["mean_abs"][shown][::-1], color="#3b6ea5")
        ax.set_xlabel(r"mean $|\partial \mu / \partial x_j|$")
        ax.set_title(f"{type(self).__name__}: feature importance")
        return ax

    def plot_waterfall(self, x, feature_names=None, baseline=None, top_k=10, ax=None):
        """Integrated Gradients waterfall for a single observation.

        Parameters
        ----------
        x : array-like of shape (n_features,) or (1, n_features)
        feature_names : sequence of str, optional
        baseline : array-like of shape (n_features,), optional
        top_k : int, default=10
            Largest |attributions| shown individually; the rest are pooled.
        ax : matplotlib.axes.Axes, optional

        Returns
        -------
        matplotlib.axes.Axes
        """
        import matplotlib.pyplot as plt

        input_row = np.atleast_2d(np.asarray(x, float))
        attributions = self.integrated_gradients(input_row, baseline)[0][0]
        names = np.asarray(
            feature_names if feature_names is not None
            else getattr(self, "feature_names_in_", [f"x{j}" for j in range(len(attributions))])
        )
        order = np.argsort(-np.abs(attributions))
        labels = list(names[order[:top_k]]) + (["other features"] if len(order) > top_k else [])
        contributions = list(attributions[order[:top_k]]) + (
            [attributions[order[top_k:]].sum()] if len(order) > top_k else []
        )
        baseline_prediction = float(self.predict(np.atleast_2d(self.baseline_ if baseline is None else baseline))[0])
        running_totals = baseline_prediction + np.concatenate([[0.0], np.cumsum(contributions)])

        ax = ax or plt.subplots(figsize=(7, 0.35 * len(labels) + 1.5))[1]
        colors = ["#c0392b" if value > 0 else "#2e86ab" for value in contributions]
        ax.barh(range(len(labels)), contributions, left=running_totals[:-1], color=colors)
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.axvline(baseline_prediction, color="grey", ls="--", lw=1, label=f"baseline = {baseline_prediction:.4g}")
        ax.axvline(running_totals[-1], color="black", lw=1, label=f"prediction = {running_totals[-1]:.4g}")
        ax.legend(loc="lower right", fontsize=8)
        ax.set_title("Integrated Gradients decomposition")
        return ax

    def plot_sensitivity_distribution(
        self,
        X,
        feature_names=None,
        feature_groups=None,
        top_k=20,
        order_by="heterogeneity",
        max_points=2000,
        seed=0,
        ax=None,
    ):
        """Distribution of per-policy local effects, coloured by covariate value.

        One row per feature (or one-hot level); each dot is a policy. A wide,
        sign-changing spread flags an effect that differs across the
        portfolio — heterogeneity a single GLM coefficient cannot show, and a
        hint of interactions worth modelling explicitly.

        Continuous features show the exact gradient × training std (effect of
        a +1 sd move); discrete ones show exact counterfactual switches (see
        :meth:`local_effects`), so the x-axis is always in units of ``mu``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        feature_names : sequence of str, optional
        feature_groups : dict of str to list of int, optional
            One-hot blocks; inferred from ``prefix_level`` names when omitted.
        top_k : int, default=20
            Number of features (rows) displayed.
        order_by : {"heterogeneity", "importance"}, default="heterogeneity"
            Rank rows by the standard deviation of the effects, or by their
            mean absolute value.
        max_points : int, default=2000
            Policies drawn (random subsample) to keep the plot readable.
        seed : int, default=0
            Seed for subsampling and vertical jitter.
        ax : matplotlib.axes.Axes, optional

        Returns
        -------
        matplotlib.axes.Axes
        """
        import matplotlib.pyplot as plt
        from scipy.stats import rankdata

        if order_by not in ("heterogeneity", "importance"):
            raise ValueError("order_by must be 'heterogeneity' or 'importance'.")
        effects_table = self.local_effects(X, feature_names, feature_groups)
        effects, covariate_values = effects_table["effects"], effects_table["covariate_values"]
        ranking_score = effects.std(axis=0) if order_by == "heterogeneity" else np.abs(effects).mean(axis=0)
        shown_columns = np.argsort(-ranking_score)[:top_k]

        random_generator = np.random.default_rng(seed)
        shown_rows = random_generator.choice(len(effects), min(max_points, len(effects)), replace=False)
        ax = ax or plt.subplots(figsize=(8, 0.4 * len(shown_columns) + 1.5))[1]
        for row_position, column in enumerate(shown_columns):
            values = covariate_values[shown_rows, column]
            color_level = (
                (rankdata(values) - 1) / max(len(values) - 1, 1)
                if effects_table["kinds"][column] == "continuous"
                else values
            )
            jitter = random_generator.uniform(-0.3, 0.3, len(shown_rows))
            scatter = ax.scatter(
                effects[shown_rows, column], row_position + jitter, c=color_level,
                cmap="coolwarm", vmin=0, vmax=1, s=5, alpha=0.6, linewidths=0,
            )

        def row_label(column):
            reference = effects_table["references"][column]
            suffix = "per +1 sd" if reference is None else f"vs {reference}"
            return f"{effects_table['names'][column]}  [{suffix}]"

        ax.set_yticks(range(len(shown_columns)), [row_label(column) for column in shown_columns])
        ax.invert_yaxis()
        ax.axvline(0.0, color="grey", lw=0.8)
        ax.set_xlabel(r"local effect on $\mu$")
        ax.set_title(f"Per-policy local effects (ranked by {order_by})")
        colorbar = plt.colorbar(scatter, ax=ax, pad=0.01)
        colorbar.set_ticks([0, 1], labels=["low / absent", "high / present"])
        colorbar.set_label("value rank / has level")
        return ax
