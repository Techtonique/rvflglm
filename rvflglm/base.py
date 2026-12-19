"""Base RVFL-GLM estimator: a fixed random hidden layer feeding a GLM head.

Model (link ``g``, inverse ``g^-1``)::

    z(x)   = (x - input_mean) / input_scale                     # optional scaling
    H(x)   = activation(z(x) @ hidden_weights + hidden_biases)  # fixed, random
    Z(x)   = [z(x), H(x), 1]                                    # direct link + bias
    eta(x) = Z(x) @ coefficients,   mu(x) = g^-1(eta(x))

Only ``coefficients`` are trained, by L2-penalised maximum likelihood (bias
unpenalised). The problem is convex: the default solver is Fisher scoring in
float64, which converges to the exact optimum and yields the information
matrices behind both the sandwich covariance and the Laplace posterior.

Bayesian reading: the ridge penalty is a Gaussian prior on the coefficients,
``beta ~ N(0, lambda^-1 I)`` with ``lambda = 2 alpha sum(w) / phi`` (``phi``
the dispersion). The Laplace approximation of the posterior is
``N(beta_hat, phi H^-1)`` with ``H`` the penalised Fisher information, and
``alpha="evidence"`` chooses the prior precisions by maximising the Laplace
approximation of the marginal likelihood (MacKay's fixed-point updates).
"""

import warnings
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.exceptions import ConvergenceWarning
from scipy import stats
from sklearn.utils.validation import (
    _check_sample_weight,
    check_is_fitted,
    validate_data,
)

from .explain import (
    build_effect_plan,
    infer_one_hot_groups,
    integrated_gradients,
    local_effects,
    pointwise_sensitivities,
    resolve_feature_groups,
    summarize_effects,
)
from .optim import adam_minimize, glm_objective_pieces, newton_minimize

ACTIVATIONS = {
    "tanh": jnp.tanh,
    "relu": jax.nn.relu,
    "sigmoid": jax.nn.sigmoid,
    "gelu": jax.nn.gelu,
    "sin": jnp.sin,
}
# float32 guard on eta at prediction / explanation time (log, logit links)
LINEAR_PREDICTOR_BOUND = 30.0
SOLVER_LINEAR_PREDICTOR_BOUND = (
    50.0  # float64 overflow guard inside the Newton solver (log, logit links)
)


def _design_matrix(input_matrix, network, activation_name, direct_link):
    """Build ``Z(x) = [z, H(z), 1]`` for a batch (or a single vector) of inputs."""
    standardized_inputs = (input_matrix - network["input_mean"]) / network[
        "input_scale"
    ]
    hidden_features = ACTIVATIONS[activation_name](
        standardized_inputs @ network["hidden_weights"]
        + network["hidden_biases"]
    )
    blocks = [standardized_inputs] if direct_link else []
    blocks += [hidden_features, jnp.ones(standardized_inputs.shape[:-1] + (1,))]
    return jnp.concatenate(blocks, axis=-1)


_design_matrix_jit = jax.jit(
    _design_matrix, static_argnames=("activation_name", "direct_link")
)


@lru_cache(maxsize=None)
def _row_mean_function(activation_name, direct_link, family, scale="mean"):
    """One ``(parameters, row) -> mu`` (or ``-> eta`` when ``scale="link"``)
    function per configuration, so explanation programs compile once per
    configuration, not once per call."""
    bound = family.linear_predictor_bound(LINEAR_PREDICTOR_BOUND)

    def row_prediction(parameters, row):
        linear_predictor = (
            _design_matrix(
                row, parameters["network"], activation_name, direct_link
            )
            @ parameters["coefficients"]
        )
        clipped = jnp.clip(linear_predictor, -bound, bound)
        return clipped if scale == "link" else family.inverse_link(clipped)

    return row_prediction


def _dispersion(
    family,
    setting,
    pearson_statistic,
    n_observations,
    effective_degrees_of_freedom,
):
    """Fixed, canonical (1 for Poisson and binomial) or Pearson dispersion."""
    if not isinstance(setting, str):
        return float(setting)
    if setting == "auto" and family.name in ("poisson", "binomial"):
        return 1.0
    return pearson_statistic / max(
        n_observations - effective_degrees_of_freedom, 1.0
    )


def _inverse_and_log_determinant(symmetric_matrix):
    """Inverse and log-determinant of a symmetric positive (semi)definite matrix."""
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric_matrix)
    eigenvalues = np.maximum(eigenvalues, eigenvalues.max() * 1e-14)
    return (eigenvectors / eigenvalues) @ eigenvectors.T, float(
        np.sum(np.log(eigenvalues))
    )


def _evidence_fit(
    design_matrix,
    initial_coefficients,
    response,
    sample_weight,
    family,
    blocks,
    dispersion_setting,
    n_observations,
    tol,
    max_iter,
    evidence_max_iter,
):
    """Maximise the Laplace evidence over one prior precision per block (MacKay updates).

    With prior precision ``lambda_b`` on block ``b`` and dispersion ``phi``,
    the sum-scale penalty is ``phi lambda_b / 2``; the updates are
    ``gamma_b = k_b - lambda_b tr_b(A^-1)`` and ``lambda_b = gamma_b / ||beta_b||²``
    with ``A = H / phi``, alternated with Pearson updates of ``phi``. Stops when
    the penalties change by less than 0.01% or the log evidence by less than
    1e-4 nats (fixed-point updates crawl along flat directions of the evidence).
    """
    penalty = np.zeros(design_matrix.shape[1])
    for indices in blocks.values():
        penalty[indices] = 1e-2 * sample_weight.sum()
    coefficients, history, evidence_converged = initial_coefficients, [], False
    for evidence_iteration in range(1, evidence_max_iter + 1):
        result = newton_minimize(
            design_matrix,
            coefficients,
            response,
            sample_weight,
            family,
            penalty,
            SOLVER_LINEAR_PREDICTOR_BOUND,
            tol,
            max_iter,
        )
        coefficients = result["coefficients"]
        fisher_inverse, log_determinant = _inverse_and_log_determinant(
            result["fisher_information"]
        )
        effective_degrees_of_freedom = float(
            np.sum(result["data_fisher_information"] * fisher_inverse)
        )
        dispersion = _dispersion(
            family,
            dispersion_setting,
            result["pearson_statistic"],
            n_observations,
            effective_degrees_of_freedom,
        )
        new_penalty, log_evidence = penalty.copy(), -result["deviance"] / (
            2 * dispersion
        )
        log_evidence -= 0.5 * (
            log_determinant - len(coefficients) * np.log(dispersion)
        )
        for indices in blocks.values():
            precision = 2 * penalty[indices[0]] / dispersion
            squared_norm = float(np.sum(coefficients[indices] ** 2))
            log_evidence += (
                0.5 * len(indices) * np.log(precision)
                - 0.5 * precision * squared_norm
            )
            well_determined = len(indices) - 2 * penalty[indices[0]] * float(
                np.trace(fisher_inverse[np.ix_(indices, indices)])
            )
            new_precision = max(well_determined, 1e-8) / max(
                squared_norm, 1e-300
            )
            new_penalty[indices] = min(
                dispersion * new_precision / 2, 1e12 * sample_weight.sum()
            )
        history.append(
            {
                "iteration": evidence_iteration,
                "log_evidence": log_evidence,
                "dispersion": dispersion,
                "effective_degrees_of_freedom": effective_degrees_of_freedom,
                **{
                    f"alpha_{name}": penalty[indices[0]] / sample_weight.sum()
                    for name, indices in blocks.items()
                },
            }
        )
        fitted_penalty = penalty
        penalty_stable = (
            np.max(
                np.abs(np.log(new_penalty[penalty > 0] / penalty[penalty > 0]))
            )
            < 1e-4
        )
        evidence_flat = (
            len(history) > 1
            and abs(history[-1]["log_evidence"] - history[-2]["log_evidence"])
            < 1e-4
        )
        if (
            penalty_stable or evidence_flat
        ):  # flat evidence: further updates change the fit negligibly
            evidence_converged = True
            break
        penalty = new_penalty
    result.update(
        penalty=fitted_penalty,
        dispersion=dispersion,
        effective_degrees_of_freedom=effective_degrees_of_freedom,
        log_evidence=log_evidence,
        evidence_history=history,
        evidence_iterations=evidence_iteration,
        evidence_converged=evidence_converged,
    )
    return result


@partial(jax.jit, static_argnames=("family", "n_steps"))
def _adam_fit(
    initial_coefficients,
    design_matrix,
    response,
    sample_weight,
    alpha,
    learning_rate,
    family,
    n_steps,
):
    """Adam on the mean-scale objective; compiled once per (family, n_steps, shapes)."""

    def objective(coefficients):
        bound = family.linear_predictor_bound(LINEAR_PREDICTOR_BOUND)
        mean_response = family.inverse_link(
            jnp.clip(design_matrix @ coefficients, -bound, bound)
        )
        data_fit = jnp.sum(
            sample_weight
            * family.negative_log_likelihood(response, mean_response)
        )
        return data_fit / jnp.sum(sample_weight) + alpha * jnp.sum(
            coefficients[:-1] ** 2
        )

    return adam_minimize(
        objective, initial_coefficients, n_steps, learning_rate
    )


class RVFLGLMBase(BaseEstimator):
    """Random Vector Functional Link generalized linear model (shared machinery).

    Subclasses choose the exponential-family head by implementing
    :meth:`_family`. Use the concrete estimators: :class:`~rvflglm.RVFLGaussianRegressor`,
    :class:`~rvflglm.RVFLPoissonRegressor`, :class:`~rvflglm.RVFLGammaRegressor`,
    :class:`~rvflglm.RVFLInverseGaussianRegressor`, :class:`~rvflglm.RVFLTweedieRegressor`
    or :class:`~rvflglm.RVFLLogisticClassifier`.

    Parameters
    ----------
    n_hidden : int, default=200
        Number of fixed random hidden units ``m``.
    alpha : float or "evidence", default=1e-2
        L2 penalty on all coefficients except the bias. The data term is a
        weighted *mean*, so this is ``alpha * sum(weights)`` in the paper's
        Eq. (4) and does not need rescaling when the sample size changes.
        ``"evidence"``: chosen by maximising the Laplace approximation of the
        marginal likelihood under the Gaussian prior (Newton solver only); the
        result is in ``alpha_``.
    activation : {"tanh", "relu", "sigmoid", "gelu", "sin"}, default="tanh"
        Hidden-layer activation.
    direct_link : bool, default=True
        Feed the (scaled) inputs straight to the GLM head as well.
    scale_inputs : bool, default=True
        Standardise inputs with training means/stds inside the model.
        Explanations are always w.r.t. the *original* inputs. With
        ``scale_inputs=False``, the penalty on direct-link coefficients
        depends on each feature's units.
    solver : {"newton", "adam"}, default="newton"
        ``"newton"``: Fisher scoring with line search in float64 — exact,
        with a convergence check; memory ``O(n_coefficients²)`` plus row
        chunks. ``"adam"``: ``n_steps`` of Adam in float32 as one compiled
        ``lax.scan`` (accelerators, very large data); convergence is checked
        after the fact.
    tol : float, default=1e-6
        Convergence tolerance on the max-abs gradient of the mean-scale
        objective. Newton stops there; Adam is flagged as not converged
        (``ConvergenceWarning``) above it.
    max_iter : int, default=100
        Maximum Newton iterations.
    n_steps : int, default=1500
        Adam iterations (``solver="adam"`` only).
    learning_rate : float, default=0.05
        Adam step size (``solver="adam"`` only).
    hidden_inputs : {"all", "continuous"}, default="all"
        Inputs the random hidden layer sees. ``"continuous"`` leaves binary
        (0/1) columns out of the random projection; they still reach the GLM
        head through the direct link (so ``direct_link=False`` is rejected
        when binary columns exist).
    max_inputs_per_unit : int or None, default=None
        ``None``: every hidden unit mixes all eligible inputs (the paper's
        dense RVFL). An integer ``k``: each unit connects to 1 to ``k``
        randomly chosen eligible inputs — a random basis of univariate shapes
        and low-order interactions.
    weight_scale : float, default=1.0
        Weights and bias of a unit with ``c`` inputs are drawn from
        ``Uniform(-weight_scale / sqrt(c), weight_scale / sqrt(c))``. The
        defaults reproduce the paper's ``Uniform(-1/sqrt(d), 1/sqrt(d))``.
    feature_groups : dict of str to list of (int or str), optional
        One-hot blocks, by column index or name. When omitted, only *full*
        one-hot blocks are inferred from ``prefix_level`` column names (see
        :func:`rvflglm.explain.infer_one_hot_groups`); declare ``drop_first``
        blocks and level names containing ``_`` explicitly.
    prior_blocks : {"shared", "direct_hidden"}, default="shared"
        With ``alpha="evidence"``: one prior precision for all coefficients,
        or one for the direct-link block and one for the hidden block.
    dispersion : "auto", "pearson" or float, default="auto"
        Dispersion ``phi``. ``"auto"``: 1 for Poisson and binomial, Pearson
        estimate otherwise; ``"pearson"``: always estimated (quasi-likelihood
        over-dispersion); a float fixes it. The Pearson estimate divides by
        ``n - edf``, with ``edf`` the effective degrees of freedom.
    evidence_max_iter : int, default=50
        Maximum evidence (MacKay) updates with ``alpha="evidence"``.
    compute_covariance : bool, default=True
        Compute the sandwich covariance and the Laplace posterior covariance
        of the coefficients at fit time (needed for :meth:`summary` and
        :meth:`predict_interval`).
    seed : int, default=42
        Seed of the random hidden layer.

    Attributes
    ----------
    coef_ : np.ndarray
        GLM coefficients on ``[z, H]`` (bias excluded), float64.
    intercept_ : float
        Bias on the log scale.
    coefficient_covariance_ : np.ndarray or None
        Sandwich covariance ``H^-1 J H^-1`` of all coefficients (bias last),
        with ``H`` the penalised Fisher information and ``J`` the sum of
        squared score contributions. Robust to over-dispersion; conditional
        on the random hidden layer and hyperparameters.
    posterior_covariance_ : np.ndarray or None
        Laplace posterior covariance ``phi H^-1`` (Gaussian prior, bias flat).
    alpha_ : float or dict of str to float
        Penalty used (per block with ``prior_blocks="direct_hidden"``).
    prior_precision_ : float or dict of str to float
        Prior precision(s) ``lambda = 2 alpha sum(w) / phi``.
    dispersion_ : float
        Dispersion ``phi`` at the solution.
    effective_degrees_of_freedom_ : float
        ``tr(F H^-1)`` with ``F`` the unpenalised Fisher information (bias included).
    log_evidence_ : float or None
        Laplace log marginal likelihood up to terms free of the prior
        precisions (``alpha="evidence"`` only).
    evidence_history_ : list of dict or None
        Log evidence, dispersion, edf and alphas along the evidence updates.
    converged_ : bool
        Whether the mean-scale gradient norm reached ``tol``.
    n_iter_ : int
        Newton iterations or Adam steps performed.
    gradient_norm_ : float
        Max-abs gradient of the mean-scale objective at the solution.
    loss_history_ : np.ndarray
        Mean-scale penalised objective at each iterate, the last included.
    clipped_fraction_ : float
        Share of training rows whose linear predictor exceeds the ±30 bound
        applied by :meth:`predict` (a warning is raised if positive).
    feature_groups_ : dict of str to list of int
        One-hot blocks used by the explanations (fixed at fit time).
    reference_levels_ : dict of str to (int or None)
        Reference level of each block: most frequent level, or ``None`` for
        an omitted (``drop_first``) level.
    binary_columns_ : np.ndarray of bool
        Columns taking only the values 0 and 1 in the training data.
    baseline_, input_std_ : np.ndarray of shape (n_features,)
        Training means (default Integrated Gradients baseline) and stds.
    """

    def __init__(
        self,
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
        prior_blocks="shared",
        dispersion="auto",
        evidence_max_iter=50,
        compute_covariance=True,
        seed=42,
    ):
        self.n_hidden = n_hidden
        self.alpha = alpha
        self.activation = activation
        self.direct_link = direct_link
        self.scale_inputs = scale_inputs
        self.solver = solver
        self.tol = tol
        self.max_iter = max_iter
        self.n_steps = n_steps
        self.learning_rate = learning_rate
        self.hidden_inputs = hidden_inputs
        self.max_inputs_per_unit = max_inputs_per_unit
        self.weight_scale = weight_scale
        self.feature_groups = feature_groups
        self.prior_blocks = prior_blocks
        self.dispersion = dispersion
        self.evidence_max_iter = evidence_max_iter
        self.compute_covariance = compute_covariance
        self.seed = seed

    # ------------------------------------------------------------------ #
    # Family hook and validation
    # ------------------------------------------------------------------ #
    def _family(self):
        """Return the :class:`~rvflglm.families.Family` of this estimator."""
        raise NotImplementedError

    def _validate_hyperparameters(self):
        def require(condition, message):
            if not condition:
                raise ValueError(message)

        def is_integer(value): return isinstance(
            value, (int, np.integer)
        ) and not isinstance(value, bool)
        require(
            is_integer(self.n_hidden) and self.n_hidden >= 1,
            "n_hidden must be a positive integer.",
        )
        require(
            isinstance(self.alpha, str)
            and self.alpha == "evidence"
            or not isinstance(self.alpha, str)
            and np.isfinite(self.alpha)
            and self.alpha >= 0,
            "alpha must be a finite non-negative number or 'evidence'.",
        )
        require(
            self.alpha != "evidence" or self.solver == "newton",
            "alpha='evidence' requires solver='newton'.",
        )
        require(
            self.prior_blocks in ("shared", "direct_hidden"),
            "prior_blocks must be 'shared' or 'direct_hidden'.",
        )
        require(
            (
                self.dispersion in ("auto", "pearson")
                if isinstance(self.dispersion, str)
                else np.isfinite(self.dispersion) and self.dispersion > 0
            ),
            "dispersion must be 'auto', 'pearson' or a positive number.",
        )
        require(
            is_integer(self.evidence_max_iter) and self.evidence_max_iter >= 1,
            "evidence_max_iter must be a positive integer.",
        )
        require(
            self.activation in ACTIVATIONS,
            f"activation must be one of {sorted(ACTIVATIONS)}.",
        )
        require(
            self.solver in ("newton", "adam"),
            "solver must be 'newton' or 'adam'.",
        )
        require(self.tol > 0, "tol must be positive.")
        require(
            is_integer(self.max_iter) and self.max_iter >= 1,
            "max_iter must be a positive integer.",
        )
        require(
            is_integer(self.n_steps) and self.n_steps >= 1,
            "n_steps must be a positive integer.",
        )
        require(self.learning_rate > 0, "learning_rate must be positive.")
        require(
            self.hidden_inputs in ("all", "continuous"),
            "hidden_inputs must be 'all' or 'continuous'.",
        )
        require(
            self.max_inputs_per_unit is None
            or (
                is_integer(self.max_inputs_per_unit)
                and self.max_inputs_per_unit >= 1
            ),
            "max_inputs_per_unit must be None or a positive integer.",
        )
        require(
            np.isfinite(self.weight_scale) and self.weight_scale > 0,
            "weight_scale must be positive.",
        )
        require(
            self.feature_groups is None
            or isinstance(self.feature_groups, dict),
            "feature_groups must be None or a dict.",
        )

    def _validated_weights(self, sample_weight, input_matrix):
        sample_weight = _check_sample_weight(
            sample_weight,
            input_matrix,
            dtype=np.float64,
            ensure_non_negative=True,
        )
        if sample_weight.sum() <= 0:
            raise ValueError("sample_weight must have a positive sum.")
        return sample_weight

    def _validated_inputs(self, X):
        check_is_fitted(self, "coefficients_")
        return validate_data(self, X, dtype=np.float64, reset=False)

    # ------------------------------------------------------------------ #
    # Fitting
    # ------------------------------------------------------------------ #
    def fit(self, X, y, sample_weight=None):
        """Fit the GLM head on the fixed random feature map.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Numerical rating factors (one-hot encode categoricals beforehand).
        y : array-like of shape (n_samples,)
            Response on the family's natural scale (claim rate, average
            severity or loss cost).
        sample_weight : array-like of shape (n_samples,), optional
            Non-negative observation weights (exposure for rates, claim counts
            for severities). Defaults to ones.

        Returns
        -------
        self
        """
        self._validate_hyperparameters()
        family = self._family()
        input_matrix, response = validate_data(
            self, X, y, dtype=np.float64, y_numeric=True
        )
        family.check_response(response)
        sample_weight = self._validated_weights(sample_weight, input_matrix)
        n_features = input_matrix.shape[1]
        feature_labels = self._feature_labels()

        self.baseline_ = input_matrix.mean(axis=0)
        self.input_std_ = input_matrix.std(axis=0)
        self.binary_columns_ = np.all(np.isin(input_matrix, (0.0, 1.0)), axis=0)
        declared_groups = (
            self.feature_groups
            if self.feature_groups is not None
            else infer_one_hot_groups(input_matrix, feature_labels)
        )
        self.feature_groups_, self.reference_levels_ = resolve_feature_groups(
            declared_groups, feature_labels, input_matrix
        )
        if (
            self.hidden_inputs == "continuous"
            and not self.direct_link
            and self.binary_columns_.any()
        ):
            raise ValueError(
                "hidden_inputs='continuous' with direct_link=False would drop every binary column."
            )

        input_scale = (
            self.input_std_ if self.scale_inputs else np.ones(n_features)
        )
        hidden_weights, hidden_biases = self._random_hidden_layer(n_features)
        self.network_ = {
            "input_mean": jnp.asarray(
                self.baseline_ if self.scale_inputs else np.zeros(n_features),
                jnp.float32,
            ),
            "input_scale": jnp.asarray(
                np.where(input_scale > 0, input_scale, 1.0), jnp.float32
            ),
            "hidden_weights": hidden_weights,
            "hidden_biases": hidden_biases,
        }
        design_matrix = np.asarray(
            self._design(input_matrix)
        )  # float32, host memory
        total_weight = sample_weight.sum()
        initial_coefficients = np.zeros(design_matrix.shape[1])
        initial_coefficients[-1] = family.initial_linear_predictor(
            response, sample_weight
        )  # null model
        n_observations = float(np.sum(sample_weight > 0))
        blocks = self._prior_blocks(n_features)
        self.log_evidence_, self.evidence_history_ = None, None

        if self.alpha == "evidence":
            result = _evidence_fit(
                design_matrix,
                initial_coefficients,
                response,
                sample_weight,
                family,
                blocks,
                self.dispersion,
                n_observations,
                self.tol,
                self.max_iter,
                self.evidence_max_iter,
            )
            penalty = result["penalty"]
            self.log_evidence_, self.evidence_history_ = (
                result["log_evidence"],
                result["evidence_history"],
            )
            if not result["evidence_converged"]:
                warnings.warn(
                    f"Evidence maximisation did not converge in {self.evidence_max_iter} updates.",
                    ConvergenceWarning,
                )
        else:
            penalty = np.full(design_matrix.shape[1], self.alpha * total_weight)
        penalty[-1] = 0.0

        if self.solver == "newton":
            if self.alpha != "evidence":
                result = newton_minimize(
                    design_matrix,
                    initial_coefficients,
                    response,
                    sample_weight,
                    family,
                    penalty,
                    SOLVER_LINEAR_PREDICTOR_BOUND,
                    self.tol,
                    self.max_iter,
                )
            coefficients = result["coefficients"]
            self.loss_history_ = result["objective_history"] / total_weight
            self.n_iter_, self.converged_, self.gradient_norm_ = (
                result["n_iter"],
                result["converged"],
                result["gradient_norm"],
            )
            pieces = result
        else:
            adam_coefficients, loss_history = _adam_fit(
                jnp.asarray(initial_coefficients, jnp.float32),
                jnp.asarray(design_matrix),
                jnp.asarray(response, jnp.float32),
                jnp.asarray(sample_weight, jnp.float32),
                jnp.float32(self.alpha),
                jnp.float32(self.learning_rate),
                family,
                int(self.n_steps),
            )
            coefficients = np.asarray(adam_coefficients, dtype=np.float64)
            pieces = glm_objective_pieces(
                design_matrix,
                coefficients,
                response,
                sample_weight,
                family,
                penalty,
                SOLVER_LINEAR_PREDICTOR_BOUND,
                with_curvature=True,
            )
            self.loss_history_ = np.asarray(loss_history, dtype=np.float64)
            self.n_iter_ = int(self.n_steps)
            self.gradient_norm_ = float(
                np.max(np.abs(pieces["gradient"])) / total_weight
            )
            self.converged_ = self.gradient_norm_ < self.tol

        if not np.all(np.isfinite(coefficients)):
            raise FloatingPointError(
                "Non-finite coefficients: lower learning_rate or use solver='newton'."
            )
        if not self.converged_:
            warnings.warn(
                f"{type(self).__name__} did not converge (gradient norm {self.gradient_norm_:.2e} > tol={self.tol:g}"
                f" after {self.n_iter_} {'iterations' if self.solver == 'newton' else 'Adam steps'}). "
                + (
                    "Increase max_iter or alpha."
                    if self.solver == "newton"
                    else "Use solver='newton', or increase n_steps."
                ),
                ConvergenceWarning,
            )
        self.clipped_fraction_ = float(
            np.mean(
                np.abs(design_matrix @ coefficients)
                > family.linear_predictor_bound(LINEAR_PREDICTOR_BOUND)
            )
        )
        if self.clipped_fraction_ > 0:
            warnings.warn(
                f"{self.clipped_fraction_:.2%} of training rows have |eta| > {LINEAR_PREDICTOR_BOUND:g}; "
                "their predictions and explanations are clipped. Consider a larger alpha.",
                RuntimeWarning,
            )

        self.coefficients_ = coefficients
        self.coef_, self.intercept_ = coefficients[:-1], float(coefficients[-1])
        fisher_inverse, _ = _inverse_and_log_determinant(
            pieces["fisher_information"]
        )
        self.effective_degrees_of_freedom_ = float(
            np.sum(pieces["data_fisher_information"] * fisher_inverse)
        )
        self.dispersion_ = _dispersion(
            family,
            self.dispersion,
            pieces["pearson_statistic"],
            n_observations,
            self.effective_degrees_of_freedom_,
        )
        block_alphas = {
            name: float(penalty[indices[0]] / total_weight)
            for name, indices in blocks.items()
        }
        block_precisions = {
            name: 2 * value * total_weight / self.dispersion_
            for name, value in block_alphas.items()
        }
        self.alpha_ = (
            block_alphas["all"] if list(blocks) == ["all"] else block_alphas
        )
        self.prior_precision_ = (
            block_precisions["all"]
            if list(blocks) == ["all"]
            else block_precisions
        )
        self.coefficient_covariance_, self.posterior_covariance_ = None, None
        if self.compute_covariance:
            self.coefficient_covariance_ = (
                fisher_inverse @ pieces["score_outer_product"] @ fisher_inverse
            )
            self.posterior_covariance_ = self.dispersion_ * fisher_inverse
        return self

    def _prior_blocks(self, n_features):
        """Indices of the penalised coefficient blocks (bias, the last coefficient, excluded)."""
        n_direct = n_features if self.direct_link else 0
        if self.prior_blocks == "shared" or n_direct == 0:
            return {"all": np.arange(n_direct + self.n_hidden)}
        return {
            "direct": np.arange(n_direct),
            "hidden": np.arange(n_direct, n_direct + self.n_hidden),
        }

    def _feature_labels(self, feature_names=None):
        if feature_names is not None:
            return [str(name) for name in feature_names]
        return [
            str(name)
            for name in getattr(
                self,
                "feature_names_in_",
                [f"x{j}" for j in range(self.n_features_in_)],
            )
        ]

    def _random_hidden_layer(self, n_features):
        """Draw the fixed hidden weights ``W`` (d, m) and biases ``b`` (m,)."""
        eligible_inputs = (
            np.arange(n_features)
            if self.hidden_inputs == "all"
            else np.flatnonzero(~self.binary_columns_)
        )
        if len(eligible_inputs) == 0:
            raise ValueError(
                "hidden_inputs='continuous' needs at least one non-binary column; "
                "use hidden_inputs='all' when every column is binary."
            )
        connection_mask = np.zeros((n_features, self.n_hidden))
        if self.max_inputs_per_unit is None:
            connection_mask[eligible_inputs, :] = 1.0
        else:
            structure_generator = np.random.default_rng(self.seed)
            largest_fan_in = min(
                int(self.max_inputs_per_unit), len(eligible_inputs)
            )
            for unit in range(self.n_hidden):
                fan_in = structure_generator.integers(1, largest_fan_in + 1)
                connection_mask[
                    structure_generator.choice(
                        eligible_inputs, fan_in, replace=False
                    ),
                    unit,
                ] = 1.0
        unit_bound = self.weight_scale / np.sqrt(connection_mask.sum(axis=0))
        weights_key, biases_key = jax.random.split(
            jax.random.PRNGKey(self.seed)
        )
        hidden_weights = jax.random.uniform(
            weights_key, (n_features, self.n_hidden), minval=-1.0, maxval=1.0
        )
        hidden_biases = jax.random.uniform(
            biases_key, (self.n_hidden,), minval=-1.0, maxval=1.0
        )
        return (
            hidden_weights
            * jnp.asarray(connection_mask * unit_bound, jnp.float32),
            hidden_biases * jnp.asarray(unit_bound, jnp.float32),
        )

    def _design(self, input_matrix):
        return _design_matrix_jit(
            jnp.asarray(input_matrix, jnp.float32),
            self.network_,
            activation_name=self.activation,
            direct_link=self.direct_link,
        )

    # ------------------------------------------------------------------ #
    # Prediction and GLM diagnostics
    # ------------------------------------------------------------------ #
    def predict_linear(self, X):
        """Linear predictor ``eta(x) = g(mu(x))``, *unclipped*, float64.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples,)
        """
        return (
            np.asarray(
                self._design(self._validated_inputs(X)), dtype=np.float64
            )
            @ self.coefficients_
        )

    def _predict_mean(self, X):
        """Expected response ``mu(x) = g^-1(eta(x))``, float64 (eta clipped to ±30
        for log and logit links, as in the explanations)."""
        family = self._family()
        bound = family.linear_predictor_bound(LINEAR_PREDICTOR_BOUND)
        return family.inverse_link(
            np.clip(self.predict_linear(X), -bound, bound)
        )

    def _response_for_scoring(self, y):
        """Map ``y`` to the numeric response the family models (labels -> 0/1 in classifiers)."""
        return np.asarray(y, dtype=np.float64)

    def mean_deviance(self, X, y, sample_weight=None):
        """Weighted mean unit deviance on ``(X, y)``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)
        sample_weight : array-like of shape (n_samples,), optional

        Returns
        -------
        float
        """
        response = self._response_for_scoring(y)
        self._family().check_response(response)
        weights = self._validated_weights(sample_weight, response[:, None])
        return float(
            np.average(
                self._family().unit_deviance(response, self._predict_mean(X)),
                weights=weights,
            )
        )

    def d2_explained(self, X, y, sample_weight=None):
        """Deviance pseudo-R², ``D² = 1 - D_model / D_null``.

        The null model predicts the weighted mean of ``y``. For the Gaussian
        family this is the usual R²; for the binomial family, McFadden's R².

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)
        sample_weight : array-like of shape (n_samples,), optional

        Returns
        -------
        float
        """
        response = self._response_for_scoring(y)
        self._family().check_response(response)
        weights = self._validated_weights(sample_weight, response[:, None])
        null_prediction = np.full_like(
            response, np.average(response, weights=weights)
        )
        null_deviance = np.average(
            self._family().unit_deviance(response, null_prediction),
            weights=weights,
        )
        return 1.0 - self.mean_deviance(X, y, weights) / null_deviance

    # ------------------------------------------------------------------ #
    # Bayesian uncertainty (Laplace posterior)
    # ------------------------------------------------------------------ #
    def _require_posterior(self):
        check_is_fitted(self, "coefficients_")
        if self.posterior_covariance_ is None:
            raise ValueError(
                "Refit with compute_covariance=True to use the posterior."
            )

    def predict_interval(
        self,
        X,
        level=0.95,
        kind="mean",
        sample_weight=None,
        n_samples=2000,
        seed=None,
    ):
        """Bayesian intervals: credible interval for ``mu(x)`` or predictive interval for ``y``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        level : float, default=0.95
            Interval probability.
        kind : {"mean", "observation"}, default="mean"
            ``"mean"``: equal-tailed credible interval for ``mu(x)``, from the
            Gaussian Laplace posterior of ``eta(x)`` mapped through the inverse
            link (exact under the approximation, no sampling). ``"observation"``:
            equal-tailed posterior predictive interval for a new response,
            from :meth:`sample_posterior_predictive` quantiles.
        sample_weight : array-like of shape (n_samples,), optional
            Weights of the new observations (exposure, claim counts), used by
            ``kind="observation"`` only.
        n_samples : int, default=2000
            Posterior predictive draws (``kind="observation"``).
        seed : int, optional
            Seed of the draws.

        Returns
        -------
        lower, upper : np.ndarray of shape (n_samples,)
        """
        if not 0 < level < 1:
            raise ValueError("level must lie in (0, 1).")
        if kind == "observation":
            draws = self.sample_posterior_predictive(
                X, n_samples, sample_weight, seed
            )
            return tuple(
                np.quantile(draws, [(1 - level) / 2, (1 + level) / 2], axis=0)
            )
        if kind != "mean":
            raise ValueError("kind must be 'mean' or 'observation'.")
        self._require_posterior()
        design = np.asarray(
            self._design(self._validated_inputs(X)), dtype=np.float64
        )
        linear_predictor = design @ self.coefficients_
        standard_error = np.sqrt(
            np.maximum(
                np.einsum(
                    "ij,jk,ik->i", design, self.posterior_covariance_, design
                ),
                0.0,
            )
        )
        critical_value = stats.norm.ppf((1 + level) / 2)
        family = self._family()
        bound = family.linear_predictor_bound(LINEAR_PREDICTOR_BOUND)
        def to_mean(eta): return family.inverse_link(
            np.clip(eta, -bound, bound))
        return to_mean(
            linear_predictor - critical_value * standard_error
        ), to_mean(linear_predictor + critical_value * standard_error)

    def sample_posterior_predictive(
        self,
        X,
        n_samples=1000,
        sample_weight=None,
        seed=None,
        parameter_uncertainty=True,
    ):
        """Draws of new responses: coefficients from the Laplace posterior, then family noise.

        Parameters
        ----------
        X : array-like of shape (n_rows, n_features)
        n_samples : int, default=1000
        sample_weight : array-like of shape (n_rows,), optional
            Weights of the new observations (exposure for rates, claim counts
            for average severities); the response is on the training scale.
        seed : int, optional
        parameter_uncertainty : bool, default=True
            ``False`` fixes the coefficients at their estimate (plug-in
            predictive: family noise only).

        Returns
        -------
        np.ndarray of shape (n_samples, n_rows)
        """
        self._require_posterior()
        design = np.asarray(
            self._design(self._validated_inputs(X)), dtype=np.float64
        )
        weights = self._validated_weights(sample_weight, design)
        random_generator = np.random.default_rng(seed)
        if parameter_uncertainty:
            eigenvalues, eigenvectors = np.linalg.eigh(
                self.posterior_covariance_
            )
            square_root = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0.0))
            coefficient_draws = (
                self.coefficients_
                + random_generator.standard_normal(
                    (n_samples, len(self.coefficients_))
                )
                @ square_root.T
            )
        else:
            coefficient_draws = np.broadcast_to(
                self.coefficients_, (n_samples, len(self.coefficients_))
            )
        family = self._family()
        bound = family.linear_predictor_bound(LINEAR_PREDICTOR_BOUND)
        mean_draws = family.inverse_link(
            np.clip(coefficient_draws @ design.T, -bound, bound)
        )
        return family.sample(
            mean_draws, self.dispersion_, weights[None, :], random_generator
        )

    # ------------------------------------------------------------------ #
    # Exact interpretability
    # ------------------------------------------------------------------ #
    def _explainer(self, scale="mean"):
        """``(prediction_function, parameters)`` for :mod:`rvflglm.explain`."""
        if scale not in ("mean", "link"):
            raise ValueError("scale must be 'mean' or 'link'.")
        return (
            _row_mean_function(
                self.activation, self.direct_link, self._family(), scale
            ),
            {
                "network": self.network_,
                "coefficients": jnp.asarray(self.coefficients_, jnp.float32),
            },
        )

    def _effect_plan(self, feature_names=None):
        return build_effect_plan(
            self._feature_labels(feature_names),
            self.binary_columns_,
            self.feature_groups_,
            self.reference_levels_,
            self.input_std_,
        )

    def sensitivities(self, X, scale="mean"):
        """Exact gradients ``d mu(x_i) / d x_ij`` (or ``d eta / d x_ij``), per raw input unit.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        scale : {"mean", "link"}, default="mean"
            Differentiate ``mu`` or the linear predictor ``eta`` (with a log
            link, ``d eta / d x`` is the relative effect ``d log mu / d x``).

        Returns
        -------
        np.ndarray of shape (n_samples, n_features)
        """
        return pointwise_sensitivities(
            *self._explainer(scale), self._validated_inputs(X)
        )

    def local_effects(self, X, feature_names=None, scale="mean"):
        """Per-policy local effects with the encoding fixed at fit time.

        Continuous inputs: exact gradient × training std (+1 sd move).
        Binary inputs: exact 0 → 1 switch. One-hot levels: exact switch from
        the block's reference level (``reference_levels_``), block kept valid.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        feature_names : sequence of str, optional
            Labels only; they do not change how columns are treated.
        scale : {"mean", "link"}, default="mean"
            Effects on ``mu`` or on ``eta``. On the link scale, an additive
            model has the same effect for every policy with the same value of
            the feature, so any spread across policies reflects interactions;
            on the ``mu`` scale, a log link also spreads effects proportionally
            to ``mu``.

        Returns
        -------
        dict
            ``names``, ``kinds``, ``references``, ``effects``,
            ``covariate_values``.
        """
        return local_effects(
            *self._explainer(scale),
            self._validated_inputs(X),
            self._effect_plan(feature_names),
        )

    def summary(
        self,
        X,
        feature_names=None,
        confidence_level=0.95,
        scale="mean",
        covariance="sandwich",
    ):
        """Average local effects with delta-method standard errors.

        See :func:`rvflglm.explain.summarize_effects`. ``std_across_policies``
        describes heterogeneity; ``standard_error``, ``p_value`` and the
        confidence interval describe the uncertainty of the *average* effect,
        conditional on the random hidden layer and hyperparameters.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows over which effects are averaged (a few thousand suffice).
        feature_names : sequence of str, optional
        confidence_level : float, default=0.95
        scale : {"mean", "link"}, default="mean"
            Effects on ``mu`` or on the linear predictor ``eta``.
        covariance : {"sandwich", "posterior"}, default="sandwich"
            Robust sandwich covariance (frequentist) or Laplace posterior
            covariance (Bayesian: the interval is then a credible interval).

        Returns
        -------
        dict of str to np.ndarray
            Wrap with ``pandas.DataFrame(...)`` for display.
        """
        if covariance not in ("sandwich", "posterior"):
            raise ValueError("covariance must be 'sandwich' or 'posterior'.")
        coefficient_covariance = (
            self.coefficient_covariance_
            if covariance == "sandwich"
            else self.posterior_covariance_
        )
        return summarize_effects(
            *self._explainer(scale),
            self._validated_inputs(X),
            self._effect_plan(feature_names),
            coefficient_covariance,
            confidence_level,
        )

    def integrated_gradients(
        self, X, baseline=None, n_quadrature_nodes=64, scale="mean"
    ):
        """Integrated Gradients attributions summing to ``mu(x) - mu(baseline)``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        baseline : array-like of shape (n_features,), optional
            Defaults to ``baseline_`` (training mean).
        n_quadrature_nodes : int, default=64
        scale : {"mean", "link"}, default="mean"
            Attribute ``mu(x) - mu(baseline)`` or ``eta(x) - eta(baseline)``.

        Returns
        -------
        attributions : np.ndarray of shape (n_samples, n_features)
        completeness_gap : np.ndarray of shape (n_samples,)
        """
        return integrated_gradients(
            *self._explainer(scale),
            self._validated_inputs(X),
            self.baseline_ if baseline is None else np.asarray(baseline, float),
            n_quadrature_nodes,
        )

    # ------------------------------------------------------------------ #
    # Plots (matplotlib imported lazily)
    # ------------------------------------------------------------------ #
    def plot_importance(
        self, X, feature_names=None, top_k=None, ax=None, scale="mean"
    ):
        """Bar chart of mean |local effect| (per +1 sd or per switch), ranked.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        feature_names : sequence of str, optional
        top_k : int, optional
        ax : matplotlib.axes.Axes, optional
        scale : {"mean", "link"}, default="mean"
            Effects on ``mu`` or on the linear predictor ``eta``.

        Returns
        -------
        matplotlib.axes.Axes
        """
        import matplotlib.pyplot as plt

        effects_table = self.local_effects(X, feature_names, scale)
        mean_abs_effect = np.abs(effects_table["effects"]).mean(axis=0)
        shown = np.argsort(-mean_abs_effect)[:top_k][::-1]
        labels = [_effect_label(effects_table, column) for column in shown]
        ax = ax or plt.subplots(figsize=(7, 0.3 * len(shown) + 1.5))[1]
        ax.barh(labels, mean_abs_effect[shown], color="#257de0")
        ax.set_xlabel(
            r"mean |local effect| on $\mu$"
            if scale == "mean"
            else r"mean |local effect| on $\eta$"
        )
        ax.set_title(f"{type(self).__name__}: feature importance")
        return ax

    def plot_waterfall(
        self, x, feature_names=None, baseline=None, top_k=10, ax=None
    ):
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
        names = np.asarray(self._feature_labels(feature_names))
        order = np.argsort(-np.abs(attributions))
        labels = list(names[order[:top_k]]) + (
            ["other features"] if len(order) > top_k else []
        )
        contributions = list(attributions[order[:top_k]]) + (
            [attributions[order[top_k:]].sum()] if len(order) > top_k else []
        )
        baseline_prediction = float(
            self._predict_mean(
                np.atleast_2d(self.baseline_ if baseline is None else baseline)
            )[0]
        )
        running_totals = baseline_prediction + np.concatenate(
            [[0.0], np.cumsum(contributions)]
        )

        ax = ax or plt.subplots(figsize=(7, 0.35 * len(labels) + 1.5))[1]
        colors = [
            "#ec4647" if value > 0 else "#257de0" for value in contributions
        ]
        ax.barh(
            range(len(labels)),
            contributions,
            left=running_totals[:-1],
            color=colors,
        )
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.axvline(
            baseline_prediction,
            color="grey",
            ls="--",
            lw=1,
            label=f"baseline = {baseline_prediction:.4g}",
        )
        ax.axvline(
            running_totals[-1],
            color="black",
            lw=1,
            label=f"prediction = {running_totals[-1]:.4g}",
        )
        ax.legend(loc="lower right", fontsize=8)
        ax.set_title("Integrated Gradients decomposition")
        return ax

    def plot_sensitivity_distribution(
        self,
        X,
        feature_names=None,
        top_k=20,
        order_by="heterogeneity",
        max_points=2000,
        seed=0,
        ax=None,
        scale="mean",
    ):
        """Distribution of per-policy local effects, coloured by covariate value.

        One row per feature (or one-hot level), one dot per policy. A wide,
        sign-changing spread flags an effect that differs across the
        portfolio: heterogeneity a single GLM coefficient cannot show.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        feature_names : sequence of str, optional
        top_k : int, default=20
        order_by : {"heterogeneity", "importance"}, default="heterogeneity"
            Rank by the std of the effects or by their mean absolute value.
        max_points : int, default=2000
            Policies drawn (random subsample).
        seed : int, default=0
            Seed for subsampling and vertical jitter.
        ax : matplotlib.axes.Axes, optional
        scale : {"mean", "link"}, default="mean"
            Effects on ``mu`` or on the linear predictor ``eta``; on the link
            scale, spread across policies reflects interactions only.

        Returns
        -------
        matplotlib.axes.Axes
        """
        import matplotlib.pyplot as plt
        from scipy.stats import rankdata

        if order_by not in ("heterogeneity", "importance"):
            raise ValueError(
                "order_by must be 'heterogeneity' or 'importance'."
            )
        effects_table = self.local_effects(X, feature_names, scale)
        effects, covariate_values = (
            effects_table["effects"],
            effects_table["covariate_values"],
        )
        ranking_score = (
            effects.std(axis=0)
            if order_by == "heterogeneity"
            else np.abs(effects).mean(axis=0)
        )
        shown_columns = np.argsort(-ranking_score)[:top_k]

        random_generator = np.random.default_rng(seed)
        shown_rows = random_generator.choice(
            len(effects), min(max_points, len(effects)), replace=False
        )
        ax = ax or plt.subplots(figsize=(8, 0.4 * len(shown_columns) + 1.5))[1]
        for row_position, column in enumerate(shown_columns):
            values = covariate_values[shown_rows, column]
            color_level = (
                (rankdata(values) - 1) / max(len(values) - 1, 1)
                if effects_table["kinds"][column] == "continuous"
                else values
            )
            scatter = ax.scatter(
                effects[shown_rows, column],
                row_position
                + random_generator.uniform(-0.3, 0.3, len(shown_rows)),
                c=color_level,
                cmap="coolwarm",
                vmin=0,
                vmax=1,
                s=5,
                alpha=0.6,
                linewidths=0,
            )
        ax.set_yticks(
            range(len(shown_columns)),
            [_effect_label(effects_table, column) for column in shown_columns],
        )
        ax.invert_yaxis()
        ax.axvline(0.0, color="grey", lw=0.8)
        ax.set_xlabel(
            r"local effect on $\mu$"
            if scale == "mean"
            else r"local effect on $\eta$ (link scale)"
        )
        ax.set_title(f"Per-policy local effects (ranked by {order_by})")
        colorbar = plt.colorbar(scatter, ax=ax, pad=0.01)
        colorbar.set_ticks([0, 1], labels=["low / absent", "high / present"])
        colorbar.set_label("value rank / has level")
        return ax


def _effect_label(effects_table, column):
    reference = effects_table["references"][column]
    return f"{effects_table['names'][column]}  [{'per +1 sd' if reference is None else f'vs {reference}'}]"


class RVFLGLMRegressor(RegressorMixin, RVFLGLMBase):
    """RVFL-GLM regressor: ``predict`` returns ``mu(x)`` and ``score`` the deviance D².

    To have ``GridSearchCV`` pass weights (e.g. exposure) to ``score``, enable
    scikit-learn metadata routing and call ``set_score_request(sample_weight=True)``.
    """

    def predict(self, X):
        """Expected response ``mu(x)``, float64.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples,)
        """
        return self._predict_mean(X)

    def score(self, X, y, sample_weight=None):
        """Deviance D² (the usual R² for the Gaussian family); see :meth:`d2_explained`."""
        return self.d2_explained(X, y, sample_weight)


class RVFLGLMClassifier(ClassifierMixin, RVFLGLMBase):
    """RVFL-GLM binary classifier: ``mu(x) = P(y = classes_[1] | x)``.

    ``score`` is accuracy (scikit-learn convention); ``d2_explained`` gives
    McFadden's R² and ``mean_deviance`` twice the mean log loss.
    """

    def fit(self, X, y, sample_weight=None):
        """Fit on binary labels of any type.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)
            Two distinct class labels.
        sample_weight : array-like of shape (n_samples,), optional

        Returns
        -------
        self
        """
        from sklearn.preprocessing import LabelEncoder
        from sklearn.utils.multiclass import check_classification_targets

        check_classification_targets(y)
        label_encoder = LabelEncoder().fit(y)
        if len(label_encoder.classes_) != 2:
            raise ValueError(
                f"{type(self).__name__} is binary; got {len(label_encoder.classes_)} classes."
            )
        self.classes_ = label_encoder.classes_
        return super().fit(
            X, label_encoder.transform(y).astype(np.float64), sample_weight
        )

    def _response_for_scoring(self, y):
        y = np.asarray(y)
        if not np.all(np.isin(y, self.classes_)):
            raise ValueError("y contains labels not seen during fit.")
        return (y == self.classes_[1]).astype(np.float64)

    def predict_proba(self, X):
        """Class probabilities, columns ordered as ``classes_``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples, 2)
        """
        positive_probability = self._predict_mean(X)
        return np.column_stack(
            [1.0 - positive_probability, positive_probability]
        )

    def predict(self, X):
        """Most probable class label (threshold 0.5).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples,)
        """
        return self.classes_[(self._predict_mean(X) > 0.5).astype(int)]
