"""Solvers for the penalised GLM head (the loss is convex in the coefficients).

- :func:`newton_minimize`: Fisher scoring (IRLS) with backtracking line search,
  in float64 NumPy. Exact to ``tol``; the default.
- :func:`adam_minimize`: Adam as a single ``jax.lax.scan``, for very large data
  or accelerators. Call it from inside a jitted function.

Both minimise the *sum-scale* objective

    sum_i w_i loss(y_i, g^-1(z_i' beta)) + alpha * sum(w) * ||beta[:-1]||²

(the last coefficient is the unpenalised bias), whose minimiser is the same
as that of the mean-scale objective reported to users.
"""

import numpy as np
import jax
import jax.numpy as jnp

ROW_CHUNK = 65_536  # rows converted to float64 at a time (bounds memory)


def glm_objective_pieces(
    design_matrix,
    coefficients,
    response,
    sample_weight,
    family,
    penalty,
    eta_bound,
    with_curvature=True,
):
    """Objective, gradient and Fisher information of the penalised GLM, in float64.

    Rows are processed in chunks so a float32 design matrix is never copied
    to float64 as a whole.

    Parameters
    ----------
    design_matrix : np.ndarray of shape (n_samples, n_coefficients)
        Design matrix ``Z`` (any float dtype); last column is the bias.
    coefficients : np.ndarray of shape (n_coefficients,)
    response, sample_weight : np.ndarray of shape (n_samples,)
    family : Family
    penalty : float or np.ndarray of shape (n_coefficients,)
        Sum-scale ridge strength ``alpha * sum(sample_weight)``, scalar or one
        value per coefficient (block-wise priors). The bias is never penalised.
    eta_bound : float
        Linear predictor clipped to ``[-eta_bound, eta_bound]`` (overflow guard;
        not applied with the identity link).
    with_curvature : bool, default=True
        Also return the Fisher information and the score outer-product matrix.

    Returns
    -------
    dict
        ``objective``, ``gradient``, ``clipped_fraction``, ``deviance`` and
        ``pearson_statistic`` (weighted sums of unit deviances and of squared
        Pearson residuals), and when requested ``fisher_information``
        (penalty included), ``data_fisher_information`` (penalty excluded) and
        ``score_outer_product``.
    """
    n_coefficients = len(coefficients)
    penalty_vector = np.broadcast_to(
        np.asarray(penalty, dtype=np.float64), (n_coefficients,)
    ).copy()
    penalty_vector[-1] = 0.0
    objective, n_clipped, deviance, pearson_statistic = 0.0, 0, 0.0, 0.0
    gradient = np.zeros(n_coefficients)
    fisher_information = (
        np.zeros((n_coefficients, n_coefficients)) if with_curvature else None
    )
    score_outer_product = (
        np.zeros((n_coefficients, n_coefficients)) if with_curvature else None
    )
    for start in range(0, len(response), ROW_CHUNK):
        rows = slice(start, start + ROW_CHUNK)
        design_chunk = np.asarray(design_matrix[rows], dtype=np.float64)
        linear_predictor = design_chunk @ coefficients
        bound = family.linear_predictor_bound(eta_bound)
        n_clipped += int(np.sum(np.abs(linear_predictor) > bound))
        linear_predictor = np.clip(linear_predictor, -bound, bound)
        weights, observed = sample_weight[rows], response[rows]
        mean_response = family.inverse_link(linear_predictor)
        unit_deviances = family.unit_deviance(observed, mean_response)
        deviance += float(weights @ unit_deviances)
        objective += 0.5 * float(weights @ unit_deviances)
        pearson_statistic += float(
            weights
            @ ((observed - mean_response) ** 2 / family.variance(mean_response))
        )
        score, fisher_weight = family.score_and_fisher_weight(
            observed, linear_predictor
        )
        gradient += design_chunk.T @ (weights * score)
        if with_curvature:
            fisher_information += design_chunk.T @ (
                (weights * fisher_weight)[:, None] * design_chunk
            )
            weighted_scores = design_chunk * (weights * score)[:, None]
            score_outer_product += weighted_scores.T @ weighted_scores
    objective += float(np.sum(penalty_vector * coefficients**2))
    gradient += 2.0 * penalty_vector * coefficients
    pieces = {
        "objective": objective,
        "gradient": gradient,
        "clipped_fraction": n_clipped / len(response),
        "deviance": deviance,
        "pearson_statistic": pearson_statistic,
    }
    if with_curvature:
        pieces["data_fisher_information"] = fisher_information
        pieces["fisher_information"] = fisher_information + 2.0 * np.diag(
            penalty_vector
        )
        pieces["score_outer_product"] = score_outer_product
    return pieces


def newton_minimize(
    design_matrix,
    initial_coefficients,
    response,
    sample_weight,
    family,
    penalty,
    eta_bound=50.0,
    tol=1e-6,
    max_iter=100,
):
    """Fisher scoring with Armijo backtracking for the penalised GLM.

    Parameters
    ----------
    design_matrix : np.ndarray of shape (n_samples, n_coefficients)
    initial_coefficients : np.ndarray of shape (n_coefficients,)
    response, sample_weight : np.ndarray of shape (n_samples,)
    family : Family
    penalty : float or np.ndarray of shape (n_coefficients,)
        Sum-scale ridge strength ``alpha * sum(sample_weight)`` (scalar or per
        coefficient; the bias is never penalised).
    eta_bound : float, default=50
        Overflow guard on the linear predictor (float64; log and logit links).
    tol : float, default=1e-6
        Stop when the max-abs gradient of the *mean-scale* objective
        (gradient / sum(weights)) is below ``tol``.
    max_iter : int, default=100
        Maximum Newton iterations.

    Returns
    -------
    dict
        ``coefficients``, ``objective_history`` (sum scale, one value per
        iterate including the last), ``n_iter``, ``converged``,
        ``gradient_norm`` (mean scale), ``clipped_fraction``, and at the
        solution ``fisher_information``, ``data_fisher_information``,
        ``score_outer_product``, ``deviance`` and ``pearson_statistic``.
    """
    total_weight = float(np.sum(sample_weight))
    coefficients = np.asarray(initial_coefficients, dtype=np.float64).copy()
    pieces = glm_objective_pieces(
        design_matrix,
        coefficients,
        response,
        sample_weight,
        family,
        penalty,
        eta_bound,
    )
    objective_history, converged, n_iter = [pieces["objective"]], False, 0
    for n_iter in range(1, max_iter + 1):
        if np.max(np.abs(pieces["gradient"])) / total_weight < tol:
            converged, n_iter = True, n_iter - 1
            break
        try:
            newton_step = np.linalg.solve(
                pieces["fisher_information"], pieces["gradient"]
            )
        except np.linalg.LinAlgError:
            newton_step = np.linalg.lstsq(
                pieces["fisher_information"], pieces["gradient"], rcond=None
            )[0]
        directional_derivative = float(pieces["gradient"] @ newton_step)
        step_size = 1.0
        while step_size > 1e-10:
            candidate = coefficients - step_size * newton_step
            candidate_objective = glm_objective_pieces(
                design_matrix,
                candidate,
                response,
                sample_weight,
                family,
                penalty,
                eta_bound,
                with_curvature=False,
            )["objective"]
            if np.isfinite(candidate_objective) and (
                candidate_objective
                <= pieces["objective"]
                - 1e-4 * step_size * directional_derivative
            ):
                break
            step_size /= 2.0
        else:  # no decrease possible at float64 precision: we are at the optimum
            converged = (
                np.max(np.abs(pieces["gradient"])) / total_weight < 1e3 * tol
            )
            break
        coefficients = candidate
        pieces = glm_objective_pieces(
            design_matrix,
            coefficients,
            response,
            sample_weight,
            family,
            penalty,
            eta_bound,
        )
        objective_history.append(pieces["objective"])
    else:
        converged = np.max(np.abs(pieces["gradient"])) / total_weight < tol
    return {
        "coefficients": coefficients,
        "objective_history": np.asarray(objective_history),
        "n_iter": n_iter,
        "converged": bool(converged),
        "gradient_norm": float(
            np.max(np.abs(pieces["gradient"])) / total_weight
        ),
        "clipped_fraction": pieces["clipped_fraction"],
        "fisher_information": pieces["fisher_information"],
        "data_fisher_information": pieces["data_fisher_information"],
        "score_outer_product": pieces["score_outer_product"],
        "deviance": pieces["deviance"],
        "pearson_statistic": pieces["pearson_statistic"],
    }


def adam_minimize(
    objective,
    initial_parameters,
    n_steps=1500,
    learning_rate=0.05,
    beta_first_moment=0.9,
    beta_second_moment=0.999,
    epsilon=1e-8,
):
    """Minimise a scalar JAX objective with Adam, as one ``jax.lax.scan``.

    Not jitted itself: call it from a jitted function whose static arguments
    identify the objective, so the program compiles once per configuration.

    Parameters
    ----------
    objective : callable
        Pure JAX function ``parameters -> scalar``.
    initial_parameters : jnp.ndarray
    n_steps : int, default=1500
    learning_rate : float, default=0.05
    beta_first_moment, beta_second_moment, epsilon : float
        Adam constants.

    Returns
    -------
    final_parameters : jnp.ndarray
    loss_history : jnp.ndarray of shape (n_steps + 1,)
        Objective at every iterate, the final one included.
    """
    value_and_gradient = jax.value_and_grad(objective)

    def adam_step(state, step_index):
        parameters, first_moment, second_moment = state
        loss_value, gradient = value_and_gradient(parameters)
        first_moment = (
            beta_first_moment * first_moment
            + (1 - beta_first_moment) * gradient
        )
        second_moment = (
            beta_second_moment * second_moment
            + (1 - beta_second_moment) * gradient**2
        )
        iteration = step_index + 1.0
        parameters = parameters - learning_rate * (
            first_moment / (1 - beta_first_moment**iteration)
        ) / (
            jnp.sqrt(second_moment / (1 - beta_second_moment**iteration))
            + epsilon
        )
        return (parameters, first_moment, second_moment), loss_value

    zeros = jnp.zeros_like(initial_parameters)
    (final_parameters, _, _), loss_history = jax.lax.scan(
        adam_step,
        (initial_parameters, zeros, zeros),
        jnp.arange(n_steps, dtype=jnp.float32),
    )
    return final_parameters, jnp.append(
        loss_history, objective(final_parameters)
    )
