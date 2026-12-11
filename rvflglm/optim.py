"""Adam optimiser compiled as a single ``jax.lax.scan`` program.

The whole optimisation loop (gradient, moment updates, parameter update) is
traced once and runs on whichever device JAX finds (CPU, GPU or TPU) without
any Python-level dispatch per step.
"""

from functools import partial

import jax
import jax.numpy as jnp


@partial(jax.jit, static_argnames=("objective", "n_steps"))
def adam_minimize(
    objective,
    initial_parameters,
    objective_arguments=(),
    n_steps=1500,
    learning_rate=0.05,
    beta_first_moment=0.9,
    beta_second_moment=0.999,
    epsilon=1e-8,
):
    """Minimise a differentiable scalar objective with Adam.

    Parameters
    ----------
    objective : callable
        Pure JAX function ``(parameters, *objective_arguments) -> scalar``.
        It is a static argument of the compiled program, so data must be
        passed through ``objective_arguments`` rather than closed over
        (closing over large arrays would bake them into the program).
    initial_parameters : jnp.ndarray
        Starting point of the optimisation.
    objective_arguments : tuple of jnp.ndarray, default=()
        Data passed to ``objective`` after the parameters (design matrix,
        response, weights, penalty strength, ...).
    n_steps : int, default=1500
        Number of Adam iterations.
    learning_rate : float, default=0.05
        Adam step size.
    beta_first_moment, beta_second_moment : float
        Exponential decay rates of the first and second moment estimates.
    epsilon : float, default=1e-8
        Numerical-stability constant in the denominator.

    Returns
    -------
    final_parameters : jnp.ndarray
        Parameters after ``n_steps`` iterations.
    loss_history : jnp.ndarray of shape (n_steps,)
        Objective value at the start of each iteration.
    """
    value_and_gradient = jax.value_and_grad(
        lambda parameters: objective(parameters, *objective_arguments)
    )

    def adam_step(state, step_index):
        parameters, first_moment, second_moment = state
        loss_value, gradient = value_and_gradient(parameters)
        first_moment = beta_first_moment * first_moment + (1 - beta_first_moment) * gradient
        second_moment = beta_second_moment * second_moment + (1 - beta_second_moment) * gradient**2
        iteration = step_index + 1.0
        first_moment_unbiased = first_moment / (1 - beta_first_moment**iteration)
        second_moment_unbiased = second_moment / (1 - beta_second_moment**iteration)
        parameters = parameters - learning_rate * first_moment_unbiased / (
            jnp.sqrt(second_moment_unbiased) + epsilon
        )
        return (parameters, first_moment, second_moment), loss_value

    zeros = jnp.zeros_like(initial_parameters)
    (final_parameters, _, _), loss_history = jax.lax.scan(
        adam_step, (initial_parameters, zeros, zeros), jnp.arange(n_steps, dtype=jnp.float32)
    )
    return final_parameters, loss_history
