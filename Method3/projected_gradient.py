import numpy as np

from optimization_utils import LN2, gradient, project_simplex, validate_problem


def projected_gradient(
    gains,
    total,
    step_factor=1.0,
    tol=1e-8,
    max_iter=25000,
    history=None,
):
    gains, total = validate_problem(gains, total)
    power = np.full(gains.size, total / gains.size)
    lipschitz_constant = np.max(gains**2) / LN2
    if total == 0 or lipschitz_constant == 0:
        return power, 0, True

    step_size = step_factor / lipschitz_constant
    for iteration in range(1, max_iter + 1):
        updated = project_simplex(
            power + step_size * gradient(power, gains),
            total,
        )
        allocation_change = np.linalg.norm(updated - power)
        if history is not None:
            history.append(
                {
                    "method": "Projected gradient",
                    "iteration": iteration,
                    "allocation_change_w": allocation_change,
                    "step_measure": "gradient step (1/L)",
                    "step_value": step_size,
                }
            )
        if allocation_change < tol:
            return updated, iteration, True
        power = updated
    return power, max_iter, False
