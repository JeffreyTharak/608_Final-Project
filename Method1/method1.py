import numpy as np
from optimization_utils import LN2, project_simplex, validate_problem


def _solve_quadratic_subproblem(center, curvature, total):
    """Minimize a diagonal quadratic over the power-allocation simplex."""
    low = np.min(curvature * center) - np.max(curvature) * total - 1.0
    high = np.max(curvature * center) + np.max(curvature) * total + 1.0

    for _ in range(100):
        level = (low + high) / 2.0
        allocation = np.maximum(center - level / curvature, 0.0)
        if allocation.sum() > total:
            low = level
        else:
            high = level

    return project_simplex(
        np.maximum(center - high / curvature, 0.0),
        total,
    )


def sequential_quadratic_programming(
    gains,
    total,
    tol=1e-8,
    max_iter=500,
    history=None,
):
    gains, total = validate_problem(gains, total)
    power = np.full(gains.size, total / gains.size)
    if total == 0 or np.all(gains == 0):
        return power, 0, True

    for iteration in range(1, max_iter + 1):
        denominator = 1.0 + gains * power
        objective_gradient = -gains / (LN2 * denominator)
        curvature = np.maximum(gains**2 / (LN2 * denominator**2), 1e-12)
        center = power - objective_gradient / curvature
        candidate = _solve_quadratic_subproblem(center, curvature, total)
        direction = candidate - power
        direction_norm = np.linalg.norm(direction)

        if direction_norm <= tol:
            if history is not None:
                history.append(
                    {
                        "method": "SQP",
                        "iteration": iteration,
                        "allocation_change_w": direction_norm,
                        "step_measure": "line-search alpha",
                        "step_value": 1.0,
                    }
                )
            return candidate, iteration, True

        current_objective = -np.sum(np.log1p(gains * power)) / LN2
        directional_derivative = np.dot(objective_gradient, direction)
        step = 1.0
        while step > 1e-10:
            trial = power + step * direction
            trial_objective = -np.sum(np.log1p(gains * trial)) / LN2
            if trial_objective <= current_objective + 1e-4 * step * directional_derivative:
                break
            step *= 0.5

        if step <= 1e-10:
            return power, iteration, False
        updated = project_simplex(power + step * direction, total)
        if history is not None:
            history.append(
                {
                    "method": "SQP",
                    "iteration": iteration,
                    "allocation_change_w": np.linalg.norm(updated - power),
                    "step_measure": "line-search alpha",
                    "step_value": step,
                }
            )
        power = updated

    return power, max_iter, False
