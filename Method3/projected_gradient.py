import numpy as np

from optimization_utils import LN2, gradient, project_simplex, validate_problem


def projected_gradient(gains, total, step_factor=1.0, tol=1e-8, max_iter=25000):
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
        if np.linalg.norm(updated - power) < tol:
            return updated, iteration, True
        power = updated
    return power, max_iter, False
