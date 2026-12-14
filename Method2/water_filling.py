import numpy as np
from optimization_utils import validate_problem


def water_filling(gains, total, tol=1e-10,
                  max_iter=100, history=None):

    gains, total = validate_problem(gains, total)

    if total == 0:
        return np.zeros_like(gains), 0, True

    active = gains > 0

    if not np.any(active):
        return np.full(gains.size, total/gains.size), 0, True

    inverse_gains = 1.0/gains[active]

    low = np.min(inverse_gains)
    high = low + total

    previous = np.zeros_like(gains)
    power = np.zeros_like(gains)
    converged = False
    iteration = 0

    for iteration in range(1, max_iter+1):

        water_level = (low+high)/2

        power[active] = np.maximum(
            water_level-inverse_gains, 0
        )

        residual = power.sum()-total

        if residual > 0:
            high = water_level
        else:
            low = water_level

        if history is not None:

            history.append({
                "method": "Water-filling",
                "iteration": iteration,
                "allocation_change_w":
                    np.linalg.norm(power-previous),
                "step_measure": "water-level interval",
                "step_value": high-low
            })

        previous = power.copy()

        if abs(residual) <= tol:
            converged = True
            break

    if power.sum() > 0:
        power *= total/power.sum()
    else:
        power[np.argmax(gains)] = total

    return power, iteration, converged