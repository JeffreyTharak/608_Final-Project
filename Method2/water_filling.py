import numpy as np

from optimization_utils import validate_problem


def water_filling(gains, total, tol=1e-10, max_iter=100, history=None):
    gains, total = validate_problem(gains, total)
    if total == 0:
        return np.zeros_like(gains), 0, True

    active = gains > 0
    if not np.any(active):
        return np.full(gains.size, total / gains.size), 0, True

    inverse_gains = 1.0 / gains[active]
    low = 0.0
    high = np.max(inverse_gains) + total + 1.0
    iterations = 0
    previous_allocation = np.zeros_like(gains)

    for iterations in range(1, max_iter + 1):
        water_level = (low + high) / 2.0
        allocated = np.maximum(water_level - inverse_gains, 0.0)
        if allocated.sum() > total:
            high = water_level
        else:
            low = water_level
        if history is not None:
            current_allocation = np.zeros_like(gains)
            current_allocation[active] = allocated
            history.append(
                {
                    "method": "Water-filling",
                    "iteration": iterations,
                    "allocation_change_w": np.linalg.norm(
                        current_allocation - previous_allocation
                    ),
                    "step_measure": "water-level interval",
                    "step_value": high - low,
                }
            )
            previous_allocation = current_allocation
        if high - low <= tol:
            break

    power = np.zeros_like(gains)
    power[active] = np.maximum((low + high) / 2.0 - inverse_gains, 0.0)
    residual = total - power.sum()
    power[np.argmax(gains)] += residual
    return power, iterations, high - low <= tol
