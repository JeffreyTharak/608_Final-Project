import numpy as np


LN2 = np.log(2.0)


def validate_problem(gains, total):
    gains = np.asarray(gains, dtype=float)
    if gains.ndim != 1 or gains.size == 0:
        raise ValueError("gains must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(gains)) or np.any(gains < 0):
        raise ValueError("gains must contain finite, non-negative values")
    if not np.isfinite(total) or total < 0:
        raise ValueError("total power must be finite and non-negative")
    return gains, float(total)


def rate(power, gains):
    gains, _ = validate_problem(gains, 0.0)
    power = np.asarray(power, dtype=float)
    if power.shape != gains.shape or not np.all(np.isfinite(power)):
        raise ValueError("power must be finite and have the same shape as gains")
    if np.any(power < 0):
        raise ValueError("power must be non-negative")
    return float(np.sum(np.log1p(gains * power)) / LN2)


def gradient(power, gains):
    return gains / (LN2 * (1.0 + gains * power))


def project_simplex(values, total):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("values must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(values)) or not np.isfinite(total) or total < 0:
        raise ValueError("values and total must be finite, and total non-negative")
    if total == 0:
        return np.zeros_like(values)

    ordered = np.sort(values)[::-1]
    cumulative = np.cumsum(ordered) - total
    indices = np.arange(1, values.size + 1)
    valid = ordered - cumulative / indices > 0
    rho = np.flatnonzero(valid)[-1]
    threshold = cumulative[rho] / (rho + 1)
    return np.maximum(values - threshold, 0.0)
