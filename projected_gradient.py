import numpy as np

from optimization_utils import LN2, gradient, project_simplex


def projected_gradient(g, total, step_factor=1.0, tol=1e-8, max_iter=10000):
    p = np.full(len(g), total / len(g))
    lipschitz_constant = np.max(g * g) / LN2
    step_size = step_factor / lipschitz_constant
    for k in range(max_iter):
        new = project_simplex(p + step_size * gradient(p, g), total)
        if np.linalg.norm(new - p) < tol:
            return new, k + 1, True
        p = new
    return p, max_iter, False
