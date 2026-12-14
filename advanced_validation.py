import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cvxpy as cp

from pathlib import Path
from time import perf_counter

from comparison import load_wifi7_channel_data, channel_windows
from Method1.method1 import sequential_quadratic_programming
from Method2.water_filling import water_filling
from Method3.projected_gradient import projected_gradient
from optimization_utils import rate

OUT = Path("advanced_results")
OUT.mkdir(exist_ok=True)

frequencies, gains = load_wifi7_channel_data()
windows = list(channel_windows(frequencies, gains))

g = windows[73][2]
P = 5.0

rng = np.random.default_rng(42)

methods = {
    "SQP": sequential_quadratic_programming,
    "Water-filling": water_filling,
    "PGA": projected_gradient
}


def save(df, name):
    df.to_csv(OUT / f"{name}.csv", index=False)
    print("\n", name)
    print(df.to_string(index=False))


def plot(name):
    plt.tight_layout()
    plt.savefig(OUT / f"{name}.png", dpi=180)
    plt.close()


# =====================================================
# 1. LAGRANGIAN DUALITY AND PRIMAL-DUAL GAP
# =====================================================

rows = []

for i, (_, _, gg) in enumerate(windows):

    p, _, _ = water_filling(gg, P)

    active = p > 1e-10

    lam = np.mean(
        gg[active] / (
            np.log(2)*(1 + gg[active]*p[active])
        )
    )

    inverse = np.divide(
        1, gg,
        out=np.full_like(gg, np.inf),
        where=gg > 0
    )

    dual_p = np.maximum(
        1/(lam*np.log(2)) - inverse, 0
    )

    primal = rate(p, gg)

    dual_bound = rate(dual_p, gg) + lam*(P-dual_p.sum())

    rows.append({
        "Window": i+1,
        "Primal": primal,
        "Dual_bound": dual_bound,
        "Duality_gap": dual_bound-primal
    })

duality = pd.DataFrame(rows)

save(duality, "duality")

plt.figure()

plt.semilogy(
    duality.Window,
    np.maximum(
        np.abs(duality.Duality_gap), 1e-16
    )
)

plt.xlabel("Window")
plt.ylabel("Absolute primal-dual gap")
plt.title("Strong Duality Validation")

plot("duality")


# =====================================================
# 2. INDEPENDENT CVXPY VALIDATION
# =====================================================

rows = []

for i in range(0, len(windows), 10):

    gg = windows[i][2]

    p = cp.Variable(len(gg), nonneg=True)

    problem = cp.Problem(

        cp.Maximize(
            cp.sum(cp.log1p(cp.multiply(gg,p)))
            / np.log(2)
        ),

        [cp.sum(p) <= P]
    )

    problem.solve(solver="CLARABEL")

    if problem.status not in [
        cp.OPTIMAL, cp.OPTIMAL_INACCURATE
    ]:
        raise RuntimeError(problem.status)

    for name, method in methods.items():

        pp, iterations, converged = method(gg,P)

        rows.append({
            "Window": i+1,
            "Method": name,
            "Rate": rate(pp,gg),
            "CVXPY_rate": problem.value,
            "Absolute_gap": abs(
                problem.value-rate(pp,gg)
            ),
            "Converged": converged
        })

cvx_results = pd.DataFrame(rows)

save(cvx_results, "cvxpy_validation")


# =====================================================
# 3. CHANNEL HETEROGENEITY
# =====================================================

channel_sets = {

    "Identical": np.ones(8)*10,

    "Low variation": np.linspace(8,12,8),

    "Medium variation": np.linspace(1,20,8),

    "High variation": np.geomspace(.1,100,8),

    "Rayleigh": 10*rng.exponential(size=8),

    "Rician": 10*np.abs(
        (
            (rng.normal(size=8)
             + 1j*rng.normal(size=8))/np.sqrt(2)
            + 2
        )/np.sqrt(5)
    )**2
}

rows = []

for scenario, gg in channel_sets.items():

    # Normalize mean gain for a fairer comparison
    gg = 10*gg/gg.mean()

    for budget in [.01,.1,1,5,10]:

        equal = np.full(len(gg),budget/len(gg))

        optimal, _, _ = water_filling(gg,budget)

        equal_rate = rate(equal,gg)
        optimal_rate = rate(optimal,gg)

        rows.append({
            "Scenario": scenario,
            "Power": budget,
            "Equal_rate": equal_rate,
            "Optimal_rate": optimal_rate,
            "Gain_pct": 100*(
                optimal_rate-equal_rate
            )/equal_rate,
            "Active_channels": np.sum(optimal>1e-10)
        })

heterogeneity = pd.DataFrame(rows)

save(heterogeneity, "channel_heterogeneity")

plt.figure(figsize=(10,5))

for name, group in heterogeneity.groupby("Scenario"):

    plt.plot(
        group.Power,
        group.Gain_pct,
        marker="o",
        label=name
    )

plt.xscale("log")
plt.xlabel("Power budget")
plt.ylabel("Improvement over equal power (%)")
plt.legend()

plot("channel_heterogeneity")


# =====================================================
# 4. EMPIRICAL BISECTION CONVERGENCE RATE
# =====================================================

history = []

water_filling(g,P,history=history)

intervals = np.array([
    h["step_value"] for h in history
])

valid = intervals[:-1] > 1e-12

ratios = intervals[1:][valid]/intervals[:-1][valid]

print("\nBisection convergence factor:",
      np.median(ratios))

save(
    pd.DataFrame({"Convergence_factor": ratios}),
    "convergence_rate"
)

plt.figure()

plt.semilogy(
    np.maximum(intervals,1e-16),
    marker="o"
)

plt.xlabel("Iteration")
plt.ylabel("Bisection interval width")
plt.title("Linear Convergence of Bisection")

plot("convergence_rate")


# =====================================================
# 5. SQP TOLERANCE SENSITIVITY
# =====================================================

rows = []

reference, _, _ = water_filling(g,P)

for tol in [1e-2,1e-4,1e-6,1e-8,1e-10]:

    start = perf_counter()

    p, iterations, converged = (
        sequential_quadratic_programming(
            g,P,tol=tol
        )
    )

    rows.append({

        "Tolerance": tol,

        "Iterations": iterations,

        "Rate": rate(p,g),

        "Rate_gap": abs(
            rate(reference,g)-rate(p,g)
        ),

        "Allocation_error":
            np.linalg.norm(p-reference),

        "Runtime_ms":
            1000*(perf_counter()-start),

        "Converged": converged
    })

sqp_results = pd.DataFrame(rows)

save(sqp_results, "sqp_tolerance")

plt.figure()

plt.semilogx(
    sqp_results.Tolerance,
    sqp_results.Iterations,
    marker="o"
)

plt.gca().invert_xaxis()

plt.xlabel("Tolerance")
plt.ylabel("Iterations")
plt.title("SQP Tolerance Sensitivity")

plot("sqp_tolerance")


print("\nALL ADVANCED EXPERIMENTS COMPLETED")
print("Results:", OUT.resolve())