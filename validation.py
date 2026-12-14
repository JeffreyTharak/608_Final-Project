import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from time import perf_counter

from comparison import (
    load_wifi7_channel_data,
    channel_windows,
    DATASET_PATH
)

from Method1.method1 import (
    sequential_quadratic_programming
)

from Method2.water_filling import water_filling

from Method3.projected_gradient import projected_gradient

from optimization_utils import rate, gradient

OUT = Path("validation_results")
OUT.mkdir(exist_ok=True)

P = 5.0

frequencies, gains = load_wifi7_channel_data()

windows = list(channel_windows(frequencies, gains))

# Representative window used in the existing GUI
g = windows[73][2]

print("Total windows:", len(windows))
print("Representative channels:", g)

methods = {
    "SQP": sequential_quadratic_programming,
    "Water-filling": water_filling,
    "PGA": projected_gradient
}


def save_results(df, name):

    df.to_csv(OUT / f"{name}.csv", index=False)

    print("\n", name)
    print(df.to_string(index=False))


def saveplot(name):

    plt.tight_layout()
    plt.savefig(OUT / f"{name}.png", dpi=180)
    plt.close()


# ======================================================
# 1. DATASET EDA
# ======================================================

df = pd.read_csv(DATASET_PATH)

print("\nDATASET EDA")

print("Shape:", df.shape)
print("Missing values:\n", df.isnull().sum())
print("Duplicates:", df.duplicated().sum())
print(df.describe())

df.describe().to_csv(OUT / "dataset_statistics.csv")

s11_col = next(
    c for c in df.columns if "s11" in c.lower()
)

freq_col = next(
    c for c in df.columns if "frequency" in c.lower()
)

df["eta"] = 1 - 10**(df[s11_col]/10)

# S11 distribution

plt.figure(figsize=(8, 5))

plt.hist(df[s11_col], bins=40)

plt.xlabel("S11 (dB)")
plt.ylabel("Frequency")
plt.title("Antenna Reflection Distribution")

saveplot("s11_distribution")


# Frequency response

plt.figure(figsize=(9, 5))

plt.scatter(df[freq_col], df[s11_col], s=5)

plt.axhline(-10, linestyle="--")

plt.xlabel("Frequency (GHz)")
plt.ylabel("S11 (dB)")
plt.title("Frequency vs S11")

saveplot("frequency_s11")


# Antenna mismatch efficiency

plt.figure(figsize=(9, 5))

plt.scatter(df[freq_col], df["eta"], s=5)

plt.xlabel("Frequency (GHz)")
plt.ylabel("Mismatch efficiency")
plt.title("Frequency vs Accepted Power Fraction")

saveplot("mismatch_efficiency")


# Correlation analysis

numeric = df.select_dtypes(include=np.number)

numeric = numeric.loc[:, numeric.nunique() > 1]

for method in ["pearson", "spearman"]:

    corr = numeric.corr(method=method)

    corr.to_csv(OUT / f"{method}_correlation.csv")

    plt.figure(figsize=(10, 7))

    plt.imshow(corr, vmin=-1, vmax=1)

    plt.colorbar()

    plt.xticks(
        range(len(corr)),
        corr.columns,
        rotation=90
    )

    plt.yticks(range(len(corr)), corr.columns)

    plt.title(f"{method.title()} Correlation")

    saveplot(f"{method}_correlation")


# ======================================================
# 2. EQUAL POWER BASELINE
# ======================================================

rows = []

for i, (_, _, gg) in enumerate(windows):

    equal = np.full(len(gg), P/len(gg))

    optimal, iterations, converged = water_filling(gg, P)

    equal_rate = rate(equal, gg)
    optimal_rate = rate(optimal, gg)

    rows.append({

        "Window": i+1,

        "Equal_rate": equal_rate,

        "Optimal_rate": optimal_rate,

        "Gain_pct": 100*(optimal_rate-equal_rate)
                    / max(equal_rate, 1e-15),

        "Iterations": iterations,

        "Converged": converged
    })

baseline = pd.DataFrame(rows)

baseline.to_csv(
    OUT / "equal_power_comparison.csv",
    index=False
)

print("\nEQUAL POWER COMPARISON")

print(baseline.mean(numeric_only=True))

plt.figure(figsize=(10, 5))

plt.plot(
    baseline["Window"],
    baseline["Equal_rate"],
    label="Equal power"
)

plt.plot(
    baseline["Window"],
    baseline["Optimal_rate"],
    linestyle="--",
    label="Water-filling"
)

plt.xlabel("Window")
plt.ylabel("Sum rate")
plt.legend()

saveplot("equal_power_comparison")


# ======================================================
# 3. POWER BUDGET SENSITIVITY
# ======================================================

rows = []

for budget in [0.01, 0.1, 0.5, 1, 5, 10]:

    # Fixed representative window for fair comparison

    reference, _, _ = water_filling(g, budget)

    reference_rate = rate(reference, g)

    for name, method in methods.items():

        start = perf_counter()

        p, iterations, converged = method(g, budget)

        runtime = 1000*(perf_counter()-start)

        rows.append({

            "Budget": budget,

            "Method": name,

            "Rate": rate(p, g),

            "Iterations": iterations,

            "Runtime_ms": runtime,

            "Active_channels": np.sum(p > 1e-10),

            "Rate_gap": reference_rate-rate(p, g),

            "Converged": converged
        })

    equal = np.full(len(g), budget/len(g))

    rows.append({

        "Budget": budget,

        "Method": "Equal power",

        "Rate": rate(equal, g),

        "Iterations": 0,

        "Runtime_ms": np.nan,

        "Active_channels": len(g),

        "Rate_gap": reference_rate-rate(equal, g),

        "Converged": True
    })

power_results = pd.DataFrame(rows)

save_results(power_results, "power_sensitivity")

plt.figure(figsize=(9, 5))

for name, group in power_results.groupby("Method"):

    plt.plot(
        group["Budget"],
        group["Rate"],
        marker="o",
        label=name
    )

plt.xscale("log")
plt.xlabel("Power budget")
plt.ylabel("Achievable rate")
plt.legend()

saveplot("power_sensitivity")


# ======================================================
# 4. BISECTION TOLERANCE SENSITIVITY
# ======================================================

rows = []

reference, _, _ = water_filling(g, P, tol=1e-13)

plt.figure(figsize=(9, 5))

for tol in [1e-2, 1e-4, 1e-6, 1e-8, 1e-10]:

    history = []

    start = perf_counter()

    p, iterations, converged = water_filling(
        g,
        P,
        tol=tol,
        history=history
    )

    runtime = 1000*(perf_counter()-start)

    rows.append({

        "Tolerance": tol,

        "Iterations": iterations,

        "Rate": rate(p, g),

        "Rate_gap": rate(reference, g)-rate(p, g),

        "Allocation_error": np.linalg.norm(p-reference),

        "Final_budget_error": abs(p.sum()-P),

        "Runtime_ms": runtime,

        "Converged": converged
    })

    plt.semilogy(

        [h["iteration"] for h in history],

        [max(h["step_value"], 1e-16) for h in history],

        label=f"tol={tol}"
    )

plt.xlabel("Iteration")
plt.ylabel("Water-level interval")
plt.title("Bisection Tolerance Sensitivity")
plt.legend()

saveplot("bisection_convergence")

tolerance_results = pd.DataFrame(rows)

save_results(
    tolerance_results,
    "bisection_tolerance"
)


# ======================================================
# 5. PROJECTED GRADIENT STEP-SIZE SENSITIVITY
# ======================================================

rows = []

plt.figure(figsize=(10, 5))

for factor in [0.01, 0.1, 0.5, 1, 2, 5]:

    history = []

    start = perf_counter()

    p, iterations, converged = projected_gradient(

        g,
        P,
        step_factor=factor,
        max_iter=25000,
        history=history
    )

    runtime = 1000*(perf_counter()-start)

    rows.append({

        "Step_factor": factor,

        "Iterations": iterations,

        "Rate": rate(p, g),

        "Rate_gap": rate(reference, g)-rate(p, g),

        "Runtime_ms": runtime,

        "Converged": converged
    })

    plt.semilogy(

        [h["iteration"] for h in history],

        [
            max(h["allocation_change_w"], 1e-16)
            for h in history
        ],

        label=str(factor)
    )

plt.xlabel("Iteration")
plt.ylabel("Allocation change")
plt.title("PGA Step-Size Sensitivity")
plt.legend(title="Step factor")

saveplot("pga_step_sensitivity")

step_results = pd.DataFrame(rows)

save_results(
    step_results,
    "pga_step_sensitivity"
)


# ======================================================
# 6. KKT OPTIMALITY VALIDATION
# ======================================================

def kkt_residual(p, gains, budget):

    d = gradient(p, gains)

    active = p > 1e-10

    if active.any():
        lam = d[active].mean()
    else:
        lam = d.max()

    mu = np.maximum(lam-d, 0)

    stationarity = np.max(
        np.abs(d-lam+mu)
    )

    complementary = np.max(
        np.abs(mu*p)
    )

    budget_slackness = abs(
        lam*(budget-p.sum())
    )

    feasibility = max(
        0,
        p.sum()-budget,
        -p.min()
    )

    return max(
        stationarity,
        complementary,
        budget_slackness,
        feasibility
    )


rows = []

for i, (_, _, gg) in enumerate(windows):

    p, iterations, converged = water_filling(gg, P)

    rows.append({

        "Window": i+1,

        "KKT_residual": kkt_residual(p, gg, P),

        "Power_error": abs(p.sum()-P),

        "Converged": converged
    })

kkt_results = pd.DataFrame(rows)

kkt_results.to_csv(
    OUT / "kkt_validation.csv",
    index=False
)

print("\nKKT VALIDATION")

print(kkt_results.describe())

plt.figure(figsize=(9, 5))

plt.semilogy(

    kkt_results["Window"],

    np.maximum(kkt_results["KKT_residual"], 1e-16)
)

plt.xlabel("Window")
plt.ylabel("KKT residual")

saveplot("kkt_validation")


# ======================================================
# 7. NOISE SENSITIVITY
# ======================================================

rows = []

for noise in [0.001, 0.01, 0.1, 1]:

    # Original channel gain assumes noise = 0.01

    adjusted_gains = g * 0.01/noise

    for name, method in methods.items():

        p, iterations, converged = method(
            adjusted_gains, P
        )

        rows.append({

            "Noise": noise,

            "Method": name,

            "Rate": rate(p, adjusted_gains),

            "Iterations": iterations,

            "Converged": converged
        })

noise_results = pd.DataFrame(rows)

save_results(noise_results, "noise_sensitivity")

plt.figure(figsize=(9, 5))

for name, group in noise_results.groupby("Method"):

    plt.plot(
        group["Noise"],
        group["Rate"],
        marker="o",
        label=name
    )

plt.xscale("log")
plt.xlabel("Noise power")
plt.ylabel("Achievable rate")
plt.legend()

saveplot("noise_sensitivity")


# ======================================================
# 8. MINIMUM-RATE FEASIBILITY
# ======================================================

targets = np.linspace(0.1, 8, 100)

required_power = np.array([

    np.sum(

        np.divide(
            2**r-1,
            g,
            out=np.full_like(g, np.inf),
            where=g > 0
        )
    )

    for r in targets
])

feasibility = pd.DataFrame({

    "Minimum_rate": targets,

    "Required_power": required_power,

    "Available_power": P,

    "Feasible": required_power <= P
})

feasibility.to_csv(
    OUT / "feasibility.csv",
    index=False
)

plt.figure(figsize=(9, 5))

plt.plot(
    targets,
    required_power,
    label="Required power"
)

plt.axhline(
    P,
    linestyle="--",
    label="Available power"
)

plt.xlabel("Minimum rate per channel")
plt.ylabel("Required power")
plt.legend()

saveplot("feasibility")


# ======================================================
# 9. SCALABILITY ANALYSIS
# ======================================================

rows = []

# Use frequency points from the first antenna sweep only

for n in [8, 16, 32, 64, 128, 256]:

    gg = gains[:n]

    budget = n*P/8

    for name, method in methods.items():

        start = perf_counter()

        p, iterations, converged = method(gg, budget)

        runtime = 1000*(perf_counter()-start)

        rows.append({

            "Channels": n,

            "Method": name,

            "Runtime_ms": runtime,

            "Iterations": iterations,

            "Rate_per_channel": rate(p, gg)/n,

            "Converged": converged
        })

scaling = pd.DataFrame(rows)

save_results(scaling, "scalability")

plt.figure(figsize=(9, 5))

for name, group in scaling.groupby("Method"):

    plt.plot(
        group["Channels"],
        group["Runtime_ms"],
        marker="o",
        label=name
    )

plt.yscale("log")
plt.xlabel("Number of channels")
plt.ylabel("Runtime (ms)")
plt.legend()

saveplot("scalability")


print("\nALL VALIDATION EXPERIMENTS COMPLETED")

print("Results saved in:", OUT.resolve())