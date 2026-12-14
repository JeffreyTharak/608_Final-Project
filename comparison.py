from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from Method1.method1 import sequential_quadratic_programming
from Method2.water_filling import water_filling
from Method3.projected_gradient import projected_gradient
from optimization_utils import rate


CHANNELS = 8
P_TOTAL = 5.0
NOISE_POWER = 0.01
DATASET_PATH = Path(__file__).resolve().parent / "data" / "dataset_WIFI7.csv"

GRAPH_FILES = {
    "Summary metrics": "method_summary_comparison.png",
    "Rate by window": "method_rate_comparison.png",
    "Rate gap by window": "method_rate_gap_comparison.png",
    "Rate vs. CNR": "method_rate_vs_cnr.png",
    "Power vs. CNR": "method_power_vs_cnr.png",
    "Iterations and runtime vs. CNR": "method_effort_vs_cnr.png",
    "Power budget use": "method_budget_use.png",
    "Allocation difference": "method_power_allocation.png",
    "Convergence trace": "method_convergence_trace.png",
    "Step-size trace": "method_step_size_trace.png",
}


def load_wifi7_channel_data(path=DATASET_PATH):
    data = pd.read_csv(path)
    s11_columns = [column for column in data.columns if "s11" in column.lower()]
    frequency_columns = [
        column for column in data.columns if "frequency" in column.lower()
    ]
    if not s11_columns:
        raise ValueError(f"No S11 column found in {path}")
    if not frequency_columns:
        raise ValueError(f"No frequency column found in {path}")

    s11_db = pd.to_numeric(data[s11_columns[0]], errors="raise").to_numpy(dtype=float)
    frequencies = pd.to_numeric(
        data[frequency_columns[0]], errors="raise"
    ).to_numpy(dtype=float)
    if not np.all(np.isfinite(s11_db)) or not np.all(np.isfinite(frequencies)):
        raise ValueError("The WiFi 7 dataset contains non-finite S11 or frequency values")
    if len(s11_db) == 0:
        raise ValueError("The WiFi 7 dataset contains no channel measurements")

    reflection_power = np.clip(10.0 ** (s11_db / 10.0), 0.0, 0.999)
    channel_gains = (1.0 - reflection_power) / NOISE_POWER
    return frequencies, channel_gains


def channel_windows(frequencies, gains):
    sweep_starts = np.r_[0, np.flatnonzero(np.diff(frequencies) < 0) + 1]
    sweep_ends = np.r_[sweep_starts[1:], len(gains)]
    for sweep, (start, end) in enumerate(zip(sweep_starts, sweep_ends), start=1):
        window_count = (end - start + CHANNELS - 1) // CHANNELS
        indices = np.arange(start, end)
        for window in np.array_split(indices, window_count):
            yield sweep, frequencies[window], gains[window]


def create_comparison_graphs(
    results,
    allocations,
    summary,
    convergence_history,
    representative_window,
):
    figures = {}

    figure = Figure(figsize=(12, 8), constrained_layout=True)
    axes = figure.subplots(2, 2)
    summary["average_rate"].plot.bar(ax=axes[0, 0], color="steelblue")
    axes[0, 0].set_title("Average achievable rate")
    axes[0, 0].set_ylabel("Rate (bits/s/Hz)")
    summary["average_gap_to_best"].plot.bar(ax=axes[0, 1], color="seagreen")
    axes[0, 1].set_title("Average rate gap to best")
    axes[0, 1].set_ylabel("Gap (bits/s/Hz)")
    summary["average_iterations"].plot.bar(ax=axes[1, 0], color="darkorange")
    axes[1, 0].set_title("Average iterations")
    axes[1, 0].set_ylabel("Iterations")
    summary["average_runtime_ms"].plot.bar(ax=axes[1, 1], color="mediumpurple")
    axes[1, 1].set_title("Average runtime per window")
    axes[1, 1].set_ylabel("Runtime (ms)")
    for axis in axes.flat:
        axis.tick_params(axis="x", rotation=18)
    figures["Summary metrics"] = figure

    sweep_boundaries = results.loc[
        results["sweep"].ne(results["sweep"].shift()), "window"
    ].iloc[1:]

    figure = Figure(figsize=(14, 4.8), constrained_layout=True)
    axes = figure.subplots(1, 3, sharex=True, sharey=True)
    for axis, (method, column, color) in zip(
        axes,
        (
            ("SQP", "sqp_rate", "tab:blue"),
            ("Water-filling", "waterfill_rate", "tab:orange"),
            ("Projected gradient", "pga_rate", "tab:green"),
        ),
    ):
        axis.plot(
            results["window"],
            results[column] / results["channel_count"],
            color=color,
            marker=".",
            markersize=3,
            linewidth=0.8,
        )
        for boundary in sweep_boundaries:
            axis.axvline(boundary - 0.5, color="gray", linestyle=":", linewidth=0.8)
        axis.set_title(method)
        axis.set_xlabel("Window")
        axis.grid(True, alpha=0.3)
    axes[0].set_ylabel("Rate (bits/s/Hz/channel)")
    figure.suptitle("Average Achievable Rate per Channel (shared y-axis)")
    figures["Rate by window"] = figure

    figure = Figure(figsize=(14, 4.8), constrained_layout=True)
    axes = figure.subplots(1, 3, sharex=True, sharey=True)
    for axis, (method, column, color) in zip(
        axes,
        (
            ("SQP", "sqp_rate_gap_to_best", "tab:blue"),
            ("Water-filling", "waterfill_rate_gap_to_best", "tab:orange"),
            ("Projected gradient", "pga_rate_gap_to_best", "tab:green"),
        ),
    ):
        axis.plot(
            results["window"],
            results[column],
            color=color,
            marker=".",
            markersize=3,
            linewidth=0.8,
        )
        for boundary in sweep_boundaries:
            axis.axvline(boundary - 0.5, color="gray", linestyle=":", linewidth=0.8)
        axis.set_title(method)
        axis.set_xlabel("Window")
        axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        axis.grid(True, alpha=0.3)
    axes[0].set_ylabel("Gap to best rate (bits/s/Hz)")
    figure.suptitle("Rate Gap to Best Method (shared y-axis)")
    figures["Rate gap by window"] = figure

    mean_cnr = (
        allocations.groupby("window")["channel_gain_cnr"]
        .mean()
        .reindex(results["window"])
        .to_numpy()
    )

    figure = Figure(figsize=(14, 4.8), constrained_layout=True)
    axes = figure.subplots(1, 3, sharex=True, sharey=True)
    for axis, (method, column, color, marker) in zip(
        axes,
        (
            ("SQP", "sqp_rate", "tab:blue", "o"),
            ("Water-filling", "waterfill_rate", "tab:orange", "s"),
            ("Projected gradient", "pga_rate", "tab:green", "^"),
        ),
    ):
        axis.scatter(
            mean_cnr,
            results[column] / results["channel_count"],
            color=color,
            marker=marker,
            s=18,
            alpha=0.55,
        )
        axis.set_title(method)
        axis.set_xlabel("Mean CNR")
        axis.grid(True, alpha=0.3)
    axes[0].set_ylabel("Rate (bits/s/Hz/channel)")
    figure.suptitle("Rate vs. Channel Conditions (shared axes)")
    figures["Rate vs. CNR"] = figure

    figure = Figure(figsize=(14, 4.8), constrained_layout=True)
    axes = figure.subplots(1, 3, sharex=True, sharey=True)
    for axis, (method, marker, color) in zip(
        axes,
        (
            ("SQP", "o", "tab:blue"),
            ("Water-filling", "s", "tab:orange"),
            ("Projected gradient", "^", "tab:green"),
        ),
    ):
        method_allocations = allocations[allocations["method"] == method]
        axis.scatter(
            method_allocations["channel_gain_cnr"],
            method_allocations["allocated_power"],
            color=color,
            marker=marker,
            s=12,
            alpha=0.4,
        )
        axis.set_title(method)
        axis.set_xlabel("Channel CNR")
        axis.grid(True, alpha=0.3)
    axes[0].set_ylabel("Allocated power (W)")
    figure.suptitle("Power Allocation vs. Channel Quality (shared axes)")
    figures["Power vs. CNR"] = figure

    figure = Figure(figsize=(12, 9), constrained_layout=True)
    axes = figure.subplots(3, 2, sharex="col", sharey="col")
    method_columns = (
        ("SQP", "sqp_iterations", "sqp_runtime_ms", "tab:blue"),
        (
            "Water-filling",
            "waterfill_bisection_iterations",
            "waterfill_runtime_ms",
            "tab:orange",
        ),
        ("Projected gradient", "pga_iterations", "pga_runtime_ms", "tab:green"),
    )
    for row, (method, iterations_column, runtime_column, color) in enumerate(
        method_columns
    ):
        axes[row, 0].scatter(
            mean_cnr,
            results[iterations_column],
            color=color,
            s=14,
            alpha=0.55,
        )
        axes[row, 1].scatter(
            mean_cnr,
            results[runtime_column],
            color=color,
            s=14,
            alpha=0.55,
        )
        axes[row, 0].set_ylabel(f"{method}\nIterations")
        axes[row, 1].set_ylabel(f"{method}\nRuntime (ms)")
    axes[0, 0].set_title("Iterations (log scale)")
    axes[0, 1].set_title("Runtime (log scale)")
    for axis in axes.flat:
        axis.set_yscale("log")
        axis.grid(True, alpha=0.3)
    axes[-1, 0].set_xlabel("Mean CNR within window")
    axes[-1, 1].set_xlabel("Mean CNR within window")
    figures["Iterations and runtime vs. CNR"] = figure

    figure = Figure(figsize=(14, 4.8), constrained_layout=True)
    axes = figure.subplots(1, 3, sharex=True, sharey=True)
    for axis, (method, column, color) in zip(
        axes,
        (
            ("SQP", "sqp_power", "tab:blue"),
            ("Water-filling", "waterfill_power", "tab:orange"),
            ("Projected gradient", "pga_power", "tab:green"),
        ),
    ):
        axis.plot(
            results["window"],
            results[column],
            label=method,
            color=color,
            linewidth=1.1,
        )
        axis.axhline(P_TOTAL, color="black", linestyle="--", label="5 W budget")
        for boundary in sweep_boundaries:
            axis.axvline(boundary - 0.5, color="gray", linestyle=":", linewidth=0.8)
        axis.set_title(method)
        axis.set_xlabel("Window")
        axis.legend()
        axis.grid(True, alpha=0.3)
    axes[0].set_ylabel("Total allocated power (W)")
    figure.suptitle("Power Budget Use (shared y-axis)")
    figures["Power budget use"] = figure

    figure = Figure(figsize=(14, 4.8), constrained_layout=True)
    axes = figure.subplots(1, 3, sharex=True, sharey=True)
    allocation_comparison = allocations.pivot(
        index=["window", "channel_in_window", "frequency_ghz"],
        columns="method",
        values="allocated_power",
    )
    frequencies = allocation_comparison.index.get_level_values("frequency_ghz")
    for axis, method, color in zip(
        axes,
        ("SQP", "Water-filling", "Projected gradient"),
        ("tab:blue", "tab:orange", "tab:green"),
    ):
        axis.scatter(
            frequencies,
            allocation_comparison[method] - allocation_comparison["Water-filling"],
            color=color,
            s=8,
            alpha=0.6,
        )
        axis.axhline(0.0, color="black", linewidth=1, linestyle="--")
        axis.set_title(method)
        axis.set_xlabel("Frequency (GHz)")
        axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        axis.grid(True, alpha=0.3)
    axes[0].set_ylabel("Difference from water-filling (W)")
    figure.suptitle("Power Allocation Difference (shared y-axis)")
    figures["Allocation difference"] = figure

    figure = Figure(figsize=(14, 4.8), constrained_layout=True)
    axes = figure.subplots(1, 3, sharex=True, sharey=True)
    for axis, method in zip(
        axes,
        ("SQP", "Water-filling", "Projected gradient"),
    ):
        trace = convergence_history[convergence_history["method"] == method]
        visible = trace["allocation_change_w"] > 0
        axis.plot(
            trace.loc[visible, "iteration"],
            trace.loc[visible, "allocation_change_w"],
            marker=".",
            markersize=3,
            linewidth=0.8,
        )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_title(method)
        axis.set_xlabel("Iteration (log scale)")
        axis.grid(True, alpha=0.3)
    axes[0].set_ylabel("Allocation change (W, log scale)")
    figure.suptitle(
        f"Convergence Trace: Change per Iteration, Window {representative_window}"
    )
    figures["Convergence trace"] = figure

    figure = Figure(figsize=(14, 4.8), constrained_layout=True)
    axes = figure.subplots(1, 3, sharex=True)
    for axis, method in zip(
        axes,
        ("SQP", "Water-filling", "Projected gradient"),
    ):
        trace = convergence_history[convergence_history["method"] == method]
        axis.plot(
            trace["iteration"],
            trace["step_value"],
            marker=".",
            markersize=3,
            linewidth=0.8,
        )
        axis.set_yscale("log")
        axis.set_title(trace["step_measure"].iloc[0])
        axis.set_xlabel("Iteration")
        axis.grid(True, alpha=0.3)
    axes[0].set_ylabel("Method-specific step measure (log scale)")
    figure.suptitle(
        f"Step-Size History for Window {representative_window} "
        "(scales differ by method)"
    )
    figures["Step-size trace"] = figure

    return figures


def run_comparison(progress_callback=None):
    frequencies, gains = load_wifi7_channel_data()
    result_rows = []
    allocation_rows = []
    windows = list(channel_windows(frequencies, gains))
    mean_cnr = np.array([window_gains.mean() for _, _, window_gains in windows])
    representative_index = int(
        np.argmin(np.abs(mean_cnr - np.median(mean_cnr)))
    )
    representative_window = representative_index + 1
    convergence_rows = []

    for window_number, (sweep, frequency_window, channel_gains) in enumerate(
        windows,
        start=1,
    ):
        record_history = window_number == representative_window
        sqp_history = [] if record_history else None
        waterfill_history = [] if record_history else None
        gradient_history = [] if record_history else None
        sqp_start = perf_counter()
        sqp_power, sqp_iterations, sqp_converged = sequential_quadratic_programming(
            channel_gains,
            P_TOTAL,
            history=sqp_history,
        )
        sqp_runtime_ms = (perf_counter() - sqp_start) * 1000.0
        waterfill_start = perf_counter()
        waterfill_power, waterfill_iterations, waterfill_converged = water_filling(
            channel_gains,
            P_TOTAL,
            history=waterfill_history,
        )
        waterfill_runtime_ms = (perf_counter() - waterfill_start) * 1000.0
        gradient_start = perf_counter()
        gradient_power, gradient_iterations, gradient_converged = projected_gradient(
            channel_gains,
            P_TOTAL,
            history=gradient_history,
        )
        gradient_runtime_ms = (perf_counter() - gradient_start) * 1000.0

        method_allocations = (
            ("SQP", sqp_power),
            ("Water-filling", waterfill_power),
            ("Projected gradient", gradient_power),
        )
        for method, allocation in method_allocations:
            if (
                not np.all(np.isfinite(allocation))
                or np.any(allocation < 0)
                or allocation.sum() > P_TOTAL + 1e-10
            ):
                raise RuntimeError(f"{method} returned an infeasible power allocation")
            allocation_rows.extend(
                [
                    window_number,
                    channel + 1,
                    frequency,
                    gain,
                    method,
                    power,
                ]
                for channel, (frequency, gain, power) in enumerate(
                    zip(frequency_window, channel_gains, allocation)
                )
            )

        result_rows.append(
            [
                window_number,
                sweep,
                len(channel_gains),
                frequency_window[0],
                frequency_window[-1],
                rate(sqp_power, channel_gains),
                rate(waterfill_power, channel_gains),
                rate(gradient_power, channel_gains),
                sqp_iterations,
                waterfill_iterations,
                gradient_iterations,
                sqp_runtime_ms,
                waterfill_runtime_ms,
                gradient_runtime_ms,
                sqp_power.sum(),
                waterfill_power.sum(),
                gradient_power.sum(),
                sqp_converged,
                waterfill_converged,
                gradient_converged,
            ]
        )
        if record_history:
            for record in (
                sqp_history + waterfill_history + gradient_history
            ):
                convergence_rows.append(
                    {
                        "window": window_number,
                        "sweep": sweep,
                        "mean_cnr": channel_gains.mean(),
                        **record,
                    }
                )
        if progress_callback and (
            window_number % 10 == 0 or window_number == len(windows)
        ):
            progress_callback(window_number, len(windows))

    results = pd.DataFrame(
        result_rows,
        columns=[
            "window",
            "sweep",
            "channel_count",
            "frequency_start_ghz",
            "frequency_end_ghz",
            "sqp_rate",
            "waterfill_rate",
            "pga_rate",
            "sqp_iterations",
            "waterfill_bisection_iterations",
            "pga_iterations",
            "sqp_runtime_ms",
            "waterfill_runtime_ms",
            "pga_runtime_ms",
            "sqp_power",
            "waterfill_power",
            "pga_power",
            "sqp_converged",
            "waterfill_converged",
            "pga_converged",
        ],
    )
    rate_columns = ["sqp_rate", "waterfill_rate", "pga_rate"]
    best_rate = results[rate_columns].max(axis=1)
    for method, column in (
        ("sqp", "sqp_rate"),
        ("waterfill", "waterfill_rate"),
        ("pga", "pga_rate"),
    ):
        results[f"{method}_rate_gap_to_best"] = best_rate - results[column]

    allocations = pd.DataFrame(
        allocation_rows,
        columns=[
            "window",
            "channel_in_window",
            "frequency_ghz",
            "channel_gain_cnr",
            "method",
            "allocated_power",
        ],
    )
    iteration_columns = [
        "sqp_iterations",
        "waterfill_bisection_iterations",
        "pga_iterations",
    ]
    summary = pd.DataFrame(
        {
            "average_rate": results[rate_columns].mean().to_numpy(),
            "average_iterations": results[iteration_columns].mean().to_numpy(),
            "average_runtime_ms": results[
                ["sqp_runtime_ms", "waterfill_runtime_ms", "pga_runtime_ms"]
            ].mean().to_numpy(),
            "average_gap_to_best": (
                best_rate.to_numpy()[:, None] - results[rate_columns]
            ).mean().to_numpy(),
            "windows_with_best_rate": results[rate_columns]
            .eq(best_rate, axis=0)
            .sum()
            .to_numpy(),
        },
        index=["SQP", "Water-filling", "Projected gradient"],
    )
    summary.index.name = "method"
    convergence_history = pd.DataFrame(
        convergence_rows,
        columns=[
            "window",
            "sweep",
            "mean_cnr",
            "method",
            "iteration",
            "allocation_change_w",
            "step_measure",
            "step_value",
        ],
    )
    return results, allocations, summary, convergence_history, representative_window


def export_results(
    directory,
    results,
    allocations,
    summary,
    convergence_history,
    figures,
):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = [
        directory / "method_comparison_results.csv",
        directory / "method_allocation_results.csv",
        directory / "method_comparison_summary.csv",
        directory / "method_convergence_history.csv",
    ]
    results.to_csv(paths[0], index=False)
    allocations.to_csv(paths[1], index=False)
    summary.to_csv(paths[2])
    convergence_history.to_csv(paths[3], index=False)

    for title, filename in GRAPH_FILES.items():
        path = directory / filename
        figures[title].savefig(path, dpi=180)
        paths.append(path)
    return paths
