from pathlib import Path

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
    "Summary: rate gap and iterations": "method_summary_comparison.png",
    "Average rate by window": "method_rate_comparison.png",
    "Rate gap by window": "method_rate_gap_comparison.png",
    "Allocation difference": "method_power_allocation.png",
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


def _create_comparison_graphs(results, allocations, summary):
    figures = {}

    figure = Figure(figsize=(12, 5), constrained_layout=True)
    axes = figure.subplots(1, 2)
    axes[0].bar(summary.index, summary["average_gap_to_best"], color="steelblue")
    axes[0].set_title("Average Rate Gap to Best")
    axes[0].set_ylabel("Gap (bits/s/Hz)")
    axes[0].tick_params(axis="x", rotation=20)
    axes[1].bar(summary.index, summary["average_iterations"], color="darkorange")
    axes[1].set_title("Average Iterations")
    axes[1].set_ylabel("Iterations")
    axes[1].tick_params(axis="x", rotation=20)
    figures["Summary: rate gap and iterations"] = figure

    sweep_boundaries = results.loc[
        results["sweep"].ne(results["sweep"].shift()), "window"
    ].iloc[1:]

    figure = Figure(figsize=(10, 5), constrained_layout=True)
    axis = figure.subplots()
    for method, column in (
        ("SQP", "sqp_rate"),
        ("Water-filling", "waterfill_rate"),
        ("Projected gradient", "pga_rate"),
    ):
        axis.plot(
            results["window"],
            results[column] / results["channel_count"],
            label=method,
            linewidth=1.2,
        )
    for boundary in sweep_boundaries:
        axis.axvline(boundary - 0.5, color="gray", linestyle=":", linewidth=0.8)
    axis.set_title("Average Achievable Rate per Channel by Window")
    axis.set_xlabel("Window (vertical lines separate frequency sweeps)")
    axis.set_ylabel("Rate (bits/s/Hz/channel)")
    axis.legend()
    axis.grid(True, alpha=0.3)
    figures["Average rate by window"] = figure

    figure = Figure(figsize=(10, 5), constrained_layout=True)
    axis = figure.subplots()
    for method, column in (
        ("SQP", "sqp_rate_gap_to_best"),
        ("Water-filling", "waterfill_rate_gap_to_best"),
        ("Projected gradient", "pga_rate_gap_to_best"),
    ):
        axis.plot(
            results["window"],
            results[column],
            label=method,
            linewidth=1.0,
        )
    for boundary in sweep_boundaries:
        axis.axvline(boundary - 0.5, color="gray", linestyle=":", linewidth=0.8)
    axis.set_title("Rate Gap to Best Method by Frequency Window")
    axis.set_xlabel("Window (vertical lines separate frequency sweeps)")
    axis.set_ylabel("Gap (bits/s/Hz)")
    axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axis.legend()
    axis.grid(True, alpha=0.3)
    figures["Rate gap by window"] = figure

    figure = Figure(figsize=(10, 5), constrained_layout=True)
    axis = figure.subplots()
    allocation_comparison = allocations.pivot(
        index=["window", "channel_in_window", "frequency_ghz"],
        columns="method",
        values="allocated_power",
    )
    frequencies = allocation_comparison.index.get_level_values("frequency_ghz")
    for method in ("SQP", "Projected gradient"):
        axis.scatter(
            frequencies,
            allocation_comparison[method] - allocation_comparison["Water-filling"],
            label=method,
            s=8,
            alpha=0.6,
        )
    axis.axhline(0.0, color="black", linewidth=1, linestyle="--", label="Water-filling")
    axis.set_title("Power Allocation Difference from Water-filling")
    axis.set_xlabel("Frequency (GHz)")
    axis.set_ylabel("Power difference (W)")
    axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axis.legend()
    axis.grid(True, alpha=0.3)
    figures["Allocation difference"] = figure

    return figures


def run_comparison():
    frequencies, gains = load_wifi7_channel_data()
    result_rows = []
    allocation_rows = []

    for window_number, (sweep, frequency_window, channel_gains) in enumerate(
        channel_windows(frequencies, gains),
        start=1,
    ):
        sqp_power, sqp_iterations, sqp_converged = (
            sequential_quadratic_programming(channel_gains, P_TOTAL)
        )
        waterfill_power, waterfill_iterations, waterfill_converged = water_filling(
            channel_gains,
            P_TOTAL,
        )
        gradient_power, gradient_iterations, gradient_converged = projected_gradient(
            channel_gains,
            P_TOTAL,
        )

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
                sqp_power.sum(),
                waterfill_power.sum(),
                gradient_power.sum(),
                sqp_converged,
                waterfill_converged,
                gradient_converged,
            ]
        )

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
    figures = _create_comparison_graphs(results, allocations, summary)
    return results, allocations, summary, figures


def export_results(directory, results, allocations, summary, figures):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = [
        directory / "method_comparison_results.csv",
        directory / "method_allocation_results.csv",
        directory / "method_comparison_summary.csv",
    ]
    results.to_csv(paths[0], index=False)
    allocations.to_csv(paths[1], index=False)
    summary.to_csv(paths[2])

    for title, filename in GRAPH_FILES.items():
        path = directory / filename
        figures[title].savefig(path, dpi=180)
        paths.append(path)
    return paths
