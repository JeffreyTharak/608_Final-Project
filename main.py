import numpy as np
import pandas as pd

from optimization_utils import rate
from projected_gradient import projected_gradient

SEED = 608
CHANNELS = 8
SNAPSHOTS = 1000
SNAPSHOTS_TO_COMPARE = 200
P_TOTAL = 5.0
MEAN_GAINS = np.array([0.18, 0.28, 0.42, 0.62, 0.90, 1.25, 1.70, 2.25])

def main():
    rng = np.random.default_rng(SEED)
    gains = rng.exponential(scale=MEAN_GAINS, size=(SNAPSHOTS, CHANNELS))
    pd.DataFrame(
        gains,
        columns=[f"channel_{i + 1}_gain" for i in range(CHANNELS)],
    ).to_csv("synthetic_rayleigh_channel_gains.csv", index=False)

    rows = []
    for j, g in enumerate(gains[:SNAPSHOTS_TO_COMPARE]):
      #Method 1
      #Method 2

      #Method 3
        p_g, n_g, _ = projected_gradient(g, P_TOTAL)
        rows.append(
            [
                j + 1,
                rate(p_q, g),
                rate(p_w, g),
                rate(p_g, g),
                n_q,
                60,
                n_g,
                p_q.sum(),
                p_w.sum(),
                p_g.sum(),
            ]
        )

    out = pd.DataFrame(
        rows,
        columns=[
            "snapshot",
            "sqp_rate",
            "waterfill_rate",
            "pga_rate",
            "sqp_iterations",
            "waterfill_bisection_iterations",
            "pga_iterations",
            "sqp_power",
            "waterfill_power",
            "pga_power",
        ],
    )
    out.to_csv("method_comparison_results.csv", index=False)
    print(out.mean(numeric_only=True))


if __name__ == "__main__":
    main()
