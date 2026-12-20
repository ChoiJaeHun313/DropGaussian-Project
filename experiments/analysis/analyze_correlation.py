from pathlib import Path
from scipy.stats import spearmanr
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

out = Path("output/analysis")

results = pd.read_csv(
    out / "all_results.csv"
)

initial = pd.read_csv(
    out / "initial_scene_stats.csv"
)

df = results.merge(
    initial,
    on="scene",
    how="inner"
)

methods = [
    "protect",
    "scale_large",
    "scale_small",
    "group_large",
    "hybrid25",
    "hybrid50",
    "hybrid75",
    "balanced010",
    "balanced020"
]

features = [
    "initial_points",
    "scene_extent",
    "nn_median",
    "nn_cv",
    "raw020_mean_occupancy",
    "raw020_occupancy_cv",
    "raw020_max_occupancy",
    "norm005_occupancy_cv"
]

rows = []

for method in methods:

    subset = df[df["method"] == method]

    if len(subset) != 8:
        continue

    for feature in features:

        x = subset[feature]
        y = subset["delta_PSNR"]

        if x.nunique() < 2 or y.nunique() < 2:
            continue

        rho, p = spearmanr(x, y)

        rows.append({
            "method": method,
            "feature": feature,
            "spearman_rho": rho,
            "p_value": p,
            "num_scenes": len(subset)
        })

        plt.figure(figsize=(7, 5))
        plt.scatter(x, y, s=50)

        for _, row in subset.iterrows():

            plt.annotate(
                row["scene"],
                (row[feature], row["delta_PSNR"]),
                xytext=(4, 4),
                textcoords="offset points"
            )

        plt.axhline(0, linestyle="--", alpha=0.5)

        plt.xlabel(feature)
        plt.ylabel("PSNR difference from Random (dB)")
        plt.title(
            f"{method}: Spearman rho={rho:.3f}"
        )

        plt.tight_layout()

        plt.savefig(
            out / f"corr_{method}_{feature}.png",
            dpi=180
        )

        plt.close()

corr = pd.DataFrame(rows)

if corr.empty:
    raise RuntimeError("No complete correlation data")

corr["abs_rho"] = corr[
    "spearman_rho"
].abs()

corr = corr.sort_values(
    "abs_rho",
    ascending=False
)

corr.to_csv(
    out / "correlation_results.csv",
    index=False
)

print("\n========== CORRELATION RESULTS ==========")

print(
    corr.head(20).to_string(index=False)
)
