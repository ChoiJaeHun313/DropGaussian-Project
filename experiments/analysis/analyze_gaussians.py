from pathlib import Path
from plyfile import PlyData
from scipy.special import expit
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

out = Path("output/analysis")

results = pd.read_csv(
    out / "all_results.csv"
)

rows = []
distributions = {}

focus_methods = [
    "random",
    "scale_large",
    "scale_small",
    "group_large",
    "hybrid25",
    "balanced010",
    "balanced020"
]

for _, result in results.iterrows():

    scene = result["scene"]
    method = result["method"]

    path = (
        Path(result["model_path"])
        / "point_cloud"
        / "iteration_10000"
        / "point_cloud.ply"
    )

    if not path.exists():
        print("MISSING:", path)
        continue

    v = PlyData.read(str(path))["vertex"].data

    required = [
        "x", "y", "z", "opacity",
        "scale_0", "scale_1", "scale_2"
    ]

    if not all(
        name in v.dtype.names
        for name in required
    ):
        print("Unexpected PLY format:", path)
        continue

    xyz = np.column_stack([
        v["x"], v["y"], v["z"]
    ]).astype(np.float64)

    opacity = expit(
        v["opacity"].astype(np.float64)
    )

    log_scale = np.column_stack([
        v["scale_0"],
        v["scale_1"],
        v["scale_2"]
    ]).astype(np.float64)

    valid = (
        np.isfinite(xyz).all(axis=1)
        & np.isfinite(opacity)
        & np.isfinite(log_scale).all(axis=1)
    )

    xyz = xyz[valid]
    opacity = opacity[valid]
    log_scale = log_scale[valid]

    if len(xyz) == 0:
        continue

    geo_scale = np.exp(
        log_scale.mean(axis=1)
    )

    anisotropy = np.exp(
        log_scale.max(axis=1)
        - log_scale.min(axis=1)
    )

    voxel = np.floor(
        xyz / 0.20
    ).astype(np.int64)

    _, counts = np.unique(
        voxel,
        axis=0,
        return_counts=True
    )

    row = {
        "scene": scene,
        "method": method,

        "gaussian_count": len(xyz),

        "opacity_mean": opacity.mean(),
        "opacity_std": opacity.std(),
        "opacity_low_ratio": (opacity < 0.1).mean(),
        "opacity_high_ratio": (opacity > 0.8).mean(),

        "scale_mean": geo_scale.mean(),
        "scale_median": np.median(geo_scale),
        "scale_p10": np.percentile(geo_scale, 10),
        "scale_p90": np.percentile(geo_scale, 90),
        "log_scale_std":
            log_scale.mean(axis=1).std(),

        "anisotropy_median":
            np.median(anisotropy),

        "voxel_count": len(counts),
        "voxel_mean": counts.mean(),
        "voxel_cv": counts.std() / counts.mean(),
        "voxel_max": counts.max(),

        "PSNR": result["PSNR"],
        "SSIM": result["SSIM"],
        "LPIPS": result["LPIPS"],
        "delta_PSNR": result["delta_PSNR"]
    }

    rows.append(row)

    if scene in ["fern", "room"] \
            and method in focus_methods:

        distributions[(scene, method)] = {
            "opacity": opacity,
            "log_scale": log_scale.mean(axis=1)
        }

    print(
        f"{scene:<10} {method:<20}"
        f" N={len(xyz):>8}"
        f" Opacity={opacity.mean():.4f}"
        f" Scale={np.median(geo_scale):.6f}"
    )

df = pd.DataFrame(rows)

df.to_csv(
    out / "gaussian_stats.csv",
    index=False
)

# 주요 방법들의 Gaussian 분포 시각화
for scene in ["fern", "room"]:

    for feature in ["opacity", "log_scale"]:

        data = {
            m: distributions[(scene, m)][feature]
            for m in focus_methods
            if (scene, m) in distributions
        }

        if not data:
            continue

        if feature == "opacity":

            bins = np.linspace(0, 1, 51)

        else:

            combined = np.concatenate(
                list(data.values())
            )

            low, high = np.percentile(
                combined, [0.5, 99.5]
            )

            bins = np.linspace(
                low, max(high, low + 1e-6), 51
            )

        plt.figure(figsize=(10, 6))

        for method, values in data.items():

            # 전체 Gaussian 개수 기준의 비율
            weights = (
                np.ones(len(values)) / len(values)
            )

            plt.hist(
                values,
                bins=bins,
                weights=weights,
                histtype="step",
                linewidth=1.5,
                label=method
            )

        plt.title(
            f"{scene}: {feature} distribution"
        )

        plt.xlabel(feature)
        plt.ylabel("Fraction per bin")
        plt.legend(fontsize=8)
        plt.tight_layout()

        plt.savefig(
            out / f"{scene}_{feature}.png",
            dpi=200
        )

        plt.close()

print("\nGaussian analysis completed.")
