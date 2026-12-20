from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("output/trace_compare")
OUT = ROOT / "analysis"
OUT.mkdir(exist_ok=True)

scenes = ["fern", "room", "trex"]

methods = {
    "random": "#333333",
    "group_large": "#D95F02",
    "balanced020": "#377EB8"
}

for scene in scenes:

    fig, axes = plt.subplots(
        2, 3, figsize=(16, 9)
    )

    for method, color in methods.items():

        path = (
            ROOT
            / f"{scene}_{method}_10000"
            / "training_trace.csv"
        )

        with path.open() as f:
            rows = list(csv.DictReader(f))

        densify = [
            r for r in rows
            if r["event"] == "densify_and_prune"
        ]

        x = [
            int(r["iteration"]) for r in densify
        ]

        count = [
            int(r["after"]) for r in densify
        ]

        scale = [
            float(r["max_scale_median"])
            for r in densify
        ]

        opacity = [
            float(r["opacity_mean"])
            for r in densify
        ]

        gradient = [
            float(r["grad_mean"])
            for r in densify
        ]

        axes[0, 0].plot(
            x, count, label=method, color=color
        )

        axes[0, 1].plot(
            x, scale, label=method, color=color
        )

        axes[0, 2].plot(
            x, opacity, label=method, color=color
        )

        axes[1, 0].plot(
            x, gradient, label=method, color=color
        )

        # 누적 Clone 생성량
        total = 0
        xs, ys = [], []

        for r in rows:
            if r["event"] == "densify_and_clone":
                total += int(r["net_change"])
                xs.append(int(r["iteration"]))
                ys.append(total)

        axes[1, 1].plot(
            xs, ys, label=method, color=color
        )

        # 누적 일반 Pruning 제거량
        total = 0
        xs, ys = [], []

        for r in rows:
            if r["event"] == "final_prune":
                total -= int(r["net_change"])
                xs.append(int(r["iteration"]))
                ys.append(total)

        axes[1, 2].plot(
            xs, ys, label=method, color=color
        )

    titles = [
        "Gaussian Count",
        "Median Max Scale",
        "Mean Opacity",
        "Mean Gradient",
        "Cumulative Clone",
        "Cumulative Pruning"
    ]

    for ax, title in zip(axes.flat, titles):
        ax.set_title(title)
        ax.set_xlabel("Iteration")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle(
        f"{scene.upper()} - Training Dynamics"
    )

    fig.tight_layout()

    filename = OUT / f"{scene}_trace.png"

    fig.savefig(filename, dpi=180)
    plt.close(fig)

    print("Saved:", filename)
