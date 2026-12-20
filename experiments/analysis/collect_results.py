from pathlib import Path
import re
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

scenes = [
    "fern", "flower", "fortress", "horns",
    "leaves", "orchids", "room", "trex"
]

root = Path("output")
out = root / "analysis"
out.mkdir(exist_ok=True)

metrics = ["PSNR", "SSIM", "LPIPS"]

rows = []

for path in sorted(root.rglob("metrics_10000.txt")):

    folder = path.parent.name
    scene = next(
        (s for s in scenes if folder.startswith(s + "_")),
        None
    )

    if scene is None:
        continue

    method = folder[len(scene) + 1:]

    if method.endswith("_10000"):
        method = method[:-6]

    # Fern 초기 실험 이름 통일
    if method == "3view":
        method = "random"

    elif method == "opacity":
        method = "protect"

    elif method == "opacity_reverse":
        method = "reverse"

    content = path.read_text()

    values = {}

    for metric in metrics:
        match = re.search(
            rf"{metric}\s*:\s*([0-9.]+)",
            content
        )

        if match:
            values[metric] = float(match.group(1))

    if len(values) != 3:
        continue

    rows.append({
        "scene": scene,
        "method": method,
        "model_path": str(path.parent),
        **values
    })

df = pd.DataFrame(rows)

if df.empty:
    raise RuntimeError("No experiment results found")

df.to_csv(
    out / "all_results_raw.csv",
    index=False
)

# 동일한 장면/방법의 중복 결과 확인
duplicates = df[
    df.duplicated(["scene", "method"], keep=False)
]

if not duplicates.empty:
    print("\nDuplicated experiments:")
    print(duplicates.to_string(index=False))
    raise RuntimeError(
        "Check duplicate model paths in all_results_raw.csv"
    )

baseline = df[
    df["method"] == "random"
][["scene"] + metrics].copy()

baseline = baseline.rename(
    columns={m: m + "_random" for m in metrics}
)

if set(baseline["scene"]) != set(scenes):
    raise RuntimeError("Some Random baselines are missing")

df = df.merge(
    baseline,
    on="scene",
    how="left"
)

# 양수일수록 좋은 성능
df["delta_PSNR"] = (
    df["PSNR"] - df["PSNR_random"]
)

df["delta_SSIM"] = (
    df["SSIM"] - df["SSIM_random"]
)

df["delta_LPIPS"] = (
    df["LPIPS_random"] - df["LPIPS"]
)

df.to_csv(
    out / "all_results.csv",
    index=False
)

for metric in metrics:

    pivot = df.pivot(
        index="method",
        columns="scene",
        values="delta_" + metric
    )

    pivot = pivot.reindex(columns=scenes)

    pivot = pivot.drop(
        index="random",
        errors="ignore"
    )

    pivot.to_csv(
        out / f"delta_{metric}.csv"
    )

    plt.figure(
        figsize=(12, max(6, len(pivot) * 0.42))
    )

    sns.heatmap(
        pivot,
        annot=True,
        fmt=".3f",
        cmap="RdYlGn",
        center=0,
        linewidths=0.4
    )

    plt.title(
        f"{metric} improvement over Random"
    )

    plt.tight_layout()

    plt.savefig(
        out / f"heatmap_{metric}.png",
        dpi=200
    )

    plt.close()

# 전체 장면을 평가한 방법만 평균 계산
summary = (
    df.groupby("method")
      .agg(
          scenes=("scene", "nunique"),
          PSNR=("PSNR", "mean"),
          SSIM=("SSIM", "mean"),
          LPIPS=("LPIPS", "mean"),
          delta_PSNR=("delta_PSNR", "mean")
      )
      .reset_index()
)

summary = summary[
    summary["scenes"] == 8
].sort_values(
    "PSNR",
    ascending=False
)

summary.to_csv(
    out / "method_summary.csv",
    index=False
)

print("\n========== METHOD SUMMARY ==========")
print(summary.to_string(index=False))

print("\n========== BEST PSNR BY SCENE ==========")

best = df.loc[
    df.groupby("scene")["PSNR"].idxmax()
]

print(best[
    ["scene", "method", "PSNR", "delta_PSNR"]
].to_string(index=False))

print("\nSaved to:", out)
