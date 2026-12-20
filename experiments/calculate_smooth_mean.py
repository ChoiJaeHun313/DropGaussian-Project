from pathlib import Path
from statistics import mean
import csv

SCENES = [
    "fern", "flower", "fortress", "horns",
    "leaves", "orchids", "room", "trex"
]

METHODS = ["random", "mid_smooth", "late_smooth"]
METRICS = ["PSNR", "SSIM", "LPIPS"]

def result_folder(scene, method):
    if method == "random":
        if scene == "fern":
            return Path("output/fern_3view_10000")

        return Path(
            f"output/llff3_compare/"
            f"{scene}_random_10000"
        )

    return Path(
        f"output/smooth_compare/"
        f"{scene}_{method}_10000"
    )

rows = []
missing = []

for method in METHODS:
    for scene in SCENES:
        path = result_folder(scene, method) / "metrics_10000.txt"

        if not path.is_file():
            missing.append(str(path))
            continue

        values = {}

        for line in path.read_text().splitlines():
            if ":" not in line:
                continue

            key, value = line.split(":", 1)
            key = key.strip()

            if key in METRICS:
                values[key] = float(value.strip())

        if not all(k in values for k in METRICS):
            missing.append(f"지표 누락: {path}")
            continue

        rows.append({
            "scene": scene,
            "method": method,
            **values
        })

if missing:
    print("누락된 실험 결과:")
    for item in missing:
        print("-", item)
    raise SystemExit(1)

summary = []

print("\n===== LLFF 8개 장면 평균 =====")

for method in METHODS:
    subset = [r for r in rows if r["method"] == method]

    avg = {
        key: mean(r[key] for r in subset)
        for key in METRICS
    }

    summary.append({
        "scene": "MEAN",
        "method": method,
        **avg
    })

    print(
        f"{method:12s} | "
        f"PSNR {avg['PSNR']:.4f} | "
        f"SSIM {avg['SSIM']:.4f} | "
        f"LPIPS {avg['LPIPS']:.4f}"
    )

output = Path("experiments/smooth_results.csv")

with output.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["scene", "method", *METRICS]
    )
    writer.writeheader()
    writer.writerows(rows + summary)

print("\n결과 저장:", output)
