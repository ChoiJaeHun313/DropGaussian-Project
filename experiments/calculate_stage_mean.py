from pathlib import Path
from statistics import mean
import csv

SCENES = [
    "fern", "flower", "fortress", "horns",
    "leaves", "orchids", "room", "trex"
]

METHODS = ["random", "early", "late", "stage"]
METRICS = ["PSNR", "SSIM", "LPIPS"]

def get_folder(scene, method):
    if method == "random":
        if scene == "fern":
            return Path("output/fern_3view_10000")
        return Path(
            f"output/llff3_compare/"
            f"{scene}_random_10000"
        )

    return Path(
        f"output/stage_compare/"
        f"{scene}_{method}_10000"
    )

results = []
missing = []

for method in METHODS:
    for scene in SCENES:
        folder = get_folder(scene, method)
        metric_file = folder / "metrics_10000.txt"

        if not metric_file.exists():
            missing.append(str(metric_file))
            continue

        values = {}

        for line in metric_file.read_text().splitlines():
            if ":" not in line:
                continue

            key, value = line.split(":", 1)
            key = key.strip()

            if key in METRICS:
                values[key] = float(value.strip())

        if any(key not in values for key in METRICS):
            missing.append(f"지표 누락: {metric_file}")
            continue

        results.append({
            "scene": scene,
            "method": method,
            **values
        })

if missing:
    print("다음 결과가 없습니다:")
    for path in missing:
        print("-", path)
    raise SystemExit(1)

summary = []

print("\n===== LLFF 8개 장면 평균 =====")

for method in METHODS:
    subset = [
        r for r in results
        if r["method"] == method
    ]

    avg = {
        metric: mean(r[metric] for r in subset)
        for metric in METRICS
    }

    summary.append({
        "scene": "MEAN",
        "method": method,
        **avg
    })

    print(
        f"{method:8s} | "
        f"PSNR {avg['PSNR']:.4f} | "
        f"SSIM {avg['SSIM']:.4f} | "
        f"LPIPS {avg['LPIPS']:.4f}"
    )

output = Path("experiments/stage_results.csv")

with output.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["scene", "method", *METRICS]
    )
    writer.writeheader()
    writer.writerows(results + summary)

print("\nCSV 저장 완료:", output)
