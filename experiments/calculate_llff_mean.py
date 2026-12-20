from pathlib import Path
from statistics import mean
import csv

SCENES = [
    "fern", "flower", "fortress", "horns",
    "leaves", "orchids", "room", "trex"
]

METHODS = ["random", "protect", "reverse"]
METRICS = ["PSNR", "SSIM", "LPIPS"]

# fern은 기존 실험 결과 폴더에 저장되어 있음
FERN_PATHS = {
    "random": "output/fern_3view_10000",
    "protect": "output/fern_opacity_10000",
    "reverse": "output/fern_opacity_reverse_10000",
}

results = []
missing = []

for scene in SCENES:
    for method in METHODS:

        if scene == "fern":
            folder = Path(FERN_PATHS[method])
        else:
            folder = Path(
                f"output/llff3_compare/"
                f"{scene}_{method}_10000"
            )

        metric_file = folder / "metrics_10000.txt"

        if not metric_file.is_file():
            missing.append(str(metric_file))
            continue

        values = {}

        for line in metric_file.read_text().splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                values[key.strip()] = float(value.strip())

        if not all(m in values for m in METRICS):
            missing.append(f"지표 누락: {metric_file}")
            continue

        results.append({
            "scene": scene,
            "method": method,
            **values
        })

# 24개 결과가 완전히 준비된 경우에만 집계
if missing:
    print("다음 실험 결과가 없습니다:")
    for path in missing:
        print(" -", path)
    raise SystemExit(1)

# 방법별 8개 장면 산술평균
summary = []

for method in METHODS:
    rows = [r for r in results if r["method"] == method]

    summary.append({
        "scene": "MEAN_8_SCENES",
        "method": method,
        **{
            metric: mean(r[metric] for r in rows)
            for metric in METRICS
        }
    })

    s = summary[-1]

    print(
        f"{method:8s} | "
        f"PSNR {s['PSNR']:.4f} | "
        f"SSIM {s['SSIM']:.4f} | "
        f"LPIPS {s['LPIPS']:.4f}"
    )

# CSV 저장
output = Path("experiments/llff3_all_results.csv")

with output.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["scene", "method", *METRICS]
    )
    writer.writeheader()
    writer.writerows(results + summary)

print(f"\nCSV 저장 완료: {output}")
