from pathlib import Path
from statistics import mean
import csv

SCENES = [
    "fern", "flower", "fortress", "horns",
    "leaves", "orchids", "room", "trex"
]

METHODS = [
    "random",
    "protect025",
    "protect050",
    "protect100"
]

METRICS = ["PSNR", "SSIM", "LPIPS"]

def get_folder(scene, method):
    if method == "random":
        if scene == "fern":
            return Path("output/fern_3view_10000")
        return Path(f"output/llff3_compare/{scene}_random_10000")

    if method == "protect050":
        if scene == "fern":
            return Path("output/fern_opacity_10000")
        return Path(f"output/llff3_compare/{scene}_protect_10000")

    return Path(f"output/llff_lambda/{scene}_{method}_10000")


results = []
missing = []

for method in METHODS:
    for scene in SCENES:
        path = get_folder(scene, method) / "metrics_10000.txt"

        if not path.is_file():
            missing.append(str(path))
            continue

        values = {}
        for line in path.read_text().splitlines():
            if ":" in line:
                name, value = line.split(":", 1)
                name = name.strip()
                if name in METRICS:
                    values[name] = float(value.strip())

        if len(values) != 3:
            missing.append(f"지표 누락: {path}")
            continue

        results.append({
            "scene": scene,
            "method": method,
            **values
        })

if missing:
    print("누락된 결과:")
    for item in missing:
        print(item)
    raise SystemExit(1)

summary = []

print("\n========= 8개 장면 평균 =========")

for method in METHODS:
    subset = [r for r in results if r["method"] == method]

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
        f"{method:10s} | "
        f"PSNR {avg['PSNR']:.4f} | "
        f"SSIM {avg['SSIM']:.4f} | "
        f"LPIPS {avg['LPIPS']:.4f}"
    )

output = Path("experiments/llff_lambda_results.csv")

with output.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["scene", "method", *METRICS]
    )
    writer.writeheader()
    writer.writerows(results + summary)

print("\n결과 저장:", output)
