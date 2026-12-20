from pathlib import Path
import re
import csv

scenes = [
    "fern", "flower", "fortress", "horns",
    "leaves", "orchids", "room", "trex"
]

variants = [
    "balanced010",
    "balanced020",
    "soft010",
    "soft025",
    "soft050",
    "rate015",
    "rate025"
]

metrics = ["PSNR", "SSIM", "LPIPS"]

output = Path("output/advanced_compare")
output.mkdir(parents=True, exist_ok=True)

rows = []
summary = []

for variant in variants:

    print(f"\n========== {variant.upper()} ==========")

    print(
        f"{'Scene':<12}"
        f"{'PSNR':>10}"
        f"{'SSIM':>10}"
        f"{'LPIPS':>10}"
    )

    print("-" * 46)

    results = []

    for scene in scenes:

        path = (
            output
            / f"{scene}_{variant}_10000"
            / "metrics_10000.txt"
        )

        if not path.exists():
            print(f"{scene:<12} MISSING")
            continue

        content = path.read_text()

        values = {}

        for metric in metrics:
            match = re.search(
                rf"{metric}\s*:\s*([0-9.]+)",
                content
            )

            if match is None:
                raise ValueError(
                    f"{metric} not found: {path}"
                )

            values[metric] = float(match.group(1))

        results.append(values)

        rows.append({
            "method": variant,
            "scene": scene,
            **values
        })

        print(
            f"{scene:<12}"
            f"{values['PSNR']:>10.4f}"
            f"{values['SSIM']:>10.4f}"
            f"{values['LPIPS']:>10.4f}"
        )

    print("-" * 46)

    if len(results) == 8:

        avg = {
            metric: sum(
                r[metric] for r in results
            ) / 8
            for metric in metrics
        }

        print(
            f"{'AVERAGE':<12}"
            f"{avg['PSNR']:>10.4f}"
            f"{avg['SSIM']:>10.4f}"
            f"{avg['LPIPS']:>10.4f}"
        )

        summary.append({
            "method": variant,
            **avg
        })

    else:
        print(f"Completed: {len(results)}/8")


with open(
    output / "scene_results.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "method", "scene",
            "PSNR", "SSIM", "LPIPS"
        ]
    )

    writer.writeheader()
    writer.writerows(rows)


with open(
    output / "average_results.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "method",
            "PSNR", "SSIM", "LPIPS"
        ]
    )

    writer.writeheader()
    writer.writerows(summary)


print("\n========== SUMMARY ==========")

print(
    f"{'Method':<16}"
    f"{'PSNR':>10}"
    f"{'SSIM':>10}"
    f"{'LPIPS':>10}"
)

for row in summary:
    print(
        f"{row['method']:<16}"
        f"{row['PSNR']:>10.4f}"
        f"{row['SSIM']:>10.4f}"
        f"{row['LPIPS']:>10.4f}"
    )

print("\nCSV files saved.")
