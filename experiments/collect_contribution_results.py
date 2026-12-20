from pathlib import Path
import csv
import json
import re
import statistics as st

ROOT = Path("output/seed_compare")
OUT = ROOT / "contribution_analysis"
OUT.mkdir(exist_ok=True)

scenes = ["fern", "room", "trex"]
methods = ["contribution000", "contribution025", "contribution050", "contribution_reverse050", "random"]
seeds = [0, 1, 2]

results = []
camera_reference = {}

for scene in scenes:
    for method in methods:
        for seed in seeds:

            path = (
                ROOT / f"seed_{seed}"
                / f"{scene}_{method}_10000"
            )

            # 실제 사용한 시드 확인
            actual_seed = int(
                (path / "seed_used.txt").read_text()
            )

            if actual_seed != seed:
                raise ValueError(
                    f"Seed mismatch: {path}"
                )

            # 학습 및 평가 이미지 확인
            cameras = json.loads(
                (path / "camera_split.json").read_text()
            )

            train = sorted(cameras["train_cameras"])
            test = sorted(cameras["test_cameras"])

            if len(train) != 3:
                raise ValueError(
                    f"Training view mismatch: {path}"
                )

            signature = (train, test)

            if scene not in camera_reference:
                camera_reference[scene] = signature
            elif camera_reference[scene] != signature:
                raise ValueError(
                    f"Camera split mismatch: {path}"
                )

            # 성능 지표
            text = (
                path / "metrics_10000.txt"
            ).read_text()

            metrics = {}

            for key in ["PSNR", "SSIM", "LPIPS"]:
                match = re.search(
                    rf"{key}\s*:\s*([0-9.]+)", text
                )

                if not match:
                    raise ValueError(
                        f"Missing {key}: {path}"
                    )

                metrics[key] = float(match.group(1))

            # Gaussian 학습 과정
            with (path / "training_trace.csv").open() as f:
                rows = list(csv.DictReader(f))

            save_idx = max(
                i for i, r in enumerate(rows)
                if r["event"] == "save_ply"
            )

            rows = rows[:save_idx + 1]

            def net(event):
                return sum(
                    int(r["net_change"])
                    for r in rows
                    if r["event"] == event
                )

            initial = int(next(
                r["after"] for r in rows
                if r["event"] == "create_from_pcd"
            ))

            final_row = rows[-1]
            final = int(final_row["after"])

            clone = net("densify_and_clone")
            split_parents = -net("split_parent_prune")
            split = net("densify_and_split") + split_parents
            prune = -net("final_prune")
            other_prune = -net("other_prune")

            expected = (
                initial + clone + split
                - split_parents - prune - other_prune
            )

            results.append({
                "scene": scene,
                "method": method,
                "seed": seed,
                **metrics,
                "initial": initial,
                "final": final,
                "clone": clone,
                "split": split,
                "split_parents": split_parents,
                "prune": prune,
                "other_prune": other_prune,
                "scale": float(
                    final_row["max_scale_median"]
                ),
                "opacity": float(
                    final_row["opacity_mean"]
                ),
                "accounting_error": final - expected
            })

def save_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(rows)

save_csv("contribution_all_results.csv", results)

# 시드별 평균 및 표준편차
summary = []

keys = [
    "PSNR", "SSIM", "LPIPS",
    "final", "clone", "split",
    "prune", "scale", "opacity"
]

for scene in scenes:
    for method in methods:

        selected = [
            r for r in results
            if r["scene"] == scene
            and r["method"] == method
        ]

        row = {
            "scene": scene,
            "method": method
        }

        for key in keys:

            values = [r[key] for r in selected]

            row[key + "_mean"] = st.mean(values)
            row[key + "_std"] = st.stdev(values)

        summary.append(row)

save_csv("contribution_summary.csv", summary)

# 동일 시드 기준 Random 대비 변화 분석
paired = []

for scene in scenes:
    for seed in seeds:

        baseline = next(
            r for r in results
            if r["scene"] == scene
            and r["seed"] == seed
            and r["method"] == "contribution000"
        )

        for method in ["contribution025", "contribution050", "contribution_reverse050", "random"]:

            current = next(
                r for r in results
                if r["scene"] == scene
                and r["seed"] == seed
                and r["method"] == method
            )

            row = {
                "scene": scene,
                "seed": seed,
                "method": method
            }

            for key in ["PSNR", "SSIM", "LPIPS"]:
                row[key + "_delta"] = (
                    current[key] - baseline[key]
                )

            for key in [
                "final", "clone", "split",
                "prune", "scale", "opacity"
            ]:
                row[key + "_change_pct"] = (
                    (current[key] / baseline[key] - 1)
                    * 100
                    if baseline[key] != 0
                    else ""
                )

            paired.append(row)

save_csv("contribution_paired_results.csv", paired)

# 결과 출력
for scene in scenes:

    print(f"\n========== {scene.upper()} ==========")

    for r in summary:
        if r["scene"] != scene:
            continue

        print(f'\n[{r["method"]}]')

        for key in keys:
            print(
                f'{key:<10}: '
                f'{r[key+"_mean"]:.4f} '
                f'+/- {r[key+"_std"]:.4f}'
            )

print("\n========== PAIRED COMPARISON ==========")

for method in ["contribution025", "contribution050", "contribution_reverse050", "random"]:

    rows = [
        r for r in paired
        if r["method"] == method
    ]

    print(f"\n[{method}]")

    for key in [
        "PSNR_delta",
        "SSIM_delta",
        "LPIPS_delta",
        "final_change_pct",
        "clone_change_pct",
        "split_change_pct",
        "prune_change_pct",
        "scale_change_pct",
        "opacity_change_pct"
    ]:

        values = [
            r[key] for r in rows
            if r[key] != ""
        ]

        if values:
            positive = sum(v > 0 for v in values)

            print(
                f"{key:<22}: "
                f"{st.mean(values):+.4f} | "
                f"positive {positive}/{len(values)}"
            )

errors = [
    r for r in results
    if r["accounting_error"] != 0
]

print(f"\nExperiments: {len(results)}/45")
print(f"Accounting errors: {len(errors)}")
print("Camera split check: PASSED")
print("Saved:", OUT)


print("\n========== OVERALL AVERAGE ==========")

for method in methods:

    selected = [
        r for r in results
        if r["method"] == method
    ]

    print(
        f"{method:<25} | "
        f"PSNR {st.mean(r['PSNR'] for r in selected):.4f} | "
        f"SSIM {st.mean(r['SSIM'] for r in selected):.4f} | "
        f"LPIPS {st.mean(r['LPIPS'] for r in selected):.4f}"
    )
