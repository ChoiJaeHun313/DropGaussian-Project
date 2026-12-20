from pathlib import Path
import csv
from collections import defaultdict

ROOT = Path("output/trace_compare")
OUT = ROOT / "analysis"
OUT.mkdir(exist_ok=True)

scenes = ["fern", "room", "trex"]
methods = ["random", "group_large", "balanced020"]

summary = []

for scene in scenes:
    for method in methods:

        path = ROOT / f"{scene}_{method}_10000"
        path = path / "training_trace.csv"

        with path.open() as f:
            rows = list(csv.DictReader(f))

        events = defaultdict(list)

        for row in rows:
            events[row["event"]].append(row)

        def net(event):
            return sum(
                int(r["net_change"])
                for r in events[event]
            )

        initial = int(
            events["create_from_pcd"][0]["after"]
        )

        final = int(
            events["save_ply"][-1]["after"]
        )

        clone_added = net("densify_and_clone")

        split_net = net("densify_and_split")
        split_parents = -net("split_parent_prune")

        split_added = split_net + split_parents

        final_pruned = -net("final_prune")
        other_pruned = -net("other_prune")

        expected = (
            initial
            + clone_added
            + split_added
            - split_parents
            - final_pruned
            - other_pruned
        )

        final_row = events["save_ply"][-1]

        summary.append({
            "scene": scene,
            "method": method,
            "initial": initial,
            "final": final,
            "growth_percent": round(
                (final / initial - 1) * 100, 2
            ),
            "clone_added": clone_added,
            "split_added": split_added,
            "split_parents": split_parents,
            "final_pruned": final_pruned,
            "other_pruned": other_pruned,
            "accounting_error": final - expected,
            "max_scale_median":
                final_row["max_scale_median"],
            "opacity_mean":
                final_row["opacity_mean"]
        })

with (OUT / "trace_summary.csv").open(
    "w", newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=summary[0].keys()
    )

    writer.writeheader()
    writer.writerows(summary)

for scene in scenes:

    print(f"\n========== {scene.upper()} ==========")

    for row in summary:

        if row["scene"] != scene:
            continue

        print(f'\n[{row["method"]}]')

        for key, value in row.items():
            if key not in ("scene", "method"):
                print(f"{key:20s}: {value}")

print("\nSummary saved:", OUT / "trace_summary.csv")
