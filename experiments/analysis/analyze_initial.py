from pathlib import Path
from plyfile import PlyData
from scipy.spatial import cKDTree
import numpy as np
import pandas as pd

scenes = [
    "fern", "flower", "fortress", "horns",
    "leaves", "orchids", "room", "trex"
]

root = Path("dataset/nerf_llff_data")
out = Path("output/analysis")
out.mkdir(exist_ok=True)

rows = []

def voxel_stats(xyz, size, prefix):

    voxel = np.floor(xyz / size).astype(np.int64)

    _, counts = np.unique(
        voxel,
        axis=0,
        return_counts=True
    )

    return {
        prefix + "_voxel_count": len(counts),
        prefix + "_mean_occupancy": counts.mean(),
        prefix + "_occupancy_cv":
            counts.std() / counts.mean(),
        prefix + "_max_occupancy": counts.max(),
        prefix + "_p95_occupancy":
            np.percentile(counts, 95)
    }

for scene in scenes:

    path = (
        root / scene /
        "3_views/dense/fused.ply"
    )

    if not path.exists():
        print("MISSING:", path)
        continue

    vertex = PlyData.read(str(path))["vertex"].data

    xyz = np.column_stack([
        vertex["x"],
        vertex["y"],
        vertex["z"]
    ]).astype(np.float64)

    xyz = xyz[np.isfinite(xyz).all(axis=1)]

    if len(xyz) < 2:
        continue

    # 이상치 영향을 줄인 공간 범위
    lower = np.percentile(xyz, 1, axis=0)
    upper = np.percentile(xyz, 99, axis=0)

    extent = np.linalg.norm(upper - lower)

    center = np.median(xyz, axis=0)

    normalized = (
        (xyz - center) / max(extent, 1e-8)
    )

    # 최근접 점과의 거리
    tree = cKDTree(normalized)
    distances, _ = tree.query(normalized, k=2)

    nn = distances[:, 1]

    row = {
        "scene": scene,
        "initial_points": len(xyz),
        "scene_extent": extent,
        "nn_mean": nn.mean(),
        "nn_median": np.median(nn),
        "nn_cv": nn.std() / max(nn.mean(), 1e-8)
    }

    # 실제 실험에서 사용한 Voxel 크기
    row.update(
        voxel_stats(xyz, 0.10, "raw010")
    )
    row.update(
        voxel_stats(xyz, 0.20, "raw020")
    )

    # 장면 크기를 정규화한 Voxel 분석
    row.update(
        voxel_stats(normalized, 0.02, "norm002")
    )
    row.update(
        voxel_stats(normalized, 0.05, "norm005")
    )

    rows.append(row)

    print(
        f"{scene:<12}"
        f" Points: {len(xyz):>8}"
        f" Extent: {extent:.4f}"
        f" Voxel CV: {row['raw020_occupancy_cv']:.4f}"
    )

df = pd.DataFrame(rows)

df.to_csv(
    out / "initial_scene_stats.csv",
    index=False
)

print("\n========== INITIAL SCENE STATS ==========")
print(df.to_string(index=False))
