import sys
import csv
import json
import statistics as st
from pathlib import Path
from argparse import ArgumentParser

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scene import Scene
from scene.gaussian_model import GaussianModel
from arguments import ModelParams, PipelineParams, get_combined_args
from utils.general_utils import safe_state
from utils.image_utils import psnr

# 기존 Random 렌더러 사용
from experiments.variants.random import render


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(rows)


def image_psnr(image, gt):
    return psnr(
        image.unsqueeze(0),
        gt.unsqueeze(0)
    ).mean().item()


@torch.no_grad()
def main():

    parser = ArgumentParser()

    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)

    parser.add_argument("--iteration", type=int, default=10000)
    parser.add_argument("--mask_rate", type=float, default=0.20)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--voxel", type=float, default=0.20)
    parser.add_argument("--mask_seed", type=int, default=42)
    parser.add_argument("--analysis_out", required=True)
    parser.add_argument("--quiet", action="store_true")

    args = get_combined_args(parser)

    safe_state(args.quiet)

    dataset = model.extract(args)
    pipe = pipeline.extract(args)

    gaussians = GaussianModel(dataset.sh_degree)

    scene = Scene(
        dataset,
        gaussians,
        load_iteration=args.iteration,
        shuffle=False
    )

    # 최종 테스트 이미지는 방법 선택에 사용하지 않음
    cameras = scene.getTrainCameras()

    if len(cameras) != 3:
        raise RuntimeError("학습 카메라가 3개가 아닙니다.")

    background = torch.tensor(
        [1, 1, 1] if dataset.white_background
        else [0, 0, 0],
        dtype=torch.float32,
        device="cuda"
    )

    out = Path(args.analysis_out)
    out.mkdir(parents=True, exist_ok=True)

    if (out / "mask_results.csv").exists():
        raise RuntimeError(
            f"기존 분석 결과가 존재합니다: {out}"
        )

    # Gaussian 특성
    xyz = gaussians.get_xyz.detach()
    opacity = gaussians.get_opacity.detach().reshape(-1)

    scale = gaussians.get_scaling.detach().max(dim=1).values

    n = xyz.shape[0]
    k = int(n * args.mask_rate)

    if k < 1 or k > n // 2:
        raise ValueError("mask_rate 설정이 적절하지 않습니다.")

    print("Gaussian count:", n)
    print("Mask count:", k)
    print("Mask rate:", k / n)

    # 원래 Opacity 파라미터 보존
    original_opacity = gaussians._opacity.detach().clone()

    # 1. Voxel 밀도
    voxel_ids = np.floor(
        xyz.cpu().numpy() / args.voxel
    ).astype(np.int64)

    _, inverse, counts = np.unique(
        voxel_ids,
        axis=0,
        return_inverse=True,
        return_counts=True
    )

    density = counts[inverse.reshape(-1)]

    # 2. 제거 전 렌더링 및 화면 투영 정보
    original_images = []
    gt_images = []
    radii_list = []

    for camera in cameras:

        pkg = render(
            camera, gaussians, pipe, background
        )

        if "radii" not in pkg:
            raise RuntimeError(
                "렌더러에서 radii 정보를 찾을 수 없습니다."
            )

        original_images.append(
            pkg["render"].detach().clone()
        )

        gt_images.append(
            camera.original_image[:3].cuda()
        )

        radii_list.append(
            pkg["radii"].detach().reshape(-1).float()
        )

    # 기본 렌더링이 반복 시 동일한지 확인
    check = render(
        cameras[0], gaussians, pipe, background
    )["render"]

    if not torch.allclose(
        check, original_images[0],
        atol=1e-5, rtol=1e-4
    ):
        raise RuntimeError(
            "기본 렌더링이 반복 시 달라집니다. "
            "렌더러의 Dropout 설정을 확인해주세요."
        )

    radii = torch.stack(radii_list)

    if radii.shape[1] != n:
        raise RuntimeError("Gaussian과 radius 개수가 다릅니다.")

    projected = radii > 0

    view_count = projected.sum(dim=0)

    # 3. 관측 각도 범위
    directions = []

    for camera in cameras:

        direction = camera.camera_center - xyz

        direction = direction / direction.norm(
            dim=1, keepdim=True
        ).clamp_min(1e-8)

        directions.append(direction)

    coverage = torch.zeros(n, device="cuda")

    for i in range(len(cameras)):
        for j in range(i + 1, len(cameras)):

            cosine = (
                directions[i] * directions[j]
            ).sum(dim=1).clamp(-1, 1)

            angle = torch.rad2deg(
                torch.acos(cosine)
            )

            valid = projected[i] & projected[j]

            angle = torch.where(
                valid, angle,
                torch.zeros_like(angle)
            )

            coverage = torch.maximum(
                coverage, angle
            )

    # 4. 렌더링 기여도 근사
    contribution = opacity * radii.square().mean(dim=0)

    features = {
        "density": density.astype(float),
        "coverage": coverage.cpu().numpy(),
        "scale": scale.cpu().numpy(),
        "opacity": opacity.cpu().numpy(),
        "contribution": contribution.cpu().numpy(),
        "view_count": view_count.cpu().numpy()
    }

    baseline = st.mean([
        image_psnr(image, gt)
        for image, gt in zip(
            original_images, gt_images
        )
    ])

    print(f"Baseline train PSNR: {baseline:.4f}")

    info = {
        "gaussian_count": n,
        "mask_count": k,
        "mask_rate": k / n,
        "iteration": args.iteration,
        "voxel_size": args.voxel,
        "baseline_train_psnr": baseline,
        "cameras": [c.image_name for c in cameras]
    }

    (out / "baseline.json").write_text(
        json.dumps(info, indent=2)
    )

    # 높은 값/낮은 값 집단 생성
    # 각 특성의 상위/하위 절반에서 무작위 샘플링
    pools = {
        "random": np.arange(n)
    }

    rng = np.random.default_rng(args.mask_seed)

    for key in [
        "density", "coverage", "scale",
        "opacity", "contribution"
    ]:

        values = features[key]

        # 값이 같은 경우 무작위 순서로 정렬
        order = np.lexsort(
            (rng.random(n), values)
        )

        pools[key + "_low"] = order[:n // 2]
        pools[key + "_high"] = order[n // 2:]

    results = []

    # Mask별 렌더링 실험
    try:
        for method, pool in pools.items():

            for rep in range(args.repeats):

                selected = rng.choice(
                    pool,
                    size=k,
                    replace=False
                )

                ids = torch.as_tensor(
                    selected,
                    dtype=torch.long,
                    device="cuda"
                )

                # 이전 Mask 복원
                gaussians._opacity.copy_(original_opacity)

                # 선택된 Gaussian의 Opacity를 0에 가깝게 변경
                gaussians._opacity[ids] = -100.0

                if gaussians.get_opacity[ids].max().item() > 1e-8:
                    raise RuntimeError("Mask 적용 실패")

                psnr_values = []
                mae_values = []
                affected_values = []

                for camera, gt, reference in zip(
                    cameras, gt_images, original_images
                ):

                    image = render(
                        camera, gaussians, pipe, background
                    )["render"]

                    psnr_values.append(
                        image_psnr(image, gt)
                    )

                    diff = (image - reference).abs()

                    mae_values.append(
                        diff.mean().item()
                    )

                    affected_values.append(
                        (
                            diff.mean(dim=0) > 0.05
                        ).float().mean().item()
                    )

                masked_psnr = st.mean(psnr_values)

                row = {
                    "method": method,
                    "repeat": rep,
                    "removed_count": k,
                    "baseline_psnr": baseline,
                    "masked_psnr": masked_psnr,
                    "psnr_loss": baseline - masked_psnr,
                    "image_mae": st.mean(mae_values),
                    "affected_pixel_ratio":
                        st.mean(affected_values)
                }

                for key, values in features.items():
                    row["removed_" + key + "_mean"] = float(
                        np.mean(values[selected])
                    )

                results.append(row)

                print(
                    f"{method:<20} "
                    f"repeat={rep} "
                    f"PSNR loss={row['psnr_loss']:.4f}"
                )

    finally:
        # 기존 모델 상태 복원
        gaussians._opacity.copy_(original_opacity)

    save_csv(
        out / "mask_results.csv",
        results
    )

    summary = []

    for method in pools:

        rows = [
            r for r in results
            if r["method"] == method
        ]

        losses = [
            r["psnr_loss"] for r in rows
        ]

        summary.append({
            "method": method,
            "psnr_loss_mean": st.mean(losses),
            "psnr_loss_std":
                st.stdev(losses) if len(losses) > 1 else 0,
            "image_mae_mean": st.mean(
                r["image_mae"] for r in rows
            ),
            "affected_pixel_ratio_mean": st.mean(
                r["affected_pixel_ratio"] for r in rows
            )
        })

    summary.sort(
        key=lambda r: r["psnr_loss_mean"]
    )

    save_csv(
        out / "mask_summary.csv",
        summary
    )

    print("\n========== SUMMARY ==========")

    for row in summary:

        print(
            f"{row['method']:<20} "
            f"Loss: {row['psnr_loss_mean']:.4f} "
            f"+/- {row['psnr_loss_std']:.4f}"
        )

    print("Saved:", out)


if __name__ == "__main__":
    main()
