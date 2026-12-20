import os
import sys
import math
import argparse
from pathlib import Path

import numpy as np
import torch
import torchvision
from scipy.spatial.transform import Rotation
from tqdm import tqdm

sys.path.insert(0, os.getcwd())

from scene import Scene
from scene.cameras import PseudoCamera
from gaussian_renderer import render, GaussianModel
from arguments import ModelParams, PipelineParams, get_combined_args


parser = argparse.ArgumentParser()
model_args = ModelParams(parser, sentinel=True)
pipe_args = PipelineParams(parser)

parser.add_argument("--iteration", type=int, default=10000)
parser.add_argument("--frames", type=int, default=120)
parser.add_argument("--fps", type=int, default=24)
parser.add_argument("--out", type=str, default=None)

parser.add_argument("--angle_deg", type=float, default=12.0)
parser.add_argument("--radius_scale", type=float, default=1.0)
parser.add_argument("--camera_idx", type=int, default=0)

args = get_combined_args(parser)

dataset = model_args.extract(args)
pipeline = pipe_args.extract(args)

out = Path(args.out) if args.out else Path(dataset.model_path) / "orbit"
frames_dir = out / "frames"
frames_dir.mkdir(parents=True, exist_ok=True)

# 저장된 모델 로드
gaussians = GaussianModel(dataset.sh_degree)

scene = Scene(
    dataset,
    gaussians,
    load_iteration=args.iteration,
    shuffle=False
)

cameras = scene.getTrainCameras()

if not cameras:
    raise RuntimeError("학습 카메라가 없습니다.")

if not 0 <= args.camera_idx < len(cameras):
    raise ValueError("camera_idx 범위가 잘못됐습니다.")

ref = cameras[args.camera_idx]

# 기준 카메라의 실제 포즈 사용
w2c = ref.world_view_transform.detach().cpu().numpy().T
c2w_ref = np.linalg.inv(w2c)

camera_pos = c2w_ref[:3, 3].copy()

# COLMAP 카메라 좌표: +Z가 전방, +Y가 아래쪽
forward = c2w_ref[:3, 2].copy()
forward /= np.linalg.norm(forward)

# 기존 카메라의 위쪽 방향을 회전축으로 사용
up_axis = -c2w_ref[:3, 1].copy()
up_axis /= np.linalg.norm(up_axis)

# Gaussian 좌표로 장면까지의 거리 추정
xyz = gaussians.get_xyz.detach()

if xyz.shape[0] > 100000:
    indices = torch.linspace(
        0, xyz.shape[0] - 1, 100000,
        device=xyz.device
    ).long()
    xyz = xyz[indices]

points = xyz.cpu().numpy()

# 카메라에서 각 Gaussian까지의 깊이
relative = points - camera_pos
depths = relative @ forward

# 카메라 앞쪽 Gaussian만 선택
positive = depths > 0.01

if not np.any(positive):
    raise RuntimeError(
        "카메라 앞쪽에서 Gaussian을 찾지 못했습니다. "
        "카메라 좌표계 확인이 필요합니다."
    )

# 화면 안에 투영될 가능성이 있는 Gaussian 우선
right = c2w_ref[:3, 0]
down = c2w_ref[:3, 1]

x_cam = relative @ right
y_cam = relative @ down

inside = (
    positive
    & (np.abs(x_cam / np.maximum(depths, 1e-6))
       < math.tan(ref.FoVx / 2))
    & (np.abs(y_cam / np.maximum(depths, 1e-6))
       < math.tan(ref.FoVy / 2))
)

selected = depths[inside] if np.any(inside) else depths[positive]

# 화면에 보이는 Gaussian들의 대표 깊이
target_depth = float(np.median(selected))
target_depth *= args.radius_scale

# 기준 카메라가 바라보는 방향의 점
target = camera_pos + forward * target_depth

print("기준 카메라:", args.camera_idx)
print("기준 위치:", camera_pos)
print("추정 대상 중심:", target)
print("대상 거리:", target_depth)
print("Orbit 각도:", args.angle_deg)

background = torch.tensor(
    [1, 1, 1] if dataset.white_background else [0, 0, 0],
    dtype=torch.float32,
    device="cuda"
)

# 먼저 기준 카메라로 렌더링하여 방향 검증
with torch.no_grad():
    reference_image = render(
        ref, gaussians, pipeline, background,
        is_train=False
    )["render"]

torchvision.utils.save_image(
    reference_image,
    str(out / "reference.png")
)

# -angle/2 ~ +angle/2
u = np.linspace(0, 1, args.frames)
smooth = 3 * u**2 - 2 * u**3
angles = (smooth - 0.5) * math.radians(args.angle_deg)

orbit_poses = []

for i, angle in enumerate(tqdm(angles, desc="Orbit")):

    # 기존 카메라의 Up 축을 기준으로 회전
    rot = Rotation.from_rotvec(up_axis * angle)
    R_delta = rot.as_matrix()

    # 중심점을 기준으로 카메라 위치 회전
    new_pos = target + R_delta @ (camera_pos - target)

    # 기존 카메라 방향도 동일하게 회전
    new_rotation = R_delta @ c2w_ref[:3, :3]

    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = new_rotation
    c2w[:3, 3] = new_pos

    new_w2c = np.linalg.inv(c2w)

    orbit_poses.append(c2w.copy())

    camera = PseudoCamera(
        R=new_w2c[:3, :3].T.copy(),
        T=new_w2c[:3, 3].copy(),
        FoVx=ref.FoVx,
        FoVy=ref.FoVy,
        width=ref.image_width,
        height=ref.image_height
    )

    with torch.no_grad():
        image = render(
            camera,
            gaussians,
            pipeline,
            background,
            is_train=False
        )["render"]

    torchvision.utils.save_image(
        image,
        str(frames_dir / f"{i:05d}.png")
    )


np.savez(
    out / "camera_path.npz",
    poses=np.stack(orbit_poses),
    fovx=float(ref.FoVx),
    fovy=float(ref.FoVy),
    width=int(ref.image_width),
    height=int(ref.image_height),
)

print("카메라 경로 저장:", out / "camera_path.npz")

print("완료:", frames_dir)
print("기준 카메라 이미지:", out / "reference.png")
