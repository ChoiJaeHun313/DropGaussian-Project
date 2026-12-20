import os
import sys
import argparse
import numpy as np
import torch
import torchvision

from pathlib import Path
from scipy.spatial.transform import Rotation, Slerp
from tqdm import tqdm

# 프로젝트 루트에서 실행할 수 있도록 경로 설정
sys.path.insert(0, os.getcwd())

from scene import Scene
from scene.cameras import PseudoCamera
from gaussian_renderer import render, GaussianModel
from arguments import (
    ModelParams,
    PipelineParams,
    get_combined_args,
)

parser = argparse.ArgumentParser()
model_args = ModelParams(parser, sentinel=True)
pipe_args = PipelineParams(parser)

parser.add_argument("--iteration", type=int, default=10000)
parser.add_argument("--frames", type=int, default=120)
parser.add_argument("--fps", type=int, default=24)
parser.add_argument("--out", type=str, default=None)

args = get_combined_args(parser)

dataset = model_args.extract(args)
pipeline = pipe_args.extract(args)

if args.frames < 2:
    raise ValueError("--frames는 2 이상이어야 합니다.")

if args.fps < 1:
    raise ValueError("--fps는 1 이상이어야 합니다.")

model_path = Path(dataset.model_path)
out = Path(args.out) if args.out else model_path / "flythrough"
frames_dir = out / "frames"
frames_dir.mkdir(parents=True, exist_ok=True)

# 모델 불러오기
gaussians = GaussianModel(dataset.sh_degree)

scene = Scene(
    dataset,
    gaussians,
    load_iteration=args.iteration,
    shuffle=False,
)

# 사용 가능한 기존 카메라 포즈 사용
cameras = scene.getTrainCameras() + scene.getTestCameras()
cameras = sorted(cameras, key=lambda c: c.image_name)

if len(cameras) < 2:
    raise RuntimeError("카메라가 최소 2개 필요합니다.")

print(f"사용 카메라 수: {len(cameras)}")

# 카메라의 World-to-Camera를 Camera-to-World로 변환
poses = []
for cam in cameras:
    w2c = cam.world_view_transform.detach().cpu().numpy().T
    c2w = np.linalg.inv(w2c)
    poses.append(c2w)


# ============================================
# 부드러운 이동을 위한 카메라 2개 선택
# ============================================

from itertools import combinations

candidates = []

for a, b in combinations(range(len(poses)), 2):

    pos_a = poses[a][:3, 3]
    pos_b = poses[b][:3, 3]

    distance = np.linalg.norm(pos_a - pos_b)

    rot_a = Rotation.from_matrix(poses[a][:3, :3])
    rot_b = Rotation.from_matrix(poses[b][:3, :3])

    angle = (rot_a.inv() * rot_b).magnitude()

    if distance > 1e-5:
        candidates.append((distance, angle, a, b))

if not candidates:
    raise RuntimeError("서로 다른 카메라 위치가 없습니다.")

# 너무 짧은 이동을 피하기 위해 거리 중앙값을 기준으로 선택
distances = [x[0] for x in candidates]
target_distance = np.median(distances)

# 두 카메라의 회전 차이가 너무 큰 경로는 우선 제외
stable = [
    x for x in candidates
    if x[1] < np.deg2rad(25)
]

if not stable:
    stable = candidates

best = min(
    stable,
    key=lambda x: abs(x[0] - target_distance)
)

distance, angle, a, b = best

poses = [poses[a], poses[b]]

print("선택한 카메라:", a, b)
print(f"카메라 이동 거리: {distance:.4f}")
print(f"회전 차이: {np.rad2deg(angle):.2f}도")


# 연속 회전 보간 준비
rotations = Rotation.from_matrix(
    np.array([p[:3, :3] for p in poses])
)

keys = np.arange(len(poses), dtype=float)
slerp = Slerp(keys, rotations)

# 기존 카메라와 동일한 해상도 및 FOV 사용
reference = cameras[0]
width = reference.image_width
height = reference.image_height

background_color = (
    [1, 1, 1] if dataset.white_background else [0, 0, 0]
)

background = torch.tensor(
    background_color,
    dtype=torch.float32,
    device="cuda",
)


# Smoothstep: 부드러운 출발과 정지
u = np.linspace(0.0, 1.0, args.frames)

frame_times = 3 * u**2 - 2 * u**3

# 카메라 경로를 따라 프레임 렌더링
for i, t in enumerate(
    tqdm(
        frame_times,
        desc="Rendering flythrough"
    )
):
    idx = min(int(np.floor(t)), len(poses) - 2)
    alpha = float(t - idx)

    # 카메라 위치 선형 보간
    position = (
        (1 - alpha) * poses[idx][:3, 3]
        + alpha * poses[idx + 1][:3, 3]
    )

    # 회전은 Slerp로 부드럽게 보간
    rotation = slerp([float(t)]).as_matrix()[0]

    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = rotation
    c2w[:3, 3] = position

    w2c = np.linalg.inv(c2w)

    # PseudoCamera는 R을 transpose 관례로 받음
    camera = PseudoCamera(
        R=w2c[:3, :3].T.copy(),
        T=w2c[:3, 3].copy(),
        FoVx=reference.FoVx,
        FoVy=reference.FoVy,
        width=width,
        height=height,
    )

    with torch.no_grad():
        image = render(
            camera,
            gaussians,
            pipeline,
            background,
            is_train=False,
        )["render"]

    torchvision.utils.save_image(
        image,
        str(frames_dir / f"{i:05d}.png")
    )

    del camera, image

print(f"프레임 저장 완료: {frames_dir}")
print(
    f"영상 생성 명령:\n"
    f'ffmpeg -y -framerate {args.fps} '
    f'-i "{frames_dir}/%05d.png" '
    f'-c:v libx264 -pix_fmt yuv420p '
    f'"{out}/flythrough.mp4"'
)
