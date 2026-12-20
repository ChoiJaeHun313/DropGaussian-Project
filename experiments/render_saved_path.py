import os
import sys
import argparse
from pathlib import Path

import numpy as np
import torch
import torchvision
from tqdm import tqdm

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

# cfg_args 병합 시 인자가 누락되지 않도록 기본값 지정
parser.add_argument("--camera_path", type=str, default="")
parser.add_argument("--out", type=str, default="")

args = get_combined_args(parser)

dataset = model_args.extract(args)
pipeline = pipe_args.extract(args)

if not args.camera_path:
    raise ValueError("--camera_path를 입력해야 합니다.")

if not args.out:
    raise ValueError("--out을 입력해야 합니다.")

out = Path(args.out)
frames_dir = out / "frames"
frames_dir.mkdir(parents=True, exist_ok=True)

# 저장한 공통 카메라 경로 불러오기
with np.load(args.camera_path) as data:
    poses = data["poses"].copy()
    fovx = float(data["fovx"])
    fovy = float(data["fovy"])
    width = int(data["width"])
    height = int(data["height"])

if poses.ndim != 3 or poses.shape[1:] != (4, 4):
    raise ValueError("카메라 경로의 행렬 형식이 잘못됐습니다.")

print("공통 카메라 프레임 수:", len(poses))

# 학습된 Gaussian 모델 불러오기
gaussians = GaussianModel(dataset.sh_degree)

scene = Scene(
    dataset,
    gaussians,
    load_iteration=args.iteration,
    shuffle=False,
)

background = torch.tensor(
    [1, 1, 1] if dataset.white_background else [0, 0, 0],
    dtype=torch.float32,
    device="cuda",
)

# 저장한 카메라 행렬을 그대로 사용
for i, c2w in enumerate(
    tqdm(poses, desc="Rendering saved path")
):
    w2c = np.linalg.inv(c2w)

    camera = PseudoCamera(
        R=w2c[:3, :3].T.copy(),
        T=w2c[:3, 3].copy(),
        FoVx=fovx,
        FoVy=fovy,
        width=width,
        height=height,
    )

    with torch.no_grad():
        result = render(
            camera,
            gaussians,
            pipeline,
            background,
            is_train=False,
        )
        image = result["render"]

    torchvision.utils.save_image(
        image,
        str(frames_dir / f"{i:05d}.png")
    )

print("렌더링 완료:", frames_dir)
