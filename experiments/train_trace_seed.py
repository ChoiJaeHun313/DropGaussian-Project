import os
import sys
import json
import runpy
import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils import general_utils
from scene import Scene

seed = int(os.environ.get("DG_SEED", "0"))

# 모델 저장 경로 확인
model_path = None

for i, arg in enumerate(sys.argv[:-1]):
    if arg in ("-m", "--model_path"):
        model_path = Path(sys.argv[i + 1])
        break

if model_path is None:
    raise SystemExit("-m 옵션이 필요합니다.")

model_path.mkdir(parents=True, exist_ok=True)

# 기존 safe_state 함수 보관
original_safe_state = general_utils.safe_state

def seeded_safe_state(*args, **kwargs):

    result = original_safe_state(*args, **kwargs)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    (model_path / "seed_used.txt").write_text(
        str(seed)
    )

    print(f"EXPERIMENT SEED: {seed}")

    return result

general_utils.safe_state = seeded_safe_state

# 실제 학습 및 평가 카메라 기록
original_scene_init = Scene.__init__

def recorded_scene_init(self, *args, **kwargs):

    original_scene_init(self, *args, **kwargs)

    train_cameras = [
        c.image_name
        for c in self.getTrainCameras()
    ]

    test_cameras = [
        c.image_name
        for c in self.getTestCameras()
    ]

    info = {
        "seed": seed,
        "train_cameras": train_cameras,
        "test_cameras": test_cameras
    }

    (model_path / "camera_split.json").write_text(
        json.dumps(info, indent=2)
    )

Scene.__init__ = recorded_scene_init

runpy.run_path(
    str(ROOT / "experiments/train_trace.py"),
    run_name="__main__"
)
