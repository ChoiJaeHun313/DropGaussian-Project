import csv
import sys
import runpy
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scene.gaussian_model import GaussianModel

# 모델 저장 경로 확인
model_path = None

for i, arg in enumerate(sys.argv[:-1]):
    if arg in ("-m", "--model_path"):
        model_path = Path(sys.argv[i + 1])
        break

if model_path is None:
    raise SystemExit("-m 옵션을 지정해주세요.")

model_path.mkdir(parents=True, exist_ok=True)

log_path = model_path / "training_trace.csv"

fields = [
    "iteration",
    "event",
    "before",
    "after",
    "net_change",
    "max_scale_median",
    "opacity_mean",
    "grad_mean"
]

if log_path.exists():
    raise SystemExit(f"로그가 이미 존재합니다: {log_path}")

with log_path.open("w", newline="") as f:
    csv.writer(f).writerow(fields)

stack = []


def get_iteration():
    frame = sys._getframe()

    while frame:
        if frame.f_code.co_name == "training":
            return frame.f_locals.get("iteration", 0)
        frame = frame.f_back

    return 0


def count_points(model):
    return int(model.get_xyz.shape[0])


@torch.no_grad()
def get_stats(model):
    if count_points(model) == 0:
        return "", ""

    scale = model.get_scaling
    opacity = model.get_opacity

    return (
        scale.max(dim=1).values.median().item(),
        opacity.mean().item()
    )


@torch.no_grad()
def get_gradient(model):
    accum = model.xyz_gradient_accum
    denom = model.denom

    if accum.numel() == 0:
        return ""

    grad = accum / denom.clamp_min(1)
    grad = torch.nan_to_num(grad)

    return grad.mean().item()


def wrap_method(name):
    original = getattr(GaussianModel, name)

    def wrapped(self, *args, **kwargs):
        iteration = get_iteration()
        before = count_points(self)
        event = name
        grad = ""

        if name == "prune_points":
            if "densify_and_split" in stack:
                event = "split_parent_prune"
            elif "densify_and_prune" in stack:
                event = "final_prune"
            else:
                event = "other_prune"

        if name == "densify_and_prune":
            grad = get_gradient(self)

        stack.append(name)

        try:
            result = original(self, *args, **kwargs)
        finally:
            stack.pop()

        after = count_points(self)

        scale, opacity = "", ""

        if name in (
            "densify_and_prune",
            "create_from_pcd",
            "save_ply"
        ):
            scale, opacity = get_stats(self)

        with log_path.open("a", newline="") as f:
            csv.writer(f).writerow([
                iteration,
                event,
                before,
                after,
                after - before,
                scale,
                opacity,
                grad
            ])

        return result

    setattr(GaussianModel, name, wrapped)


methods = [
    "create_from_pcd",
    "densify_and_clone",
    "densify_and_split",
    "densify_and_prune",
    "prune_points",
    "save_ply"
]

for method in methods:
    if not hasattr(GaussianModel, method):
        raise SystemExit(f"함수를 찾지 못했습니다: {method}")

    wrap_method(method)

sys.argv[0] = str(ROOT / "train.py")

runpy.run_path(
    str(ROOT / "train.py"),
    run_name="__main__"
)
