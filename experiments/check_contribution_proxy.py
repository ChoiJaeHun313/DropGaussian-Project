import sys
from pathlib import Path
from argparse import ArgumentParser

import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scene import Scene
from scene.gaussian_model import GaussianModel
from arguments import (
    ModelParams,
    PipelineParams,
    get_combined_args
)
from utils.general_utils import safe_state

from experiments.variants.random import render
from experiments.variants.contribution025 import (
    contribution_score
)

@torch.no_grad()
def main():

    parser = ArgumentParser()

    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)

    parser.add_argument("--iteration", type=int, default=10000)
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

    background = torch.tensor(
        [1, 1, 1] if dataset.white_background
        else [0, 0, 0],
        dtype=torch.float32,
        device="cuda"
    )

    for camera in scene.getTrainCameras():

        pkg = render(
            camera, gaussians, pipe, background
        )

        radii = pkg["radii"].float().reshape(-1)

        opacity = gaussians.get_opacity.reshape(-1)

        exact = opacity * radii.square()

        estimated, eligible = contribution_score(
            camera, gaussians
        )

        visible = radii > 0

        valid = visible & eligible

        if valid.sum().item() < 2:
            print("Not enough visible Gaussians")
            continue

        corr = spearmanr(
            exact[valid].cpu().numpy(),
            estimated[valid].cpu().numpy()
        )[0]

        agreement = (
            valid.sum().item()
            / max(visible.sum().item(), 1)
        )

        print(
            f"Camera: {camera.image_name} | "
            f"Spearman: {corr:.4f} | "
            f"Visible coverage: {agreement*100:.2f}%"
        )

if __name__ == "__main__":
    main()
