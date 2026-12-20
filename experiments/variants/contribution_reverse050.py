#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import math
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh


@torch.no_grad()
def contribution_score(camera, pc, scaling_modifier=1.0):

    xyz = pc.get_xyz.detach()
    opacity = pc.get_opacity.detach().reshape(-1)

    scale = (
        pc.get_scaling.detach().max(dim=1).values
        * scaling_modifier
    )

    # World 좌표를 카메라 좌표로 변환
    matrix = camera.world_view_transform

    camera_xyz = (
        xyz @ matrix[:3, :3]
        + matrix[3, :3]
    )

    depth = camera_xyz[:, 2]

    near = max(float(camera.znear), 1e-6)

    safe_depth = depth.clamp_min(near)

    tanx = math.tan(camera.FoVx * 0.5)
    tany = math.tan(camera.FoVy * 0.5)

    fx = camera.image_width / (2 * tanx)
    fy = camera.image_height / (2 * tany)

    focal = max(fx, fy)

    # 화면 투영 반경 근사
    radius = 3.0 * focal * scale / safe_depth

    max_radius = math.hypot(
        camera.image_width,
        camera.image_height
    )

    radius = radius.clamp_max(max_radius)

    score = opacity * radius.square()

    # 화면에 투영될 가능성이 있는 Gaussian 선별
    eligible = (
        (depth > near)
        & (
            camera_xyz[:, 0].abs()
            <= safe_depth * tanx + 3 * scale
        )
        & (
            camera_xyz[:, 1].abs()
            <= safe_depth * tany + 3 * scale
        )
        & torch.isfinite(score)
    )

    score = torch.where(
        eligible,
        score,
        torch.zeros_like(score)
    )

    return score, eligible


def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, \
           override_color = None, is_train=False, iteration=None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None

    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            shs = pc.get_features
    else:
        colors_precomp = override_color


    # Contribution-aware DropGaussian
    if is_train:

        drop_rate = 0.2 * (iteration / 10000)

        strength = -0.5

        with torch.no_grad():

            probabilities = torch.full(
                (opacity.shape[0],),
                drop_rate,
                dtype=torch.float32,
                device=opacity.device
            )

            if strength != 0:

                score, eligible = contribution_score(
                    viewpoint_camera,
                    pc,
                    scaling_modifier
                )

                ids = eligible.nonzero(
                    as_tuple=True
                )[0]

                if ids.numel() > 1:

                    order = torch.argsort(score[ids])

                    ranks = torch.linspace(
                        0.0,
                        1.0,
                        ids.numel(),
                        device=opacity.device
                    )

                    ranked_ids = ids[order]

                    probabilities[ranked_ids] = (
                        drop_rate * (
                            1
                            + strength * (1 - 2 * ranks)
                        )
                    )

            # Gaussian별 무작위 제거
            keep = (
                torch.rand_like(probabilities)
                >= probabilities
            ).float()

            # 개별 Dropout 확률에 맞춰 보정
            compensation = (
                keep / (1 - probabilities)
            )

            if iteration in (
                1, 1000, 3000,
                6000, 10000
            ):
                print(
                    f"[Contribution] "
                    f"iter={iteration} "
                    f"p_mean={probabilities.mean().item():.4f} "
                    f"p_min={probabilities.min().item():.4f} "
                    f"p_max={probabilities.max().item():.4f} "
                    f"actual_drop="
                    f"{(1-keep.mean()).item():.4f}"
                )

        opacity = opacity * compensation[:, None]

    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    rendered_image, radii = rasterizer(
        means3D = means3D,
        means2D = means2D,
        shs = shs,
        colors_precomp = colors_precomp,
        opacities = opacity,
        scales = scales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp)

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    rendered_image = rendered_image.clamp(0, 1)
    out = {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter" : (radii > 0).nonzero(),
        "radii": radii
        }
    
    return out
