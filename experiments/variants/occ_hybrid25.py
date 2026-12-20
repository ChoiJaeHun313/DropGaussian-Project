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

    # Screen-space Occlusion-aware Dropout

    if is_train:
        with torch.no_grad():

            drop_rate = 0.2 * (iteration / 10000)

            xyz = pc.get_xyz.detach()
            n = xyz.shape[0]
            device = xyz.device

            # 기본 Random Dropout 확률
            prob = torch.full(
                (n,),
                drop_rate,
                dtype=torch.float32,
                device=device
            )

            use_occlusion = (
                0.25 >= 1.0
                or torch.rand((), device=device).item()
                   < 0.25
            )

            if use_occlusion:

                view = viewpoint_camera.world_view_transform
                proj = viewpoint_camera.full_proj_transform

                # 카메라 좌표 및 깊이 계산
                camera_xyz = (
                    xyz @ view[:3, :3]
                    + view[3, :3]
                )

                depth = camera_xyz[:, 2]

                # 화면 좌표로 투영
                clip = (
                    xyz @ proj[:3, :]
                    + proj[3, :]
                )

                w = clip[:, 3]

                ndc = (
                    clip[:, :2]
                    / w.clamp_min(1e-6)[:, None]
                )

                # 카메라 앞쪽 및 화면 내부 Gaussian
                valid = (
                    (depth > 0.2)
                    & (w > 1e-6)
                    & torch.isfinite(ndc).all(dim=1)
                    & (ndc.abs() < 1.0).all(dim=1)
                )

                idx = torch.where(valid)[0]

                if idx.numel() > 1:

                    width = int(
                        viewpoint_camera.image_width
                    )
                    height = int(
                        viewpoint_camera.image_height
                    )

                    # NDC -> Pixel
                    px = (
                        (ndc[idx, 0] + 1.0)
                        * width / 2.0
                    )

                    py = (
                        (ndc[idx, 1] + 1.0)
                        * height / 2.0
                    )

                    # 16 x 16 screen-space Tile
                    tile_size = 16

                    tile_x = (
                        px / tile_size
                    ).floor().long()

                    tile_y = (
                        py / tile_size
                    ).floor().long()

                    num_tiles_x = (
                        width + tile_size - 1
                    ) // tile_size

                    tile_ids = (
                        tile_y * num_tiles_x + tile_x
                    )

                    _, groups, counts = torch.unique(
                        tile_ids,
                        return_inverse=True,
                        return_counts=True
                    )

                    # 깊이순 정렬
                    depth_order = torch.argsort(
                        depth[idx]
                    )

                    # Tile별 정렬, 깊이 순서 유지
                    order = depth_order[
                        torch.argsort(
                            groups[depth_order],
                            stable=True
                        )
                    ]

                    sorted_groups = groups[order]

                    starts = (
                        counts.cumsum(0) - counts
                    )

                    ranks = (
                        torch.arange(
                            idx.numel(),
                            device=device
                        )
                        - starts[sorted_groups]
                    )

                    group_sizes = counts[sorted_groups]

                    # 뒤에 있는 Gaussian 비율
                    behind = group_sizes - ranks - 1

                    scores = (
                        behind.float()
                        / (group_sizes - 1)
                          .clamp_min(1).float()
                    )

                    # 여러 Gaussian이 있는 Tile만 고려
                    eligible = group_sizes > 1

                    if eligible.any():

                        selected = idx[order[eligible]]

                        score = scores[eligible]

                        # 평균 Dropout 확률 보존
                        score = score - score.mean()

                        prob[selected] = (
                            drop_rate
                            * (1.0 + 0.5 * score)
                        )

            # 확률에 따른 Gaussian 제거
            keep = (
                torch.rand_like(prob) >= prob
            )

            # 개별 Opacity 기대값 보정
            compensation = (
                keep.to(opacity.dtype)
                / (1.0 - prob)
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
