from pathlib import Path

root = Path("experiments/variants")
source = root / "group_large.py"

original = source.read_text()

start_marker = "    # Spatial Group Dropout"
end_marker = "    # Rasterize visible Gaussians"

if original.count(start_marker) != 1:
    raise RuntimeError("Dropout block not found")

start = original.index(start_marker)
end = original.index(end_marker, start)


def occlusion_block(strength, group_ratio):

    return f'''    # Screen-space Occlusion-aware Dropout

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
                {group_ratio} >= 1.0
                or torch.rand((), device=device).item()
                   < {group_ratio}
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
                            * (1.0 + {strength} * score)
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

'''


variants = {
    "occ025": (0.25, 1.0),
    "occ050": (0.50, 1.0),
    "occ_hybrid25": (0.50, 0.25),
}

for name, (strength, ratio) in variants.items():

    modified = (
        original[:start]
        + occlusion_block(strength, ratio)
        + original[end:]
    )

    compile(modified, f"{name}.py", "exec")

    path = root / f"{name}.py"
    path.write_text(modified)

    print("Created:", path)

print("Occlusion-aware Dropout setup completed!")
