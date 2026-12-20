from pathlib import Path

ROOT = Path("experiments/variants")
BASE = ROOT / "random.py"

source = BASE.read_text()

helper = '''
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

'''

block = '''
    # Contribution-aware DropGaussian
    if is_train:

        drop_rate = 0.2 * (iteration / 10000)

        strength = STRENGTH_VALUE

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

'''

variants = {
    "contribution000": 0.0,
    "contribution025": 0.25,
    "contribution050": 0.50,
    "contribution_reverse050": -0.50
}

render_anchor = "def render("
start_anchor = "    # DropGaussian"
end_anchor = "    # Rasterize visible Gaussians"

if render_anchor not in source:
    raise RuntimeError("render 함수 위치를 찾지 못했습니다.")

if start_anchor not in source or end_anchor not in source:
    raise RuntimeError("DropGaussian 코드 위치를 찾지 못했습니다.")

for name, strength in variants.items():

    text = source.replace(
        render_anchor,
        helper + "\n" + render_anchor,
        1
    )

    start = text.index(start_anchor)
    end = text.index(end_anchor)

    replacement = block.replace(
        "STRENGTH_VALUE",
        str(strength)
    )

    text = (
        text[:start]
        + replacement
        + text[end:]
    )

    path = ROOT / f"{name}.py"

    path.write_text(text)

    print(f"Created: {path}")

