from pathlib import Path

root = Path("experiments/variants")
source = root / "group_large.py"

if not source.exists():
    raise FileNotFoundError(f"파일이 없습니다: {source}")

original = source.read_text()

start_marker = "    # Spatial Group Dropout"
end_marker = "    # Rasterize visible Gaussians"

if original.count(start_marker) != 1:
    raise RuntimeError(
        "Spatial Group Dropout 블록을 찾지 못했습니다."
    )

if original.count(end_marker) != 1:
    raise RuntimeError(
        "Rasterize 블록을 찾지 못했습니다."
    )

start = original.index(start_marker)
end = original.index(end_marker, start)

def make_block(group_ratio):
    return f'''    # Hybrid Random + Spatial Group Dropout
    # Group selection probability: {group_ratio}
    # Voxel size: 0.20

    if is_train:
        with torch.no_grad():
            drop_rate = min(
                0.2 * (iteration / 10000),
                0.999
            )

            xyz = pc.get_xyz.detach()

            # 매 iteration마다 제거 방식을 선택
            use_group = (
                torch.rand((), device=xyz.device)
                < {group_ratio}
            )

            if use_group:
                # Spatial Group Dropout
                voxel = torch.floor(
                    xyz / 0.20
                ).to(torch.int64)

                _, group_ids = torch.unique(
                    voxel,
                    dim=0,
                    return_inverse=True
                )

                num_groups = (
                    int(group_ids.max().item()) + 1
                )

                group_keep = (
                    torch.rand(
                        num_groups,
                        device=xyz.device
                    ) >= drop_rate
                )

                keep = group_keep[group_ids]

            else:
                # 기존 Random Dropout
                keep = (
                    torch.rand(
                        xyz.shape[0],
                        device=xyz.device
                    ) >= drop_rate
                )

            compensation = (
                keep.to(opacity.dtype)
                / (1.0 - drop_rate)
            )

        opacity = opacity * compensation[:, None]

'''

variants = {
    "hybrid25": 0.25,
    "hybrid50": 0.50,
    "hybrid75": 0.75,
}

for name, ratio in variants.items():
    modified = (
        original[:start]
        + make_block(ratio)
        + original[end:]
    )

    compile(modified, f"{name}.py", "exec")

    output = root / f"{name}.py"
    output.write_text(modified)

    print("생성 완료:", output)

print("Hybrid Dropout 코드 생성 완료")
