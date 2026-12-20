from pathlib import Path
import re

root = Path("experiments/variants")
source = root / "random.py"

if not source.exists():
    raise FileNotFoundError(
        f"기준 렌더러가 없습니다: {source}"
    )

code = source.read_text()

# 기존 DropGaussian 블록을 찾는다.
pattern = (
    r"    # DropGaussian\s*\n"
    r".*?"
    r"(?=    # Rasterize visible Gaussians)"
)

matches = list(re.finditer(pattern, code, re.DOTALL))

if len(matches) != 1:
    raise RuntimeError(
        "Random 렌더러의 DropGaussian 블록을 "
        "정확히 찾지 못했습니다. 파일을 확인해야 합니다."
    )

def make_block(voxel_size):
    return f'''    # Spatial Group Dropout
    # Voxel size: {voxel_size}

    if is_train:
        with torch.no_grad():
            xyz = pc.get_xyz.detach()

            # Gaussian을 3차원 Voxel에 할당
            voxel = torch.floor(
                xyz / {voxel_size}
            ).to(torch.int64)

            # 동일 Voxel에 같은 그룹 ID 부여
            _, group_ids = torch.unique(
                voxel,
                dim=0,
                return_inverse=True
            )

            num_groups = int(
                group_ids.max().item()
            ) + 1

            drop_rate = min(
                0.2 * (iteration / 10000),
                0.999
            )

            # 그룹별 유지 여부 결정
            group_keep = (
                torch.rand(
                    num_groups,
                    device=xyz.device
                ) >= drop_rate
            )

            # 그룹 Mask를 개별 Gaussian에 적용
            keep = group_keep[group_ids]

            compensation = (
                keep.to(opacity.dtype)
                / (1.0 - drop_rate)
            )

        opacity = opacity * compensation[:, None]

'''

variants = {
    "group_small": 0.05,
    "group_medium": 0.10,
    "group_large": 0.20,
}

for name, size in variants.items():
    modified = re.sub(
        pattern,
        lambda _: make_block(size),
        code,
        count=1,
        flags=re.DOTALL
    )

    compile(modified, f"{name}.py", "exec")

    out = root / f"{name}.py"
    out.write_text(modified)

    print(f"생성 완료: {out}")

print("Spatial Group Dropout 준비 완료")
