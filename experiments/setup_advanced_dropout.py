from pathlib import Path
import re

root = Path("experiments/variants")

group_source = root / "group_large.py"
random_source = root / "random.py"

original = group_source.read_text()
random_code = random_source.read_text()

start_marker = "    # Spatial Group Dropout"
end_marker = "    # Rasterize visible Gaussians"

if original.count(start_marker) != 1:
    raise RuntimeError("Group Dropout block not found")

start = original.index(start_marker)
end = original.index(end_marker, start)


# ==============================
# Balanced Spatial Dropout
# ==============================

def balanced_block(voxel_size):
    return f'''    # Balanced Spatial Dropout
    if is_train:
        with torch.no_grad():

            drop_rate = 0.2 * (iteration / 10000)

            xyz = pc.get_xyz.detach()
            n = xyz.shape[0]

            voxel = torch.floor(
                xyz / {voxel_size}
            ).to(torch.int64)

            _, groups, counts = torch.unique(
                voxel,
                dim=0,
                return_inverse=True,
                return_counts=True
            )

            groups = groups.reshape(-1)

            # Voxel별 목표 제거 개수
            expected = counts.float() * drop_rate
            base = torch.floor(expected)
            fraction = expected - base

            # 확률적 반올림
            quotas = (
                base.long()
                + (
                    torch.rand_like(fraction)
                    < fraction
                ).long()
            )

            # 각 그룹 내부의 순서를 무작위로 섞음
            perm = torch.randperm(
                n, device=xyz.device
            )

            order = perm[
                torch.argsort(
                    groups[perm],
                    stable=True
                )
            ]

            sorted_groups = groups[order]

            starts = counts.cumsum(0) - counts

            ranks = (
                torch.arange(n, device=xyz.device)
                - starts[sorted_groups]
            )

            # 그룹마다 quotas 개수만큼 제거
            keep = torch.ones(
                n,
                dtype=torch.bool,
                device=xyz.device
            )

            keep[order] = (
                ranks >= quotas[sorted_groups]
            )

            compensation = (
                keep.to(opacity.dtype)
                / (1.0 - drop_rate)
            )

        opacity = opacity * compensation[:, None]

'''


# ==============================
# Soft Dropout
# ==============================

def soft_block(q):
    return f'''    # Soft Dropout
    if is_train:
        with torch.no_grad():

            drop_rate = 0.2 * (iteration / 10000)

            dropped = (
                torch.rand(
                    opacity.shape[0],
                    device=opacity.device
                ) < drop_rate
            )

            # 선택된 Gaussian의 일부 기여도 유지
            mask = torch.ones(
                opacity.shape[0],
                dtype=opacity.dtype,
                device=opacity.device
            )

            mask[dropped] = {q}

            # Opacity 기대값 보정
            compensation = (
                mask
                / (1.0 - drop_rate * (1.0 - {q}))
            )

        opacity = opacity * compensation[:, None]

'''


variants = {}

for name, size in [
    ("balanced010", 0.10),
    ("balanced020", 0.20),
]:
    variants[name] = (
        original[:start]
        + balanced_block(size)
        + original[end:]
    )

for name, q in [
    ("soft010", 0.10),
    ("soft025", 0.25),
    ("soft050", 0.50),
]:
    variants[name] = (
        original[:start]
        + soft_block(q)
        + original[end:]
    )


# ==============================
# Random Dropout Rate Tuning
# ==============================

for name, rate in [
    ("rate015", 0.15),
    ("rate025", 0.25),
]:
    modified, count = re.subn(
        r"(?m)^([ \t]*drop_rate\s*=\s*)0\.2(?=\s*\*)",
        lambda m: m.group(1) + str(rate),
        random_code
    )

    if count != 1:
        raise RuntimeError(
            "Random dropout rate not found"
        )

    variants[name] = modified


# 문법 검사 후 파일 생성
for name, code in variants.items():
    compile(code, f"{name}.py", "exec")

for name, code in variants.items():
    path = root / f"{name}.py"
    path.write_text(code)
    print("Created:", path)

print("All advanced dropout variants created.")
