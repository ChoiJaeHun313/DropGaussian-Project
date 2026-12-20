#!/usr/bin/env python3
"""Create scale-aware DropGaussian variants from an existing verified Random renderer."""
from pathlib import Path
import re

root = Path(__file__).resolve().parent.parent
source = root / 'experiments' / 'variants' / 'random.py'
out_dir = root / 'experiments' / 'variants'
if not source.is_file():
    raise SystemExit(f'Random 기준 렌더러가 없습니다: {source}')
s = source.read_text(encoding='utf-8')
pattern = r'(?ms)^    # DropGaussian\s*\n.*?(?=^    # Rasterize visible Gaussians)'
found = re.search(pattern, s)
if not found:
    raise SystemExit('DropGaussian 코드 위치를 찾지 못했습니다. random.py의 렌더러 구조를 확인하세요.')
block = found.group()
if 'if is_train:' not in block or 'opacity = opacity * compensation' not in block:
    raise SystemExit('기준 코드가 예상한 Random DropGaussian 형태가 아닙니다. 파일을 덮어쓰지 않습니다.')

template = '''    # Scale-aware DropGaussian: {label}
    if is_train:
        if iteration is None:
            raise ValueError("Scale-aware Dropout requires iteration during training")
        # Preserve DropGaussian's original linear schedule.
        base_rate = 0.2 * (iteration / 10000.0)
        lam = 0.5  # lambda in [0, 0.5] keeps probabilities valid for base_rate <= 0.2

        with torch.no_grad():
            # Log-geometric mean of the three positive axis scales.
            log_scale = torch.log(pc.get_scaling.detach().clamp_min(1e-8)).mean(dim=1)
            centered = log_scale - log_scale.mean()
            standardized = centered / centered.std(unbiased=False).clamp_min(1e-6)
            score = torch.tanh(standardized)  # bounded in [-1, 1]
            score = {direction}score
            score = score - score.mean()  # mean dropout rate remains base_rate
            drop_prob = (base_rate * (1.0 + lam * score)).clamp(0.0, 0.999)
            keep = (torch.rand_like(drop_prob) >= drop_prob).to(opacity.dtype)
            compensation = keep / (1.0 - drop_prob)
        opacity = opacity * compensation[:, None]
'''

for label, direction, name in [
    ('Large-first', '', 'scale_large.py'),
    ('Small-first', '-', 'scale_small.py'),
]:
    replacement = template.format(label=label, direction=direction)
    result = re.sub(pattern, lambda _: replacement, s, count=1)
    compile(result, name, 'exec')
    target = out_dir / name
    target.write_text(result, encoding='utf-8')
    print('생성:', target)
print('완료. random.py는 변경하지 않았습니다.')
