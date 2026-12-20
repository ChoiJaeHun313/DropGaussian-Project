#!/usr/bin/env bash
set -Eeuo pipefail
cd "$HOME/projects/DropGaussian_release"
RENDERER="gaussian_renderer/__init__.py"
BACKUP="$(mktemp /tmp/dropgaussian_renderer.XXXXXX.py)"
cp "$RENDERER" "$BACKUP"
restore() { cp "$BACKUP" "$RENDERER"; rm -f "$BACKUP"; }
trap restore EXIT

for variant in scale_large scale_small; do
  cp "experiments/variants/${variant}.py" "$RENDERER"
  OUT="./output/scale_compare/fern_${variant}_10000"
  echo "=== Training $variant => $OUT ==="
  python train.py \
    -s ./dataset/nerf_llff_data/fern \
    -m "$OUT" \
    --eval -r 8 --n_views 3 \
    --iterations 10000 \
    --save_iterations 10000 \
    --test_iterations 10000
  echo "=== Rendering $variant ==="
  python render.py -m "$OUT" --iteration 10000 --skip_train
  echo "=== Finished $variant ==="
done
