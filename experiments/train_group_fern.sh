#!/usr/bin/env bash
set -Eeuo pipefail

cd "$HOME/projects/DropGaussian_release"

RENDERER="gaussian_renderer/__init__.py"
BACKUP="$(mktemp /tmp/dropgaussian_group.XXXXXX.py)"

cp "$RENDERER" "$BACKUP"

restore() {
    cp "$BACKUP" "$RENDERER"
    rm -f "$BACKUP"
}

trap restore EXIT

for VARIANT in \
    group_small \
    group_medium \
    group_large
do
    echo "================================="
    echo "Training $VARIANT"
    echo "================================="

    cp "experiments/variants/${VARIANT}.py" "$RENDERER"

    python -m py_compile "$RENDERER"

    OUT="./output/group_compare/fern_${VARIANT}_10000"

    if [ -e "$OUT" ]; then
        echo "이미 결과 폴더가 존재합니다: $OUT"
        echo "기존 결과 보호를 위해 중단합니다."
        exit 1
    fi

    python train.py \
        -s ./dataset/nerf_llff_data/fern \
        -m "$OUT" \
        --eval \
        -r 8 \
        --n_views 3 \
        --iterations 10000 \
        --save_iterations 10000 \
        --test_iterations 10000

    python render.py \
        -m "$OUT" \
        --iteration 10000 \
        --skip_train

    echo "=== Finished: $VARIANT ==="
done

echo "All Spatial Group experiments completed!"
