#!/usr/bin/env bash
set -Eeuo pipefail

cd "$HOME/projects/DropGaussian_release"

RENDERER="gaussian_renderer/__init__.py"

BACKUP="$(mktemp /tmp/dropgaussian_advanced.XXXXXX.py)"
cp "$RENDERER" "$BACKUP"

restore() {
    cp "$BACKUP" "$RENDERER"
    rm -f "$BACKUP"
}
trap restore EXIT

SCENES=(
    fern flower fortress horns
    leaves orchids room trex
)

# 장면을 직접 지정할 경우 해당 장면만 실행
if [ "$#" -gt 0 ]; then
    SCENES=("$@")
fi

read -r -a VARIANTS <<< "${METHODS:-balanced010 balanced020 soft010 soft025 soft050 rate015 rate025}"

# 데이터셋 및 렌더러 확인
for SCENE in "${SCENES[@]}"; do
    test -d "dataset/nerf_llff_data/$SCENE" || {
        echo "Dataset missing: $SCENE"
        exit 1
    }
done

for VARIANT in "${VARIANTS[@]}"; do
    test -f "experiments/variants/${VARIANT}.py" || {
        echo "Renderer missing: $VARIANT"
        exit 1
    }
done

for VARIANT in "${VARIANTS[@]}"; do

    cp "experiments/variants/${VARIANT}.py" "$RENDERER"
    python -m py_compile "$RENDERER"

    for SCENE in "${SCENES[@]}"; do

        OUT="./output/advanced_compare/${SCENE}_${VARIANT}_10000"

        MODEL="$OUT/point_cloud/iteration_10000/point_cloud.ply"
        METRICS="$OUT/metrics_10000.txt"

        echo "========================================"
        echo "Scene: $SCENE"
        echo "Variant: $VARIANT"
        echo "========================================"

        if [ ! -s "$MODEL" ]; then

            if [ -e "$OUT" ]; then
                echo "Incomplete output: $OUT"
                echo "Stopped to protect existing results."
                exit 1
            fi

            python train.py \
                -s "./dataset/nerf_llff_data/$SCENE" \
                -m "$OUT" \
                --eval \
                -r 8 \
                --n_views 3 \
                --iterations 10000 \
                --save_iterations 10000 \
                --test_iterations 10000

        else
            echo "Training already completed."
        fi

        if [ ! -s "$METRICS" ]; then

            python render.py \
                -m "$OUT" \
                --iteration 10000 \
                --skip_train

        else
            echo "Metrics already available."
        fi

        test -s "$METRICS"

        echo "Completed: $SCENE / $VARIANT"

    done
done

echo "All selected experiments completed!"
