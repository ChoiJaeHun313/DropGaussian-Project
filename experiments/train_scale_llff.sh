#!/usr/bin/env bash
set -Eeuo pipefail

cd "$HOME/projects/DropGaussian_release"

RENDERER="gaussian_renderer/__init__.py"
BACKUP="$(mktemp /tmp/dropgaussian_renderer.XXXXXX.py)"

cp "$RENDERER" "$BACKUP"

restore() {
    cp "$BACKUP" "$RENDERER"
    rm -f "$BACKUP"
}

trap restore EXIT

SCENES=(
    flower
    fortress
    horns
    leaves
    orchids
    room
    trex
)

VARIANTS=(
    scale_large
    scale_small
)

# 실험에 필요한 파일 확인
for VARIANT in "${VARIANTS[@]}"; do
    test -f "experiments/variants/${VARIANT}.py" || {
        echo "렌더러가 없습니다: $VARIANT"
        exit 1
    }
done

for SCENE in "${SCENES[@]}"; do
    test -d "dataset/nerf_llff_data/${SCENE}" || {
        echo "데이터셋이 없습니다: $SCENE"
        exit 1
    }
done

for VARIANT in "${VARIANTS[@]}"; do

    cp "experiments/variants/${VARIANT}.py" "$RENDERER"

    python -m py_compile "$RENDERER"

    for SCENE in "${SCENES[@]}"; do

        OUT="./output/scale_compare/${SCENE}_${VARIANT}_10000"

        echo "======================================"
        echo "Scene: $SCENE"
        echo "Variant: $VARIANT"
        echo "Output: $OUT"
        echo "======================================"

        # 학습된 모델이 존재하면 재학습하지 않음
        MODEL_FILE="$OUT/point_cloud/iteration_10000/point_cloud.ply"

        if [ ! -s "$MODEL_FILE" ]; then
            if [ -e "$OUT" ]; then
                echo "미완료 출력 폴더 발견: $OUT"
                echo "기존 결과 보호를 위해 중단합니다."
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
            echo "기존 학습 모델 사용"
        fi

        echo "=== Rendering ==="

        python render.py \
            -m "$OUT" \
            --iteration 10000 \
            --skip_train

        echo "=== Finished: $SCENE / $VARIANT ==="

    done
done

echo "LLFF Scale-aware experiments completed!"
