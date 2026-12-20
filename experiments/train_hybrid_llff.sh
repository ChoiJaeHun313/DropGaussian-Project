#!/usr/bin/env bash
set -Eeuo pipefail

cd "$HOME/projects/DropGaussian_release"

RENDERER="gaussian_renderer/__init__.py"

BACKUP="$(mktemp /tmp/dropgaussian_hybrid.XXXXXX.py)"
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

VARIANTS=(
    hybrid25 hybrid50 hybrid75
)

# 필요한 데이터와 렌더러 확인
for SCENE in "${SCENES[@]}"; do
    test -d "dataset/nerf_llff_data/$SCENE" || {
        echo "데이터셋 없음: $SCENE"
        exit 1
    }
done

for VARIANT in "${VARIANTS[@]}"; do
    test -f "experiments/variants/${VARIANT}.py" || {
        echo "렌더러 없음: $VARIANT"
        exit 1
    }
done

for VARIANT in "${VARIANTS[@]}"; do

    cp "experiments/variants/${VARIANT}.py" "$RENDERER"

    python -m py_compile "$RENDERER"

    for SCENE in "${SCENES[@]}"; do

        OUT="./output/hybrid_compare/${SCENE}_${VARIANT}_10000"
        MODEL="$OUT/point_cloud/iteration_10000/point_cloud.ply"
        METRICS="$OUT/metrics_10000.txt"

        echo "========================================"
        echo "Scene: $SCENE"
        echo "Variant: $VARIANT"
        echo "Output: $OUT"
        echo "========================================"

        if [ ! -s "$MODEL" ]; then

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
            echo "학습 완료 모델 발견: 학습 생략"
        fi

        if [ ! -s "$METRICS" ]; then

            python render.py \
                -m "$OUT" \
                --iteration 10000 \
                --skip_train

        else
            echo "기존 평가 결과 발견: 렌더링 생략"
        fi

        echo "완료: $SCENE / $VARIANT"

    done
done

echo "Hybrid LLFF 실험 완료!"
