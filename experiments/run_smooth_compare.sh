#!/usr/bin/env bash
set -Eeuo pipefail

cd "$HOME/projects/DropGaussian_release"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate DropGaussian

METHODS=(mid_smooth late_smooth)

if [ "$#" -gt 0 ]; then
    SCENES=("$@")
else
    SCENES=(
        fern flower fortress horns
        leaves orchids room trex
    )
fi

RENDERER="gaussian_renderer/__init__.py"

# 렌더러 원본 백업
BACKUP=$(mktemp)
cp "$RENDERER" "$BACKUP"

trap 'cp "$BACKUP" "$RENDERER"; rm -f "$BACKUP"' EXIT

# 입력 파일 확인
for method in "${METHODS[@]}"; do
    test -f "experiments/variants/${method}.py" || {
        echo "코드 없음: $method"
        exit 1
    }
done

for scene in "${SCENES[@]}"; do
    test -s \
    "dataset/nerf_llff_data/${scene}/3_views/dense/fused.ply" || {
        echo "데이터 없음: $scene"
        exit 1
    }
done

# 실험 시작
for method in "${METHODS[@]}"; do

    VARIANT="experiments/variants/${method}.py"

    cp "$VARIANT" "$RENDERER"
    python -m py_compile "$RENDERER"

    for scene in "${SCENES[@]}"; do

        OUT="output/smooth_compare/${scene}_${method}_10000"
        MODEL="$OUT/point_cloud/iteration_10000/point_cloud.ply"
        METRIC="$OUT/metrics_10000.txt"

        echo "======================================"
        echo "Scene: $scene / Method: $method"
        echo "======================================"

        if [ -s "$MODEL" ] && [ -s "$METRIC" ]; then
            echo "이미 완료된 실험: 건너뛰기"
            continue
        fi

        if [ ! -s "$MODEL" ]; then

            if [ -e "$OUT" ]; then
                echo "미완료 출력 폴더가 존재합니다: $OUT"
                echo "폴더 상태 확인 후 다시 실행하세요."
                exit 1
            fi

            mkdir -p "$OUT"
            cp "$VARIANT" "$OUT/renderer_used.py"

            python train.py \
                -s "./dataset/nerf_llff_data/$scene" \
                -m "$OUT" \
                --eval \
                -r 8 \
                --n_views 3 \
                --iterations 10000 \
                --save_iterations 10000 \
                --test_iterations 10000
        fi

        python render.py \
            -m "$OUT" \
            --iteration 10000 \
            --skip_train

        echo "===== 평가 결과 ====="
        cat "$METRIC"
    done
done

echo "Smooth Stage-wise 실험 완료!"
