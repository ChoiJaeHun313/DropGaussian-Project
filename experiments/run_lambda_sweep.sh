#!/usr/bin/env bash
set -Eeuo pipefail

cd "$HOME/projects/DropGaussian_release"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate DropGaussian

SCENES=(
    fern flower fortress horns
    leaves orchids room trex
)

METHODS=(protect025 protect100)

# 기존 렌더러 백업 및 종료 시 자동 복원
BACKUP=$(mktemp)
cp gaussian_renderer/__init__.py "$BACKUP"

trap 'cp "$BACKUP" gaussian_renderer/__init__.py; rm -f "$BACKUP"' EXIT

# 데이터 및 코드 확인
for scene in "${SCENES[@]}"; do
    DATA="dataset/nerf_llff_data/$scene/3_views/dense/fused.ply"

    if [ ! -s "$DATA" ]; then
        echo "데이터 없음: $DATA"
        exit 1
    fi
done

for method in "${METHODS[@]}"; do
    if [ ! -f "experiments/variants/$method.py" ]; then
        echo "코드 없음: $method"
        exit 1
    fi
done

# 학습 및 평가
for method in "${METHODS[@]}"; do

    VARIANT="experiments/variants/$method.py"

    cp "$VARIANT" gaussian_renderer/__init__.py
    python -m py_compile gaussian_renderer/__init__.py

    for scene in "${SCENES[@]}"; do

        OUT="output/llff_lambda/${scene}_${method}_10000"
        MODEL="$OUT/point_cloud/iteration_10000/point_cloud.ply"
        METRIC="$OUT/metrics_10000.txt"

        echo "================================="
        echo "Scene: $scene"
        echo "Method: $method"
        echo "================================="

        # 이미 학습과 평가가 완료된 경우 건너뛰기
        if [ -s "$MODEL" ] && [ -s "$METRIC" ]; then
            echo "이미 완료된 실험입니다."
            continue
        fi

        # 학습 모델이 없을 때만 학습
        if [ ! -s "$MODEL" ]; then

            if [ -e "$OUT" ]; then
                echo "미완료 출력 폴더가 존재합니다: $OUT"
                echo "상태 확인 후 다시 실행하세요."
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

        # 모델이 저장됐다면 렌더링 및 평가
        python render.py \
            -m "$OUT" \
            --iteration 10000 \
            --skip_train

        echo "===== 결과 ====="
        cat "$METRIC"

    done
done

echo "전체 Lambda 실험 완료!"
