#!/usr/bin/env bash
set -Eeuo pipefail

cd "$HOME/projects/DropGaussian_release"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate DropGaussian

SCENES=(horns leaves orchids trex)
METHODS=(random protect reverse)

# 실행 전 코드 보관 및 종료 시 복원
BACKUP=$(mktemp)
cp gaussian_renderer/__init__.py "$BACKUP"
trap 'cp "$BACKUP" gaussian_renderer/__init__.py; rm -f "$BACKUP"' EXIT

# 데이터와 실험 코드 존재 확인
for method in "${METHODS[@]}"; do
    test -f "experiments/variants/$method.py" || {
        echo "실험 코드 없음: $method"
        exit 1
    }
done

for scene in "${SCENES[@]}"; do
    test -s "dataset/nerf_llff_data/$scene/3_views/dense/fused.ply" || {
        echo "3-view Point Cloud 없음: $scene"
        exit 1
    }
done

# 모든 실험 실행
for scene in "${SCENES[@]}"; do
    for method in "${METHODS[@]}"; do

        echo "======================================"
        echo "Scene: $scene / Method: $method"
        echo "======================================"

        VARIANT="experiments/variants/$method.py"
        OUT="output/llff3_compare/${scene}_${method}_10000"
        MODEL="$OUT/point_cloud/iteration_10000/point_cloud.ply"
        METRIC="$OUT/metrics_10000.txt"

        # 이미 평가까지 완료했다면 생략
        if [ -f "$MODEL" ] && [ -f "$METRIC" ]; then
            echo "이미 완료됨: 건너뛰기"
            continue
        fi

        # 학습 모델이 없다면 새로 학습
        if [ ! -f "$MODEL" ]; then

            # 미완료 폴더를 덮어쓰지 않도록 보호
            if [ -e "$OUT" ]; then
                echo "미완료 출력 폴더 확인 필요: $OUT"
                exit 1
            fi

            cp "$VARIANT" gaussian_renderer/__init__.py
            python -m py_compile gaussian_renderer/__init__.py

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

        # 학습된 모델 렌더링 및 평가
        python render.py \
            -m "$OUT" \
            --iteration 10000 \
            --skip_train

        echo "===== $scene / $method 결과 ====="
        cat "$METRIC"

    done
done

echo "남은 LLFF 장면 실험 완료!"
