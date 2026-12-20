#!/usr/bin/env bash
set -Eeuo pipefail

cd "$HOME/projects/DropGaussian_release"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate DropGaussian

SCENES=(
    fern flower fortress horns
    leaves orchids room trex
)

METHODS=(early late stage)

RENDERER="gaussian_renderer/__init__.py"

# 실행 시작 시 렌더러 보관
BACKUP=$(mktemp)
cp "$RENDERER" "$BACKUP"

# 정상 종료 또는 오류 발생 시 원본 복원
trap 'cp "$BACKUP" "$RENDERER"; rm -f "$BACKUP"' EXIT

# 사전 검증
for method in "${METHODS[@]}"; do
    test -f "experiments/variants/${method}.py" || {
        echo "실험 코드 없음: $method"
        exit 1
    }
done

for scene in "${SCENES[@]}"; do
    test -s \
    "dataset/nerf_llff_data/${scene}/3_views/dense/fused.ply" || {
        echo "3-view Point Cloud 없음: $scene"
        exit 1
    }
done

# 방법별 학습
for method in "${METHODS[@]}"; do

    VARIANT="experiments/variants/${method}.py"

    cp "$VARIANT" "$RENDERER"
    python -m py_compile "$RENDERER"

    for scene in "${SCENES[@]}"; do

        OUT="output/stage_compare/${scene}_${method}_10000"

        MODEL="$OUT/point_cloud/iteration_10000/point_cloud.ply"
        METRIC="$OUT/metrics_10000.txt"

        echo "======================================"
        echo "Scene  : $scene"
        echo "Method : $method"
        echo "======================================"

        # 평가까지 완료했다면 건너뛰기
        if [ -s "$MODEL" ] && [ -s "$METRIC" ]; then
            echo "이미 완료됨: 건너뛰기"
            continue
        fi

        # 모델 학습
        if [ ! -s "$MODEL" ]; then

            if [ -e "$OUT" ]; then
                echo "미완료 출력 폴더 발견: $OUT"
                echo "기존 파일을 확인한 뒤 재실행하세요."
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

        # 학습 모델의 렌더링 및 평가
        python render.py \
            -m "$OUT" \
            --iteration 10000 \
            --skip_train

        echo "===== 결과 ====="
        cat "$METRIC"

    done
done

echo "전체 Stage-wise 실험 완료!"
