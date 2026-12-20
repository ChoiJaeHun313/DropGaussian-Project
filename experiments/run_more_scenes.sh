#!/usr/bin/env bash
set -Eeuo pipefail

cd "$HOME/projects/DropGaussian_release"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate DropGaussian

# 실행 직전의 렌더러 코드를 임시 백업
ORIGINAL=$(mktemp)
cp gaussian_renderer/__init__.py "$ORIGINAL"

# 정상 종료하거나 오류가 나도 기존 코드 복원
trap 'cp "$ORIGINAL" gaussian_renderer/__init__.py; rm -f "$ORIGINAL"' EXIT

for scene in fortress room; do

  # 3-view Point Cloud 존재 확인
  DATA="./dataset/nerf_llff_data/$scene"

  if [ ! -s "$DATA/3_views/dense/fused.ply" ]; then
    echo "Point Cloud 없음: $scene"
    exit 1
  fi

  for method in random protect reverse; do

    echo "=================================="
    echo "Scene: $scene / Method: $method"
    echo "=================================="

    VARIANT="experiments/variants/$method.py"
    OUT="./output/llff3_compare/${scene}_${method}_10000"

    if [ ! -f "$VARIANT" ]; then
      echo "실험 코드 없음: $VARIANT"
      exit 1
    fi

    # 완료된 실험은 건너뛰기
    if [ -f "$OUT/metrics_10000.txt" ] && \
       [ -f "$OUT/point_cloud/iteration_10000/point_cloud.ply" ]; then
      echo "이미 완료된 실험: 건너뛰기"
      continue
    fi

    # 중단된 실험이 있으면 임의로 덮어쓰지 않기
    if [ -e "$OUT" ]; then
      echo "미완료 출력 폴더 존재: $OUT"
      echo "폴더 상태를 확인한 뒤 다시 실행해 주세요."
      exit 1
    fi

    # 실험 전략 적용
    cp "$VARIANT" gaussian_renderer/__init__.py
    python -m py_compile gaussian_renderer/__init__.py

    mkdir -p "$OUT"
    cp "$VARIANT" "$OUT/renderer_used.py"

    # 학습
    python train.py \
      -s "$DATA" \
      -m "$OUT" \
      --eval \
      -r 8 \
      --n_views 3 \
      --iterations 10000 \
      --save_iterations 10000 \
      --test_iterations 10000

    # 렌더링 및 평가
    python render.py \
      -m "$OUT" \
      --iteration 10000 \
      --skip_train

    echo "완료: $scene / $method"
    cat "$OUT/metrics_10000.txt"

  done
done

echo "전체 실험 완료!"
