#!/usr/bin/env bash
set -Eeuo pipefail

cd "$HOME/projects/DropGaussian_release"

RENDERER="gaussian_renderer/__init__.py"
VARIANT="experiments/variants/group_large.py"

# 기존 렌더러 보관
BACKUP="$(mktemp /tmp/dropgaussian_group_llff.XXXXXX.py)"
cp "$RENDERER" "$BACKUP"

restore() {
    cp "$BACKUP" "$RENDERER"
    rm -f "$BACKUP"
}
trap restore EXIT

# Group Large 렌더러 적용
if [ ! -f "$VARIANT" ]; then
    echo "오류: $VARIANT 파일이 없습니다."
    exit 1
fi

cp "$VARIANT" "$RENDERER"
python -m py_compile "$RENDERER"

SCENES=(
    flower
    fortress
    horns
    leaves
    orchids
    room
    trex
)

for SCENE in "${SCENES[@]}"; do

    OUT="./output/group_compare/${SCENE}_group_large_10000"
    MODEL="$OUT/point_cloud/iteration_10000/point_cloud.ply"

    echo "========================================"
    echo "Scene: $SCENE"
    echo "Variant: Group Large (voxel=0.20)"
    echo "========================================"

    if [ ! -s "$MODEL" ]; then
        if [ -e "$OUT" ]; then
            echo "미완료 결과 폴더 발견: $OUT"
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
        echo "기존 학습 모델 발견: 학습 생략"
    fi

    # 기존 평가 결과가 있으면 렌더링 생략
    if [ ! -s "$OUT/metrics_10000.txt" ]; then
        python render.py \
            -m "$OUT" \
            --iteration 10000 \
            --skip_train
    else
        echo "평가 결과 존재: 렌더링 생략"
    fi

    echo "완료: $SCENE"
done

echo "모든 Group Large 실험 완료!"
