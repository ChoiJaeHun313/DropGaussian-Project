#!/usr/bin/env bash
set -Eeuo pipefail

cd "$HOME/projects/DropGaussian_release"

SCENE="${1:-fern}"
DEPTH="${2:?사용법: bash experiments/render_comparison.sh fern 2.5}"

case "$SCENE" in
    fern)
        RANDOM_MODEL="output/fern_3view_10000"
        ;;
    *)
        RANDOM_MODEL="output/llff3_compare/${SCENE}_random_10000"
        ;;
esac

# 모델 경로
OPACITY_MODEL="output/llff_lambda/${SCENE}_protect025_10000"
STAGE_MODEL="output/smooth_compare/${SCENE}_late_smooth_10000"

NAMES=(random opacity025 late_smooth)

MODELS=(
    "$RANDOM_MODEL"
    "$OPACITY_MODEL"
    "$STAGE_MODEL"
)

BASE="output/videos/comparison_${SCENE}"
mkdir -p "$BASE"

# 먼저 모든 모델이 존재하는지 확인
for MODEL in "${MODELS[@]}"; do
    if [ ! -s "$MODEL/point_cloud/iteration_10000/point_cloud.ply" ]; then
        echo "모델을 찾지 못했습니다: $MODEL"
        echo "실제 모델 저장 경로를 확인해야 합니다."
        exit 1
    fi
done

# 동일한 Orbit 경로로 렌더링
for i in "${!NAMES[@]}"; do
    NAME="${NAMES[$i]}"
    MODEL="${MODELS[$i]}"
    OUT="$BASE/$NAME"

    echo "================================"
    echo "Scene: $SCENE"
    echo "Method: $NAME"
    echo "================================"

    python experiments/render_orbit.py \
        -m "$MODEL" \
        --iteration 10000 \
        --frames 120 \
        --fps 24 \
        --angle_deg 12 \
        --camera_idx 0 \
        --target_depth "$DEPTH" \
        --out "$OUT"

    ffmpeg -y -loglevel error \
        -framerate 24 \
        -i "$OUT/frames/%05d.png" \
        -c:v libx264 \
        -pix_fmt yuv420p \
        -crf 18 \
        "$OUT/orbit.mp4"
done

echo "영상 생성 완료: $BASE"
