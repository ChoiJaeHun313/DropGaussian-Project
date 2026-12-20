#!/usr/bin/env bash
set -Eeuo pipefail
: "${DG_SEED:?DG_SEED를 지정해주세요.}"
export DG_SEED

cd "$HOME/projects/DropGaussian_release"

RENDERER="gaussian_renderer/__init__.py"

# 기본 실험 대상
SCENES=(fern room trex)

if [ "$#" -gt 0 ]; then
    SCENES=("$@")
fi

read -r -a METHODS_LIST <<< \
    "${METHODS:-random group_large balanced020}"

# 기존 렌더러 백업 및 복원
BACKUP="$(mktemp /tmp/dropgaussian_trace.XXXXXX.py)"
cp "$RENDERER" "$BACKUP"

restore() {
    cp "$BACKUP" "$RENDERER"
    rm -f "$BACKUP"
    echo "기존 렌더러 복원 완료"
}

trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# 데이터셋 확인
for SCENE in "${SCENES[@]}"; do

    test -s "dataset/nerf_llff_data/$SCENE/3_views/dense/fused.ply" || {
        echo "Point Cloud 없음: $SCENE"
        exit 1
    }

done

# 실험 코드 확인
for METHOD in "${METHODS_LIST[@]}"; do

    test -f "experiments/variants/$METHOD.py" || {
        echo "실험 코드 없음: $METHOD"
        exit 1
    }

done

# 학습 및 평가
for SCENE in "${SCENES[@]}"; do
    for METHOD in "${METHODS_LIST[@]}"; do

        VARIANT="experiments/variants/$METHOD.py"
        OUT="./output/seed_compare/seed_${DG_SEED}/${SCENE}_${METHOD}_10000"

        MODEL="$OUT/point_cloud/iteration_10000/point_cloud.ply"
        METRICS="$OUT/metrics_10000.txt"
        TRACE="$OUT/training_trace.csv"

        echo "========================================"
        echo "Scene: $SCENE"
        echo "Method: $METHOD"
        echo "========================================"

        if [ -s "$MODEL" ] && \
           [ -s "$METRICS" ] && \
           [ -s "$TRACE" ]; then

            echo "이미 완료된 실험: 건너뛰기"
            continue
        fi

        # 해당 Dropout 방식 적용
        cp "$VARIANT" "$RENDERER"
        python -m py_compile "$RENDERER"

        if [ ! -s "$MODEL" ]; then

            if [ -e "$OUT" ]; then
                echo "미완료 폴더 발견: $OUT"
                exit 1
            fi

            mkdir -p "$OUT"

            cp "$VARIANT" "$OUT/renderer_used.py"

            python -u experiments/train_trace_seed.py \
                -s "./dataset/nerf_llff_data/$SCENE" \
                -m "$OUT" \
                --eval \
                -r 8 \
                --n_views 3 \
                --iterations 10000 \
                --save_iterations 10000 \
                --test_iterations 10000 \
                2>&1 | tee "$OUT/train.log"

        fi

        test -s "$MODEL"
        test -s "$TRACE"

        # 렌더링 및 성능 평가
        if [ ! -s "$METRICS" ]; then

            python render.py \
                -m "$OUT" \
                --iteration 10000 \
                --skip_train

        fi

        test -s "$METRICS"
        cat "$METRICS"

        echo "완료: $SCENE / $METHOD"

    done
done

echo "모든 실험 완료!"
