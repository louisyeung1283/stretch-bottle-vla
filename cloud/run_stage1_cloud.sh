#!/usr/bin/env bash
set -euo pipefail

TARGET="${1:-250}"
STEPS="${2:-10000}"

ROOT="$(pwd)"
PROJ="$ROOT/mobile_bc_teaching_v1"
REPO="$ROOT/stretch4-hierarchical-vla"
OUT="$ROOT/stage1_out"
SIM_PY="$ROOT/.venv/bin/python"
VLA_PY="$ROOT/.venv-vla/bin/python"
REGION="$PROJ/full_task_demos_v1/outputs/spread_v1/region.json"
MODELS="$OUT/demos/models"

mkdir -p "$OUT/logs"
export MUJOCO_GL=egl
NCPU=$(nproc)
COLLECT_SHARDS=$(( NCPU > 20 ? 20 : (NCPU > 2 ? NCPU - 2 : 1) ))
VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')

if [ "$VRAM_MB" -ge 40000 ]; then
  BS=32; GA=1; EVAL_SHARDS=6
elif [ "$VRAM_MB" -ge 20000 ]; then
  BS=16; GA=2; EVAL_SHARDS=4
else
  BS=8; GA=4; EVAL_SHARDS=2
fi

wait_pids() {
  local rc=0
  for pid in "$@"; do
    if ! wait "$pid"; then
      rc=1
    fi
  done
  return "$rc"
}

echo "=== Stage 1 Cloud Run: TARGET=$TARGET STEPS=$STEPS CPUs=$NCPU SHARDS=$COLLECT_SHARDS VRAM=${VRAM_MB}MB BS=${BS}x${GA} ===" | tee "$OUT/logs/summary.log"

if [ ! -f "$MODELS/upper/verified_retrieval_build/bottle_70mm.mjb" ]; then
  "$SIM_PY" "$REPO/pipeline/collect_wide.py" \
    --project-root "$PROJ" --output "$OUT/demos" --region "$REGION" \
    --build-models-only | tee -a "$OUT/logs/summary.log"
fi

t0=$(date +%s)
if [ ! -f "$OUT/demos/raw/collection.json" ]; then
  echo "--- Step 1: Collecting $TARGET wide+varied demos across $COLLECT_SHARDS shards ---" | tee -a "$OUT/logs/summary.log"
  PIDS=()
  for s in $(seq 0 $((COLLECT_SHARDS - 1))); do
    "$SIM_PY" "$REPO/pipeline/collect_wide.py" \
      --project-root "$PROJ" --output "$OUT/demos" --region "$REGION" \
      --target "$TARGET" --max-cases $((TARGET + 100)) --shard "$s" --shards "$COLLECT_SHARDS" \
      > "$OUT/logs/collect_${s}.log" 2>&1 &
    PIDS+=($!)
  done
  wait_pids "${PIDS[@]}"
  "$SIM_PY" "$REPO/pipeline/collect_wide.py" \
    --project-root "$PROJ" --output "$OUT/demos" --region "$REGION" \
    --target "$TARGET" --finalize --shards "$COLLECT_SHARDS" | tee -a "$OUT/logs/summary.log"
fi
t1=$(date +%s)
echo "Step 1 (collect+render) minutes: $(( (t1 - t0) / 60 ))" | tee -a "$OUT/logs/summary.log"

if [ ! -f "$OUT/dataset/provenance/validation.json" ]; then
  echo "--- Step 2: Exporting LeRobot dataset ---" | tee -a "$OUT/logs/summary.log"
  (cd "$PROJ/full_task_demos_v1" && "$VLA_PY" export_lerobot.py \
    --collection "$OUT/demos/raw" --renders "$OUT/demos/renders" \
    --third-camera wrist --output "$OUT/dataset" --repo-id local/stretch-wide) \
    > "$OUT/logs/export.log" 2>&1
  tail -n 5 "$OUT/logs/export.log" | tee -a "$OUT/logs/summary.log"
  "$VLA_PY" -c "import json; v=json.load(open('$OUT/dataset/provenance/validation.json')); assert v['status']=='passed'"
  rm -rf "$OUT/demos/renders"
  echo "Removed duplicated raw PNG renders after verified export." | tee -a "$OUT/logs/summary.log"
fi
t2=$(date +%s)
echo "Step 2 (export) minutes: $(( (t2 - t1) / 60 ))" | tee -a "$OUT/logs/summary.log"

FIRST_DEMO=$(ls -d "$OUT/demos/raw"/w* | head -1)
echo "--- Step 3: Simulator parity check on $FIRST_DEMO ---" | tee -a "$OUT/logs/summary.log"
"$SIM_PY" "$REPO/pipeline/eval_stage1.py" \
  --project-root "$PROJ" --region "$REGION" --models "$MODELS" \
  --output "$OUT/parity" --verify-parity "$FIRST_DEMO" | tee -a "$OUT/logs/summary.log"

if [ ! -f "$OUT/bc/checkpoints/step_$(printf '%06d' "$STEPS")/report.json" ]; then
  echo "--- Step 4: Training SmolVLA ($STEPS updates, Unfrozen VLM, K=4, bs=${BS}x${GA}) ---" | tee -a "$OUT/logs/summary.log"
  "$VLA_PY" "$REPO/pipeline/train_stage1.py" \
    --project-root "$PROJ" --dataset-root "$OUT/dataset" --raw "$OUT/demos/raw" \
    --output "$OUT/bc" --steps "$STEPS" --batch-size "$BS" --grad-accum "$GA" \
    --k-samples 4 --lr 1e-4 --vlm-lr-scale 0.3 --warmup 500 --ema 0.995 \
    --eval-every 1000 --save-every 2500 --workers 8 \
    > "$OUT/logs/train.log" 2>&1
  tail -n 10 "$OUT/logs/train.log" | tee -a "$OUT/logs/summary.log"
fi
t3=$(date +%s)
echo "Step 4 (training) minutes: $(( (t3 - t2) / 60 ))" | tee -a "$OUT/logs/summary.log"

STEP_TAG=$(printf 'step_%06d' "$STEPS")
for variant in "${STEP_TAG}_ema" "$STEP_TAG"; do
  CK="$OUT/bc/checkpoints/$variant"
  EOUT="$OUT/eval_$variant"
  echo "--- Step 5: 30-case held-out benchmark ($variant, $EVAL_SHARDS shards) ---" | tee -a "$OUT/logs/summary.log"
  PIDS=()
  for s in $(seq 0 $((EVAL_SHARDS - 1))); do
    POLICY_IMAGE_CRF=22 POLICY_ZERO_NOISE=1 "$SIM_PY" "$REPO/pipeline/eval_stage1.py" \
      --project-root "$PROJ" --model-dir "$CK" --policy-python "$VLA_PY" \
      --region "$REGION" --models "$MODELS" --output "$EOUT" \
      --episodes 30 --shard "$s" --shards "$EVAL_SHARDS" \
      > "$OUT/logs/eval_${variant}_${s}.log" 2>&1 &
    PIDS+=($!)
  done
  wait_pids "${PIDS[@]}"
  "$SIM_PY" "$REPO/pipeline/eval_stage1.py" \
    --project-root "$PROJ" --region "$REGION" --models "$MODELS" \
    --output "$EOUT" --merge "$EVAL_SHARDS" | tee -a "$OUT/logs/summary.log"
done
t4=$(date +%s)
echo "Step 5 (eval) minutes: $(( (t4 - t3) / 60 ))" | tee -a "$OUT/logs/summary.log"
echo "=== TOTAL STAGE 1 MINUTES: $(( (t4 - t0) / 60 )) ===" | tee -a "$OUT/logs/summary.log"
