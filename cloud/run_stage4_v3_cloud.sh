#!/usr/bin/env bash
set -euo pipefail

STEPS="${1:-6000}"
WS="${STAGE4_WS:-/workspace/stage4_cloud}"
REPO="$WS/stretch4-hierarchical-vla"
DATA_BASE="$WS/data_v3_base"
DATA_DAGGER="$WS/data_v3_dagger"
BASE="$WS/smolvla_base/base"
PROC="$WS/smolvla_base/processor"
S4_V2_RESUME="$WS/stage4_v2_ckpt/checkpoints/step_004000_ema/pretrained_model"
OUT="$WS/outputs/vla4_v3_450m_6k"
VENV="$WS/.venv-vla"
PY="$VENV/bin/python"

: "${HF_TOKEN:?Set HF_TOKEN (write token for private HF repo)}"
: "${HF_MODEL_REPO:?Set HF_MODEL_REPO=your_user/stretch4-smolvla-450m-stage4-v3}"
AUTO_TERMINATE="${AUTO_TERMINATE_POD:-1}"

if [[ ! -x "$PY" ]]; then
    echo "ERROR: Missing venv at $VENV — run setup_stage4_v3_cloud.sh first." >&2
    exit 1
fi

VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
if [[ "$VRAM_MB" -ge 31000 ]]; then
    BS=16
    GA=2
else
    BS=8
    GA=4
fi

NCPU=$(nproc)
DL_WORKERS=$(( NCPU > 12 ? 10 : (NCPU > 3 ? NCPU - 2 : 2) ))

mkdir -p "$OUT"
echo "=== Sleep-Proof Stage 4 v3 Full-450M Clean-Bifurcation + DAgger Polish ==="
echo "GPU=$GPU_NAME (${VRAM_MB} MB) | vCPU=$NCPU (workers=$DL_WORKERS) | steps=$STEPS | bs=${BS}x${GA}=32 | hf_repo=$HF_MODEL_REPO | pod=${RUNPOD_POD_ID:-unset} | auto_terminate=$AUTO_TERMINATE"

set +e
"$PY" -u "$REPO/pipeline/stage4_train_vla.py" \
    --data-dirs "$DATA_BASE" "$DATA_DAGGER" \
    --round-weights 0.78,0.22 \
    --output "$OUT" \
    --base-model "$BASE" \
    --processor "$PROC" \
    --resume-stage4 "$S4_V2_RESUME" \
    --unfreeze-vlm-layers -1 \
    --unfreeze-vision \
    --use-sdpa \
    --hf-repo "$HF_MODEL_REPO" \
    --steps "$STEPS" \
    --batch-size "$BS" \
    --grad-accum "$GA" \
    --k-samples 4 \
    --lr 2e-5 \
    --state-proj-lr-scale 1.0 \
    --vlm-lr-scale 0.25 \
    --vision-lr-scale 0.1 \
    --min-lr 2e-6 \
    --warmup 200 \
    --ema 0.995 \
    --near-weight 2.0 \
    --contact-lift-weight 2.0 \
    --contact-grip-weight 2.0 \
    --color-jitter 0.05 \
    --state-noise 0.01 \
    --weight-decay 1e-3 \
    --val-fraction 0.10 \
    --val-frames 256 \
    --eval-every 1000 \
    --save-every 2000 \
    --workers "$DL_WORKERS" \
    --split-seed 0 \
    --seed 108 2>&1 | tee "$OUT/train.log"
TRAIN_RC=${PIPESTATUS[0]}
set -e

echo "=== Training exited with code $TRAIN_RC — verifying final upload on Hugging Face ==="
VERIFIED=0
if "$PY" - <<PY
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
final_path = f"checkpoints/step_{int($STEPS):06d}_ema/pretrained_model/model.safetensors"
ok = api.file_exists(repo_id="$HF_MODEL_REPO", filename=final_path, repo_type="model")
print("HF_FINAL_CHECKPOINT_VERIFIED:", ok, final_path)
raise SystemExit(0 if ok else 1)
PY
then
    VERIFIED=1
fi

if [[ "$AUTO_TERMINATE" == "1" && -n "${RUNPOD_API_KEY:-}" && -n "${RUNPOD_POD_ID:-}" ]]; then
    if [[ "$VERIFIED" == "1" || "$TRAIN_RC" -ne 0 ]]; then
        echo "=== Pod-side self-termination triggered (VERIFIED=$VERIFIED, TRAIN_RC=$TRAIN_RC, POD=$RUNPOD_POD_ID) ==="
        sleep 5
        runpodctl pod delete "$RUNPOD_POD_ID" || runpodctl remove pod "$RUNPOD_POD_ID" || true
    fi
else
    echo "=== Skipping pod self-termination (AUTO_TERMINATE=$AUTO_TERMINATE, RUNPOD_API_KEY/RUNPOD_POD_ID unset) ==="
fi
exit "$TRAIN_RC"
