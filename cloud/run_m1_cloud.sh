#!/usr/bin/env bash
set -euo pipefail

STEPS="${1:-15000}"
WS="${M1_WS:-/workspace/m1_cloud}"
REPO="$WS/stretch4-hierarchical-vla"
DATA="$WS/data_240"
BASE="$WS/smolvla_base/base"
PROC="$WS/smolvla_base/processor"
S3_WARMSTART="$WS/stage3_ckpt/checkpoints/step_010000_ema/pretrained_model"
OUT="$WS/outputs/m1_vla_450m"
VENV="$WS/.venv-vla"
PY="$VENV/bin/python"

: "${HF_TOKEN:?Set HF_TOKEN (private Hugging Face write token)}"
: "${HF_MODEL_REPO:?Set HF_MODEL_REPO (e.g. user/stretch4-smolvla-450m-m1)}"
AUTO_TERMINATE="${AUTO_TERMINATE_POD:-1}"

if [[ ! -x "$PY" ]]; then
    echo "ERROR: Missing venv at $VENV — run setup_m1_cloud.sh first." >&2
    exit 1
fi

VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
if [[ "$VRAM_MB" -ge 60000 ]]; then
    BS=16
    GA=2
elif [[ "$VRAM_MB" -ge 31000 ]]; then
    BS=12
    GA=3
else
    BS=8
    GA=4
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

mkdir -p "$OUT"
echo "=== Milestone 1 Full-450M Clean Multi-Goal Training ==="
echo "GPU=$GPU_NAME (${VRAM_MB} MB) | steps=$STEPS | bs=${BS}x${GA}=32 | ram_cache=1 | hf_repo=$HF_MODEL_REPO | auto_terminate=$AUTO_TERMINATE"

set +e
"$PY" -u "$REPO/pipeline/m1_train_vla.py" \
    --data-dirs "$DATA" \
    --output "$OUT" \
    --base-model "$BASE" \
    --processor "$PROC" \
    --warmstart-stage3 "$S3_WARMSTART" \
    --unfreeze-vlm-layers -1 \
    --unfreeze-vision \
    --use-sdpa \
    --ram-cache \
    --hf-repo "$HF_MODEL_REPO" \
    --steps "$STEPS" \
    --batch-size "$BS" \
    --grad-accum "$GA" \
    --k-samples 4 \
    --lr 5e-5 \
    --state-proj-lr-scale 3.0 \
    --vlm-lr-scale 0.3 \
    --vision-lr-scale 0.1 \
    --min-lr 5e-6 \
    --warmup 500 \
    --ema 0.995 \
    --near-weight 2.0 \
    --contact-lift-weight 1.5 \
    --contact-grip-weight 2.5 \
    --color-jitter 0.05 \
    --state-noise 0.02 \
    --weight-decay 1e-3 \
    --val-fraction 0.10 \
    --val-frames 256 \
    --eval-every 2500 \
    --save-every 5000 \
    --workers 8 \
    --split-seed 0 \
    --seed 42 2>&1 | tee "$OUT/train.log"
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
        echo "=== Pod self-termination triggered (VERIFIED=$VERIFIED, TRAIN_RC=$TRAIN_RC, POD=$RUNPOD_POD_ID) ==="
        sleep 5
        runpodctl pod delete "$RUNPOD_POD_ID" || runpodctl remove pod "$RUNPOD_POD_ID" || true
    fi
fi
exit "$TRAIN_RC"
