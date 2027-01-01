#!/usr/bin/env bash
set -euo pipefail

STEPS="${1:-10000}"
WS="${STAGE3_WS:-/workspace/stage3_cloud}"
REPO="$WS/stretch4-hierarchical-vla"
DATA="$WS/data_r0_v2"
BASE="$WS/smolvla_base/base"
PROC="$WS/smolvla_base/processor"
OUT="$WS/outputs/vla_r0_v2_450m_10k"
VENV="$WS/.venv-vla"
PY="$VENV/bin/python"

: "${HF_TOKEN:?Set HF_TOKEN (write token for private HF repo)}"
: "${HF_MODEL_REPO:?Set HF_MODEL_REPO=your_user/stretch4-smolvla-450m-stage3}"
AUTO_TERMINATE="${AUTO_TERMINATE_POD:-1}"

if [[ ! -x "$PY" ]]; then
    echo "ERROR: Missing venv at $VENV — run setup_stage3_cloud.sh first." >&2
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

mkdir -p "$OUT"
echo "=== Sleep-Proof Stage 3 Full-450M Run ==="
echo "GPU=$GPU_NAME (${VRAM_MB} MB) | steps=$STEPS | bs=${BS}x${GA}=32 | hf_repo=$HF_MODEL_REPO | pod=${RUNPOD_POD_ID:-unset} | auto_terminate=$AUTO_TERMINATE"

set +e
"$PY" -u "$REPO/pipeline/stage3_train_vla.py" \
    --data-dirs "$DATA" \
    --output "$OUT" \
    --base-model "$BASE" \
    --processor "$PROC" \
    --unfreeze-vlm-layers -1 \
    --unfreeze-vision \
    --use-sdpa \
    --hf-repo "$HF_MODEL_REPO" \
    --steps "$STEPS" \
    --batch-size "$BS" \
    --grad-accum "$GA" \
    --k-samples 4 \
    --lr 1e-4 \
    --vlm-lr-scale 0.2 \
    --vision-lr-scale 0.1 \
    --min-lr 5e-6 \
    --warmup 300 \
    --ema 0.995 \
    --contact-frac 0.55 \
    --near-weight 2.0 \
    --color-jitter 0.05 \
    --val-fraction 0.10 \
    --val-frames 256 \
    --eval-every 1000 \
    --save-every 5000 \
    --workers 10 \
    --split-seed 0 \
    --seed 0 2>&1 | tee "$OUT/train.log"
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
