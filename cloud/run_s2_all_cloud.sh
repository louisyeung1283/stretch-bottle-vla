#!/usr/bin/env bash
set -euo pipefail

STEPS_A1="${1:-5000}"
STEPS_A2="${2:-4500}"
STEPS_B1="${3:-4000}"
STEPS_B2="${4:-3500}"

WS="${S2_WS:-/workspace/s2_cloud}"
REPO="$WS/stretch4-hierarchical-vla"
SIM_ROOT="$WS/sim_kit/mobile_bc_teaching_v1"
MODELS_EVAL="$WS/models_eval_cache"
REGION="$SIM_ROOT/full_task_demos_v1/outputs/spread_v1/region.json"
BASE="$WS/smolvla_base/base"
PROC="$WS/smolvla_base/processor"
SKILL1_CKPT="$WS/skill1_m1_r0/checkpoints/step_015000_ema/pretrained_model"
OUT_A1="$WS/outputs/s2_place_v2_a1"
OUT_A2="$WS/outputs/s2_place_v2_a2"
OUT_B1="$WS/outputs/s2_door_v2_b1"
OUT_B2="$WS/outputs/s2_door_v2_b2"
PY="$WS/.venv-vla/bin/python"

: "${HF_TOKEN:?Set HF_TOKEN (private Hugging Face write token)}"
: "${HF_PLACE_MODEL_REPO:?Set HF_PLACE_MODEL_REPO}"
: "${HF_DOOR_MODEL_REPO:?Set HF_DOOR_MODEL_REPO}"
AUTO_TERMINATE="${AUTO_TERMINATE_POD:-1}"

VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
if [[ "$VRAM_MB" -ge 60000 ]]; then
    BS=16; GA=2
elif [[ "$VRAM_MB" -ge 31000 ]]; then
    BS=12; GA=3
else
    BS=8; GA=4
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export MUJOCO_GL=egl

mkdir -p "$OUT_A1" "$OUT_A2" "$OUT_B1" "$OUT_B2" "$MODELS_EVAL"

terminate_pod() {
    local reason="$1"
    echo "=== Pod self-termination triggered ($reason) ==="
    if [[ "$AUTO_TERMINATE" == "1" && -n "${RUNPOD_API_KEY:-}" && -n "${RUNPOD_POD_ID:-}" ]]; then
        runpodctl config --apiKey="$RUNPOD_API_KEY" >/dev/null 2>&1 || true
        sleep 5
        runpodctl remove pod "$RUNPOD_POD_ID" || runpodctl pod delete "$RUNPOD_POD_ID" || true
    fi
}

upload_hf_file() {
    local local_path="$1"
    local repo_path="$2"
    local repo_id="$3"
    if [[ -f "$local_path" ]]; then
        "$PY" - <<PY
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_file(path_or_fileobj="$local_path", path_in_repo="$repo_path", repo_id="$repo_id", repo_type="model")
print("Uploaded:", "$repo_path", "->", "$repo_id", flush=True)
PY
    fi
}

echo "=== System 2 + System 1 Fail-Fast Cloud Run (v2) ==="
echo "GPU=$GPU_NAME (${VRAM_MB} MB) | bs=${BS}x${GA} | A=${STEPS_A1}+${STEPS_A2} | B=${STEPS_B1}+${STEPS_B2}"

set +e
"$PY" -u "$REPO/pipeline/s2_train_skill.py" \
    --skill-mode place_counter \
    --data-dir "$WS/data_s2_place" \
    --output "$OUT_A1" \
    --base-model "$BASE" \
    --processor "$PROC" \
    --resume-stage4 "$SKILL1_CKPT" \
    --unfreeze-vlm-layers -1 \
    --unfreeze-vision \
    --use-sdpa \
    --ram-cache \
    --hf-repo "$HF_PLACE_MODEL_REPO" \
    --steps "$STEPS_A1" \
    --batch-size "$BS" \
    --grad-accum "$GA" \
    --k-samples 4 \
    --lr 8e-5 \
    --min-lr 2.5e-5 \
    --vlm-lr-scale 0.30 \
    --vision-lr-scale 0.10 \
    --warmup 350 \
    --ema 0.995 \
    --near-weight 2.0 \
    --contact-lift-weight 1.5 \
    --contact-grip-weight 3.5 \
    --color-jitter 0.05 \
    --state-noise 0.010 \
    --eval-every 2500 \
    --save-every "$STEPS_A1" \
    --workers 8 \
    --seed 42 2>&1 | tee "$OUT_A1/train.log"
RC_A1=${PIPESTATUS[0]}
if [[ "$RC_A1" -ne 0 ]]; then
    terminate_pod "RC_A1=$RC_A1"
    exit "$RC_A1"
fi

CK_A1=$(printf "%s/checkpoints/step_%06d_ema" "$OUT_A1" "$STEPS_A1")
echo "=== GATE A (Halfway Fail-Fast): 5-ep closed-loop S1->S2 check on $CK_A1 ==="
"$PY" -u "$REPO/pipeline/s2_eval_cloud.py" \
    --mode s1_s2 \
    --project-root "$SIM_ROOT" \
    --models-dir "$MODELS_EVAL" \
    --region "$REGION" \
    --processor "$PROC" \
    --skill1-ckpt "$SKILL1_CKPT" \
    --skill2-ckpt "$CK_A1" \
    --onboard-strain-guard \
    --output "$OUT_A1/gateA_dev5.json" \
    --episodes 5 --seed0 90000 --replan 5 2>&1 | tee "$OUT_A1/gateA.log"
upload_hf_file "$OUT_A1/gateA_dev5.json" "v2_gateA_dev5.json" "$HF_PLACE_MODEL_REPO"

GATE_A_OK=$("$PY" - <<PY
import json
d = json.loads(open("$OUT_A1/gateA_dev5.json").read())["summary"]
print(1 if d["full_task_success"] >= 2 else 0)
PY
)
echo "GATE_A_OK=$GATE_A_OK (requires >= 2/5 = 40%)"

BEST_S2="$CK_A1"
if [[ "$GATE_A_OK" == "1" ]]; then
    "$PY" -u "$REPO/pipeline/s2_train_skill.py" \
        --skill-mode place_counter \
        --data-dir "$WS/data_s2_place" \
        --output "$OUT_A2" \
        --base-model "$BASE" \
        --processor "$PROC" \
        --resume-stage4 "$CK_A1/pretrained_model" \
        --unfreeze-vlm-layers -1 \
        --unfreeze-vision \
        --use-sdpa \
        --ram-cache \
        --hf-repo "$HF_PLACE_MODEL_REPO" \
        --steps "$STEPS_A2" \
        --batch-size "$BS" \
        --grad-accum "$GA" \
        --k-samples 4 \
        --lr 2.5e-5 \
        --min-lr 5e-6 \
        --vlm-lr-scale 0.30 \
        --vision-lr-scale 0.10 \
        --warmup 150 \
        --ema 0.995 \
        --near-weight 2.0 \
        --contact-lift-weight 1.5 \
        --contact-grip-weight 3.5 \
        --color-jitter 0.05 \
        --state-noise 0.008 \
        --eval-every 2000 \
        --save-every "$STEPS_A2" \
        --workers 8 \
        --seed 142 2>&1 | tee "$OUT_A2/train.log"
    RC_A2=${PIPESTATUS[0]}
    if [[ "$RC_A2" -eq 0 ]]; then
        BEST_S2=$(printf "%s/checkpoints/step_%06d_ema" "$OUT_A2" "$STEPS_A2")
    fi
    echo "=== Stage A Final Closed-Loop Eval: dev15 S1->S2 (guard=1) on $BEST_S2 ==="
    "$PY" -u "$REPO/pipeline/s2_eval_cloud.py" \
        --mode s1_s2 \
        --project-root "$SIM_ROOT" \
        --models-dir "$MODELS_EVAL" \
        --region "$REGION" \
        --processor "$PROC" \
        --skill1-ckpt "$SKILL1_CKPT" \
        --skill2-ckpt "$BEST_S2" \
        --onboard-strain-guard \
        --output "$OUT_A2/eval_s1_s2_v2_dev15_guard1.json" \
        --episodes 15 --seed0 90000 --replan 5 2>&1 | tee "$OUT_A2/eval_dev15_guard1.log"
    upload_hf_file "$OUT_A2/eval_s1_s2_v2_dev15_guard1.json" "eval_s1_s2_v2_dev15_guard1.json" "$HF_PLACE_MODEL_REPO"
else
    echo "GATE A FAILED (< 40%): Skipping A2 polish to save budget; proceeding to Stage B1 door check."
fi

"$PY" -u "$REPO/pipeline/s2_train_skill.py" \
    --skill-mode fridge_door \
    --data-dir "$WS/data_door_240" \
    --output "$OUT_B1" \
    --base-model "$BASE" \
    --processor "$PROC" \
    --resume-stage4 "$SKILL1_CKPT" \
    --unfreeze-vlm-layers -1 \
    --unfreeze-vision \
    --use-sdpa \
    --ram-cache \
    --hf-repo "$HF_DOOR_MODEL_REPO" \
    --steps "$STEPS_B1" \
    --batch-size "$BS" \
    --grad-accum "$GA" \
    --k-samples 4 \
    --lr 8e-5 \
    --min-lr 2.5e-5 \
    --vlm-lr-scale 0.30 \
    --vision-lr-scale 0.10 \
    --warmup 300 \
    --ema 0.995 \
    --near-weight 2.0 \
    --contact-lift-weight 1.5 \
    --contact-grip-weight 2.0 \
    --color-jitter 0.05 \
    --state-noise 0.010 \
    --eval-every 2000 \
    --save-every "$STEPS_B1" \
    --workers 8 \
    --seed 77 2>&1 | tee "$OUT_B1/train.log"
RC_B1=${PIPESTATUS[0]}
if [[ "$RC_B1" -ne 0 ]]; then
    terminate_pod "RC_B1=$RC_B1"
    exit "$RC_B1"
fi

CK_B1=$(printf "%s/checkpoints/step_%06d_ema" "$OUT_B1" "$STEPS_B1")
echo "=== GATE B (Halfway Fail-Fast): 5 open + 5 close closed-loop check on $CK_B1 ==="
"$PY" -u "$REPO/pipeline/s2_eval_cloud.py" \
    --mode door \
    --project-root "$SIM_ROOT" \
    --models-dir "$MODELS_EVAL" \
    --region "$REGION" \
    --processor "$PROC" \
    --door-ckpt "$CK_B1" \
    --output "$OUT_B1/gateB_door_dev5.json" \
    --episodes 5 --seed0 90000 --replan 5 2>&1 | tee "$OUT_B1/gateB.log"
upload_hf_file "$OUT_B1/gateB_door_dev5.json" "v2_gateB_door_dev5.json" "$HF_DOOR_MODEL_REPO"

GATE_B_OK=$("$PY" - <<PY
import json
d = json.loads(open("$OUT_B1/gateB_door_dev5.json").read())
ok = int(d["open_fridge"]["success"]) + int(d["close_fridge"]["success"])
print(1 if ok >= 4 else 0)
PY
)
echo "GATE_B_OK=$GATE_B_OK (requires >= 4/10 = 40%)"

DOOR_FINAL="$CK_B1"
if [[ "$GATE_B_OK" == "1" ]]; then
    "$PY" -u "$REPO/pipeline/s2_train_skill.py" \
        --skill-mode fridge_door \
        --data-dir "$WS/data_door_240" \
        --output "$OUT_B2" \
        --base-model "$BASE" \
        --processor "$PROC" \
        --resume-stage4 "$CK_B1/pretrained_model" \
        --unfreeze-vlm-layers -1 \
        --unfreeze-vision \
        --use-sdpa \
        --ram-cache \
        --hf-repo "$HF_DOOR_MODEL_REPO" \
        --steps "$STEPS_B2" \
        --batch-size "$BS" \
        --grad-accum "$GA" \
        --k-samples 4 \
        --lr 2.5e-5 \
        --min-lr 5e-6 \
        --vlm-lr-scale 0.30 \
        --vision-lr-scale 0.10 \
        --warmup 120 \
        --ema 0.995 \
        --near-weight 2.0 \
        --contact-lift-weight 1.5 \
        --contact-grip-weight 2.0 \
        --color-jitter 0.05 \
        --state-noise 0.008 \
        --eval-every 1500 \
        --save-every "$STEPS_B2" \
        --workers 8 \
        --seed 177 2>&1 | tee "$OUT_B2/train.log"
    RC_B2=${PIPESTATUS[0]}
    if [[ "$RC_B2" -eq 0 ]]; then
        DOOR_FINAL=$(printf "%s/checkpoints/step_%06d_ema" "$OUT_B2" "$STEPS_B2")
    fi

    echo "=== Stage B Final Closed-Loop Eval: Standalone Door (dev15) & FULL 4-SKILL CHAIN (dev15) ==="
    "$PY" -u "$REPO/pipeline/s2_eval_cloud.py" \
        --mode door \
        --project-root "$SIM_ROOT" \
        --models-dir "$MODELS_EVAL" \
        --region "$REGION" \
        --processor "$PROC" \
        --door-ckpt "$DOOR_FINAL" \
        --output "$OUT_B2/eval_door_v2_dev15.json" \
        --episodes 15 --seed0 90000 --replan 5 2>&1 | tee "$OUT_B2/eval_door.log"
    upload_hf_file "$OUT_B2/eval_door_v2_dev15.json" "eval_door_v2_dev15.json" "$HF_DOOR_MODEL_REPO"

    if [[ "$GATE_A_OK" == "1" ]]; then
        "$PY" -u "$REPO/pipeline/s2_eval_cloud.py" \
            --mode chain4 \
            --project-root "$SIM_ROOT" \
            --models-dir "$MODELS_EVAL" \
            --region "$REGION" \
            --processor "$PROC" \
            --skill1-ckpt "$SKILL1_CKPT" \
            --skill2-ckpt "$BEST_S2" \
            --door-ckpt "$DOOR_FINAL" \
            --onboard-strain-guard \
            --output "$OUT_B2/eval_chain4_v2_dev15.json" \
            --episodes 15 --seed0 90000 --replan 5 2>&1 | tee "$OUT_B2/eval_chain4.log"
        upload_hf_file "$OUT_B2/eval_chain4_v2_dev15.json" "eval_chain4_v2_dev15.json" "$HF_DOOR_MODEL_REPO"
    fi
else
    echo "GATE B FAILED (< 40%): Aborting cleanly to protect budget!"
fi
set -e

terminate_pod "COMPLETE_GATEA=${GATE_A_OK}_GATEB=${GATE_B_OK}"
exit 0
