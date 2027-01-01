#!/usr/bin/env bash
set -euo pipefail

STEPS_DOOR_B2="${1:-3500}"
STEPS_PLACE_H="${2:-2000}"
WS="${S2_WS:-/workspace/s2_polish}"
VENV="$WS/.venv-vla"
BASE="$WS/smolvla_base/base"
PROC="$WS/smolvla_base/processor"
REPO="$WS/stretch4-hierarchical-vla"
SIM_ROOT="$WS/sim_kit/mobile_bc_teaching_v1"
OUT_DOOR="$WS/outputs/s2_door_b2"
OUT_PLACE="$WS/outputs/s2_place_hinged"

: "${HF_TOKEN:?Set HF_TOKEN}"
: "${HF_PLACE_DATA_REPO:?Set HF_PLACE_DATA_REPO}"
: "${HF_DOOR_DATA_REPO:?Set HF_DOOR_DATA_REPO}"
: "${HF_PLACE_MODEL_REPO:?Set HF_PLACE_MODEL_REPO}"
: "${HF_DOOR_MODEL_REPO:?Set HF_DOOR_MODEL_REPO}"
AUTO_TERMINATE="${AUTO_TERMINATE_POD:-1}"
RENDER_WORKERS="${RENDER_WORKERS:-12}"

terminate_pod() {
    local reason="$1"
    echo "=== Pod self-termination triggered ($reason) ==="
    if [[ "$AUTO_TERMINATE" == "1" && -n "${RUNPOD_API_KEY:-}" && -n "${RUNPOD_POD_ID:-}" ]]; then
        runpodctl config --apiKey="$RUNPOD_API_KEY" >/dev/null 2>&1 || true
        sleep 5
        runpodctl remove pod "$RUNPOD_POD_ID" || runpodctl pod delete "$RUNPOD_POD_ID" || true
    fi
}
trap 'rc=$?; if [[ $rc -ne 0 ]]; then terminate_pod "ERROR_RC=$rc"; fi' EXIT

mkdir -p "$WS/outputs" "$WS/smolvla_base" "$REPO" "$OUT_DOOR" "$OUT_PLACE"

echo "=== 1. Setting up .venv-vla + EGL + runpodctl ==="
if ! ldconfig -p | grep -q libEGL.so.1; then
    apt-get update -qq && apt-get install -y -qq libegl1 libgl1 libgles2 >/dev/null
fi
python3 -m venv "$VENV" --system-site-packages
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q "lerobot==0.4.4" "transformers==4.57.1" "mujoco==3.5.0" "gymnasium" "num2words" "huggingface_hub" "hf_xet" "safetensors" "pillow" "accelerate" "scipy"
if ! command -v runpodctl >/dev/null 2>&1; then
    curl -sSL https://raw.githubusercontent.com/runpod/runpodctl/main/install.sh | bash || true
fi
PY="$VENV/bin/python"

echo "=== 2. Downloading bundles + existing v2 checkpoints (door 4k & place 4.5k) ==="
"$PY" - <<PY
import os
from huggingface_hub import hf_hub_download, snapshot_download

tok = os.environ["HF_TOKEN"]
for repo, fn in (
    ("$HF_PLACE_DATA_REPO", "s2_place_bundle.tar.gz"),
    ("$HF_DOOR_DATA_REPO", "s2_door_bundle.tar.gz"),
):
    hf_hub_download(repo_id=repo, repo_type="dataset", filename=fn, local_dir="$WS", token=tok)

snapshot_download("$HF_DOOR_MODEL_REPO", repo_type="model", allow_patterns=["checkpoints/step_004000_ema/**"], local_dir="$WS/ckpt_door_b1", token=tok)
snapshot_download("$HF_PLACE_MODEL_REPO", repo_type="model", allow_patterns=["checkpoints/step_004500_ema/**"], local_dir="$WS/ckpt_place_a2", token=tok)
snapshot_download("lerobot/smolvla_base", local_dir="$BASE")
snapshot_download("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", local_dir="$PROC")
print("Downloads complete.", flush=True)
PY

echo "=== 3. Unpacking & Hardware-EGL rendering BOTH datasets in HingedFridgeEnv (mj_forward!) ==="
tar -xzf "$WS/s2_place_bundle.tar.gz" -C "$WS/"
rm -f "$WS/s2_place_bundle.tar.gz"
tar -xzf "$WS/s2_door_bundle.tar.gz" -C "$WS/"
rm -f "$WS/s2_door_bundle.tar.gz"
rm -rf "$REPO/pipeline" "$REPO/sim_door" "$REPO/cloud"
mv "$WS/pipeline" "$WS/sim_door" "$WS/cloud" "$REPO/"
if [[ -f "/workspace/code_patch_polish.tar.gz" ]]; then
    tar -xzf "/workspace/code_patch_polish.tar.gz" -C "$REPO/"
fi

export MUJOCO_GL=egl
"$PY" -u "$REPO/sim_door/s2_render_door_qpos.py" \
    --data-dir "$WS/data_door_240" --project-root "$SIM_ROOT" --n-workers "$RENDER_WORKERS" --keep-qpos
"$PY" -u "$REPO/sim_door/s2_render_door_qpos.py" \
    --data-dir "$WS/data_s2_place" --project-root "$SIM_ROOT" --n-workers "$RENDER_WORKERS" --keep-qpos

echo "=== 4. GATE 1: Hard Pixel Parity (abs_diff <= 2.0) on BOTH door & hinged-place datasets ==="
"$PY" -u "$REPO/pipeline/s2_verify_pixel_parity.py" \
    --mode door --data-dir "$WS/data_door_240" --project-root "$SIM_ROOT" --episodes 3 --max-abs-diff 2.0
"$PY" -u "$REPO/pipeline/s2_verify_pixel_parity.py" \
    --mode door --data-dir "$WS/data_s2_place" --project-root "$SIM_ROOT" --episodes 3 --max-abs-diff 2.0

VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
if [[ "$VRAM_MB" -ge 60000 ]]; then
    BS=16; GA=2
elif [[ "$VRAM_MB" -ge 31000 ]]; then
    BS=12; GA=3
else
    BS=8; GA=4
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

echo "=== 5. POLISH 1: Door Stage B2 ($STEPS_DOOR_B2 steps, 42% open_pull_park share, bs=${BS}x${GA}) ==="
"$PY" -u "$REPO/pipeline/s2_train_skill.py" \
    --skill-mode fridge_door \
    --data-dir "$WS/data_door_240" \
    --output "$OUT_DOOR" \
    --base-model "$BASE" \
    --processor "$PROC" \
    --resume-stage4 "$WS/ckpt_door_b1/checkpoints/step_004000_ema/pretrained_model" \
    --bucket-shares "0.18,0.42,0.18,0.22" \
    --unfreeze-vlm-layers -1 \
    --unfreeze-vision \
    --use-sdpa \
    --ram-cache \
    --hf-repo "$HF_DOOR_MODEL_REPO" \
    --steps "$STEPS_DOOR_B2" \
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
    --eval-every 1750 \
    --save-every "$STEPS_DOOR_B2" \
    --workers 8 \
    --seed 177 2>&1 | tee "$OUT_DOOR/train.log"

echo "=== 6. POLISH 2: Place Hinged-Door Visual Adaptation ($STEPS_PLACE_H steps, bs=${BS}x${GA}) ==="
"$PY" -u "$REPO/pipeline/s2_train_skill.py" \
    --skill-mode place_counter \
    --data-dir "$WS/data_s2_place" \
    --output "$OUT_PLACE" \
    --base-model "$BASE" \
    --processor "$PROC" \
    --resume-stage4 "$WS/ckpt_place_a2/checkpoints/step_004500_ema/pretrained_model" \
    --unfreeze-vlm-layers -1 \
    --unfreeze-vision \
    --use-sdpa \
    --ram-cache \
    --hf-repo "$HF_PLACE_MODEL_REPO" \
    --steps "$STEPS_PLACE_H" \
    --batch-size "$BS" \
    --grad-accum "$GA" \
    --k-samples 4 \
    --lr 2.0e-5 \
    --min-lr 5e-6 \
    --vlm-lr-scale 0.30 \
    --vision-lr-scale 0.15 \
    --warmup 100 \
    --ema 0.995 \
    --near-weight 2.0 \
    --contact-lift-weight 1.5 \
    --contact-grip-weight 3.5 \
    --color-jitter 0.05 \
    --state-noise 0.008 \
    --eval-every 1000 \
    --save-every "$STEPS_PLACE_H" \
    --workers 8 \
    --seed 242 2>&1 | tee "$OUT_PLACE/train.log"

echo "=== 7. Verifying BOTH final polish checkpoints on HF before self-termination ==="
"$PY" - <<PY
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
ok_d = api.file_exists("$HF_DOOR_MODEL_REPO", f"checkpoints/step_{int($STEPS_DOOR_B2):06d}_ema/pretrained_model/model.safetensors", repo_type="model")
ok_p = api.file_exists("$HF_PLACE_MODEL_REPO", f"checkpoints/step_{int($STEPS_PLACE_H):06d}_ema/pretrained_model/model.safetensors", repo_type="model")
print("HF_POLISH_VERIFIED:", {"door_b2": ok_d, "place_hinged": ok_p}, flush=True)
assert ok_d and ok_p, f"Missing HF upload: door={ok_d} place={ok_p}"
PY

terminate_pod "POLISH_COMPLETE_VERIFIED"
exit 0
