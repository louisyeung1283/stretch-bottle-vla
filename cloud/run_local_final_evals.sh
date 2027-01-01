#!/usr/bin/env bash
set -euo pipefail

export MUJOCO_GL=egl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

WIN_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WSL_REPO="$HOME/ros2_projects/stretch4-hierarchical-vla"
SIM_ROOT="$HOME/ros2_projects/stretch4_mujoco/mobile_bc_teaching_v1"
VLA_PY="$SIM_ROOT/full_task_demos_v1/.venv-vla/bin/python"
SIM_SITE="$HOME/ros2_projects/stretch4_mujoco/.venv/lib/python3.12/site-packages"
PROC="$SIM_ROOT/full_task_demos_v1/checkpoints/smolvla_base/processor"
MODS="$SIM_ROOT/full_task_demos_v1/outputs/spread_v1/demos/models"
REGION="$SIM_ROOT/full_task_demos_v1/outputs/spread_v1/region.json"
SKILL1_CKPT="$WSL_REPO/outputs/m1/vla_m1_450m_15k/checkpoints/step_015000_ema/pretrained_model"
CK_ROOT="$WSL_REPO/outputs/system2/checkpoints"
OUT_RES="$WIN_REPO/docs/results"
OUT_VID="$WIN_REPO/docs/results/videos"

mkdir -p "$CK_ROOT/s2_place_v2" "$CK_ROOT/s2_door_v2" "$OUT_RES" "$OUT_VID"

echo "=== 1. Syncing latest pipeline/sim_door/cloud code into WSL ext4 ==="
cp -f "$WIN_REPO/pipeline/s2_eval_cloud.py" "$WSL_REPO/pipeline/s2_eval_cloud.py"
cp -f "$WIN_REPO/sim_door/door_env.py" "$WSL_REPO/sim_door/door_env.py"
"$VLA_PY" -m py_compile "$WSL_REPO/pipeline/s2_eval_cloud.py" "$WSL_REPO/sim_door/door_env.py"

: "${HF_PLACE_MODEL_REPO:?Set HF_PLACE_MODEL_REPO (e.g. org/stretch4-smolvla-450m-s2-place)}"
: "${HF_DOOR_MODEL_REPO:?Set HF_DOOR_MODEL_REPO (e.g. org/stretch4-smolvla-450m-s2-door)}"

echo "=== 2. Downloading final HF checkpoints & cloud eval JSONs ==="
"$VLA_PY" - <<PY
import os, shutil
from pathlib import Path
from huggingface_hub import snapshot_download

p1 = Path(snapshot_download(
    repo_id=os.environ["HF_PLACE_MODEL_REPO"],
    repo_type="model",
    allow_patterns=["checkpoints/step_004500_ema/**", "eval_s1_s2_v2_dev15_guard1.json", "v2_gateA_dev5.json", "report.json"],
    local_dir="$CK_ROOT/s2_place_v2",
))
p2 = Path(snapshot_download(
    repo_id=os.environ["HF_DOOR_MODEL_REPO"],
    repo_type="model",
    allow_patterns=["checkpoints/step_004000_ema/**", "v2_gateB_door_dev5.json", "report.json"],
    local_dir="$CK_ROOT/s2_door_v2",
))
assert (p1 / "checkpoints/step_004500_ema/pretrained_model/model.safetensors").exists()
assert (p2 / "checkpoints/step_004000_ema/pretrained_model/model.safetensors").exists()

out_res = Path("$OUT_RES")
for src, dst_name in [
    (p1 / "eval_s1_s2_v2_dev15_guard1.json", "eval_s1_s2_v2_dev15_guard1.json"),
    (p1 / "v2_gateA_dev5.json", "v2_gateA_dev5.json"),
    (p2 / "v2_gateB_door_dev5.json", "v2_gateB_door_dev5.json"),
]:
    if src.exists():
        shutil.copy2(src, out_res / dst_name)
print("Checkpoints & cloud eval JSONs verified!", flush=True)
PY

PLACE_CKPT="$CK_ROOT/s2_place_v2/checkpoints/step_004500_ema"
DOOR_CKPT="$CK_ROOT/s2_door_v2/checkpoints/step_004000_ema"

echo "=== 3. Running local dev15 standalone DOOR eval (15 open_fridge + 15 close_fridge) ==="
"$VLA_PY" -u - <<PY 2>&1 | tee "$OUT_RES/eval_door_dev15.log"
import sys, torch
sys.path.append("$SIM_SITE")
sys.path.insert(0, "$WSL_REPO/pipeline")
import s2_eval_cloud as ev
sys.argv = [
    "s2_eval_cloud.py",
    "--mode", "door",
    "--project-root", "$SIM_ROOT",
    "--models-dir", "$MODS",
    "--region", "$REGION",
    "--processor", "$PROC",
    "--door-ckpt", "$DOOR_CKPT",
    "--output", "$OUT_RES/eval_door_v2_dev15.json",
    "--record-video-dir", "$OUT_VID",
    "--episodes", "15", "--seed0", "90000", "--replan", "5",
]
ev.main()
PY

echo "=== 4. Running local dev15 FULL 4-SKILL CHAIN (open -> retrieve -> place -> close, VRAM-safe!) ==="
"$VLA_PY" -u - <<PY 2>&1 | tee "$OUT_RES/eval_chain4_dev15.log"
import sys, torch
sys.path.append("$SIM_SITE")
sys.path.insert(0, "$WSL_REPO/pipeline")
import s2_eval_cloud as ev
sys.argv = [
    "s2_eval_cloud.py",
    "--mode", "chain4",
    "--project-root", "$SIM_ROOT",
    "--models-dir", "$MODS",
    "--region", "$REGION",
    "--processor", "$PROC",
    "--skill1-ckpt", "$SKILL1_CKPT",
    "--skill2-ckpt", "$PLACE_CKPT",
    "--door-ckpt", "$DOOR_CKPT",
    "--onboard-strain-guard",
    "--low-vram",
    "--output", "$OUT_RES/eval_chain4_v2_dev15.json",
    "--record-video-dir", "$OUT_VID",
    "--episodes", "15", "--seed0", "90000", "--replan", "5",
]
ev.main()
PY

echo "=== ALL LOCAL FINAL EVALUATIONS COMPLETE! Results saved in $OUT_RES ==="
