#!/usr/bin/env bash
set -euo pipefail

WS="${S2_WS:-/workspace/s2_cloud}"
VENV="$WS/.venv-vla"
BASE="$WS/smolvla_base/base"
PROC="$WS/smolvla_base/processor"
SKILL1_CKPT="$WS/skill1_m1_r0"

: "${HF_TOKEN:?Set HF_TOKEN (private Hugging Face write token)}"
: "${HF_PLACE_DATA_REPO:?Set HF_PLACE_DATA_REPO (e.g. user/stretch4-s2-place-data)}"
: "${HF_DOOR_DATA_REPO:?Set HF_DOOR_DATA_REPO (e.g. user/stretch4-s2-door-data)}"
: "${HF_SKILL1_MODEL_REPO:?Set HF_SKILL1_MODEL_REPO (e.g. user/stretch4-smolvla-450m-m1)}"

mkdir -p "$WS/outputs" "$WS/smolvla_base" "$WS/stretch4-hierarchical-vla" "$SKILL1_CKPT"

echo "=== 1. Ensuring EGL runtime + creating .venv-vla ==="
if ! ldconfig -p | grep -q libEGL.so.1; then
    apt-get update -qq && apt-get install -y -qq libegl1 libgl1 libgles2 >/dev/null
fi
python3 -m venv "$VENV" --system-site-packages
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q "lerobot==0.4.4" "transformers==4.57.1" "mujoco==3.5.0" "gymnasium" "num2words" "huggingface_hub" "hf_xet" "safetensors" "pillow" "accelerate" "scipy"

echo "=== 2. Installing runpodctl for guaranteed pod-side self-termination ==="
if ! command -v runpodctl >/dev/null 2>&1; then
    curl -sSL https://raw.githubusercontent.com/runpod/runpodctl/main/install.sh | bash || true
fi

echo "=== 3. Pulling Skill 2 place bundle + Skills 3-4 door bundle + Skill 1 (M1-R0) checkpoint ==="
"$VENV/bin/python" - <<PY
import os
from huggingface_hub import hf_hub_download, snapshot_download

tok = os.environ["HF_TOKEN"]
for repo, fn in (
    ("$HF_PLACE_DATA_REPO", "s2_place_bundle.tar.gz"),
    ("$HF_DOOR_DATA_REPO", "s2_door_bundle.tar.gz"),
):
    p = hf_hub_download(repo_id=repo, repo_type="dataset", filename=fn, local_dir="$WS", token=tok)
    print("Downloaded:", p, flush=True)

snapshot_download(
    repo_id="$HF_SKILL1_MODEL_REPO",
    repo_type="model",
    allow_patterns=["checkpoints/step_015000_ema/**"],
    local_dir="$SKILL1_CKPT",
    token=tok,
)
snapshot_download("lerobot/smolvla_base", local_dir="$BASE")
snapshot_download("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", local_dir="$PROC")
print("All models & bundles downloaded.", flush=True)
PY

echo "=== 4. Unpacking bundles & hardware-EGL rendering all 480 episodes ==="
tar -xzf "$WS/s2_place_bundle.tar.gz" -C "$WS/"
rm -f "$WS/s2_place_bundle.tar.gz"
tar -xzf "$WS/s2_door_bundle.tar.gz" -C "$WS/"
rm -f "$WS/s2_door_bundle.tar.gz"
rm -rf "$WS/stretch4-hierarchical-vla/pipeline" "$WS/stretch4-hierarchical-vla/sim_door" "$WS/stretch4-hierarchical-vla/cloud"
mv "$WS/pipeline" "$WS/sim_door" "$WS/cloud" "$WS/stretch4-hierarchical-vla/"

RENDER_WORKERS="${RENDER_WORKERS:-8}"
MUJOCO_GL=egl "$VENV/bin/python" -u "$WS/stretch4-hierarchical-vla/pipeline/m1_render_qpos.py" \
    --data-dir "$WS/data_s2_place" --models-dir "$WS/models_3mjb" --n-workers "$RENDER_WORKERS" --keep-qpos
MUJOCO_GL=egl "$VENV/bin/python" -u "$WS/stretch4-hierarchical-vla/sim_door/s2_render_door_qpos.py" \
    --data-dir "$WS/data_door_240" --project-root "$WS/sim_kit/mobile_bc_teaching_v1" --n-workers "$RENDER_WORKERS" --keep-qpos

echo "=== 4b. GATE 1: Hard Pixel-Parity Check (abs_diff <= 2.0 on all 3 cameras, both datasets) ==="
mkdir -p "$WS/models_eval_cache"
MUJOCO_GL=egl "$VENV/bin/python" -u "$WS/stretch4-hierarchical-vla/pipeline/s2_verify_pixel_parity.py" \
    --mode place --data-dir "$WS/data_s2_place" \
    --project-root "$WS/sim_kit/mobile_bc_teaching_v1" \
    --models-dir "$WS/models_eval_cache" --episodes 3 --max-abs-diff 2.0
MUJOCO_GL=egl "$VENV/bin/python" -u "$WS/stretch4-hierarchical-vla/pipeline/s2_verify_pixel_parity.py" \
    --mode door --data-dir "$WS/data_door_240" \
    --project-root "$WS/sim_kit/mobile_bc_teaching_v1" \
    --episodes 3 --max-abs-diff 2.0

echo "=== 5. Byte-verifying all rendered episodes + pre-flight bucket audits ==="
"$VENV/bin/python" - <<PY
import json
from pathlib import Path
import numpy as np

cams = ("fridge", "overview", "wrist")
for label, root, min_n in (("data_s2_place", Path("$WS/data_s2_place"), 200), ("data_door_240", Path("$WS/data_door_240"), 200)):
    n_ep = 0
    bad = []
    for mp in sorted(root.glob("*/meta.json")):
        ep = mp.parent
        if not json.loads(mp.read_text()).get("accepted"):
            continue
        n_ep += 1
        with np.load(ep / "traj.npz", allow_pickle=False) as z:
            for c in cams:
                f = ep / f"cam_{c}.bin"
                if not f.exists() or int(z[f"off_{c}"][-1]) != f.stat().st_size:
                    bad.append(f"{ep.name}:{c}")
    print(json.dumps({"dataset": label, "verified_episodes": n_ep, "bad_count": len(bad)}))
    assert n_ep >= min_n and not bad, f"{label} verification failed: n_ep={n_ep} bad={bad[:5]}"
PY

"$VENV/bin/python" "$WS/stretch4-hierarchical-vla/pipeline/s2_train_skill.py" \
    --skill-mode place_counter --data-dir "$WS/data_s2_place" \
    --base-model "$BASE" --processor "$PROC" --output "$WS/outputs/audit_place" --audit-only
"$VENV/bin/python" "$WS/stretch4-hierarchical-vla/pipeline/s2_train_skill.py" \
    --skill-mode fridge_door --data-dir "$WS/data_door_240" \
    --base-model "$BASE" --processor "$PROC" --output "$WS/outputs/audit_door" --audit-only

echo "=== System 2 + System 1 Cloud Setup COMPLETE ==="
