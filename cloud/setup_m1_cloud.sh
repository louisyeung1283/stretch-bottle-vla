#!/usr/bin/env bash
set -euo pipefail

WS="${M1_WS:-/workspace/m1_cloud}"
VENV="$WS/.venv-vla"
BASE="$WS/smolvla_base/base"
PROC="$WS/smolvla_base/processor"
S3_CKPT="$WS/stage3_ckpt"
: "${HF_TOKEN:?Set HF_TOKEN (private Hugging Face write token)}"
: "${HF_M1_DATA_REPO:?Set HF_M1_DATA_REPO (e.g. user/stretch4-m1-data-240)}"
: "${HF_STAGE3_REPO:?Set HF_STAGE3_REPO (e.g. user/stretch4-smolvla-450m-stage3)}"

mkdir -p "$WS/outputs" "$WS/smolvla_base" "$WS/stretch4-hierarchical-vla" "$S3_CKPT"

echo "=== 1. Creating .venv-vla (LeRobot 0.4.4 + transformers 4.57.1 + MuJoCo 3.5.0 EGL) ==="
python3 -m venv "$VENV" --system-site-packages
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q "lerobot==0.4.4" "transformers==4.57.1" "mujoco==3.5.0" "num2words" "huggingface_hub" "hf_xet" "safetensors" "pillow" "accelerate" "scipy"

echo "=== 2. Installing runpodctl for optional pod-side self-termination ==="
if ! command -v runpodctl >/dev/null 2>&1; then
    curl -sSL https://raw.githubusercontent.com/runpod/runpodctl/main/install.sh | bash || true
fi

echo "=== 3. Pulling compact M1 bundle (~95 MB) + Stage 3 warm-start + SmolVLA base ==="
"$VENV/bin/python" - <<PY
import os
from huggingface_hub import hf_hub_download, snapshot_download

tok = os.environ["HF_TOKEN"]
p = hf_hub_download(repo_id="$HF_M1_DATA_REPO", repo_type="dataset", filename="m1_bundle_240.tar.gz", local_dir="$WS", token=tok)
print("Downloaded M1 bundle:", p, flush=True)

snapshot_download(
    repo_id="$HF_STAGE3_REPO",
    repo_type="model",
    allow_patterns=["checkpoints/step_010000_ema/**"],
    local_dir="$S3_CKPT",
    token=tok,
)
snapshot_download("lerobot/smolvla_base", local_dir="$BASE")
snapshot_download("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", local_dir="$PROC")
print("All models & bundle ready.", flush=True)
PY

echo "=== 4. Unpacking M1 bundle & hardware-EGL rendering 240 episodes from verified qpos ==="
tar -xzf "$WS/m1_bundle_240.tar.gz" -C "$WS/"
rm -f "$WS/m1_bundle_240.tar.gz"
rm -rf "$WS/stretch4-hierarchical-vla/pipeline" "$WS/stretch4-hierarchical-vla/cloud"
mv "$WS/pipeline" "$WS/cloud" "$WS/stretch4-hierarchical-vla/"

RENDER_WORKERS="${RENDER_WORKERS:-6}"
MUJOCO_GL=egl "$VENV/bin/python" -u "$WS/stretch4-hierarchical-vla/pipeline/m1_render_qpos.py" \
    --data-dir "$WS/data_240" \
    --models-dir "$WS/models_3mjb" \
    --n-workers "$RENDER_WORKERS"

echo "=== 5. Byte-verifying every rendered episode + running hard sampling audit ==="
"$VENV/bin/python" - <<PY
import json
from pathlib import Path
import numpy as np

root = Path("$WS/data_240")
cams = ("fridge", "overview", "wrist")
n_ep = 0
bad = []
for mp in sorted(root.glob("*/meta.json")):
    ep = mp.parent
    m = json.loads(mp.read_text())
    if not m.get("accepted"):
        continue
    n_ep += 1
    with np.load(ep / "traj.npz", allow_pickle=False) as z:
        for c in cams:
            f = ep / f"cam_{c}.bin"
            if not f.exists() or int(z[f"off_{c}"][-1]) != f.stat().st_size:
                bad.append(f"{ep.name}:{c}")
print(json.dumps({"verified_episodes": n_ep, "bad_count": len(bad), "bad_sample": bad[:5]}))
assert n_ep >= 230 and not bad, f"Render verification failed: n_ep={n_ep}, bad={bad[:5]}"
PY

"$VENV/bin/python" "$WS/stretch4-hierarchical-vla/pipeline/m1_train_vla.py" \
    --data-dirs "$WS/data_240" \
    --base-model "$BASE" \
    --processor "$PROC" \
    --output "$WS/outputs/m1_audit_check" \
    --audit-only

echo "=== M1 Cloud Setup COMPLETE — ready for run_m1_cloud.sh ==="
