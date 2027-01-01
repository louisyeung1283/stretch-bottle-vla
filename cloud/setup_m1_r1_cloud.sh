#!/usr/bin/env bash
set -euo pipefail

WS="${M1_WS:-/workspace/m1_r1_cloud}"
VENV="$WS/.venv-vla"
BASE="$WS/smolvla_base/base"
PROC="$WS/smolvla_base/processor"
M1_R0_CKPT="$WS/m1_r0_ckpt"
: "${HF_TOKEN:?Set HF_TOKEN (private Hugging Face write token)}"
: "${HF_M1_DATA_REPO:?Set HF_M1_DATA_REPO (e.g. user/stretch4-m1-data-240)}"
: "${HF_M1_R1_REPO:?Set HF_M1_R1_REPO (e.g. user/stretch4-m1-data-r1)}"
: "${HF_M1_R0_MODEL_REPO:?Set HF_M1_R0_MODEL_REPO (e.g. user/stretch4-smolvla-450m-m1)}"

mkdir -p "$WS/outputs" "$WS/smolvla_base" "$WS/stretch4-hierarchical-vla" "$M1_R0_CKPT"

echo "=== 1. Ensuring EGL runtime + creating .venv-vla ==="
if ! ldconfig -p | grep -q libEGL.so.1; then
    apt-get update -qq && apt-get install -y -qq libegl1 libgl1 libgles2 >/dev/null
fi
python3 -m venv "$VENV" --system-site-packages
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q "lerobot==0.4.4" "transformers==4.57.1" "mujoco==3.5.0" "num2words" "huggingface_hub" "hf_xet" "safetensors" "pillow" "accelerate" "scipy"

echo "=== 2. Installing runpodctl for guaranteed pod-side self-termination ==="
if ! command -v runpodctl >/dev/null 2>&1; then
    curl -sSL https://raw.githubusercontent.com/runpod/runpodctl/main/install.sh | bash || true
fi

echo "=== 3. Pulling base bundle (106 MB) + R1 delta (~25 MB) + M1 R0 step_015000_ema ==="
"$VENV/bin/python" - <<PY
import os
from huggingface_hub import hf_hub_download, snapshot_download

tok = os.environ["HF_TOKEN"]
for repo, fn in (
    ("$HF_M1_DATA_REPO", "m1_bundle_240.tar.gz"),
    ("$HF_M1_R1_REPO", "m1_r1_delta.tar.gz"),
):
    p = hf_hub_download(repo_id=repo, repo_type="dataset", filename=fn, local_dir="$WS", token=tok)
    print("Downloaded:", p, flush=True)

snapshot_download(
    repo_id="$HF_M1_R0_MODEL_REPO",
    repo_type="model",
    allow_patterns=["checkpoints/step_015000_ema/**"],
    local_dir="$M1_R0_CKPT",
    token=tok,
)
snapshot_download("lerobot/smolvla_base", local_dir="$BASE")
snapshot_download("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", local_dir="$PROC")
print("All models & bundles ready.", flush=True)
PY

echo "=== 4. Unpacking & hardware-EGL rendering data_240 + data_r1 ==="
tar -xzf "$WS/m1_bundle_240.tar.gz" -C "$WS/"
rm -f "$WS/m1_bundle_240.tar.gz"
tar -xzf "$WS/m1_r1_delta.tar.gz" -C "$WS/"
rm -f "$WS/m1_r1_delta.tar.gz"
rm -rf "$WS/stretch4-hierarchical-vla/pipeline" "$WS/stretch4-hierarchical-vla/cloud"
mv "$WS/pipeline" "$WS/cloud" "$WS/stretch4-hierarchical-vla/"

RENDER_WORKERS="${RENDER_WORKERS:-8}"
MUJOCO_GL=egl "$VENV/bin/python" -u "$WS/stretch4-hierarchical-vla/pipeline/m1_render_qpos.py" \
    --data-dir "$WS/data_240" --models-dir "$WS/models_3mjb" --n-workers "$RENDER_WORKERS"
MUJOCO_GL=egl "$VENV/bin/python" -u "$WS/stretch4-hierarchical-vla/pipeline/m1_render_qpos.py" \
    --data-dir "$WS/data_r1" --models-dir "$WS/models_3mjb" --n-workers "$RENDER_WORKERS"

echo "=== 5. Byte-verifying all rendered episodes + hard R1 bucket-balance audit ==="
"$VENV/bin/python" - <<PY
import json
from pathlib import Path
import numpy as np

cams = ("fridge", "overview", "wrist")
for label, root in (("data_240", Path("$WS/data_240")), ("data_r1", Path("$WS/data_r1"))):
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
    assert n_ep >= 50 and not bad, f"{label} verification failed: n_ep={n_ep} bad={bad[:5]}"
PY

"$VENV/bin/python" "$WS/stretch4-hierarchical-vla/pipeline/m1_train_vla.py" \
    --data-dirs "$WS/data_240" "$WS/data_r1" \
    --r1-weight 0.45 \
    --base-model "$BASE" \
    --processor "$PROC" \
    --output "$WS/outputs/m1_r1_audit" \
    --steps 6000 --batch-size 12 --grad-accum 3 \
    --audit-only

echo "=== M1-R1 Cloud Setup COMPLETE ==="
