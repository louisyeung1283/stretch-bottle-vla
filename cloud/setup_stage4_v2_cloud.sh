#!/usr/bin/env bash
set -euo pipefail

WS="${STAGE4_WS:-/workspace/stage4_cloud}"
VENV="$WS/.venv-vla"
BASE="$WS/smolvla_base/base"
PROC="$WS/smolvla_base/processor"
S4_V1_CKPT="$WS/stage4_v1_ckpt"
: "${HF_V1_DATA_REPO:?Set HF_V1_DATA_REPO}"
: "${HF_V2_DATA_REPO:?Set HF_V2_DATA_REPO}"
: "${HF_STAGE4_V1_REPO:?Set HF_STAGE4_V1_REPO}"
: "${HF_TOKEN:?Set HF_TOKEN (private Hugging Face write token)}"

mkdir -p "$WS/outputs" "$WS/smolvla_base" "$WS/stretch4-hierarchical-vla" "$S4_V1_CKPT"

echo "=== 1. Creating .venv-vla and installing LeRobot 0.4.4 + transformers 4.57.1 + num2words ==="
python3 -m venv "$VENV" --system-site-packages
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q "lerobot==0.4.4" "transformers==4.57.1" "num2words" "huggingface_hub" "hf_xet" "safetensors" "pillow" "accelerate" "scipy"

echo "=== 2. Installing runpodctl >= 3.1.1 for reliable pod-side self-termination ==="
if ! command -v runpodctl >/dev/null 2>&1 || ! runpodctl version 2>/dev/null | grep -qE '^runpodctl v?3\.'; then
    curl -sSL https://raw.githubusercontent.com/runpod/runpodctl/main/install.sh | bash || true
fi
runpodctl version || true

echo "=== 3. Pulling Stage 4 v1 base JPEGs + v2 delta + v1 step_012000_ema from private HF repos ==="
"$VENV/bin/python" - <<PY
import os
from huggingface_hub import hf_hub_download, snapshot_download

tok = os.environ["HF_TOKEN"]
tar_v1 = hf_hub_download(
    repo_id="$HF_V1_DATA_REPO",
    repo_type="dataset",
    filename="stage4_bundle.tar",
    local_dir="$WS",
    token=tok,
)
print("Downloaded v1 base bundle:", tar_v1, flush=True)
tar_v2 = hf_hub_download(
    repo_id="$HF_V2_DATA_REPO",
    repo_type="dataset",
    filename="stage4_v2_delta.tar",
    local_dir="$WS",
    token=tok,
)
print("Downloaded v2 delta bundle:", tar_v2, flush=True)
snapshot_download(
    repo_id="$HF_STAGE4_V1_REPO",
    repo_type="model",
    allow_patterns=["checkpoints/step_012000_ema/**"],
    local_dir="$S4_V1_CKPT",
    token=tok,
)
print("Stage 4 v1 resume checkpoint ready:", "$S4_V1_CKPT/checkpoints/step_012000_ema", flush=True)
snapshot_download("lerobot/smolvla_base", local_dir="$BASE")
snapshot_download("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", local_dir="$PROC")
print("SmolVLA base & processor ready:", "$BASE", "$PROC", flush=True)
PY

echo "=== 4. Unpacking v1 base JPEGs + v2 delta and hardlinking shared s1_*/bk_* blobs ==="
tar -xf "$WS/stage4_bundle.tar" -C "$WS/" --wildcards 'data_r0/s1_*' 'data_r0/bk_*'
rm -f "$WS/stage4_bundle.tar"
tar -xf "$WS/stage4_v2_delta.tar" -C "$WS/"
rm -f "$WS/stage4_v2_delta.tar"
rm -rf "$WS/stretch4-hierarchical-vla/pipeline" "$WS/stretch4-hierarchical-vla/cloud"
mv "$WS/pipeline" "$WS/cloud" "$WS/stretch4-hierarchical-vla/"

"$VENV/bin/python" - <<PY
import json, os, shutil
from pathlib import Path
import numpy as np

ws = Path("$WS")
v1 = ws / "data_r0"
v2 = ws / "data_v2"
cams = ("fridge", "overview", "wrist")
linked = 0
for ep in sorted(v2.iterdir()):
    if not ep.is_dir() or not (ep / "meta.json").exists():
        continue
    if ep.name.startswith(("s1_", "bk_")):
        src = v1 / ep.name
        for c in cams:
            dst_f = ep / f"cam_{c}.bin"
            if not dst_f.exists():
                os.link(src / f"cam_{c}.bin", dst_f)
                linked += 1
shutil.rmtree(v1, ignore_errors=True)

# Byte-exact verification of assembled data_v2
bad = []
n_eps = 0
for mp in sorted(v2.glob("*/meta.json")):
    ep = mp.parent
    m = json.loads(mp.read_text())
    if not m.get("accepted"):
        continue
    n_eps += 1
    with np.load(ep / "traj.npz", allow_pickle=False) as z:
        for c in cams:
            f = ep / f"cam_{c}.bin"
            if not f.exists() or int(z[f"off_{c}"][-1]) != f.stat().st_size:
                bad.append(f"{ep.name}:{c}")
print(json.dumps({"assembled_v2_episodes": n_eps, "hardlinked_cam_files": linked, "bad": bad}))
assert not bad and n_eps >= 350, f"Assembly check failed: n_eps={n_eps} bad={bad[:5]}"
PY

echo "=== 5. Sanity check GPU + HF auth + disk ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h /workspace | tail -n 1
"$VENV/bin/python" -c "import torch, lerobot, transformers, num2words, huggingface_hub as h; print('OK:', torch.__version__, torch.cuda.get_device_name(), 'lerobot:', lerobot.__version__, 'hf_user:', h.HfApi().whoami()['name'])"
echo "=== Sleep-proof Stage 4 v2 cloud setup complete! ==="
