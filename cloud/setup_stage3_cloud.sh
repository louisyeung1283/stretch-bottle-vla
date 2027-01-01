#!/usr/bin/env bash
set -euo pipefail

WS="${STAGE3_WS:-/workspace/stage3_cloud}"
VENV="$WS/.venv-vla"
BASE="$WS/smolvla_base/base"
PROC="$WS/smolvla_base/processor"
HF_DATA_REPO="${HF_DATA_REPO:?Set HF_DATA_REPO=your_user/stretch4-stage3-data-r0-v2}"
: "${HF_TOKEN:?Set HF_TOKEN (private Hugging Face write token)}"

mkdir -p "$WS/outputs" "$WS/smolvla_base" "$WS/stretch4-hierarchical-vla"

echo "=== 1. Creating .venv-vla and installing LeRobot 0.4.4 + transformers 4.57.1 + num2words ==="
python3 -m venv "$VENV" --system-site-packages
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q "lerobot==0.4.4" "transformers==4.57.1" "num2words" "huggingface_hub" "hf_xet" "safetensors" "pillow" "accelerate" "scipy"

echo "=== 2. Installing runpodctl >= 3.1.1 for reliable pod-side self-termination ==="
if ! command -v runpodctl >/dev/null 2>&1 || ! runpodctl version 2>/dev/null | grep -qE '^runpodctl v?3\.'; then
    curl -sSL https://raw.githubusercontent.com/runpod/runpodctl/main/install.sh | bash || true
fi
runpodctl version || true

echo "=== 3. Pulling data_r0_v2 + scripts from private HF dataset ($HF_DATA_REPO) at datacenter speed ==="
"$VENV/bin/python" - <<PY
import os
from huggingface_hub import hf_hub_download, snapshot_download

tar_path = hf_hub_download(
    repo_id="$HF_DATA_REPO",
    repo_type="dataset",
    filename="stage3_bundle.tar",
    local_dir="$WS",
    token=os.environ["HF_TOKEN"],
)
print("Downloaded bundle:", tar_path)
snapshot_download("lerobot/smolvla_base", local_dir="$BASE")
snapshot_download("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", local_dir="$PROC")
print("SmolVLA base & processor ready:", "$BASE", "$PROC")
PY

echo "=== 4. Unpacking stage3_bundle.tar and freeing archive disk ==="
tar -xf "$WS/stage3_bundle.tar" -C "$WS/"
mv "$WS/pipeline" "$WS/cloud" "$WS/stretch4-hierarchical-vla/"
rm -f "$WS/stage3_bundle.tar"

echo "=== 5. Sanity check GPU + HF auth + disk ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h /workspace | tail -n 1
"$VENV/bin/python" -c "import torch, lerobot, transformers, num2words, huggingface_hub as h; print('OK:', torch.__version__, torch.cuda.get_device_name(), 'lerobot:', lerobot.__version__, 'hf_user:', h.HfApi().whoami()['name'])"
echo "=== Sleep-proof Stage 3 cloud setup complete! ==="
