#!/usr/bin/env bash
set -euo pipefail

WS="${STAGE4_WS:-/workspace/stage4_cloud}"
VENV="$WS/.venv-vla"
BASE="$WS/smolvla_base/base"
PROC="$WS/smolvla_base/processor"
S4_V2_CKPT="$WS/stage4_v2_ckpt"
: "${HF_V1_DATA_REPO:?Set HF_V1_DATA_REPO}"
: "${HF_V2_DATA_REPO:?Set HF_V2_DATA_REPO}"
: "${HF_V3_DATA_REPO:?Set HF_V3_DATA_REPO}"
: "${HF_STAGE4_V2_REPO:?Set HF_STAGE4_V2_REPO}"
: "${HF_TOKEN:?Set HF_TOKEN (private Hugging Face write token)}"

mkdir -p "$WS/outputs" "$WS/smolvla_base" "$WS/stretch4-hierarchical-vla" "$S4_V2_CKPT"

echo "=== 1. Creating .venv-vla and installing LeRobot 0.4.4 + transformers 4.57.1 + num2words ==="
python3 -m venv "$VENV" --system-site-packages
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q "lerobot==0.4.4" "transformers==4.57.1" "num2words" "huggingface_hub" "hf_xet" "safetensors" "pillow" "accelerate" "scipy"

echo "=== 2. Installing runpodctl >= 3.1.1 for reliable pod-side self-termination ==="
if ! command -v runpodctl >/dev/null 2>&1 || ! runpodctl version 2>/dev/null | grep -qE '^runpodctl v?3\.'; then
    curl -sSL https://raw.githubusercontent.com/runpod/runpodctl/main/install.sh | bash || true
fi
runpodctl version || true

echo "=== 3. Pulling v1/v2 base JPEGs + v3 delta (DAgger + labels) + v2 step_004000_ema ==="
"$VENV/bin/python" - <<PY
import os
from huggingface_hub import hf_hub_download, snapshot_download

tok = os.environ["HF_TOKEN"]
for repo, fn in (
    ("$HF_V1_DATA_REPO", "stage4_bundle.tar"),
    ("$HF_V2_DATA_REPO", "stage4_v2_delta.tar"),
    ("$HF_V3_DATA_REPO", "stage4_v3_delta.tar"),
):
    p = hf_hub_download(repo_id=repo, repo_type="dataset", filename=fn, local_dir="$WS", token=tok)
    print("Downloaded:", p, flush=True)

snapshot_download(
    repo_id="$HF_STAGE4_V2_REPO",
    repo_type="model",
    allow_patterns=["checkpoints/step_004000_ema/**"],
    local_dir="$S4_V2_CKPT",
    token=tok,
)
print("Stage 4 v2 step_004000_ema ready:", "$S4_V2_CKPT/checkpoints/step_004000_ema", flush=True)
snapshot_download("lerobot/smolvla_base", local_dir="$BASE")
snapshot_download("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", local_dir="$PROC")
print("SmolVLA base & processor ready.", flush=True)
PY

echo "=== 4. Unpacking & assembling spliced data_v3_base + data_v3_dagger (freeing tars immediately) ==="
tar -xf "$WS/stage4_bundle.tar" -C "$WS/" --wildcards 'data_r0/s1_*' 'data_r0/bk_*'
rm -f "$WS/stage4_bundle.tar"
tar -xf "$WS/stage4_v2_delta.tar" -C "$WS/" --wildcards 'data_v2/mh_*' 'data_v2/vx_*'
rm -f "$WS/stage4_v2_delta.tar"
tar -xf "$WS/stage4_v3_delta.tar" -C "$WS/"
rm -f "$WS/stage4_v3_delta.tar"
rm -rf "$WS/stretch4-hierarchical-vla/pipeline" "$WS/stretch4-hierarchical-vla/cloud"
mv "$WS/pipeline" "$WS/cloud" "$WS/stretch4-hierarchical-vla/"

"$VENV/bin/python" - <<PY
import json, os, shutil
from pathlib import Path
import numpy as np

ws = Path("$WS")
v1 = ws / "data_r0"
v2 = ws / "data_v2"
v3_base = ws / "data_v3_base"
v3_dag = ws / "data_v3_dagger"
cams = ("fridge", "overview", "wrist")

spliced = 0
linked = 0
for ep in sorted(v3_base.iterdir()):
    if not ep.is_dir() or not (ep / "meta.json").exists():
        continue
    m = json.loads((ep / "meta.json").read_text())
    if ep.name.startswith("s1_"):
        src = v1 / ep.name
        hr = m.get("spliced_hold_range")
        if hr is not None:
            h0, h1 = int(hr[0]), int(hr[1])
            with np.load(src / "traj.npz", allow_pickle=False) as z_old:
                for c in cams:
                    dst_f = ep / f"cam_{c}.bin"
                    if dst_f.exists():
                        continue
                    offs_old = z_old[f"off_{c}"].astype(np.int64)
                    b_start = int(offs_old[h0])
                    b_end = int(offs_old[h1 + 1])
                    with (src / f"cam_{c}.bin").open("rb") as fin, dst_f.open("wb") as fout:
                        if b_start > 0:
                            fout.write(fin.read(b_start))
                        fin.seek(b_end)
                        shutil.copyfileobj(fin, fout, length=1024 * 1024)
            spliced += 1
        else:
            for c in cams:
                dst_f = ep / f"cam_{c}.bin"
                if not dst_f.exists():
                    os.link(src / f"cam_{c}.bin", dst_f)
                    linked += 1
    elif ep.name.startswith("bk_"):
        src = v1 / ep.name
        for c in cams:
            dst_f = ep / f"cam_{c}.bin"
            if not dst_f.exists():
                os.link(src / f"cam_{c}.bin", dst_f)
                linked += 1
    elif ep.name.startswith(("mh_", "vx_")):
        src = v2 / ep.name
        for c in cams:
            dst_f = ep / f"cam_{c}.bin"
            if not dst_f.exists():
                os.link(src / f"cam_{c}.bin", dst_f)
                linked += 1

shutil.rmtree(v1, ignore_errors=True)
shutil.rmtree(v2, ignore_errors=True)

bad = []
n_base = n_dag = 0
for label, root in (("base", v3_base), ("dagger", v3_dag)):
    if not root.exists():
        continue
    for mp in sorted(root.glob("*/meta.json")):
        ep = mp.parent
        m = json.loads(mp.read_text())
        if not m.get("accepted"):
            continue
        if label == "base":
            n_base += 1
        else:
            n_dag += 1
        with np.load(ep / "traj.npz", allow_pickle=False) as z:
            for c in cams:
                f = ep / f"cam_{c}.bin"
                if not f.exists() or int(z[f"off_{c}"][-1]) != f.stat().st_size:
                    bad.append(f"{label}/{ep.name}:{c}")

print(json.dumps({
    "assembled_v3_base": n_base,
    "assembled_v3_dagger": n_dag,
    "s1_spliced_on_pod": spliced,
    "hardlinked_cams": linked,
    "bad": bad[:10],
}))
assert not bad and n_base == 397 and n_dag >= 40, f"Assembly check failed: base={n_base} dag={n_dag} bad={bad[:5]}"
PY

echo "=== 5. Sanity check GPU + HF auth + disk ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h /workspace | tail -n 1
"$VENV/bin/python" -c "import torch, lerobot, transformers, num2words, huggingface_hub as h; print('OK:', torch.__version__, torch.cuda.get_device_name(), 'lerobot:', lerobot.__version__, 'hf_user:', h.HfApi().whoami()['name'])"
echo "=== Sleep-proof Stage 4 v3 cloud setup complete! ==="
