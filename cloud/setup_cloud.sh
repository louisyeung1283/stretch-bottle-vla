#!/usr/bin/env bash
set -euo pipefail

ROOT="$(pwd)"
PROJ="$ROOT/mobile_bc_teaching_v1"
REPO="$ROOT/stretch4-hierarchical-vla"
export MUJOCO_GL=egl
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

echo "=== 1. System libraries (headless EGL + FFmpeg + tmux) ==="
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
  libegl1 libgl1 libgles2 libglvnd0 libosmesa6 libglew-dev ffmpeg tmux git curl rsync >/dev/null

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

echo "=== 2. Simulator venv (.venv: Python 3.12 + MuJoCo 3.5.0 + SB3 teacher) ==="
if [ ! -x "$ROOT/.venv/bin/python" ]; then
  uv venv --python 3.12 "$ROOT/.venv"
  uv pip install --python "$ROOT/.venv/bin/python" \
    torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
  uv pip install --python "$ROOT/.venv/bin/python" \
    mujoco==3.5.0 numpy==2.2.5 scipy pillow imageio imageio-ffmpeg \
    gymnasium==1.4.0 stable-baselines3==2.9.2 av==15.1.0 pyarrow
fi

echo "=== 3. VLA training venv (.venv-vla: Python 3.12 + LeRobot 0.4.4 + CUDA Torch) ==="
if [ ! -x "$ROOT/.venv-vla/bin/python" ]; then
  CUDA_VER=$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9]*\.[0-9]*\).*/\1/p' | head -1)
  CUDA_MAJ=${CUDA_VER%%.*}
  CUDA_MIN=${CUDA_VER#*.}
  if [ "${CUDA_MAJ:-12}" -gt 12 ] || { [ "${CUDA_MAJ:-12}" -eq 12 ] && [ "${CUDA_MIN:-4}" -ge 8 ]; }; then
    TORCH_IDX="https://download.pytorch.org/whl/cu128"
    TORCH_SPEC="torch==2.10.0 torchvision==0.25.0"
  elif [ "${CUDA_MAJ:-12}" -eq 12 ] && [ "${CUDA_MIN:-4}" -ge 6 ]; then
    TORCH_IDX="https://download.pytorch.org/whl/cu126"
    TORCH_SPEC="torch==2.9.1 torchvision==0.24.1"
  else
    TORCH_IDX="https://download.pytorch.org/whl/cu124"
    TORCH_SPEC="torch==2.6.0 torchvision==0.21.0"
  fi
  echo "Detected driver CUDA ${CUDA_VER:-unknown} -> using $TORCH_IDX ($TORCH_SPEC)"
  uv venv --python 3.12 "$ROOT/.venv-vla"
  uv pip install --python "$ROOT/.venv-vla/bin/python" $TORCH_SPEC --index-url "$TORCH_IDX"
  uv pip install --python "$ROOT/.venv-vla/bin/python" \
    lerobot==0.4.4 transformers==4.57.1 av==15.1.0 datasets==4.1.1 peft huggingface_hub pyarrow scipy
fi

echo "=== 4. Download pinned SmolVLA base weights + processor ==="
CK="$PROJ/full_task_demos_v1/checkpoints/smolvla_base"
mkdir -p "$CK"
"$ROOT/.venv-vla/bin/python" - <<PY
import json
from pathlib import Path
from huggingface_hub import snapshot_download

pins = json.loads(Path("$REPO/cloud/smolvla_pins.json").read_text())
ck = Path("$CK")
if not (ck / "base/model.safetensors").exists():
    snapshot_download(repo_id=pins["policy"]["repo_id"], revision=pins["policy"]["revision"],
                      local_dir=str(ck / "base"))
if not (ck / "processor/tokenizer.json").exists():
    snapshot_download(repo_id=pins["backbone"]["repo_id"], revision=pins["backbone"]["revision"],
                      local_dir=str(ck / "processor"),
                      allow_patterns=["*.json", "*.txt", "*.model", "*tokenizer*"])
print("SmolVLA checkpoints ready:", ck)
PY

echo "=== 5. Build 63 household fridge MuJoCo models (lower/middle/upper x 50-70mm) ==="
mkdir -p "$ROOT/stage1_out"
"$ROOT/.venv/bin/python" "$REPO/pipeline/collect_wide.py" \
  --project-root "$PROJ" --output "$ROOT/stage1_out/demos" \
  --region "$PROJ/full_task_demos_v1/outputs/spread_v1/region.json" \
  --build-models-only

echo "=== 6. Sanity check GPU + headless EGL + Teacher + LeRobot ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$ROOT/.venv/bin/python" - <<PY
import sys
from pathlib import Path
import mujoco
import numpy as np

sys.path[:0] = ["$REPO/pipeline", "$PROJ/full_task_demos_v1/spread_v1", "$PROJ/full_task_demos_v1"]
from wide_teacher import make_wide_teacher

models = Path("$ROOT/stage1_out/demos")
case = {"id": "check", "shelf": "middle", "shelf_top_m": 0.72, "diameter_mm": 60, "bottle_xy": [0.0, -1.40], "seed": 1}
env = make_wide_teacher(case, models, open_target=0.40)
env.reset(seed=1)
obs, _, _, _, _ = env.step(np.zeros(9, dtype=np.float32))
cam = env.robot.model.camera(0).name
r = mujoco.Renderer(env.robot.model, height=120, width=160)
r.update_scene(env.robot.data, camera=cam)
img = r.render()
assert img.shape == (120, 160, 3) and img.mean() > 5.0, f"Bad EGL render: {img.shape}, mean={img.mean()}"
r.close()
env.close()
print("Sim + Teacher + EGL OK:", mujoco.__version__, "cam=", cam, "obs=", obs.shape, "render_mean=", round(float(img.mean()), 1))
PY
"$ROOT/.venv-vla/bin/python" -c "import torch, lerobot, av; assert torch.cuda.is_available(); print('VLA OK:', torch.__version__, 'GPU:', torch.cuda.get_device_name(0), 'lerobot:', lerobot.__version__)"
echo "=== Cloud setup complete ==="
