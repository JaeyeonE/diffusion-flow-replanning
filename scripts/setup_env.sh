#!/usr/bin/env bash
# Creates an isolated venv on a Linux CUDA host. Never uses sudo and never
# installs into the system/global interpreter.
#
# Required (choose the PyTorch wheel matching your CUDA driver):
#   TORCH_INDEX_URL  PyTorch wheel index URL for your CUDA version
#   TORCH_SPEC       e.g. "torch==<ver> torchvision==<ver>"
# Optional:
#   VENV (default .venv), DOWNLOAD_DATASET=1, DATA_DIR (default data)
#   CUDA_VISIBLE_DEVICES, MUJOCO_GL (default egl), MUJOCO_EGL_DEVICE_ID are
#   respected if already set, both here and after venv activation.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${VENV:-$ROOT/.venv}"
DATA_DIR="${DATA_DIR:-$ROOT/data}"
TS="$(date +%Y%m%d_%H%M%S)"
mkdir -p "$ROOT/logs"
LOG="$ROOT/logs/setup_$TS.log"
exec > >(tee -a "$LOG") 2>&1
echo "[setup] log: $LOG"

[[ "$(uname -s)" == "Linux" ]] || { echo "[setup] Linux only"; exit 1; }
[[ "$(id -u)" != "0" ]] || { echo "[setup] do not run as root"; exit 1; }

PY=""
for cand in python3.11 python3.10; do
  if command -v "$cand" >/dev/null 2>&1; then PY="$(command -v "$cand")"; break; fi
done
[[ -n "$PY" ]] || { echo "[setup] need python3.10 or python3.11"; exit 1; }
echo "[setup] base interpreter: $PY ($("$PY" --version))"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
echo "[setup] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-<unset>}" \
  "MUJOCO_GL=$MUJOCO_GL MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID-<unset>}"

if [[ -z "${TORCH_INDEX_URL:-}" || -z "${TORCH_SPEC:-}" ]]; then
  echo "[setup] set TORCH_INDEX_URL and TORCH_SPEC explicitly"
  exit 1
fi

[[ -d "$VENV" ]] || "$PY" -m venv "$VENV"
VPY="$VENV/bin/python"
"$VPY" -c 'import sys; assert sys.prefix != sys.base_prefix, "not a venv"; assert (3,10) <= sys.version_info[:2] < (3,12), "venv requires Python 3.10 or 3.11"'
PIP=("$VPY" -m pip)
"${PIP[@]}" install --upgrade pip

# shellcheck disable=SC2086
"${PIP[@]}" install --index-url "$TORCH_INDEX_URL" $TORCH_SPEC

# keep later installs from replacing the chosen torch build
CONSTRAINTS="$ROOT/logs/constraints_$TS.txt"
"${PIP[@]}" freeze | grep -iE '^(torch|torchvision)==' > "$CONSTRAINTS"
echo "numpy<2" >> "$CONSTRAINTS"
"${PIP[@]}" install -c "$CONSTRAINTS" \
  "numpy<2" "mujoco==3.2.7" "robosuite==1.5.1" \
  "diffusers==0.11.1" "huggingface_hub==0.23.4" "transformers==4.41.2" \
  h5py imageio imageio-ffmpeg six
"${PIP[@]}" install -c "$CONSTRAINTS" -e "$ROOT/vendor/robomimic"
"${PIP[@]}" install -c "$CONSTRAINTS" -e "$ROOT"

# Only fill in a default renderer; never override the caller's GPU selection.
cat > "$VENV/policy_study_env.sh" <<'EOF'
export MUJOCO_GL="${MUJOCO_GL:-egl}"
EOF
grep -q policy_study_env.sh "$VENV/bin/activate" || \
  echo "source \"$VENV/policy_study_env.sh\"" >> "$VENV/bin/activate"

"$VPY" - <<'EOF'
import os, numpy, torch, mujoco, robosuite, robomimic, diffusers
from robomimic.config import config_factory

config_factory("diffusion_policy")
print("numpy", numpy.__version__, "torch", torch.__version__, "cuda", torch.version.cuda)
print("mujoco", mujoco.__version__, "robosuite", robosuite.__version__,
      "robomimic", robomimic.__version__, "diffusers", diffusers.__version__)
assert torch.cuda.is_available(), "CUDA not available in venv torch"
dev = torch.cuda.current_device()
print("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
      "visible", torch.cuda.device_count())
print(f"cuda:{dev}", torch.cuda.get_device_name(dev),
      "capability", torch.cuda.get_device_capability(dev),
      "memory_GiB", round(torch.cuda.get_device_properties(dev).total_memory / 2**30, 1))
x = torch.ones(8, device=f"cuda:{dev}") * 2
torch.cuda.synchronize(dev)
assert float(x.sum()) == 16.0
EOF

if [[ "${DOWNLOAD_DATASET:-0}" == "1" ]]; then
  # path comes from robomimic's DATASET_REGISTRY, not a guessed filename
  "$VPY" - "$DATA_DIR" <<'EOF'
import hashlib, sys
from huggingface_hub import hf_hub_download
from robomimic import DATASET_REGISTRY, HF_REPO_ID
rel = DATASET_REGISTRY["can"]["ph"]["low_dim"]["url"]
print(f"[setup] https://huggingface.co/datasets/{HF_REPO_ID}/resolve/main/{rel}")
path = hf_hub_download(repo_id=HF_REPO_ID, filename=rel, repo_type="dataset", local_dir=sys.argv[1])
h = hashlib.sha256()
with open(path, "rb") as f:
    for block in iter(lambda: f.read(1 << 20), b""):
        h.update(block)
print(f"[setup] dataset {path} sha256 {h.hexdigest()}")
EOF
fi

"${PIP[@]}" freeze > "$ROOT/logs/freeze_$TS.txt"
echo "[setup] done. freeze: logs/freeze_$TS.txt  activate: source $VENV/bin/activate"
