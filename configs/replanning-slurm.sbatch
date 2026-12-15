#!/bin/bash
# 1106_replanning-hawk: two independent single-GPU workers in one Slurm job.
#   worker0 (SLURM_PROCID 0): can, square, lift, tool_hang
#   worker1 (SLURM_PROCID 1): transport
# Partition, account and QOS are not set here: pass them as sbatch flags if your site needs them,
# or rely on the site defaults. Submit from a login node after `hawk_replanning.py prepare` passes:
#   sbatch [--partition=P] [--account=A] [--qos=Q] configs/replanning-slurm.sbatch /absolute/path/to/hawk-config.json
# Guide: docs/hawk.md
#SBATCH --job-name=replanning
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --gpus-per-task=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=36:00:00
#SBATCH --no-requeue
#SBATCH --output=%x-%j.out
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "usage: sbatch [sbatch flags] configs/replanning-slurm.sbatch /absolute/path/to/hawk-config.json" >&2
  exit 2
fi
if [ -z "${SLURM_JOB_ID:-}" ]; then
  echo "submit with sbatch; the worker step runs only inside the allocation" >&2
  exit 2
fi
CONFIG=$1
case "$CONFIG" in
  /*) ;;
  *) echo "config path must be absolute: $CONFIG" >&2; exit 2 ;;
esac
if [ ! -f "$CONFIG" ]; then
  echo "config not found: $CONFIG" >&2
  exit 2
fi

# Only the interpreter and the orchestration checkout are read here; the worker validates the rest.
read_field() {
  python3 -I -c '
import json, sys
value = json.load(open(sys.argv[1])).get(sys.argv[2])
if not isinstance(value, str) or not value.startswith("/"):
    sys.exit(sys.argv[2] + " must be an absolute path in the config")
print(value)
' "$CONFIG" "$1"
}
PY=$(read_field python)
TOOLS=$(read_field orchestration_root)

echo "job ${SLURM_JOB_ID} on ${SLURM_JOB_NODELIST:-unknown}; config ${CONFIG}"
srun --ntasks=2 --gpus-per-task=1 --gpu-bind=single:1 --cpus-per-task=4 --cpu-bind=cores \
     --kill-on-bad-exit=1 --label \
     "$PY" -B "$TOOLS/scripts/hawk_replanning.py" worker --config "$CONFIG"
