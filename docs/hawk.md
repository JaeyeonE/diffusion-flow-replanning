# Hawk Slurm workflow

The reported replanning sweep ran as one Slurm job with two A100 40 GB GPUs and four CPU cores per worker. Worker 0 ran Can, Lift, Square and ToolHang. Worker 1 ran Transport. Each worker ran validation, the H=8 reference and the H=2 sweep in that order. Every task stayed on one GPU.

The [batch template](../configs/jyheo-replanning-hawk.sbatch) takes an absolute path to a config file. The config points to the orchestration checkout, a separate frozen evaluation source, Python environment, baseline metadata, source manifest, checkpoint inventory and validation banks. Path maps let the runner verify inputs after moving the archive between machines.

```bash
python scripts/hawk_replanning.py prepare --config "$CONFIG"
sbatch --test-only configs/jyheo-replanning-hawk.sbatch "$CONFIG"
```

The worker verifies its Slurm allocation and the input hashes before running. After both workers finish, use `python scripts/hawk_replanning.py analyze --config "$CONFIG" --out "$ANALYSIS_DIR"` for the paired report. Use the [portable runner](experiments.md) to repeat the grid from a fresh checkout.
