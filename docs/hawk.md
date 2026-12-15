# Hawk Slurm workflow

The reported replanning sweep ran as one Slurm job with two A100 40 GB GPUs and four CPU cores per worker. Worker 0 ran Can, Lift, Square and ToolHang. Worker 1 ran Transport. Each worker ran validation, the H=8 reference and the H=2 sweep in that order. Every task stayed on one GPU.

The [batch template](../configs/replanning-slurm.sbatch) takes an absolute path to a config file. The config points to the orchestration checkout, a separate frozen evaluation source, Python environment, baseline metadata, source manifest, checkpoint inventory and validation banks. Path maps let the runner verify inputs after moving the archive between machines.

Pass the partition, account and QoS your site requires with `sbatch`. Omit a flag to use the scheduler default. The worker records the actual job settings and checks them again during the run.

```bash
python scripts/hawk_replanning.py prepare --config "$CONFIG"
sbatch --test-only --partition="$PARTITION" --account="$ACCOUNT" configs/replanning-slurm.sbatch "$CONFIG"
sbatch --partition="$PARTITION" --account="$ACCOUNT" configs/replanning-slurm.sbatch "$CONFIG"
```

By default each worker GPU must be an A100 with 38000 to 42000 MiB of memory, which matches the reported run. To use another GPU, add an optional `gpu` entry to the config, for example `"gpu": {"family": "H100", "memory_mib": [79000, 82000]}`. The family is matched as part of the device name. Leave the entry out when you resume or analyze the archived A100 run.

The worker verifies its Slurm allocation and the input hashes before running. After both workers finish, use `python scripts/hawk_replanning.py analyze --config "$CONFIG" --out "$ANALYSIS_DIR"` for the paired report. Use the [portable runner](experiments.md) to repeat the grid from a fresh checkout.
