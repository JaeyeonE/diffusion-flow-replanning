# Evaluation configs

The five `*_eval.json` files describe task-specific checkpoints, episode limits and the original sampling sweep. The [study presets](../docs/experiments.md) reuse these configs for the other reported conditions.

The [Slurm guide](../docs/hawk.md) shows which settings to pass to `sbatch`. The [H200 guide](../docs/h200.md) shows how to supply the image, storage and node label when rendering the Kubernetes template.
