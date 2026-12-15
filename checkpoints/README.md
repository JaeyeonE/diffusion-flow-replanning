# Checkpoints

The studied weights are stored separately. For evaluation, put each checkpoint at `checkpoints/<task>/<method>_seed<seed>/checkpoint.pth`, using the task names in [`configs/`](../configs/) and method names `diffusion` or `flow`. Each checkpoint must contain EMA weights and the action normalization fitted on its training split.

See [training](../docs/multitask_training.md) and the [original SHA-256 inventory](../results/checkpoint-sha256.txt).
