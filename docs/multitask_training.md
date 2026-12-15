# Train a checkpoint

Use the [CUDA environment](setup.md) to download the five robomimic v1.5 low-dimensional proficient-human datasets.

```bash
python scripts/prepare_tasks.py --tasks can lift square tool_hang transport --download
```

The preparation script checks action and observation dimensions and verifies the 180/20 demonstration split. Action normalization is fitted on the training split and applied to the validation split.

Each method uses a conditional 1-D U-Net with two observations and a prediction window of 16 actions. Training uses batch size 100, AdamW at (10^{-4}), cosine learning-rate decay, and 200,000 optimizer steps. Diffusion predicts noise on 100 squared-cosine timesteps. Flow matching predicts the velocity along a linear path from Gaussian noise to the normalized action chunk.

This command trains the Can DDIM checkpoint for seed 0. Add `--dry-run` to inspect the resolved configuration without training.

```bash
python scripts/train_policy.py --task can --method diffusion --seed 0 \
  --dataset data/v1.5/can/ph/low_dim_v15.hdf5 \
  --num-epochs 200 --epoch-every-n-steps 1000
```

Repeat for both `diffusion` and `flow` with seeds 0, 1 and 2 on each task. Place the final `last.pth` from each run at `checkpoints/<task>/<method>_seed<seed>/checkpoint.pth`. The evaluation loader reads the EMA weights, configuration and action normalization from the checkpoint.
