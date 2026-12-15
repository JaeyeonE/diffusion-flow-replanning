# Reproduce the experiments

The study used the final EMA checkpoint for each of two methods and three training seeds on each task. The [training guide](multitask_training.md) describes how to train new checkpoints. If you have the original weights, place them in the [expected directories](../checkpoints/README.md) and verify their hashes with `sha256sum -c results/checkpoint-sha256.txt` from the repository root. Retraining repeats the protocol and may produce different weights.

## Test rollouts

Install the [simulator environment](setup.md) and unpack the scene banks. The archive preserves the original scenes with portable robosuite asset paths.

```bash
mkdir -p runs/study
tar -xzf results/scene-banks.tar.gz -C runs/study
export NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
```

| Preset | Tasks and methods | Sampling depth (K) | Executed actions (H) | Episodes |
| --- | --- | --- | --- | ---: |
| `sampling` | All five tasks, both methods | 1, 4, 8, 16, 50, 100 | 8 | 9,000 |
| `replanning` | All five tasks, both methods | 1, 4, 16 | 2, 8 | 9,000 |
| `ddim-followup` | All five tasks, DDIM | 2, 3 | 8 | 1,500 |
| `toolhang-timeout` | ToolHang, Euler | 1, 16 | 2, 8 | 600 |

Each condition uses seeds 0, 1 and 2 and the same 50 test scenes per task. The step cap is 400 for Can, Lift and Square and 700 for ToolHang and Transport. The ToolHang timeout preset raises the cap to 1,000. The outcome at step 700 can be recovered from the same trajectory using the success flag and termination step.

Preview the commands for a task, then add `--execute` to run them.

```bash
python scripts/run_experiments.py --config configs/can_eval.json --study replanning
python scripts/run_experiments.py --config configs/can_eval.json --study replanning --execute
```

Use `configs/{can,lift,square,tool_hang,transport}_eval.json` for the corresponding task. The matrix runner writes one JSONL file and one metadata file per condition under `runs/study/<preset>/<task>/`. Use `--output-dir` to choose a fresh directory for each run. For a single condition, run the `policy_study.cli evaluate` command printed in the preview.

The sampling sweep ran on RTX PRO 6000 GPUs at revision `b9f423b`. The paired replanning sweep ran on Hawk A100 GPUs at revision `9685586` and repeated its `H=8` conditions on the same GPU as `H=2` for each task. The two follow-up sweeps used the frozen evaluation code on RTX PRO 6000 GPUs. See the [report](AI50201_UJUMONJI_Final_Project_Report.pdf) for cross-server agreement and timing scope.

## Action probe

The probe follows the policy with `K=16, H=8` on three validation scenes per checkpoint. At each policy call it reuses 32 draws of Gaussian noise at depths of 1, 2, 4, and 16. It measures saturation and variation in the eight executed actions before unnormalization, excluding gripper components from the arm statistics.

```bash
python scripts/probe_actions.py --method diffusion \
  --checkpoint checkpoints/can/diffusion_seed0/checkpoint.pth \
  --bank runs/study/banks/can/validation.json \
  --out runs/study/probe/can_diffusion_seed0.json
```

Repeat the probe for each of the 30 task, method, and seed combinations. In the published aggregate, calls are averaged within a checkpoint before the three checkpoint means are averaged for each task.
