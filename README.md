# Sampling Budget and Replanning in Diffusion and Flow Policies

(Team UJIMONJI) Jaeyeon Heo and Davin Kim · UNIST AI50201

Diffusion and flow policies generate an action chunk in `K` network steps, execute `H` actions, then replan from a new observation. At the same average compute cost (`K/H` network evaluations per action), should a policy sample more carefully or replan more often?

We trained Diffusion+DDIM and Flow+Euler with the same data, U-Net, and training budget on five robomimic tasks: Lift, Can, Square, Transport, and ToolHang. We tested how few sampling steps each method can use and whether episode limits or evaluation hardware explain ToolHang's drop under frequent replanning.

- At `H=8`, one-step DDIM reached 1.5% mean success across tasks. At two steps, it reached 73.6%. One-step Euler reached 78.9%.
- At the same nominal budget of two network evaluations per control step, `(K, H) = (16, 8)` beat `(4, 2)` by 6.7 percentage points for DDIM and 7.3 for Euler.

![Five-task success and action saturation at different sampling depths](report/paper/figures/sampling-and-saturation.png)

## Reproduce the experiments

### 1. Clone the repository and fetch the datasets

Install Git and [Git LFS](https://git-lfs.com/) first. The five robomimic v1.5 low-dimensional proficient-human datasets are tracked with Git LFS.

```bash
git lfs install
git clone --recurse-submodules https://github.com/JaeyeonE/diffusion-flow-replanning.git
cd diffusion-flow-replanning
git lfs pull
```

### 2. Create the Python environment

Training and new simulator rollouts require Linux, Python 3.10 or 3.11, an NVIDIA GPU, and a compatible CUDA driver. These commands create `.venv` and install the PyTorch 2.7.1 / CUDA 11.8 stack, the simulator, and the pinned robomimic submodule without `sudo`. Use `python3.10` if `python3.11` is unavailable, and set `CUDA_VISIBLE_DEVICES` to your assigned GPU if needed.

```bash
python3.11 -m venv .venv
TORCH_INDEX_URL=https://download.pytorch.org/whl/cu118 \
TORCH_SPEC='torch==2.7.1 torchvision==0.22.1' \
bash scripts/setup_env.sh
source .venv/bin/activate
python -m unittest discover -s tests -v
python -m pip install -e '.[report]'
python scripts/prepare_tasks.py --tasks can lift square tool_hang transport
```

The preparation command validates all five datasets and creates the checkpoint directories. On first use, robomimic may download its CLIP text encoder from Hugging Face, including for state-only tasks; make the model available in the local or shared `HF_HOME` cache before running offline.

### 3. Check the published results and regenerate figures

The archived results require no GPU or checkpoints. If you are only checking these results, skip step 2 and install the report dependencies in a Python 3.10 or 3.11 virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[report]'
```

With either environment active, run:

```bash
python report/check_results.py
python report/paper/make_figure.py --output-dir runs/report-figures
```

The checker verifies the headline values using `results/episodes.csv.gz`, `results/action-probe.csv.gz`, `results/sampling-replanning.json`, and `results/followup.json`. The figure script reads the archived summaries and writes plots to `runs/report-figures/`.

### 4. Train the 30 checkpoints

Train both methods with seeds 0, 1, and 2 on every task. Each run uses 200 epochs × 1,000 updates; its final `last.pth` is copied to the path expected by the evaluation configs. The checkpoint contains EMA weights and the action normalization fitted on the training demonstrations.

```bash
for task in can lift square tool_hang transport; do
  for method in diffusion flow; do
    for seed in 0 1 2; do
      python scripts/train_policy.py --task "$task" --method "$method" --seed "$seed" \
        --dataset "data/v1.5/$task/ph/low_dim_v15.hdf5" \
        --num-epochs 200 --epoch-every-n-steps 1000
      cp runs/train/"$task"/"${method}_seed${seed}"/*/last.pth \
        "checkpoints/$task/${method}_seed${seed}/checkpoint.pth"
    done
  done
done
```

The original weights are not hosted here; `results/checkpoint-sha256.txt` lists their hashes. Newly trained weights follow the same protocol but can produce different numerical results.

### 5. Rerun the test rollouts

The scene-bank archive provides the same 50 test resets per task for every condition. Unpack it and set the timing environment:

```bash
mkdir -p runs/study
tar -xzf results/scene-banks.tar.gz -C runs/study
export NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
```

| Preset | Policies and tasks | Sampling steps `K` | Executed actions `H` | Episodes |
| --- | --- | --- | --- | ---: |
| `sampling` | Both policies, all five tasks | 1, 4, 8, 16, 50, 100 | 8 | 9,000 |
| `replanning` | Both policies, all five tasks | 1, 4, 16 | 2, 8 | 9,000 |
| `ddim-followup` | DDIM, all five tasks | 2, 3 | 8 | 1,500 |
| `toolhang-timeout` | Euler, ToolHang | 1, 16 | 2, 8 | 600 |

Each condition uses three training seeds and the shared test scenes. The episode limit is 400 steps for Lift, Can, and Square; 700 for Transport and ToolHang; and 1,000 for the ToolHang timeout follow-up. Preview a grid by omitting `--execute`, then run all four presets:

```bash
python scripts/run_experiments.py --config configs/can_eval.json --study sampling
for task in can lift square tool_hang transport; do
  for study in sampling replanning ddim-followup; do
    python scripts/run_experiments.py --config "configs/${task}_eval.json" \
      --study "$study" --execute
  done
done
python scripts/run_experiments.py --config configs/tool_hang_eval.json \
  --study toolhang-timeout --execute
```

The runner writes a JSONL file and metadata for each condition under `runs/study/<preset>/<task>/`. It checks that the required checkpoint and scene bank exist before starting. The published sampling and replanning sweeps used revisions `b9f423b` and `9685586`, respectively.

### 6. Rerun the action probe

For every checkpoint, probe three validation scenes using the same 32 noise draws at `K = 1, 2, 4, 16`. The probe measures the eight executed actions from a `K = 16, H = 8` rollout and writes one JSON file per checkpoint.

```bash
for task in can lift square tool_hang transport; do
  for method in diffusion flow; do
    for seed in 0 1 2; do
      python scripts/probe_actions.py --method "$method" \
        --checkpoint "checkpoints/$task/${method}_seed${seed}/checkpoint.pth" \
        --bank "runs/study/banks/$task/validation.json" \
        --out "runs/study/probe/${task}_${method}_seed${seed}.json"
    done
  done
done
```

New rollouts and probes stay under `runs/study/`; the archived `results/` files and figure commands above remain the reference for the published numbers.

## Code

- [`policy_models/`](policy_models/) implements the DDIM and Euler samplers and the flow training objective.
- [`policy_study/`](policy_study/) handles checkpoint loading, action execution, and rollout metrics.
- [`scripts/`](scripts/) contains the training, evaluation, and action-probe commands.

## Extra Materials

- [Final project report (PDF)](docs/AI50201_UJUMONJI_Final_Project_Report.pdf)
- [Results files and scene banks](results/README.md)
- [CUDA setup details](docs/setup.md)
- [Training guide](docs/multitask_training.md)
- [Experiment guide](docs/experiments.md)
- [Checkpoint layout](checkpoints/README.md)
- [Figure-generation notes](report/README.md)
