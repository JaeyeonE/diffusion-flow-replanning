# Sampling Budget and Replanning in Diffusion and Flow Policies

Jaeyeon Heo and Davin Kim · UNIST AI50201

We compare DDIM diffusion and Euler flow matching on five state-based robomimic tasks. Each policy generates an action chunk in `K` sampling steps and executes `H` actions before observing and replanning. We vary both settings using the same trained checkpoints and simulator scenes.

- At `H=8`, one-step DDIM reached 1.5% mean success across tasks. At two steps, it reached 73.6%. One-step Euler reached 78.9%.
- At the same nominal budget of two network evaluations per control step, `(K, H) = (16, 8)` beat `(4, 2)` by 6.7 percentage points for DDIM and 7.3 for Euler.

![Five-task success and action saturation at different sampling depths](report/paper/figures/sampling-and-saturation.png)

[Final report (PDF)](report/paper/AI50201_Final_Report.pdf) · [Results and scene banks](results/README.md) · [Reproduction](docs/experiments.md)

## Check the results

```bash
git clone --recurse-submodules https://github.com/JaeyeonE/diffusion-flow-replanning.git
cd diffusion-flow-replanning
python3 report/check_results.py
```

The repository includes 20,100 episode records, the scene banks used in the study, and the data behind the paper figures. Checking the results requires only Python. To run new rollouts, follow the [CUDA setup](docs/setup.md) instructions and use the [training guide](docs/multitask_training.md) to produce checkpoints. The results directory includes SHA-256 hashes of the original checkpoints.

## Code

- [`policy_models/`](policy_models/) implements the DDIM and Euler samplers and the flow training objective.
- [`policy_study/`](policy_study/) handles checkpoint loading, action execution, and rollout metrics.
- [`scripts/`](scripts/) contains the training, evaluation, and action-probe commands.
