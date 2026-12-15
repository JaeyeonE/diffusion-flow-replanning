# Rollout evaluation

`handoff.py` adapts the trained models to the simulator. `rollout.py` restores scene states, executes chunks and records outcomes. `metrics.py` and `replanning_metrics.py` summarize sampling and paired-horizon runs. The [experiment runner](experiments.py) expands task configs into calls to [the common CLI](cli.py).
