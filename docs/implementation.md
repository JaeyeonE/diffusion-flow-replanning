# Evaluation interface

The shared CLI takes a checkpoint and a scene bank. It validates their simulator metadata before starting. In each episode, it resets a fresh environment to the scene, seeds the policy, and records the outcome, control steps, model calls and wall-clock generation times. Video runs are excluded from latency comparisons.

Use `python -m policy_study.cli --help` for individual evaluation, bank creation and record summaries. See [reproduction](experiments.md) for the commands and settings used in the study.
