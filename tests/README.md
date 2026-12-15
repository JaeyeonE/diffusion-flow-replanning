# Tests

From the repository root, run `python -m unittest discover -s tests -v`. The suite covers the sampler equations, checkpoint compatibility, rollout and metric logic, configuration expansion, and cluster orchestration. Torch and robomimic tests skip when their dependencies are unavailable.
