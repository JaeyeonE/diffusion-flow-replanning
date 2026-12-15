# Policy inference

Both models expose `load_policy(checkpoint, device)` and `generate_actions(policy, observations, initial_noise=..., steps=..., sampler=...)`. Observations are a dictionary of tensors with shape `(B, 2, feature_dim)`. Both the initial Gaussian noise and the generated normalized actions have shape `(B, 16, action_dim)`. Transport uses 14 action dimensions. The other tasks use seven.

The [handoff adapter](../policy_study/handoff.py) loads the EMA weights, seeds the noise generator per episode, checks the number of network evaluations, and converts the actions back to simulator units. Execution starts at index 1 and consumes `H` actions or stops when the episode terminates.

DDIM uses deterministic updates and starts from training timestep 99 for every sampling depth. Euler integrates the flow field on a uniform grid from 0 to 1. In both cases each sampling step calls the network once.
