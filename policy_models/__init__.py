"""Checkpoint loading and action generation for Diffusion and Flow (implemented by dvkim).

Each method module exposes the same functions:

    load_policy(checkpoint, device) -> torch.nn.Module
    generate_actions(policy, observations, *, initial_noise, steps, sampler) -> torch.Tensor

The output is the full normalized prediction (B, 16, action_dim). Selecting H actions,
un-normalization and simulator control belong to the evaluation adapter.
Torch is imported inside functions so scripts can show --help without it.
See docs/policy_inference.md.
"""

# Raw low-dim observations in the exact order the network sees them (robomimic sorts keys).
OBS_DIMS = {"object": 14, "robot0_eef_pos": 3, "robot0_eef_quat": 4, "robot0_gripper_qpos": 2}
OBS_HORIZON = 2
PREDICTION_HORIZON = 16
ACTION_DIM = 7
