"""Flow Matching with the same ConditionalUnet1D as Diffusion.

Path and target: x_u = (1 - u) * z + u * a, v = a - z, with z the noise at
u = 0 and a the normalized action chunk at u = 1. The network time input is the
float tensor ``TIME_SCALE * u``, matching the 0..99 range of Diffusion timesteps.
Training registers algo ``flow_policy`` with robomimic (policy_models.flow_algo).
"""

SAMPLER = "euler"
TIME_SCALE = 99.0


def load_policy(checkpoint, device):
    """Loads the EMA velocity network of a Flow checkpoint.

    Args:
        checkpoint: path to ``checkpoint.pth`` in robomimic ``TrainUtils.save_model``
            format (see docs/policy_inference.md).
        device: torch device string such as ``"cpu"`` or ``"cuda:0"``.

    Returns:
        torch.nn.Module with EMA weights (observation encoder and velocity U-Net)
        on ``device``.
    """
    import torch
    import robomimic.utils.file_utils as FileUtils
    from policy_models import flow_algo  # registers flow_policy

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if ckpt["algo_name"] != flow_algo.ALGO_NAME:
        raise ValueError(f"expected {flow_algo.ALGO_NAME} checkpoint, got {ckpt['algo_name']}")
    if ckpt["model"].get("ema") is None:
        raise ValueError(f"{checkpoint}: no EMA weights (ckpt['model']['ema'] is None)")
    rollout_policy, _ = FileUtils.policy_from_checkpoint(device=torch.device(device), ckpt_dict=ckpt)
    return rollout_policy.policy.ema.averaged_model


def condition(nets, observations):
    """Global condition (B, 2 * obs_dim) from raw observations (B, 2, D), as in training."""
    import robomimic.utils.tensor_utils as TensorUtils
    features = TensorUtils.time_distributed({"obs": observations, "goal": None},
                                            nets["policy"]["obs_encoder"], inputs_as_kwargs=True)
    return features.flatten(start_dim=1)


def euler(nets, obs_cond, noise, steps):
    """K Euler steps of the velocity field from u = 0 to 1; one network call per step."""
    import torch
    x = noise
    for i in range(steps):
        u = torch.full((x.shape[0],), TIME_SCALE * (i / steps), dtype=torch.float32, device=x.device)
        x = x + nets["policy"]["noise_pred_net"](x, u, global_cond=obs_cond) / steps
    return x


def generate_actions(policy, observations, *, initial_noise, steps, sampler):
    """Integrates the velocity field with K Euler steps from ``initial_noise``.

    Args:
        policy: module returned by load_policy, already in eval mode.
        observations: dict ordered by the task observation keys; each value is a
            raw (not normalized) torch float32 tensor (B, 2, D) on the policy device.
        initial_noise: torch float32 (B, 16, action_dim), used as z at u = 0. Draw no other
            random numbers so the same input always gives the same output.
        steps: K, the number of velocity network calls.
        sampler: must be ``"euler"``.

    Returns:
        torch float32 (B, 16, action_dim) in normalized action space, clipped to [-1, 1].
        Index 0 is the previous control step. Do not slice H or un-normalize.
    """
    if sampler != SAMPLER:
        raise ValueError(f"flow supports sampler {SAMPLER!r}, got {sampler!r}")
    return euler(policy, condition(policy, observations), initial_noise, steps).clamp(-1, 1)


def compute_loss(policy, observations, actions, noise, u):
    """Conditional Flow Matching loss for one batch (used by flow_algo training).

    Args:
        policy: training-mode module with the same layout as load_policy returns.
        observations: dict as in generate_actions, (B, 2, D) raw float32.
        actions: normalized action chunks a, float32 (B, 16, action_dim).
        noise: z, float32 (B, 16, action_dim).
        u: float32 (B,) sampled in [0, 1] by the caller.

    Returns:
        Scalar tensor, mean squared error between net(x_u, TIME_SCALE * u, cond)
        and the target a - z.
    """
    import torch.nn.functional as F
    ub = u[:, None, None]
    x_u = (1 - ub) * noise + ub * actions
    v = policy["policy"]["noise_pred_net"](x_u, TIME_SCALE * u, global_cond=condition(policy, observations))
    return F.mse_loss(v, actions - noise)
