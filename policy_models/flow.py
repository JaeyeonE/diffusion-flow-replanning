"""Flow Matching with the same ConditionalUnet1D as Diffusion.

Path and target: x_u = (1 - u) * z + u * a, v = a - z, with z the noise at
u = 0 and a the normalized action chunk at u = 1. The network time input is the
float tensor ``TIME_SCALE * u``, matching the 0..99 range of Diffusion timesteps.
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

    TODO(dvkim):
        - ``torch.load(checkpoint, map_location="cpu", weights_only=False)`` and
          check ``ckpt["algo_name"]``.
        - Rebuild the networks from ``ckpt["config"]`` and ``ckpt["shape_metadata"]``.
        - Use ``ckpt["model"]["ema"]``. Raise if it is None; never fall back to
          the raw ``nets`` weights.
    """
    raise NotImplementedError("load Flow checkpoint and its EMA weights")


def generate_actions(policy, observations, *, initial_noise, steps, sampler):
    """Integrates the velocity field with K Euler steps from ``initial_noise``.

    Args:
        policy: module returned by load_policy, already in eval mode.
        observations: dict ordered as ``policy_models.OBS_DIMS``; each value is a
            raw (not normalized) torch float32 tensor (B, 2, D) on the policy device.
        initial_noise: torch float32 (B, 16, 7), used as z at u = 0. Draw no other
            random numbers so the same input always gives the same output.
        steps: K, the number of velocity network calls.
        sampler: must be ``"euler"``.

    Returns:
        torch float32 (B, 16, 7) in normalized action space, clipped to [-1, 1].
        Index 0 is the previous control step. Do not slice H or un-normalize.

    TODO(dvkim):
        - Encode observations into the global condition as in training.
        - For i in range(K): u = i / K, v = net(x, TIME_SCALE * u as float tensor (B,),
          cond), x = x + v / K.
        - ``clamp(-1, 1)`` the final sample.
    """
    if sampler != SAMPLER:
        raise ValueError(f"flow supports sampler {SAMPLER!r}, got {sampler!r}")
    raise NotImplementedError("run Euler integration from initial_noise with the EMA network")


def compute_loss(policy, observations, actions, noise, u):
    """Conditional Flow Matching loss for one batch (optional helper for training).

    Args:
        policy: training-mode module with the same layout as load_policy returns.
        observations: dict as in generate_actions, (B, 2, D) raw float32.
        actions: normalized action chunks a, float32 (B, 16, 7).
        noise: z, float32 (B, 16, 7).
        u: float32 (B,) sampled in [0, 1] by the caller.

    Returns:
        Scalar tensor, mean squared error between net(x_u, TIME_SCALE * u, cond)
        and the target a - z.

    TODO(dvkim): build x_u = (1 - u) * z + u * a with u broadcast to (B, 1, 1).
    """
    raise NotImplementedError("linear CFM loss with target a - z")
