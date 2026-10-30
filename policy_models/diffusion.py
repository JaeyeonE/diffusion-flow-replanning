"""Official robomimic DiffusionPolicyUNet behind the handoff functions.

Training uses official robomimic ``diffusion_policy`` unchanged; this module only
reads the trained checkpoint and runs DDIM from explicit initial noise.
"""

SAMPLER = "ddim"


def load_policy(checkpoint, device):
    """Loads the EMA network of an official robomimic diffusion_policy checkpoint.

    Args:
        checkpoint: path to ``checkpoint.pth`` written by robomimic ``TrainUtils.save_model``.
        device: torch device string such as ``"cpu"`` or ``"cuda:0"``.

    Returns:
        torch.nn.Module with EMA weights on ``device``. Attach whatever
        generate_actions needs, e.g. the training noise schedule.

    TODO(dvkim):
        - ``torch.load(checkpoint, map_location="cpu", weights_only=False)`` and
          require ``ckpt["algo_name"] == "diffusion_policy"``.
        - Rebuild the algo from ``ckpt["config"]`` and ``ckpt["shape_metadata"]``.
        - Use ``ckpt["model"]["ema"]``. Raise if it is None; never fall back to
          the raw ``nets`` weights.
        - Keep ``num_train_timesteps``, ``beta_schedule``, ``clip_sample`` and
          ``prediction_type`` of the schedule enabled at training.
    """
    raise NotImplementedError("load diffusion_policy checkpoint and its EMA weights")


def generate_actions(policy, observations, *, initial_noise, steps, sampler):
    """Runs K DDIM steps from ``initial_noise`` and returns normalized actions.

    Args:
        policy: module returned by load_policy, already in eval mode.
        observations: dict ordered as ``policy_models.OBS_DIMS``; each value is a
            raw (not normalized) torch float32 tensor (B, 2, D) on the policy device.
        initial_noise: torch float32 (B, 16, 7), used as x_T as is. Draw no other
            random numbers so the same input always gives the same output.
        steps: K, the number of noise prediction network calls.
        sampler: must be ``"ddim"``.

    Returns:
        torch float32 (B, 16, 7) in normalized action space, clipped to [-1, 1].
        Index 0 is the previous control step. Do not slice H or un-normalize.

    TODO(dvkim):
        - Follow robomimic ``DiffusionPolicyUNet._get_action_trajectory`` but
          start from ``initial_noise`` instead of ``torch.randn``.
        - Use the training noise schedule and jyheo's endpoint-aligned DDIM
          scheduler: edges = rint(linspace(100, 0, K + 1)) - 1. Each update
          uses the next edge as prev_t, ending at -1 (alpha_bar = 1).
          All K start at 99; eta = 0. See docs/policy_inference.md.
        - ``clamp(-1, 1)`` the final sample.
    """
    if sampler != SAMPLER:
        raise ValueError(f"diffusion supports sampler {SAMPLER!r}, got {sampler!r}")
    raise NotImplementedError("run DDIM from initial_noise with the EMA network")
