"""Official robomimic DiffusionPolicyUNet behind the handoff functions.

Training uses official robomimic ``diffusion_policy`` unchanged; this module only
reads the trained checkpoint and runs DDIM from explicit initial noise.
"""
import numpy as np

SAMPLER = "ddim"


def ddim_edges(steps, num_train_timesteps):
    """Endpoint-aligned DDIM grid: K + 1 edges from T - 1 down to -1 (alpha_bar = 1)."""
    if not 1 <= steps <= num_train_timesteps:
        raise ValueError(f"K={steps} must be in [1, num_train_timesteps={num_train_timesteps}]")
    return np.rint(np.linspace(num_train_timesteps, 0, steps + 1)).astype(np.int64) - 1


def load_policy(checkpoint, device):
    """Loads the EMA network of an official robomimic diffusion_policy checkpoint.

    Args:
        checkpoint: path to ``checkpoint.pth`` written by robomimic ``TrainUtils.save_model``.
        device: torch device string such as ``"cpu"`` or ``"cuda:0"``.

    Returns:
        torch.nn.Module with EMA weights on ``device``. The training noise
        scheduler (DDPM or DDIM block enabled at training) is attached as
        ``noise_scheduler``.
    """
    import torch
    import robomimic.utils.file_utils as FileUtils

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if ckpt["algo_name"] != "diffusion_policy":
        raise ValueError(f"expected diffusion_policy checkpoint, got {ckpt['algo_name']}")
    if ckpt["model"].get("ema") is None:
        raise ValueError(f"{checkpoint}: no EMA weights (ckpt['model']['ema'] is None)")
    algo = FileUtils.policy_from_checkpoint(device=torch.device(device), ckpt_dict=ckpt)[0].policy
    nets = algo.ema.averaged_model
    nets.noise_scheduler = algo.noise_scheduler
    return nets


def generate_actions(policy, observations, *, initial_noise, steps, sampler):
    """Runs K DDIM steps from ``initial_noise`` and returns normalized actions.

    Args:
        policy: module returned by load_policy, already in eval mode.
        observations: dict ordered by the task observation keys; each value is a
            raw (not normalized) torch float32 tensor (B, 2, D) on the policy device.
        initial_noise: torch float32 (B, 16, action_dim), used as x_T as is. Draw no other
            random numbers so the same input always gives the same output.
        steps: K, the number of noise prediction network calls.
        sampler: must be ``"ddim"``.

    Returns:
        torch float32 (B, 16, action_dim) in normalized action space, clipped to [-1, 1].
        Index 0 is the previous control step. Do not slice H or un-normalize.
    """
    import torch
    import robomimic.utils.tensor_utils as TensorUtils

    if sampler != SAMPLER:
        raise ValueError(f"diffusion supports sampler {SAMPLER!r}, got {sampler!r}")
    schedule = policy.noise_scheduler.config
    if schedule.prediction_type != "epsilon":
        raise ValueError(f"only epsilon prediction is supported, got {schedule.prediction_type!r}")
    alphas_cumprod = policy.noise_scheduler.alphas_cumprod.to(initial_noise.device)
    features = TensorUtils.time_distributed({"obs": observations, "goal": None},
                                            policy["policy"]["obs_encoder"], inputs_as_kwargs=True)
    obs_cond = features.flatten(start_dim=1)

    # same update as diffusers 0.11.1 DDIMScheduler.step with eta = 0, on explicit (t, prev_t) pairs
    edges = ddim_edges(steps, schedule.num_train_timesteps)
    x = initial_noise
    for t, prev_t in zip(edges[:-1].tolist(), edges[1:].tolist()):
        timestep = torch.full((x.shape[0],), t, dtype=torch.long, device=x.device)
        eps = policy["policy"]["noise_pred_net"](x, timestep, global_cond=obs_cond)
        alpha_t = alphas_cumprod[t]
        alpha_prev = alphas_cumprod[prev_t] if prev_t >= 0 else alpha_t.new_tensor(1.0)
        x0 = (x - (1 - alpha_t).sqrt() * eps) / alpha_t.sqrt()
        if schedule.clip_sample:
            x0 = x0.clamp(-1, 1)
        x = alpha_prev.sqrt() * x0 + (1 - alpha_prev).sqrt() * eps
    return x.clamp(-1, 1)
