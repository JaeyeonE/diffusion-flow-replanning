"""Registers Flow Matching with robomimic as algo ``flow_policy``. Importing this module registers it.

The networks are built exactly as in ``DiffusionPolicyUNet`` (observation encoder,
ConditionalUnet1D, EMA); only the loss and the sampler differ (policy_models.flow).
"""
from collections import OrderedDict

import torch
import torch.nn as nn
from diffusers.training_utils import EMAModel

import robomimic.models.diffusion_policy_nets as DPNets
import robomimic.models.obs_nets as ObsNets
import robomimic.utils.obs_utils as ObsUtils
import robomimic.utils.tensor_utils as TensorUtils
import robomimic.utils.torch_utils as TorchUtils
from robomimic.algo import PolicyAlgo, register_algo_factory_func
from robomimic.algo.diffusion_policy import DiffusionPolicyUNet, replace_bn_with_gn
from robomimic.config.diffusion_policy_config import DiffusionPolicyConfig

from policy_models import flow

ALGO_NAME = "flow_policy"


class FlowPolicyConfig(DiffusionPolicyConfig):
    ALGO_NAME = ALGO_NAME

    def algo_config(self):
        super().algo_config()
        # no noise schedule: Flow uses the linear path in policy_models.flow
        self.algo.ddpm.enabled = False
        self.algo.ddim.enabled = False
        self.algo.flow.num_inference_steps = 4  # Euler steps K for robomimic rollouts


@register_algo_factory_func(ALGO_NAME)
def algo_config_to_class(algo_config):
    return FlowPolicyUNet, {}


class FlowPolicyUNet(DiffusionPolicyUNet):
    def _create_networks(self):
        # same construction as DiffusionPolicyUNet._create_networks, without the noise scheduler
        observation_group_shapes = OrderedDict()
        observation_group_shapes["obs"] = OrderedDict(self.obs_shapes)
        encoder_kwargs = ObsUtils.obs_encoder_kwargs_from_config(self.obs_config.encoder)
        obs_encoder = ObsNets.ObservationGroupEncoder(
            observation_group_shapes=observation_group_shapes,
            encoder_kwargs=encoder_kwargs,
        )
        obs_encoder = replace_bn_with_gn(obs_encoder)
        obs_dim = obs_encoder.output_shape()[0]
        velocity_net = DPNets.ConditionalUnet1D(
            input_dim=self.ac_dim,
            global_cond_dim=obs_dim * self.algo_config.horizon.observation_horizon
        )
        # keep the key "noise_pred_net" so state dicts and NFE hooks match Diffusion
        nets = nn.ModuleDict({
            "policy": nn.ModuleDict({
                "obs_encoder": obs_encoder,
                "noise_pred_net": velocity_net
            })
        })
        self.nets = nets.float().to(self.device)
        self.noise_scheduler = None
        self.ema = EMAModel(model=self.nets, power=self.algo_config.ema.power) if self.algo_config.ema.enabled else None
        self.action_check_done = False
        self.obs_queue = None
        self.action_queue = None

    def train_on_batch(self, batch, epoch, validate=False):
        with TorchUtils.maybe_no_grad(no_grad=validate):
            info = PolicyAlgo.train_on_batch(self, batch, epoch, validate=validate)
            actions = batch["actions"]
            noise = torch.randn(actions.shape, device=self.device)
            u = torch.rand(actions.shape[0], device=self.device)
            loss = flow.compute_loss(self.nets, batch["obs"], actions, noise, u)
            info["losses"] = TensorUtils.detach({"l2_loss": loss})
            if not validate:
                policy_grad_norms = TorchUtils.backprop_for_loss(
                    net=self.nets,
                    optim=self.optimizers["policy"],
                    loss=loss,
                )
                if self.ema is not None:
                    self.ema.step(self.nets)
                info.update({"policy_grad_norms": policy_grad_norms})
        return info

    def _get_action_trajectory(self, obs_dict, goal_dict=None):
        assert not self.nets.training
        hz = self.algo_config.horizon
        nets = self.ema.averaged_model if self.ema is not None else self.nets
        obs_cond = flow.condition(nets, obs_dict)
        noise = torch.randn((obs_cond.shape[0], hz.prediction_horizon, self.ac_dim), device=self.device)
        naction = flow.euler(nets, obs_cond, noise, self.algo_config.flow.num_inference_steps).clamp(-1, 1)
        start = hz.observation_horizon - 1
        return naction[:, start:start + hz.action_horizon]
