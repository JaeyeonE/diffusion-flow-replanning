"""Measure action saturation and noise sensitivity on validation rollouts."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from policy_models import PREDICTION_HORIZON
from policy_study import rollout
from policy_study.cli import evaluation_horizon
from policy_study.contracts import check_env_compat
from policy_study.handoff import HandoffAdapter, SAMPLERS


DEPTHS = (1, 2, 4, 16)
EXECUTED = slice(1, 9)


class ActionProbe(HandoffAdapter):
    def __init__(self, method, checkpoint, device, noises):
        super().__init__(method, checkpoint, device, SAMPLERS[method], 16, 8)
        self.noises = noises
        self.probe_generator = self._torch.Generator(device=self.device).manual_seed(20261126)
        self.arm = np.ones(self.action_dim, dtype=bool)
        self.arm[6::7] = False  # Every seventh component is a gripper command.
        self.measurements = []

    def predict(self, history):
        prediction = super().predict(history)
        torch = self._torch
        with torch.inference_mode():
            obs = {
                key: tensor.expand(self.noises, -1, -1).contiguous()
                for key, tensor in self._observations(history).items()
            }
            noise = torch.randn(
                (self.noises, PREDICTION_HORIZON, self.action_dim),
                generator=self.probe_generator, device=self.device, dtype=torch.float32,
            )
            chunks = {
                depth: self._module.generate_actions(
                    self.policy, obs, initial_noise=noise, steps=depth, sampler=self.sampler
                ).cpu().numpy()[:, EXECUTED]
                for depth in DEPTHS
            }
        measures = {}
        reference = chunks[16].mean(axis=0)
        for depth, chunk in chunks.items():
            arm = chunk[..., self.arm]
            measures[f"std_k{depth}"] = float(arm.std(axis=0).mean())
            measures[f"sat_arm_k{depth}"] = float((np.abs(arm) >= 0.999).mean())
            measures[f"sat_all_k{depth}"] = float((np.abs(chunk) >= 0.999).mean())
            measures[f"absdiff_mean_to_k16_k{depth}"] = float(
                np.abs(chunk.mean(axis=0) - reference)[..., self.arm].mean()
            )
        self.measurements.append(measures)
        return prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--method", required=True, choices=SAMPLERS)
    parser.add_argument("--bank", required=True)
    parser.add_argument("--scenes", type=int, default=3)
    parser.add_argument("--noises", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    bank = rollout.load_bank(args.bank)
    if bank["split"] != "validation" or not 1 <= args.scenes <= len(bank["entries"]):
        parser.error("select a positive number of scenes from a validation bank")
    if args.noises < 2:
        parser.error("--noises must be at least 2")
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")

    probe = ActionProbe(args.method, args.checkpoint, args.device, args.noises)
    env = bank["env_metadata"]
    check_env_compat(probe.metadata["env_metadata"], env)
    rows = []
    for seed, entry in enumerate(bank["entries"][:args.scenes]):
        probe.measurements.clear()
        result = rollout.run_episode(
            lambda: rollout.make_robosuite_env(env),
            probe, entry, evaluation_horizon(env), seed, 8,
        )
        if not result["comparison_complete"]:
            raise RuntimeError(f"{entry['id']}: {result['error'] or result['artifact_errors']}")
        rows.extend(
            {"scene": entry["id"], "call": index, **measurements}
            for index, measurements in enumerate(probe.measurements)
        )
    output = {
        "task": probe.metadata["task"],
        "method": args.method,
        "train_seed": probe.metadata["train_seed"],
        "checkpoint_sha256": probe.metadata["checkpoint_sha256"],
        "noises": args.noises,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(output, f)


if __name__ == "__main__":
    main()
