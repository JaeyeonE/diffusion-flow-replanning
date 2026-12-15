# Policy models

`diffusion.py` loads the robomimic diffusion policy and implements the deterministic DDIM schedule used in the study. `flow.py` samples the flow policy using Euler integration. `flow_algo.py` registers the flow-matching objective with robomimic.

See the [inference interface](../docs/policy_inference.md) for tensor shapes and checkpoint requirements.
