# Setup

Use Python 3.10 or 3.11 on Linux with an NVIDIA GPU for training and rollout evaluation. The Hawk run used PyTorch 2.7.1 with CUDA 11.8, robosuite 1.5.1, and MuJoCo 3.2.7. robomimic is pinned to v0.5.0 at `ae5799f0fae05c4559ee1f9645b0f77eb5251929`.

From the repository root, install into a local virtual environment. Choose the PyTorch wheel index for your driver and GPU. This example uses the Hawk build.

```bash
git submodule update --init --recursive
TORCH_INDEX_URL=https://download.pytorch.org/whl/cu118 \
TORCH_SPEC='torch==2.7.1 torchvision==0.22.1' \
bash scripts/setup_env.sh
source .venv/bin/activate
python -m unittest discover -s tests -v
```

On first use, the pinned robomimic code loads its [CLIP text encoder](https://huggingface.co/openai/clip-vit-large-patch14) even for state-only experiments. If your workers are offline, run `python -c 'import robomimic.utils.lang_utils'` on a host with Hugging Face access and the same shared cache. Set `HF_HOME` to control the cache location.

Set `CUDA_VISIBLE_DEVICES` to your assigned GPU if your scheduler has not set it. The evaluation CLI addresses the first visible GPU as `cuda:0`. Keep both horizon settings on the same GPU when comparing generation time.

To work with the archived results on a machine without CUDA, run `python3 report/check_results.py`. To install the figure dependencies, run `python -m pip install -e '.[report]'` in a Python 3.10 or 3.11 virtual environment.
