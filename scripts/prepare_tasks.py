"""Download or inspect official PH v1.5 data and prepare empty checkpoint slots."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policy_study.tasks import TASKS, ADDITIONAL_TASKS, validate_dataset
from policy_study.contracts import sha256_file


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(ADDITIONAL_TASKS))
    p.add_argument("--data-dir", default="data")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--download", action="store_true", help="download missing datasets through the pinned official registry")
    a = p.parse_args(argv)
    for name in a.tasks:
        task = TASKS[name]
        path = Path(a.data_dir) / task.dataset_relative_path
        if not path.is_file() and a.download:
            from huggingface_hub import hf_hub_download
            from robomimic import DATASET_REGISTRY, HF_REPO_ID
            rel = DATASET_REGISTRY[name]["ph"]["low_dim"]["url"]
            if rel != task.dataset_relative_path:
                raise ValueError(f"registry path {rel} differs from pinned task path {task.dataset_relative_path}")
            hf_hub_download(repo_id=HF_REPO_ID, filename=rel, repo_type="dataset", local_dir=a.data_dir)
        if not path.is_file():
            p.error(f"missing {path}; pass --download to download it")
        info = validate_dataset(path, task)
        info.update(dataset=str(path.resolve()), dataset_sha256=sha256_file(path),
                    normalization="min_max fitted on train mask; same stats applied to valid")
        for method in ("diffusion", "flow"):
            for seed in (0, 1, 2):
                (Path(a.checkpoint_dir) / name / f"{method}_seed{seed}").mkdir(parents=True, exist_ok=True)
        print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
