"""Expand JSON experiment settings into calls to the shared evaluation CLI."""
import argparse
from dataclasses import dataclass
import importlib
import itertools
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys


STUDIES = {
    "sampling": ((1, 4, 8, 16, 50, 100), (8,)),
    "replanning": ((1, 4, 16), (2, 8)),
    "ddim-followup": ((2, 3), (8,)),
    "toolhang-timeout": ((1, 16), (2, 8)),
}


@dataclass(frozen=True)
class Run:
    name: str
    checkpoint: Path
    plugin: str | None
    output: Path
    command: tuple[str, ...]


@dataclass(frozen=True)
class Plan:
    root: Path
    bank: Path
    output_dir: Path
    runs: tuple[Run, ...]


def _integer(value, label, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _steps(values, label):
    if not isinstance(values, list) or not values:
        raise ValueError(f"{label} must be a nonempty list")
    for value in values:
        _integer(value, label)
    if len(set(values)) != len(values):
        raise ValueError(f"duplicate values in {label}")
    return values


def load_plan(config_path, python=None, *, study=None, output_dir=None):
    """Paths are relative to config.root, itself relative to the JSON file."""
    config_path = Path(config_path).resolve()
    with config_path.open() as f:
        cfg = json.load(f)
    root = (config_path.parent / cfg["root"]).resolve()
    if study is not None:
        task = config_path.stem.removesuffix("_eval")
        if study == "toolhang-timeout" and task != "tool_hang":
            raise ValueError("toolhang-timeout requires configs/tool_hang_eval.json")
        ks, hs = STUDIES[study]
        cfg.update(
            bank=f"runs/study/banks/{task}/test.json",
            output_dir=f"runs/study/{study}/{task}",
            sampler_steps=list(ks),
            action_horizons=list(hs),
        )
        if study == "toolhang-timeout":
            cfg["horizon"] = 1000
        if study in ("ddim-followup", "toolhang-timeout"):
            method = "diffusion" if study == "ddim-followup" else "flow"
            cfg["models"] = [model for model in cfg["models"] if model["method"] == method]
    bank = (root / cfg["bank"]).resolve()
    output_dir = (root / (output_dir or cfg["output_dir"])).resolve()
    device = cfg.get("device", "cuda:0")
    if device not in ("cuda", "cuda:0", "cpu"):
        raise ValueError(
            f"unsupported device {device!r}; use cpu, cuda or cuda:0 (the first GPU visible "
            "through CUDA_VISIBLE_DEVICES). Select the physical GPU with CUDA_VISIBLE_DEVICES, "
            "e.g. CUDA_VISIBLE_DEVICES=1, not with the config device")
    horizon = _integer(cfg.get("horizon", 400), "horizon")
    base_seed = _integer(cfg.get("base_seed", 0), "base_seed", 0)
    warmup = _integer(cfg.get("warmup_calls", 3), "warmup_calls", 0)
    ks = _steps(cfg["sampler_steps"], "sampler_steps")
    hs = _steps(cfg["action_horizons"], "action_horizons")
    if max(hs) > 15:
        raise ValueError("H must be <= 15 for observation horizon 2 and prediction horizon 16")
    if not isinstance(cfg["models"], list) or not cfg["models"]:
        raise ValueError("models must be a nonempty list")
    runs, names = [], set()
    for model in cfg["models"]:
        name = model["name"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("model name must contain only letters, digits, underscore or dash")
        if name in names:
            raise ValueError(f"duplicate model name: {name}")
        names.add(name)
        train_seed = _integer(model["train_seed"], "train_seed", 0)
        checkpoint = (root / model["checkpoint"]).resolve()
        plugin = model.get("plugin")
        if plugin is not None and not re.fullmatch(
                r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", plugin):
            raise ValueError(f"plugin must be module:factory, got {plugin!r}")
        if model["method"] == "flow" and not plugin:
            raise ValueError("Flow requires a plugin entry point")
        for k, h in itertools.product(ks, hs):
            run_name = f"{name}_seed{train_seed}_k{k}_h{h}"
            output = output_dir / (run_name + ".jsonl")
            command = [str(python or sys.executable), "-m", "policy_study.cli", "evaluate",
                       "--checkpoint", str(checkpoint), "--bank", str(bank),
                       "--method", model["method"], "--sampler", model["sampler"],
                       "--steps", str(k), "--action-horizon", str(h),
                       "--train-seed", str(train_seed), "--device", device,
                       "--horizon", str(horizon), "--base-seed", str(base_seed),
                       "--warmup-calls", str(warmup), "--out", str(output)]
            if plugin:
                command.extend(["--plugin", plugin])
            runs.append(Run(run_name, checkpoint, plugin, output, tuple(command)))
    return Plan(root, bank, output_dir, tuple(runs))


def preflight(plan):
    """Check every input/output before the first evaluation process starts."""
    for path in {plan.bank, *(run.checkpoint for run in plan.runs)}:
        if not path.is_file():
            raise FileNotFoundError(f"required input missing: {path}")
    for run in plan.runs:
        for path in (run.output, Path(str(run.output) + ".meta.json")):
            if path.exists():
                raise FileExistsError(f"output already exists: {path}; choose another output_dir")
    from .rollout import load_bank
    bank = load_bank(plan.bank)
    sys.path.insert(0, str(plan.root))
    try:
        for plugin in sorted({run.plugin for run in plan.runs if run.plugin}):
            module, attr = plugin.split(":")
            if module.startswith("REPLACE_"):
                raise ValueError("replace the Flow plugin placeholder before execution")
            factory = getattr(importlib.import_module(module), attr)
            if not callable(factory):
                raise TypeError(f"{plugin} must be callable")
    finally:
        sys.path.pop(0)
    return len(bank["entries"])


def execute_plan(plan):
    # Respect an explicit GPU assignment (index, UUID, or "" for CPU-only); default to GPU 0
    # only when unset. Evaluation subprocesses inherit this environment.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    count = preflight(plan)
    plan.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Executing {len(plan.runs)} conditions x {count} scenes = {len(plan.runs) * count} episodes",
          flush=True)
    for index, run in enumerate(plan.runs, 1):
        print(f"[{index}/{len(plan.runs)}] {run.name}", flush=True)
        result = subprocess.run(list(run.command), cwd=plan.root, shell=False)
        if result.returncode:
            print(f"Stopped at {run.name}: exit {result.returncode}", file=sys.stderr)
            return result.returncode if result.returncode > 0 else 1
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Plan or run a JSON evaluation matrix")
    parser.add_argument("--config", required=True)
    parser.add_argument("--study", choices=STUDIES, help="use a reported grid with the archived test bank")
    parser.add_argument("--output-dir", help="override the output directory relative to the config root")
    parser.add_argument("--execute", action="store_true", help="execute after checking all inputs and outputs")
    args = parser.parse_args(argv)
    try:
        plan = load_plan(args.config, study=args.study, output_dir=args.output_dir)
    except ValueError as exc:
        parser.error(str(exc))
    if args.execute:
        return execute_plan(plan)
    print(f"Planned conditions: {len(plan.runs)} (dry run)")
    print(f"Bank: {plan.bank}\nOutputs: {plan.output_dir}")
    for run in plan.runs:
        print(shlex.join(run.command))
    return 0
