"""Initial-state banks, shared rollout loop and episode records."""
import json
import os
import random
import time
import traceback

import numpy as np

from .contracts import ObsHistory, to_jsonable, validate_adapter, validate_prediction

BANK_FORMAT = "policy_study.bank.v1"
SPLITS = ("validation", "test")
VIDEO_CAMERAS = ("agentview", "robot0_eye_in_hand")


# ---------------------------------------------------------------- environment

def make_robosuite_env(env_meta, render_offscreen=False):
    """Fresh low-dim env. No FrameStackWrapper: ObsHistory owns the history."""
    import robomimic.utils.env_utils as EnvUtils
    import robomimic.utils.obs_utils as ObsUtils
    if not ObsUtils.OBS_KEYS_TO_MODALITIES:
        # no checkpoint config loaded (bank / smoke): register low-dim keys only
        ObsUtils.initialize_obs_utils_with_obs_specs({"obs": {"low_dim": ["robot0_eef_pos"], "rgb": []}})
    return EnvUtils.create_env_from_metadata(
        env_meta=env_meta, render=False, render_offscreen=render_offscreen, use_image_obs=False)


def close_env(env):
    inner = getattr(env, "env", None)
    if inner is not None and hasattr(inner, "close"):
        inner.close()


def control_freq(env_meta):
    return int(env_meta.get("env_kwargs", {}).get("control_freq", 20))


def render_cameras(env, cameras=VIDEO_CAMERAS, height=256, width=256):
    """Same-size renders concatenated side by side; no resizing, aspect kept."""
    frames = [env.render(mode="rgb_array", height=height, width=width, camera_name=c) for c in cameras]
    return np.concatenate(frames, axis=1)


def write_video(path, frames, fps):
    import imageio  # optional dependency, only needed when video is requested
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with imageio.get_writer(path, fps=fps) as writer:
        for f in frames:
            writer.append_data(f)


# ---------------------------------------------------------------- state bank

def state_to_json(state):
    out = {"states": np.asarray(state["states"], dtype=np.float64).tolist(), "model": state["model"]}
    out["ep_meta"] = state.get("ep_meta")
    return out


def state_from_json(entry):
    state = {"states": np.asarray(entry["states"], dtype=np.float64), "model": entry["model"]}
    if entry.get("ep_meta") is not None:
        state["ep_meta"] = entry["ep_meta"]
    return state


def make_bank(make_env, env_meta, count, seed, split):
    """Random scenes from env.reset(); dataset demo initial states are not reused."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if count < 1:
        raise ValueError("bank count must be positive")
    np.random.seed(seed)
    random.seed(seed)
    env = make_env()
    entries = []
    try:
        for i in range(count):
            env.reset()
            entry = state_to_json(env.get_state())
            entry["id"] = f"{split}-s{seed}-{i:04d}"
            entries.append(entry)
    finally:
        close_env(env)
    return {"format": BANK_FORMAT, "split": split, "seed": seed, "source": "env.reset",
            "env_metadata": to_jsonable(env_meta), "entries": entries}


def load_bank(path):
    with open(path) as f:
        bank = json.load(f)
    if bank.get("format") != BANK_FORMAT:
        raise ValueError(f"{path}: unknown bank format {bank.get('format')!r}")
    if bank.get("split") not in SPLITS:
        raise ValueError(f"{path}: split label must be one of {SPLITS}")
    ids = [e["id"] for e in bank["entries"]]
    if not ids:
        raise ValueError(f"{path}: empty initial state bank")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate initial state ids")
    return bank


# ---------------------------------------------------------------- rollout

def run_episode(make_env, adapter, entry, horizon, seed, action_horizon,
                video_path=None, fps=20, artifact_path=None):
    """One episode in a fresh env. Exceptions are recorded, never dropped."""
    rec = {"initial_state_id": entry["id"], "episode_seed": seed, "status": "ok",
           "success": False, "control_steps": 0, "termination": None, "n_calls": 0,
           "nfe_per_call": [], "latency_s_per_call": [], "error": None,
           "artifact_errors": []}
    actions, call_idx, chunk_idx, states, frames = [], [], [], [], []
    env = None
    try:
        if horizon < 1:
            raise ValueError("episode horizon must be positive")
        np.random.seed(seed)
        random.seed(seed)
        env = make_env()
        adapter.reset(seed)
        initial_state = state_from_json(entry)
        obs = env.reset_to(initial_state)
        restored = np.asarray(env.get_state()["states"])
        if restored.shape != initial_state["states"].shape or not np.allclose(
                restored, initial_state["states"], atol=1e-8, rtol=0):
            raise ValueError("simulator initial state did not restore within atol=1e-8")
        validate_adapter(adapter, action_horizon, env.action_dimension)
        history = ObsHistory(adapter.obs_keys, adapter.obs_horizon)
        history.reset(obs)
        if artifact_path:
            states.append(np.asarray(env.get_state()["states"]))
        if video_path:
            frames.append(render_cameras(env))
        t = 0
        while rec["termination"] is None:
            pred = adapter.predict(history.array())
            chunk = validate_prediction(pred, action_horizon, env.action_dimension)
            rec["nfe_per_call"].append(int(pred.nfe))
            rec["latency_s_per_call"].append(float(pred.latency_s))
            rec["n_calls"] += 1
            for j, action in enumerate(chunk):
                obs, _, done, _ = env.step(action)
                history.push(obs)
                actions.append(action)
                call_idx.append(rec["n_calls"] - 1)
                chunk_idx.append(j)
                t += 1
                if artifact_path:
                    states.append(np.asarray(env.get_state()["states"]))
                if video_path:
                    frames.append(render_cameras(env))
                if env.is_success()["task"]:
                    rec["success"], rec["termination"] = True, "success"
                elif done:
                    rec["termination"] = "done"
                elif t >= horizon:
                    rec["termination"] = "horizon"
                if rec["termination"]:
                    break
        rec["control_steps"] = t
    except Exception as exc:
        rec.update(status="error", success=False, control_steps=len(actions), termination="error",
                   error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    finally:
        if env is not None:
            try:
                close_env(env)
            except Exception as exc:
                rec["artifact_errors"].append(f"close_env: {type(exc).__name__}: {exc}")
    rec["nfe_total"] = int(sum(rec["nfe_per_call"]))
    if artifact_path and actions:
        try:
            np.savez_compressed(artifact_path, actions=np.asarray(actions), call_index=np.asarray(call_idx),
                                chunk_index=np.asarray(chunk_idx), states=np.asarray(states))
            rec["artifact"] = str(artifact_path)
        except Exception as exc:
            rec["artifact_errors"].append(f"artifact: {type(exc).__name__}: {exc}")
    if video_path and frames:
        try:
            write_video(video_path, frames, fps)
            rec["video"] = str(video_path)
        except Exception as exc:
            rec["artifact_errors"].append(f"video: {type(exc).__name__}: {exc}")
    rec["comparison_complete"] = rec["status"] == "ok" and not rec["artifact_errors"]
    return rec


def evaluate(make_env, adapter, bank, out_jsonl, horizon, action_horizon, run_config,
             base_seed=0, video_dir=None, artifact_dir=None, warmup_calls=0):
    """Runs every bank entry once into a new JSONL file."""
    if os.path.exists(out_jsonl):
        raise FileExistsError(f"{out_jsonl} already exists; use a new output for this run")
    if horizon < 1 or warmup_calls < 0 or not bank["entries"]:
        raise ValueError("positive horizon, nonnegative warmup and nonempty bank required")
    timing = "comparable" if not video_dir and warmup_calls else "not_comparable_video_or_no_warmup"
    fps = control_freq(bank["env_metadata"])
    if warmup_calls:
        env = make_env()
        try:
            adapter.reset(base_seed)
            history = ObsHistory(adapter.obs_keys, adapter.obs_horizon)
            history.reset(env.reset_to(state_from_json(bank["entries"][0])))
            for _ in range(warmup_calls):
                adapter.predict(history.array())
                adapter.reset(base_seed)
        finally:
            close_env(env)
    for d in (video_dir, artifact_dir):
        if d:
            os.makedirs(d, exist_ok=True)
    records = []
    with open(out_jsonl, "x") as f:
        for i, entry in enumerate(bank["entries"]):
            seed = base_seed + i
            tag = f"{entry['id']}_seed{seed}"
            rec = run_episode(
                make_env, adapter, entry, horizon, seed, action_horizon,
                video_path=os.path.join(video_dir, tag + ".mp4") if video_dir else None, fps=fps,
                artifact_path=os.path.join(artifact_dir, tag + ".npz") if artifact_dir else None)
            rec.update(run_config, split=bank["split"], timing=timing, finished_at=time.time())
            f.write(json.dumps(to_jsonable(rec)) + "\n")
            f.flush()
            records.append(rec)
    return records


def summarize(records):
    """Policy success uses valid episodes; execution errors make the condition incomplete."""
    n = len(records)
    done = [r for r in records if r["status"] == "ok"]
    succ = sum(bool(r["success"]) for r in done)
    artifact_errors = sum(bool(r.get("artifact_errors")) for r in records)
    return {"attempted": n, "valid": len(done), "scheduled": n, "completed": len(done),
            "errors": n - len(done), "artifact_errors": artifact_errors,
            "comparison_complete": n > 0 and len(done) == n and artifact_errors == 0,
            "successes": succ, "success_rate": succ / len(done) if done else None,
            "success_rate_scheduled": succ / n if n else None,
            "success_rate_completed": succ / len(done) if done else None}
