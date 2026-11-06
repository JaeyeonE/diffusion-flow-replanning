"""Result layouts, condition loading and selection of tasks and new-results roots.

Reads ``<name>_seed<s>_k<K>_h<H>.jsonl`` + ``.meta.json`` from exactly two layouts: baseline
``<task>/main/<method>_s<s>_seed<s>_k<K>_h<H>.jsonl`` and replanning runner
``main/outputs/<task>_<method>_seed<s>_k<K>_h<H>.jsonl`` (task/method from metadata; the file name
must agree). A timing analysis additionally reads H=8 ``timing_replay/outputs``.
"""
import itertools
import os
from pathlib import Path
import re

from policy_study.tasks import TASKS as TASK_SPECS

from ..design import H_NEW as NEW_H, KS as STEPS, METHODS, TASKS as TASK_NAMES, TRAIN_SEEDS
from .schema import cap_errors, meta_errors, read_json, read_jsonl, record_errors, timing_flags
from .stats import condition_stats

FILE_RE = re.compile(r"^(?P<name>[A-Za-z0-9_-]+)_seed(?P<seed>\d+)_k(?P<k>\d+)_h(?P<h>\d+)\.jsonl$")
SKIP_DIRS = {"smoke", "videos", "video"}
TIMING_REPLAY_DIR = "timing_replay"


def _is_runner_output(path):
    """Replanning runner layout: <exp>/main/outputs/<task>_<method>_seed<s>_k<K>_h<H>.jsonl."""
    return path.parent.name == "outputs" and path.parent.parent.name == "main"


def _is_main_result(path):
    """Exactly the baseline <task>/main/<file> layout or the runner main/outputs/<file> layout."""
    return path.parent.name == "main" or _is_runner_output(path)


def _has_runner_name(path):
    """Runner-named outputs (<task>_<method>_...): main/outputs or timing_replay/outputs."""
    return path.parent.name == "outputs" and path.parent.parent.name in ("main", TIMING_REPLAY_DIR)


def _in_timing_replay(root, rel_dirs):
    return root.name.lower() == TIMING_REPLAY_DIR or TIMING_REPLAY_DIR in {p.lower() for p in rel_dirs}


def _is_timing_replay_output(root, rel_dirs):
    """Exactly <root>/timing_replay/outputs/<file>, or <root>/outputs/<file> when root is timing_replay."""
    return (tuple(rel_dirs) == (TIMING_REPLAY_DIR, "outputs")
            or (root.name == TIMING_REPLAY_DIR and tuple(rel_dirs) == ("outputs",)))


def load_condition(path, expected_episodes=50):
    """Load and audit one JSONL + .meta.json. Returns a dict with valid/errors/stats."""
    path = Path(path)
    m = FILE_RE.match(path.name)
    if not m:
        raise ValueError(f"{path.name} is not <name>_seed<s>_k<K>_h<H>.jsonl")
    dir_task = path.parent.parent.name if path.parent.parent.name in TASK_SPECS else None
    prefix = m["name"].split("_")[0]
    cond = {"path": str(path), "task": dir_task, "method": prefix if prefix in METHODS else None,
            "train_seed": int(m["seed"]), "steps": int(m["k"]), "action_horizon": int(m["h"]),
            "errors": [], "valid": False, "meta": None, "records": [], "stats": None, "timing": None}
    meta = read_json(Path(str(path) + ".meta.json"), cond["errors"])
    records = read_jsonl(path, cond["errors"])
    try:
        if isinstance(meta, dict):
            cond["errors"] += meta_errors(meta, cond)
            if (_has_runner_name(path) and cond["task"] and cond["method"]
                    and m["name"] != f"{cond['task']}_{cond['method']}"):
                cond["errors"].append(f"file name {m['name']!r} != metadata "
                                      f"'{cond['task']}_{cond['method']}'")
        elif meta is not None:
            cond["errors"].append("meta is not a JSON object")
        cond["errors"] += record_errors(records, meta, cond, expected_episodes)
        if not cond["errors"]:
            stats, timing = condition_stats(records), timing_flags(meta, records)
            cond.update(valid=True, meta=meta, records=records, stats=stats, timing=timing)
    except (TypeError, KeyError, AttributeError, ValueError, IndexError) as exc:
        # malformed metadata must make the condition invalid, never crash the audit
        cond.update(valid=False, meta=None, records=[], stats=None, timing=None)
        cond["errors"].append(f"audit could not parse condition: {type(exc).__name__}: {exc}")
    cond["errors"] = cap_errors(cond["errors"])
    return cond


def collect(root, h, expected_episodes, timing_replay=False, excluded=None):
    """{(task, method, seed, K): condition} for main results with this H; plus unattributed files.

    timing_replay=False (primary analysis, and every new H=2 root): files under a timing_replay
    directory (or a root named timing_replay) are never read; their paths are appended to
    ``excluded``. timing_replay=True (baseline of a timing analysis only): the exact timing-replay
    output layout is read in addition to the main layouts. Each condition records its ``source``
    ("main" or "timing_replay") and ``source_root``.
    """
    root = Path(root)
    if not root.is_dir():
        return {}, [], [f"{root} is not a directory; every H={h} condition is missing"]
    found, unattributed = {}, []
    for path in sorted(root.rglob("*.jsonl")):
        m = FILE_RE.match(path.name)
        rel_dirs = path.relative_to(root).parts[:-1]
        dirs = {p.lower() for p in rel_dirs}
        if not m or dirs & SKIP_DIRS:
            continue
        source = "main"
        if _in_timing_replay(root, rel_dirs):
            if not (timing_replay and _is_timing_replay_output(root, rel_dirs)):
                if excluded is not None:
                    excluded.append(str(path))
                continue
            source = "timing_replay"
        elif not _is_main_result(path):
            continue
        if int(m["h"]) != h or int(m["k"]) not in STEPS or int(m["seed"]) not in TRAIN_SEEDS:
            continue
        cond = load_condition(path, expected_episodes)
        cond.update(source=source, source_root=str(root))
        if cond["task"] is None or cond["method"] is None:
            unattributed.append({"path": str(path), "errors": cond["errors"] or ["task/method unknown"]})
            continue
        found.setdefault((cond["task"], cond["method"], cond["train_seed"], cond["steps"]), []).append(cond)
    out = {}
    for key, conds in found.items():
        cond = conds[0]
        if len(conds) > 1:
            cond.update(valid=False, stats=None)
            cond["errors"].append("duplicate condition files: " + ", ".join(c["path"] for c in conds))
        out[key] = cond
    return out, unattributed, []


def normalize_tasks(tasks=None):
    """None -> all TASK_NAMES; else a nonempty list/tuple of unique known names (canonical order)."""
    if tasks is None:
        return TASK_NAMES
    if isinstance(tasks, (str, bytes)) or not isinstance(tasks, (list, tuple)):
        raise ValueError(f"tasks must be a list of task names from {TASK_NAMES}, got {tasks!r}")
    if not tasks:
        raise ValueError("tasks must be nonempty")
    unknown = [t for t in tasks if t not in TASK_NAMES]
    if unknown:
        raise ValueError(f"unknown tasks {unknown}; choose from {list(TASK_NAMES)}")
    if len(set(tasks)) != len(tasks):
        raise ValueError(f"duplicate tasks in {list(tasks)}")
    return tuple(t for t in TASK_NAMES if t in tasks)


def normalize_new_roots(new_results):
    """One root (str/PathLike) or a nonempty list/tuple of distinct, non-nested roots -> list of Paths."""
    if isinstance(new_results, (str, os.PathLike)):
        return [Path(new_results)]
    if not isinstance(new_results, (list, tuple)) or not new_results:
        raise ValueError("new_results must be a path or a nonempty list of paths")
    if any(not isinstance(r, (str, os.PathLike)) for r in new_results):
        raise ValueError("every new_results root must be a path")
    roots = [Path(r) for r in new_results]
    resolved = [r.resolve() for r in roots]
    for (i, a), (j, b) in itertools.combinations(enumerate(resolved), 2):
        if a == b or a in b.parents or b in a.parents:
            raise ValueError(f"--new-results roots must be distinct and not nested: {roots[i]} vs {roots[j]}")
    return roots


def collect_new(roots, expected_episodes, excluded):
    """Merge H=2 conditions across roots. A key found in several roots invalidates the first-seen
    condition (never overwritten, never content-compared). Returns (sides, unattributed, notes, dups)."""
    merged, unattributed, notes, dups = {}, [], [], []
    for root in roots:
        found, bad, note = collect(root, NEW_H, expected_episodes, timing_replay=False, excluded=excluded)
        unattributed += bad
        notes += note
        for key, cond in found.items():
            prev = merged.get(key)
            if prev is None:
                merged[key] = cond
                continue
            prev.update(valid=False, stats=None)
            prev["errors"].append(f"duplicate condition across --new-results roots: {prev['path']} and {cond['path']}")
            task, method, seed, k = key
            dups.append({"task": task, "method": method, "train_seed": seed, "steps": k,
                         "action_horizon": NEW_H, "paths": [prev["path"], cond["path"]]})
    return merged, unattributed, notes, dups
