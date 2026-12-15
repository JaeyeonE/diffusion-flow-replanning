"""Check the reported means and generation costs against the archived records."""
from collections import Counter, defaultdict
import csv
import gzip
import json
from math import isclose
from pathlib import Path
from statistics import mean


RESULTS = Path(__file__).resolve().parents[1] / "results"
TASKS = ("can", "lift", "square", "tool_hang", "transport")
METHODS = ("diffusion", "flow")


def rows(filename):
    with gzip.open(RESULTS / filename, "rt", encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def check(value, expected, label):
    if not isclose(value, expected, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(f"{label}: recomputed {value}, expected {expected}")
    return value


def main():
    primary = json.loads((RESULTS / "sampling-replanning.json").read_text())
    followup = json.loads((RESULTS / "followup.json").read_text())
    episodes = defaultdict(dict)
    for row in rows("episodes.csv.gz"):
        condition = (row["study"], row["task"], row["method"], int(row["steps"]),
                     int(row["action_horizon"]), int(row["train_seed"]))
        scene = (row["initial_state_id"], int(row["episode_seed"]))
        if scene in episodes[condition]:
            raise ValueError(f"Duplicate episode: {condition}, {scene}")
        episodes[condition][scene] = row
    counts = Counter()
    for (study, *condition), group in episodes.items():
        if len(group) != 50:
            raise ValueError(f"Incomplete condition: {study}, {condition}")
        counts[study] += len(group)
    expected = {"sampling": 9000, "replanning": 9000, "ddim-followup": 1500, "toolhang-timeout": 600}
    if counts != expected:
        raise ValueError(f"Unexpected episode counts: {counts}")

    def success(study, task, method, k, h, cutoff=None):
        return 100 * mean(
            row["success"] == "True" and (cutoff is None or int(row["control_steps"]) <= cutoff)
            for seed in range(3) for row in episodes[study, task, method, k, h, seed].values()
        )

    for key, stats in primary["aga_table"].items():
        task, method, depth = key.split("|")
        check(success("sampling", task, method, int(depth), 8), stats["mean"], key)
    for depth in (2, 3):
        for task in TASKS:
            key = f"{task}|{depth}"
            check(success("ddim-followup", task, "diffusion", depth, 8),
                  followup["E3_ksweep"][key]["mean"], key)
    for key, stats in primary["hawk_cost"].items():
        task, method, depth, horizon = key.split("|")
        group = [row for seed in range(3)
                 for row in episodes["replanning", task, method, int(depth), int(horizon), seed].values()]
        steps = sum(int(row["control_steps"]) for row in group)
        check(sum(int(row["nfe_total"]) for row in group) / steps, stats["nfe_per_control_step"], key)
        check(1000 * sum(float(row["generation_s"]) for row in group) / steps,
              stats["ms_per_control_step"], key)
    for depth in (1, 16):
        for h in (2, 8):
            stats = followup["E2_horizon1000"][f"K{depth}"][f"H{h}"]
            for cutoff, label in ((700, "mean_by_700_new_run"), (1000, "mean_by_1000")):
                check(success("toolhang-timeout", "tool_hang", "flow", depth, h, cutoff),
                      stats[label], f"ToolHang K={depth}, H={h}, cap={cutoff}")

    probe = defaultdict(list)
    for row in rows("action-probe.csv.gz"):
        probe[row["task"], row["method"], int(row["train_seed"])].append(row)
    for task in TASKS:
        for method in METHODS:
            for metric in ("sat_arm", "std"):
                for depth in (1, 2, 4, 16):
                    key = f"{metric}_k{depth}"
                    value = mean(mean(float(r[key]) for r in probe[task, method, seed]) for seed in range(3))
                    check(value, followup["E1_probe"][f"{task}|{method}"][key], f"{task}|{method}|{key}")

    print(f"Checked {sum(counts.values()):,} test episodes and {len(probe)} action-probe checkpoints.")
    ddim = primary["aga_macro"]["diffusion|1"]["mean"]
    euler = primary["aga_macro"]["flow|1"]["mean"]
    fine = followup["E3_ksweep"]["MACRO|2"]
    print(f"At H=8: DDIM {ddim:.1f}% at K=1, {fine:.1f}% at K=2. Euler {euler:.1f}% at K=1.")
    for method in METHODS:
        gain = mean(
            success("replanning", task, method, 16, 8) - success("replanning", task, method, 4, 2)
            for task in TASKS
        )
        contrast = primary["contrasts"][f"HAWK K4H2-K16H8 {method} MACRO"]
        check(gain, -contrast["diff"], method)
        print(f"{method}: (K, H) = (16, 8) gains {gain:.1f} percentage points over (4, 2).")


if __name__ == "__main__":
    main()
