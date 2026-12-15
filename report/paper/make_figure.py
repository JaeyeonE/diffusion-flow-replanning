"""Render the submission figures from the archived main and follow-up analyses."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

TASK_NAMES = {
    "lift": "Lift",
    "can": "Can",
    "square": "Square",
    "transport": "Transport",
    "tool_hang": "ToolHang",
}
METHODS = {
    "diffusion": ("DDIM", "#24588d", "o"),
    "flow": ("Flow + Euler", "#a84d24", "D"),
}
INK, MUTED, GRID = "#182a3b", "#526374", "#dce4ec"
PAPER_BLUE, PAPER_GRAY = "#eef4fa", "#f3f5f8"
MAIN_STEPS = (1, 4, 8, 16, 50, 100)
PROBE_STEPS = (1, 2, 4, 16)
RESULTS = Path(__file__).resolve().parents[2] / "results"


def style_axis(axis, grid="y"):
    axis.set_axisbelow(True)
    axis.grid(True, axis=grid)
    axis.tick_params(length=2.7, width=0.65, color="#8b99a6", pad=3)


def legend_handles():
    return [
        Line2D([], [], color=color, marker=marker, markersize=4.3, linewidth=1.4, label=label)
        for label, color, marker in METHODS.values()
    ]


def sampling_figure(main, followup, output_dir):
    fig, (success, bound) = plt.subplots(
        1, 2, figsize=(7.1, 2.6), gridspec_kw={"width_ratios": [1.22, 1]}
    )
    fig.subplots_adjust(left=0.075, right=0.986, bottom=0.265, top=0.88, wspace=0.33)
    success.axvspan(0.85, 1.28, color=PAPER_BLUE, linewidth=0, zorder=0)
    for index, (method, (_, color, marker)) in enumerate(METHODS.items()):
        means = [main["aga_macro"][f"{method}|{k}"]["mean"] for k in MAIN_STEPS]
        depths = MAIN_STEPS
        linestyle = "-" if index == 0 else "--"
        if method == "diffusion":
            depths = (1, 2, 3, *MAIN_STEPS[1:])
            means = [means[0], *[followup["E3_ksweep"][f"MACRO|{k}"] for k in (2, 3)], *means[1:]]
        success.plot(depths, means, color=color, linewidth=1.75, linestyle=linestyle,
                     solid_capstyle="round", zorder=2)
        success.scatter(MAIN_STEPS, [main["aga_macro"][f"{method}|{k}"]["mean"] for k in MAIN_STEPS],
                        marker=marker, s=23, color=color, edgecolors="white", linewidths=0.55, zorder=3)
        if method == "diffusion":
            success.scatter((2, 3), means[1:3], marker=marker, s=25, facecolors="white",
                            edgecolors=color, linewidths=1.25, zorder=4)
        y = means[0]
        success.annotate(f"{y:.1f}%", (1, y), xytext=(6, 7 if index == 0 else 8),
                         textcoords="offset points", color=color, fontsize=8.2, weight="bold")
        if method == "diffusion":
            success.annotate(f"{means[1]:.1f}%", (2, means[1]), xytext=(4, -13),
                             textcoords="offset points", color=color, fontsize=8.2, weight="bold")

        for i, k in enumerate(PROBE_STEPS):
            values = np.array([100 * followup["E1_probe"][f"{task}|{method}"][f"sat_arm_k{k}"]
                               for task in TASK_NAMES])
            x = i + (-0.11 if index == 0 else 0.11)
            bound.vlines(x, values.min(), values.max(), color=color, alpha=0.55, linewidth=2.6, zorder=2)
            bound.scatter(np.full(len(values), x), values, marker=marker, color=color, s=15,
                          edgecolors="white", linewidths=0.5, alpha=0.8, zorder=3)
            if method == "diffusion" and k in (1, 2):
                precision = 0 if k == 1 else 1
                label = f"{values.min():.{precision}f}–{values.max():.{precision}f}%"
                bound.annotate(label, (x, values.max()), xytext=(4 if k == 1 else 0, 7 if k == 1 else 9),
                               textcoords="offset points", ha="left" if k == 1 else "center",
                               color=color, fontsize=8.2, weight="bold")

    success.set_xscale("log")
    ticks = (1, 2, 3, 4, 8, 16, 50, 100)
    success.set_xticks(ticks, labels=ticks)
    success.minorticks_off()
    success.set_xlim(0.81, 122)
    bound.set_xlim(-0.44, 3.46)
    bound.set_xticks(range(len(PROBE_STEPS)), labels=PROBE_STEPS)
    for ax, title, ylabel in (
        (success, "A   Rollout success", "Five-task mean success (%)"),
        (bound, "B   Near-bound action values", "Near-bound components (%)"),
    ):
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold", pad=7)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Sampling depth $K$")
        ax.set_ylim(-6, 106)
        ax.set_yticks((0, 25, 50, 75, 100))
        style_axis(ax)
    fig.legend(handles=legend_handles(), loc="lower center", bbox_to_anchor=(0.54, 0.01),
               frameon=False, ncols=2, fontsize=8.2, handlelength=1.6, columnspacing=1.7)
    fig.savefig(output_dir / "sampling-and-saturation.pdf")
    fig.savefig(output_dir / "sampling-and-saturation.png", dpi=180)
    plt.close(fig)


def matched_budget_figure(main, output_dir):
    fig, ax = plt.subplots(figsize=(3.55, 2.78))
    fig.subplots_adjust(left=0.311, right=0.979, top=0.945, bottom=0.236)
    tasks = (*TASK_NAMES, "MACRO")
    labels = [*TASK_NAMES.values(), "Five-task mean"]
    positions = np.arange(len(tasks))[::-1]
    ax.axhspan(-0.46, 0.46, color=PAPER_BLUE, linewidth=0, zorder=0)
    ax.axvline(0, color="#73859a", linewidth=0.8, zorder=1)
    for i, (method, (_, color, marker)) in enumerate(METHODS.items()):
        dy = 0.15 if i == 0 else -0.15
        for task, y in zip(tasks, positions):
            contrast = main["contrasts"][f"HAWK K4H2-K16H8 {method} {task}"]
            gain = -contrast["diff"]
            if task == "MACRO":
                lo, hi = [-value for value in contrast["ci95"][::-1]]
                ax.hlines(y + dy, lo, hi, color=color, linewidth=1.3, alpha=0.8, zorder=2)
                anchor = hi
            else:
                ax.hlines(y + dy, 0, gain, color=color, linewidth=0.85, alpha=0.33, zorder=2)
                anchor = max(0, gain)
            ax.scatter(gain, y + dy, color=color, marker=marker, s=18, edgecolors="white",
                       linewidths=0.5, zorder=3)
            label = f"{gain:+.1f}" if abs(gain) >= 0.05 else "0.0"
            ax.annotate(label, (anchor, y + dy), xytext=(3, 0),
                        textcoords="offset points", color=color, va="center", fontsize=7.1,
                        fontweight="bold" if task in ("MACRO", "tool_hang") else "normal")
    ax.set_xlim(-3.2, 30.5)
    ax.set_ylim(-0.47, 5.48)
    ax.set_yticks(positions, labels=labels)
    ax.set_xticks((0, 10, 20, 30))
    ax.set_xlabel("Success gain (percentage points)")
    style_axis(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    fig.legend(handles=legend_handles(), loc="lower center", bbox_to_anchor=(0.59, 0),
               frameon=False, ncols=2, fontsize=7.5, handlelength=1.3, columnspacing=1.25)
    fig.savefig(output_dir / "matched-budget.pdf")
    plt.close(fig)


def task_sampling_figure(main, output_dir):
    fig, axes = plt.subplots(1, len(TASK_NAMES), figsize=(7.1, 2.0), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.30, top=0.85, wspace=0.17)
    x = np.arange(len(MAIN_STEPS))
    for ax, (task, name) in zip(axes, TASK_NAMES.items()):
        ax.axvspan(-0.34, 0.34, color=PAPER_BLUE, linewidth=0, zorder=0)
        for method, (_, color, marker) in METHODS.items():
            table = [main["aga_table"][f"{task}|{method}|{k}"] for k in MAIN_STEPS]
            for j, row in enumerate(table):
                ax.scatter(np.full(len(row["seeds"]), x[j]), row["seeds"], color=color, s=8,
                           alpha=0.26, linewidths=0, zorder=2)
            ax.plot(x, [row["mean"] for row in table], color=color, marker=marker,
                    linewidth=1.35, markersize=3.2, zorder=3)
        ax.set_title(name, fontsize=8.8, fontweight="bold", pad=6)
        ax.set_xticks((0, 1, 2, 3, 4, 5), labels=MAIN_STEPS, fontsize=7)
        ax.set_xlim(-0.35, 5.36)
        ax.set_ylim(-5, 104)
        ax.set_yticks((0, 50, 100))
        style_axis(ax)
    axes[0].set_ylabel("Success (%)")
    fig.supxlabel("Sampling depth $K$", y=0.11, fontsize=8.5)
    fig.legend(handles=legend_handles(), loc="lower center", bbox_to_anchor=(0.53, -0.01),
               frameon=False, ncols=2, fontsize=7.3)
    fig.savefig(output_dir / "fig1_success_vs_K.pdf")
    plt.close(fig)


def horizon_figure(main, output_dir):
    fig, axes = plt.subplots(1, len(TASK_NAMES), figsize=(7.1, 2.12), sharey=True)
    fig.subplots_adjust(left=0.156, right=0.985, bottom=0.21, top=0.85, wspace=0.15)
    conditions = [(method, k) for method in METHODS for k in (1, 4, 16)]
    y_positions = np.arange(len(conditions))[::-1]
    for ax, (task, name) in zip(axes, TASK_NAMES.items()):
        band = main["aa_aga_vs_hawk_h8"]["by_task"][task]["three_seed_mean_abs_diff_max_pp"]
        ax.axvspan(-band, band, color=PAPER_GRAY, linewidth=0, zorder=0)
        ax.axvline(0, color="#73859a", linewidth=0.7, zorder=1)
        for y, (method, k) in zip(y_positions, conditions):
            _, color, marker = METHODS[method]
            contrast = main["contrasts"][f"HAWK H2-H8 {method} K{k} {task}"]
            ax.hlines(y, *contrast["ci95"], color=color, alpha=0.75, linewidth=1.3, zorder=2)
            ax.scatter(contrast["seed_diffs"], [y + 0.18] * len(contrast["seed_diffs"]),
                       color=color, alpha=0.35, s=8, linewidths=0, zorder=2)
            ax.scatter(contrast["diff"], y, color=color, marker=marker, s=22,
                       edgecolors="white", linewidths=0.6, zorder=3)
        ax.set_title(name, fontsize=8.8, fontweight="bold", pad=6)
        ax.set_xlim(-40, 22)
        ax.set_xticks((-30, -15, 0, 15), labels=("−30", "−15", "0", "15"), fontsize=7)
        ax.set_ylim(-0.43, 5.53)
        style_axis(ax, "x")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y_positions, labels=[f"{'DDIM' if method == 'diffusion' else 'Euler'}, K={k}"
                                           for method, k in conditions], fontsize=7.5)
    fig.supxlabel("Success difference, $H=2$ minus $H=8$ (percentage points)", y=0.045, fontsize=8.5)
    fig.savefig(output_dir / "fig3_H2_minus_H8.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/report-figures"))
    args = parser.parse_args()
    main_results = json.loads((RESULTS / "sampling-replanning.json").read_text())
    followup = json.loads((RESULTS / "followup.json").read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#a2aebb",
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "grid.color": GRID,
        "grid.linewidth": 0.55,
        "pdf.fonttype": 42,
    })
    sampling_figure(main_results, followup, args.output_dir)
    matched_budget_figure(main_results, args.output_dir)
    task_sampling_figure(main_results, args.output_dir)
    horizon_figure(main_results, args.output_dir)


if __name__ == "__main__":
    main()
