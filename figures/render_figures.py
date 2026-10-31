"""Render the three explanatory plates for the robomimic Can sampling study.

    /Users/jaeyeon/env/bin/python figures/render_figures.py [--outdir DIR] [--only fig1 fig2 fig3]

Writes SVG, PDF and 300-dpi PNG files to figures/generated/ (CPU only).

Facts follow docs/experiments.md, docs/implementation.md and policy_study/
(contracts.py, adapters.py, rollout.py). All curves, fields, paths and the
tabletop scene are schematic, generated from closed-form expressions below;
no measured result is drawn.
"""
import argparse
from pathlib import Path

import numpy as np

from figkit import (DIFF, DIFF_WASH, FIELD, FLOW, FLOW_DOT, FLOW_WASH,
                    FS_BODY, FS_FORMULA, FS_MATH, FS_SMALL, INK, MUTED, NOISE_DOT, WHITE,
                    action_strip, apply_style, arrow, box, can_scene, checkpoint_stack,
                    chunk_glyph, curve_arrow, dot, hrule, line, new_plate, panel_header,
                    poly_arrow, save_plate, text)

HERE = Path(__file__).resolve().parent
H_MAIN = 8  # execution horizon drawn in every action strip

CAPTIONS_KO = {
    "Figure1_pipeline": (
        "그림 1. 비교 파이프라인. 같은 Can PH 시연 200개와 데이터 분할·정규화·UNet 구조로 "
        "두 정책의 가중치를 각각 학습한다. 공통 평가기는 한 번에 한 방법의 checkpoint를 실행한다. "
        "관측 2개로 행동 16개를 만들고 index 1부터 H개를 실행한 뒤 다시 관측한다. "
        "같은 초기 장면에서 K와 H를 바꾸고 성공률·실제 NFE·생성 시간을 학습 seed별로 비교한다. "
        "아래 표는 평가 계획이며, 시간은 영상 저장을 끄고 측정한다."
    ),
    "Figure2_diffusion": (
        "그림 2. Diffusion 정책. 정규화한 행동 A에 noise ε를 섞고, 관측 c와 이산 noise index n을 "
        "조건으로 ε를 예측한다. 가운데 UNet 개념도는 시간축의 down/up 경로, skip 연결, FiLM 조건을 "
        "보여준다. 생성은 Gaussian noise에서 K번 DDIM 갱신한 뒤 행동 역변환과 실행 구간 선택을 "
        "거친다. 수식은 clipping 전 형태이며 실제 clipping은 checkpoint 설정을 따른다. "
        "마지막 갱신은 ᾱ_{n_{K+1}}=1로 두어 예측한 깨끗한 행동을 반환한다(set_alpha_to_one=True). "
        "timestep 격자 규칙은 본평가 전에 확정하고 실제 배열을 기록한다."
    ),
    "Figure3_flow_matching": (
        "그림 3. Conditional Flow Matching. 학습에서는 독립적인 noise z와 시연 행동 A를 "
        "직선으로 보간하고 목표 속도 A−z를 예측한다. 추론에서는 학습된 속도장을 따라 noise를 "
        "행동으로 바꾼다. Euler는 간격 1/K마다 모델을 한 번 호출하므로 NFE=K다. "
        "보조 실험은 같은 Flow checkpoint를 사용해 Euler와 RK4의 NFE를 4·8·16으로 맞춘다. "
        "RK4 한 step에는 모델 호출 4회가 들어간다. 속도장과 경로는 개념도다."
    ),
}


# ---------------------------------------------------------------- schematic data
def smooth_chunk(phase=0.0):
    """Three smooth action dimensions over 16 slots, in [-1, 1] (schematic)."""
    u = np.linspace(0, 1, 16)
    return [0.65 * np.sin(2.2 * u + 0.3 + phase),
            0.55 * np.cos(1.6 * u + 1.0 + phase) - 0.1,
            0.35 * np.sin(3.5 * u + 2.0 + phase) + 0.25]


def noise_chunk(seed):
    rng = np.random.default_rng(seed)
    return list(np.clip(0.42 * rng.standard_normal((3, 16)), -0.95, 0.95))


def noised_chunk(clean, noise, alpha_bar):
    return [np.sqrt(alpha_bar) * a + np.sqrt(1 - alpha_bar) * e for a, e in zip(clean, noise)]


FLOW_TARGET = np.array([1.0, 1.0])  # center of the schematic action mode in panel coords


def schematic_velocity(x, t, curl=1.2):
    """Hand-made 2-D field standing in for v_theta; curved on purpose, not learned."""
    d = FLOW_TARGET - x
    return d / (1.0 - t) + curl * (1.0 - t) * np.array([-d[1], d[0]])


def euler_path(z, K):
    xs = [np.asarray(z, float)]
    for j in range(K):
        xs.append(xs[-1] + schematic_velocity(xs[-1], j / K) / K)
    return np.array(xs)


def dist_to_polyline(p, pts):
    best = np.inf
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a
        s = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
        best = min(best, np.hypot(*(p - (a + s * ab))))
    return best


# ================================================================ Figure 1
def fig1_training(ax):
    panel_header(ax, 0.35, 5.85, "a", "Training: shared data, independent branches")

    box(ax, 0.35, 3.8, 1.6, 1.0)
    text(ax, 1.15, 4.53, "robomimic Can PH", weight="bold")
    text(ax, 1.15, 4.28, "200 demonstrations", size=FS_SMALL)
    text(ax, 1.15, 4.05, "low-dim state", size=FS_SMALL, color=MUTED)
    arrow(ax, (1.15, 3.8), (1.15, 3.35))

    box(ax, 0.35, 1.95, 1.6, 1.4)
    text(ax, 1.15, 3.13, "Shared data setup", weight="bold")
    text(ax, 1.15, 2.89, "same data split", size=FS_SMALL)
    text(ax, 1.15, 2.67, "same normalization", size=FS_SMALL)
    text(ax, 1.15, 2.38, r"$c=(o_{s-1},\,o_s)$", size=FS_MATH)
    text(ax, 1.15, 2.12, r"$A\in\mathbb{R}^{16\times d_a}$", size=FS_MATH)

    poly_arrow(ax, [(1.95, 2.65), (2.15, 2.65), (2.15, 4.1), (2.4, 4.1)])
    poly_arrow(ax, [(2.15, 2.65), (2.15, 1.7), (2.4, 1.7)])

    branches = (
        (3.4, DIFF, DIFF_WASH, "Diffusion", "noise prediction",
         r"$\epsilon_\theta(x_n,n,c)\approx\epsilon$",
         r"$\mathcal{L}_{\mathrm{diff}}=\mathbb{E}\,\Vert\epsilon_\theta-\epsilon\Vert^2$"),
        (1.0, FLOW, FLOW_WASH, "Flow Matching", "velocity regression",
         r"$v_\theta(x_t,t,c)\approx A-z$",
         r"$\mathcal{L}_{\mathrm{FM}}=\mathbb{E}\,\Vert v_\theta-(A-z)\Vert^2$"),
    )
    for y, col, wash, title, sub, f1, f2 in branches:
        box(ax, 2.4, y, 1.9, 1.4, fc=wash, ec=col)
        text(ax, 3.35, y + 1.15, title, weight="bold", color=col, size=11)
        text(ax, 3.35, y + 0.9, sub, size=FS_SMALL, color=MUTED)
        text(ax, 3.35, y + 0.6, f1, size=FS_MATH)
        text(ax, 3.35, y + 0.26, f2, size=11)

    text(ax, 3.35, 3.1, "same ConditionalUnet1D", size=FS_SMALL, color=MUTED)
    text(ax, 3.35, 2.9, "architecture,", size=FS_SMALL, color=MUTED)
    text(ax, 3.35, 2.7, "independent weights", size=FS_SMALL, color=MUTED)

    for cy, label, col, wash in ((4.1, r"$\theta_D$", DIFF, DIFF_WASH),
                                 (1.7, r"$\theta_F$", FLOW, FLOW_WASH)):
        arrow(ax, (4.3, cy), (4.575, cy), color=col)
        right = checkpoint_stack(ax, 4.85, cy, label, col, wash)
        text(ax, 4.85, cy - 0.4, "3 seeds", size=FS_SMALL, color=MUTED)
        arrow(ax, (right + 0.045, cy), (5.85, cy), color=col)


def fig1_evaluation(ax):
    panel_header(ax, 5.85, 5.85, "b", "Closed-loop evaluation: one shared evaluator")

    # one policy call per chunk; a run holds one checkpoint and one K
    box(ax, 5.85, 1.0, 1.5, 3.8, fc=WHITE)
    cx = 6.6
    text(ax, cx, 4.52, "Policy call", weight="bold")
    text(ax, cx, 4.33, "one method per run", size=FS_SMALL, color=MUTED)
    text(ax, cx, 4.12, r"$\theta_D$ + DDIM", size=FS_MATH, color=DIFF)
    text(ax, cx, 3.88, r"$K$ steps", size=FS_SMALL, color=MUTED)
    text(ax, cx, 3.0, "fixed weights", size=FS_SMALL, color=MUTED)
    text(ax, cx, 2.78, r"while $K$ varies", size=FS_SMALL, color=MUTED)
    text(ax, cx, 1.72, r"$\theta_F$ + Euler", size=FS_MATH, color=FLOW)
    text(ax, cx, 1.48, r"$K$ steps", size=FS_SMALL, color=MUTED)

    arrow(ax, (7.35, 4.6), (7.75, 4.6))
    strip = action_strip(ax, 7.75, 4.45, H=H_MAIN, pitch=0.23, slot_w=0.2, slot_h=0.3,
                         exec_label=r"execute indices $1\ldots H$")
    text(ax, (strip["left"] + strip["right"]) / 2, 5.22,
         r"predicted chunk $A=(a_{s-1},a_s,\ldots,a_{s+14})$")

    ex = strip["exec_center"]
    arrow(ax, (ex, 3.98), (ex, 3.58))
    can_scene(ax, ex, 2.5)
    text(ax, ex, 2.3, "Can task (schematic)", size=FS_SMALL, color=MUTED, style="italic")
    arrow(ax, (ex, 2.17), (ex, 1.75))

    box(ax, ex - 0.935, 1.0, 1.87, 0.75)
    text(ax, ex, 1.53, "new observation pair", size=FS_SMALL)
    text(ax, ex, 1.24, r"$c\leftarrow(o_{s+H-1},\,o_{s+H})$", size=FS_MATH)
    arrow(ax, (ex - 0.935, 1.375), (7.35, 1.375))

    box(ax, 10.15, 3.05, 1.5, 0.6)
    text(ax, 10.9, 3.46, "saved initial states", size=FS_SMALL)
    text(ax, 10.9, 3.24, "shared by all runs", size=FS_SMALL, color=MUTED)
    arrow(ax, (10.15, 3.35), (9.8, 3.35))

    arrow(ax, (9.8, 2.6), (10.15, 2.6))
    box(ax, 10.15, 1.0, 1.5, 1.75)
    text(ax, 10.9, 2.52, "Episode record", weight="bold")
    for y, s in ((2.28, "success"), (2.07, "actual NFE"), (1.86, "generation latency"),
                 (1.65, "video (untimed run)")):
        text(ax, 10.9, y, s, size=FS_SMALL)
    hrule(ax, 10.3, 11.5, 1.52)
    text(ax, 10.9, 1.35, "summarized per", size=FS_SMALL, color=MUTED)
    text(ax, 10.9, 1.14, "training seed", size=FS_SMALL, color=MUTED)


def fig1_sweep_table(ax):
    """Compact booktabs-style footnote of the planned conditions (no outcomes)."""
    for y in (0.8, 0.53, 0.22):
        hrule(ax, 0.35, 11.65, y)
    cols = (0.35, 3.0, 6.2, 8.9)
    heads = ("Evaluation grid", "Main comparison", "Execution horizon (supplement)",
             "Flow sampler (supplement)")
    vals = (r"both methods $\times$ 3 training seeds",
            r"$K\in\{1,4,8,16,50,100\}$,  $H=8$",
            r"$K\in\{4,16\}$,  $H\in\{2,8\}$",
            r"Euler vs RK4,  NFE $\in\{4,8,16\}$,  $H=8$")
    for x, h, v in zip(cols, heads, vals):
        text(ax, x, 0.665, h, size=FS_SMALL, weight="bold", ha="left")
        text(ax, x, 0.375, v, size=FS_BODY, ha="left")


def figure1():
    fig, ax = new_plate(12.0, 6.2)
    fig1_training(ax)
    fig1_evaluation(ax)
    fig1_sweep_table(ax)
    return fig


# ================================================================ Figure 2
def fig2_training_target(ax):
    panel_header(ax, 0.35, 6.25, "a", "Training target: forward noising and loss")
    text(ax, 0.35, 5.95, "curves: schematic action dimensions over the 16 slots",
         size=FS_SMALL, color=MUTED, style="italic", ha="left")

    clean, noise = smooth_chunk(), noise_chunk(seed=4)
    chunk_glyph(ax, 0.55, 4.95, 1.15, 0.7, clean)
    text(ax, 1.925, 5.3, "+", size=14, color=MUTED)
    chunk_glyph(ax, 2.15, 4.95, 1.15, 0.7, noise)
    arrow(ax, (3.38, 5.3), (3.96, 5.3), color=DIFF)
    text(ax, 3.67, 5.48, r"mix at $n$", size=FS_SMALL, color=MUTED)
    chunk_glyph(ax, 3.98, 4.95, 1.15, 0.7, noised_chunk(clean, noise, alpha_bar=0.45))

    text(ax, 1.125, 4.72, r"$A$ (normalized)", size=FS_BODY)
    text(ax, 2.725, 4.72, r"$\epsilon\sim\mathcal{N}(0,I)$", size=FS_MATH)
    text(ax, 4.555, 4.72, r"$x_n$", size=FS_MATH)

    text(ax, 2.8, 4.25, r"$x_n=\sqrt{\bar{\alpha}_n}\,A+\sqrt{1-\bar{\alpha}_n}\,\epsilon$",
         size=FS_FORMULA)
    text(ax, 2.8, 3.84, r"$n\sim\mathcal{U}\{0,\ldots,T-1\}$ (discrete index);   "
                        r"$\bar{\alpha}_n$ from the training noise schedule",
         size=FS_SMALL, color=MUTED)
    text(ax, 2.8, 3.42, r"$\mathcal{L}_{\mathrm{diff}}=\mathbb{E}_{A,\epsilon,n}\,"
                        r"\Vert\epsilon_\theta(x_n,n,c)-\epsilon\Vert^2$",
         size=FS_FORMULA, color=DIFF)


def fig2_denoiser(ax):
    panel_header(ax, 6.0, 6.25, "b", r"Noise predictor $\epsilon_\theta(x_n,n,c)$")
    text(ax, 6.0, 5.97, "temporal ConditionalUnet1D (schematic)",
         size=FS_SMALL, color=MUTED, style="italic", ha="left")

    # (cx, cy, w = temporal length, h = channels): stylized, not layer-exact
    blocks = [(7.0, 5.4, 0.55, 0.3), (7.7, 4.9, 0.42, 0.44), (8.4, 4.45, 0.3, 0.58),
              (9.1, 4.9, 0.42, 0.44), (9.8, 5.4, 0.55, 0.3)]
    for cx, cy, w, h in blocks:
        box(ax, cx - w / 2, cy - h / 2, w, h, fc=DIFF_WASH, ec=DIFF, r=0.04, zorder=3)
    for (xa, ya, wa, _), (xb, yb, wb, _) in zip(blocks[:-1], blocks[1:]):
        arrow(ax, (xa + wa / 2, ya), (xb - wb / 2, yb), color=DIFF)

    dashed = dict(color=MUTED, lw=0.8, ls=(0, (4, 2.5)))
    poly_arrow(ax, [(7.0, 5.55), (7.0, 5.75), (9.8, 5.75), (9.8, 5.55)], **dashed)
    poly_arrow(ax, [(7.7, 5.12), (7.7, 5.35), (9.1, 5.35), (9.1, 5.12)], **dashed)
    text(ax, 8.4, 5.55, "skip connections", size=FS_SMALL, color=MUTED)

    text(ax, 6.42, 5.4, r"$x_n$", size=FS_MATH)
    arrow(ax, (6.55, 5.4), (6.725, 5.4))
    arrow(ax, (10.075, 5.4), (10.3, 5.4))
    text(ax, 10.48, 5.4, r"$\epsilon_\theta$", size=FS_MATH, color=DIFF)

    # FiLM conditioning bus feeding every block
    line(ax, (7.0, 3.92), (9.8, 3.92), color=MUTED, lw=0.8)
    line(ax, (8.4, 3.68), (8.4, 3.92), color=MUTED, lw=0.8)
    for cx, cy, _, h in blocks:
        arrow(ax, (cx, 3.92), (cx, cy - h / 2), color=MUTED, lw=0.8)
    text(ax, 8.4, 3.55, r"$[\,\phi(c),\ \mathrm{emb}(n)\,]\ \rightarrow$ "
                        "FiLM scale and bias in every block", size=FS_BODY)
    text(ax, 8.4, 3.3, r"$c=(o_{s-1},o_s)$: two observed states;   $n$: diffusion index",
         size=FS_SMALL, color=MUTED)


def fig2_sampling(ax):
    panel_header(ax, 0.35, 2.95, "c",
                 r"Sampling: $K$ DDIM updates with fixed weights, then execute $H$ actions")
    yc = 1.95

    chunk_glyph(ax, 0.4, 1.65, 0.9, 0.6, noise_chunk(seed=11))
    text(ax, 0.85, 1.47, r"$z\sim\mathcal{N}(0,I)$", size=FS_MATH)
    arrow(ax, (1.3, yc), (1.6, yc), color=DIFF)

    # the boxes name the selected grid without implying any spacing
    for x0, label in ((1.6, r"$n_1$"), (2.45, r"$n_2$"), (3.65, r"$n_K$")):
        box(ax, x0, 1.72, 0.55, 0.46, fc=DIFF_WASH, ec=DIFF, r=0.06)
        text(ax, x0 + 0.275, yc, label, size=FS_FORMULA)
    arrow(ax, (2.15, yc), (2.45, yc), color=DIFF)
    arrow(ax, (3.0, yc), (3.15, yc), color=DIFF)
    text(ax, 3.325, yc, r"$\cdots$", size=FS_FORMULA, color=DIFF)
    arrow(ax, (3.5, yc), (3.65, yc), color=DIFF)
    text(ax, 2.9, 1.47, r"$K$ updates on grid $\{n_j\}$, NFE $=K$", size=FS_SMALL)
    arrow(ax, (4.2, yc), (4.5, yc), color=DIFF)

    chunk_glyph(ax, 4.5, 1.65, 0.9, 0.6, smooth_chunk(phase=0.15))
    text(ax, 4.95, 1.47, r"$\hat{A}$, normalized", size=FS_SMALL)
    arrow(ax, (5.4, yc), (5.7, yc))

    box(ax, 5.7, 1.65, 1.5, 0.6)
    text(ax, 6.45, 2.06, "inverse action", size=FS_SMALL)
    text(ax, 6.45, 1.84, "transform", size=FS_SMALL)
    text(ax, 6.45, 1.47, "un-normalize, rotation", size=FS_SMALL, color=MUTED)
    arrow(ax, (7.2, yc), (7.5, yc))
    action_strip(ax, 7.5, 1.8, H=H_MAIN, pitch=0.18, slot_w=0.155, slot_h=0.3)

    text(ax, 0.4, 0.98, r"DDIM ($\eta=0$), unclipped form; "
                        r"$\hat{\epsilon}_j=\epsilon_\theta(x_{n_j},n_j,c)$:",
         size=FS_SMALL, color=MUTED, ha="left")
    text(ax, 0.4, 0.66, r"$\hat{A}_j=(x_{n_j}-\sqrt{1-\bar{\alpha}_{n_j}}\,\hat{\epsilon}_j)"
                        r"\,/\,\sqrt{\bar{\alpha}_{n_j}}$", size=FS_MATH, ha="left")
    text(ax, 0.4, 0.32, r"$x_{n_{j+1}}=\sqrt{\bar{\alpha}_{n_{j+1}}}\,\hat{A}_j"
                        r"+\sqrt{1-\bar{\alpha}_{n_{j+1}}}\,\hat{\epsilon}_j$",
         size=FS_MATH, ha="left")

    text(ax, 5.75, 0.98, r"Selected grid $\{n_j\}_{j=1}^{K}$: exact values are logged per run.",
         size=FS_SMALL, ha="left")
    text(ax, 5.75, 0.65, "Fix the grid rule before the main evaluation.",
         size=FS_SMALL, ha="left")
    text(ax, 5.75, 0.32, "Prediction clipping follows the checkpoint config.",
         size=FS_SMALL, color=MUTED, ha="left")


def figure2():
    fig, ax = new_plate(11.0, 6.6)
    fig2_training_target(ax)
    fig2_denoiser(ax)
    fig2_sampling(ax)
    return fig


# ================================================================ Figure 3
K_SHOWN = 4  # Euler steps drawn in panels b and c


def fig3_training(ax):
    panel_header(ax, 0.35, 6.6, "a", "Training: linear bridge from noise to action")
    text(ax, 0.35, 6.32, "schematic 2-D illustration",
         size=FS_SMALL, color=MUTED, style="italic", ha="left")

    origin, scale = np.array([0.6, 3.75]), 1.9
    P = lambda p: origin + scale * np.asarray(p)  # noqa: E731
    rng = np.random.default_rng(7)
    for p in rng.normal([0.2, 0.2], 0.1, size=(45, 2)):
        dot(ax, *P(p), r=0.022, fc=NOISE_DOT, zorder=2)
    rot = np.array([[np.cos(0.6), -np.sin(0.6)], [np.sin(0.6), np.cos(0.6)]])
    for p in (rng.normal(0, 1, size=(45, 2)) * [0.075, 0.04]) @ rot.T + [0.95, 0.95]:
        dot(ax, *P(p), r=0.022, fc=FLOW_DOT, zorder=2)

    z, A, t = np.array([0.25, 0.12]), np.array([0.98, 1.0]), 0.45
    xt = (1 - t) * z + t * A
    line(ax, P(z), P(A), color=INK, lw=0.9, ls=(0, (4, 3)))
    dot(ax, *P(z), r=0.045, fc=MUTED, ec=WHITE, zorder=6)
    dot(ax, *P(A), r=0.045, fc=FLOW, ec=WHITE, zorder=6)
    dot(ax, *P(xt), r=0.045, fc=INK, ec=WHITE, zorder=6)

    # target velocity, drawn beside the bridge so the two lines stay distinct
    u = (A - z) / np.hypot(*(A - z))
    perp = np.array([u[1], -u[0]])
    v0 = xt + 0.07 * perp
    arrow(ax, P(v0), P(v0 + 0.33 * (A - z)), color=FLOW, lw=1.5)

    text(ax, P(z)[0] - 0.12, P(z)[1] - 0.06, r"$z$  ($t=0$)", size=FS_MATH, ha="right", halo=True)
    text(ax, P(A)[0] - 0.1, P(A)[1] + 0.15, r"$A$  ($t=1$)", size=FS_MATH, ha="right", halo=True)
    text(ax, P(xt)[0] - 0.12, P(xt)[1] + 0.1, r"$x_t$", size=FS_MATH, ha="right", halo=True)
    text(ax, *P((0.84, 0.54)), r"$v^{\ast}=A-z$", size=FS_MATH, color=FLOW, ha="left", halo=True)

    rows = (r"$z\sim\mathcal{N}(0,I)$, independent of $A$",
            r"$A\sim p_{\mathrm{demo}}(A\mid c)$",
            r"$t\sim\mathcal{U}[0,1]$",
            r"$x_t=(1-t)\,z+t\,A$",
            r"$v^{\ast}=\mathrm{d}x_t/\mathrm{d}t=A-z$")
    for i, s in enumerate(rows):
        text(ax, 3.2, 5.55 - 0.38 * i, s, size=FS_MATH, ha="left")

    text(ax, 2.8, 3.25, r"$\mathcal{L}_{\mathrm{FM}}=\mathbb{E}_{z,A,t}\,"
                        r"\Vert v_\theta(x_t,t,c)-(A-z)\Vert^2$", size=FS_FORMULA, color=FLOW)


def fig3_inference(ax):
    panel_header(ax, 5.75, 6.6, "b", "Inference: integrate the learned velocity field")
    text(ax, 5.75, 6.32, "schematic 2-D field and Euler path",
         size=FS_SMALL, color=MUTED, style="italic", ha="left")

    origin, scale = np.array([6.3, 3.7]), 1.9
    P = lambda p: origin + scale * np.asarray(p)  # noqa: E731
    path = euler_path(z=(0.0, 0.0), K=K_SHOWN)

    # label boxes (inch) kept free of field arrows
    labels = [(6.45, 3.47, 7.95, 3.63), (7.1, 5.13, 8.5, 5.31)]
    for gx in np.linspace(-0.15, 1.15, 7):
        for gy in np.linspace(-0.05, 1.15, 6):
            p = np.array([gx, gy])
            if dist_to_polyline(p, path) < 0.1 or np.hypot(*(p - FLOW_TARGET)) < 0.2:
                continue
            q = P(p)
            if any(x0 - 0.07 < q[0] < x1 + 0.07 and y0 - 0.07 < q[1] < y1 + 0.07
                   for x0, y0, x1, y1 in labels):
                continue
            v = schematic_velocity(p, 0.5)
            d = v / np.hypot(*v)
            arrow(ax, q - 0.06 * d, q + 0.06 * d, color=FIELD, lw=0.6,
                  head=(0.04, 0.032), zorder=1)

    rng = np.random.default_rng(5)
    for p in rng.normal(FLOW_TARGET, 0.06, size=(35, 2)):
        dot(ax, *P(p), r=0.022, fc=FLOW_DOT, zorder=2)

    for j in range(K_SHOWN):
        a, b = P(path[j]), P(path[j + 1])
        d = (b - a) / np.hypot(*(b - a))
        arrow(ax, a, b - 0.035 * d, color=FLOW, lw=1.9 if j == 2 else 1.2, zorder=4)
    for p in path[1:-1]:
        dot(ax, *P(p), r=0.03, fc=FLOW, zorder=6)
    dot(ax, *P(path[0]), r=0.05, fc=MUTED, ec=WHITE, zorder=6)
    dot(ax, *P(path[-1]), r=0.05, fc=FLOW, ec=WHITE, zorder=6)

    text(ax, 6.45, 3.55, r"$t=0$:  $z\sim\mathcal{N}(0,I)$", size=FS_BODY, ha="left", halo=True)
    text(ax, 7.1, 5.22, r"$\Delta t\,v_\theta(x_j,t_j,c)$", size=FS_BODY, color=FLOW,
         ha="left", halo=True)
    text(ax, 8.6, P(path[-1])[1], r"$t=1$:  $\approx p(A\mid c)$", size=FS_BODY,
         ha="left", halo=True)

    text(ax, 8.85, 4.85, r"$\mathrm{d}x/\mathrm{d}t=v_\theta(x,t,c)$", size=FS_MATH, ha="left")
    for i, s in enumerate(("The learned field maps", "noise samples to the",
                           "conditional action", "distribution.")):
        text(ax, 8.85, 4.42 - 0.22 * i, s, size=FS_SMALL, color=MUTED, ha="left")


def fig3_euler_grid(ax):
    panel_header(ax, 0.35, 2.62, "c", rf"Uniform Euler grid ($K={K_SHOWN}$ shown)")
    y = 1.55
    xs = np.linspace(0.8, 5.0, K_SHOWN + 1)
    line(ax, (xs[0], y), (xs[-1], y), color=INK, lw=0.9)
    for x in xs:
        line(ax, (x, y - 0.05), (x, y + 0.05), color=INK, lw=0.9)
    for a, b in zip(xs[:-1], xs[1:]):
        curve_arrow(ax, (a + 0.08, y + 0.08), (b - 0.08, y + 0.08), bend=0.18,
                    color=FLOW, lw=1.0)
    for x in xs[:-1]:
        dot(ax, x, y, r=0.055, fc=FLOW, zorder=6)
    dot(ax, xs[-1], y, r=0.055, fc=WHITE, ec=FLOW, lw=1.2, zorder=6)
    text(ax, (xs[0] + xs[1]) / 2, 1.98, r"$\Delta t=1/K$", size=FS_BODY)

    ticks = [r"$t_0=0$"] + [rf"$t_{j}$" for j in range(1, K_SHOWN)] + [r"$t_K=1$"]
    for x, s in zip(xs, ticks):
        text(ax, x, 1.3, s, size=FS_MATH)
    text(ax, xs[0], 1.07, "noise", size=FS_SMALL, color=MUTED)
    text(ax, xs[-1], 1.07, "action chunk", size=FS_SMALL, color=MUTED)

    text(ax, 2.9, 0.72, r"$x_{j+1}=x_j+\Delta t\,v_\theta(x_j,t_j,c)$,    $t_j=j/K$",
         size=FS_FORMULA)
    dot(ax, 0.85, 0.33, r=0.05, fc=FLOW)
    text(ax, 0.97, 0.33, r"evaluation of $v_\theta$", size=FS_SMALL, ha="left")
    dot(ax, 2.85, 0.33, r=0.05, fc=WHITE, ec=FLOW, lw=1.2)
    text(ax, 2.97, 0.33, r"$x_K$: generated chunk;  NFE $=K$", size=FS_SMALL, ha="left")


def fig3_equal_nfe(ax):
    panel_header(ax, 6.0, 2.62, "d", "Equal-NFE check: Euler vs RK4 (supplement)")
    pitch, r = 0.17, 0.045
    x_dots = 7.35

    dot(ax, 6.08, 2.3, r=r, fc=FLOW)
    text(ax, 6.2, 2.3, r"one $v_\theta$ evaluation", size=FS_SMALL, ha="left")
    box(ax, 7.95, 2.22, 0.3, 0.16, fc=FLOW_WASH, ec=FLOW, lw=0.8, r=0.08)
    text(ax, 8.35, 2.3, "one RK4 step = 4 evaluations", size=FS_SMALL, ha="left")

    for nfe, y in ((4, 1.91), (8, 1.41), (16, 0.91)):
        ye, yr = y + 0.11, y - 0.11
        text(ax, 6.05, y, f"NFE {nfe}", size=FS_BODY, weight="bold", ha="left")
        text(ax, 6.75, ye, "Euler", size=FS_SMALL, ha="left")
        text(ax, 6.75, yr, "RK4", size=FS_SMALL, ha="left")
        for i in range(nfe):
            dot(ax, x_dots + i * pitch, ye, r=r, fc=FLOW)
        for g in range(nfe // 4):
            gx = x_dots + 4 * g * pitch
            box(ax, gx - r - 0.03, yr - 0.08, 3 * pitch + 2 * r + 0.06, 0.16,
                fc=FLOW_WASH, ec=FLOW, lw=0.8, r=0.08, zorder=2)
            for i in range(4):
                dot(ax, gx + i * pitch, yr, r=r, fc=FLOW)
        text(ax, 10.1, ye, f"{nfe} steps", size=FS_SMALL, color=MUTED, ha="left")
        n_rk = nfe // 4
        text(ax, 10.1, yr, f"{n_rk} step" + ("s" if n_rk > 1 else ""), size=FS_SMALL,
             color=MUTED, ha="left")

    text(ax, 6.05, 0.5, r"RK4 evaluates $v_\theta$ at $t_j$, $t_j+\Delta t/2$ (twice), "
                        r"$t_j+\Delta t$.", size=FS_SMALL, color=MUTED, ha="left")
    text(ax, 6.05, 0.28, "Same trained Flow checkpoint in every row.",
         size=FS_SMALL, color=MUTED, ha="left")


def figure3():
    fig, ax = new_plate(11.0, 7.0)
    fig3_training(ax)
    fig3_inference(ax)
    fig3_euler_grid(ax)
    fig3_equal_nfe(ax)
    return fig


# ================================================================ entry point
FIGURES = {
    "fig1": ("Figure1_pipeline", figure1),
    "fig2": ("Figure2_diffusion", figure2),
    "fig3": ("Figure3_flow_matching", figure3),
}


def write_captions(outdir):
    lines = []
    for stem, caption in CAPTIONS_KO.items():
        lines += [f"## {stem}", "", caption, ""]
    (Path(outdir) / "captions_ko.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outdir", default=str(HERE / "generated"))
    parser.add_argument("--only", nargs="+", choices=sorted(FIGURES), default=sorted(FIGURES))
    args = parser.parse_args()

    apply_style()
    for key in args.only:
        stem, build = FIGURES[key]
        for path in save_plate(build(), args.outdir, stem):
            print(path)
    write_captions(args.outdir)


if __name__ == "__main__":
    main()
