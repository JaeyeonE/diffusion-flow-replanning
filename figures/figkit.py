"""Small vector-drawing toolkit shared by the three explanatory plates.

Every plate is one full-figure axes whose data units are inches, with the
origin at the bottom-left of the artboard. Positions, gaps and arrow lengths in
render_figures.py can therefore be read directly in physical units, and text
sizes (points, 72 pt = 1 inch) are the final sizes at 1:1 placement.

Arrows are drawn as a plain line plus a solid triangular head so that dashed
and curved arrows look the same as straight ones and end exactly where asked.
"""
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

# ---------------------------------------------------------------- palette
INK = "#1F2A44"         # navy ink: text, neutral structure, executed actions
MUTED = "#5F6B7C"       # secondary text and connectors
FAINT = "#C9D0D9"       # unused slots, glyph frames
HAIR = "#DDE2E8"        # table rules
WASH = "#F4F6F9"        # neutral box fill
PAST = "#A7AFBA"        # index-0 (past) action slot
FIELD = "#AEB8C4"       # schematic vector field
NOISE_DOT = "#B8C0CB"   # schematic noise samples
DIFF = "#D0742A"        # Diffusion accent (warm orange)
DIFF_WASH = "#FCEFE3"
FLOW = "#23877C"        # Flow Matching accent (restrained teal)
FLOW_WASH = "#E2F2EF"
FLOW_DOT = "#9CCFC7"
WHITE = "#FFFFFF"
CURVE_COLORS = (INK, "#55657F", "#93A1B5")

# ---------------------------------------------------------------- type scale (pt at 1:1)
FS_SMALL = 10       # smallest text anywhere on a plate
FS_BODY = 10.5
FS_MATH = 11.5
FS_FORMULA = 12.5
FS_TITLE = 12
FS_LETTER = 13

LW = 0.9            # default stroke (pt)
HEAD = (0.075, 0.055)  # arrow head length, width (inch)


def apply_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica Neue", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "stix",
        "svg.fonttype": "none",        # SVG text stays editable text
        "svg.hashsalt": "policy-sampling-figures",
        "pdf.fonttype": 42,            # embed TrueType fonts in PDF
        "ps.fonttype": 42,
        "figure.facecolor": WHITE,
        "savefig.facecolor": WHITE,
        "savefig.transparent": False,
    })


def new_plate(width, height):
    """Figure plus one axes spanning it, in inch data units."""
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def save_plate(fig, outdir, stem, dpi=300):
    """Writes stem.svg, stem.pdf and a dpi-resolution stem.png; returns the paths."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    formats = (("svg", {"metadata": {"Date": None}}),
               ("pdf", {"metadata": {"CreationDate": None}}),
               ("png", {"dpi": dpi}))
    paths = []
    for ext, kw in formats:
        path = outdir / f"{stem}.{ext}"
        fig.savefig(path, facecolor=WHITE, edgecolor="none", transparent=False, **kw)
        if ext == "svg":
            # Keep editable text while reducing inter-element indentation for attachments.
            svg = path.read_text(encoding="utf-8")
            svg = re.sub(r"<!--.*?-->", "", svg, flags=re.DOTALL)
            svg = re.sub(r"(?<![\w#])(-?\d+\.\d{4,})(?!\w)",
                         lambda m: f"{float(m.group(1)):.3f}".rstrip("0").rstrip("."), svg)
            path.write_text(re.sub(r">\s+<", "><", svg), encoding="utf-8")
        paths.append(path)
    plt.close(fig)
    return paths


# ---------------------------------------------------------------- text
def text(ax, x, y, s, size=FS_BODY, color=INK, ha="center", va="center",
         weight="normal", style="normal", halo=False, zorder=6):
    """Text at inch coordinates. halo=True knocks out lines drawn underneath."""
    t = ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va,
                fontweight=weight, fontstyle=style, zorder=zorder)
    if halo:
        t.set_bbox(dict(boxstyle="round,pad=0.12", fc=WHITE, ec="none"))
    return t


def panel_header(ax, x, y, letter, title):
    text(ax, x, y, letter, size=FS_LETTER, weight="bold", ha="left", va="baseline")
    text(ax, x + 0.28, y, title, size=FS_TITLE, ha="left", va="baseline")


def hrule(ax, x0, x1, y, color=HAIR, lw=0.8):
    ax.plot([x0, x1], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=1)


# ---------------------------------------------------------------- shapes
def box(ax, x, y, w, h, fc=WASH, ec=INK, lw=LW, r=0.08, ls="-", zorder=1):
    """Rounded rectangle with lower-left corner (x, y)."""
    patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                           fc=fc, ec=ec, lw=lw, ls=ls, zorder=zorder)
    ax.add_patch(patch)
    return patch


def dot(ax, x, y, r=0.03, fc=INK, ec="none", lw=0.8, zorder=5):
    ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=lw, zorder=zorder))


# ---------------------------------------------------------------- arrows
def arrow_head(ax, tip, direction, color=INK, head=HEAD, zorder=4):
    d = np.asarray(direction, float)
    d = d / np.hypot(*d)
    n = np.array([-d[1], d[0]])
    tip = np.asarray(tip, float)
    base = tip - d * head[0]
    tri = [tip, base + n * head[1] / 2, base - n * head[1] / 2]
    ax.add_patch(Polygon(tri, closed=True, fc=color, ec=color, lw=0.3,
                         joinstyle="miter", zorder=zorder))


def poly_arrow(ax, pts, color=INK, lw=LW, ls="-", head=HEAD, arrow=True, zorder=3):
    """Polyline through pts with an arrow head at the last point."""
    pts = np.asarray(pts, float)
    line = pts
    if arrow:
        tip = pts[-1]
        d = tip - pts[-2]
        trim = head[0] * 0.7
        keep = [p for p in pts[:-1] if np.hypot(*(p - tip)) > trim]
        line = np.array(keep + [tip - d / np.hypot(*d) * trim])
    ax.plot(line[:, 0], line[:, 1], color=color, lw=lw, ls=ls, solid_capstyle="butt",
            dash_capstyle="butt", solid_joinstyle="miter", zorder=zorder)
    if arrow:
        arrow_head(ax, pts[-1], pts[-1] - pts[-2], color=color, head=head, zorder=zorder + 1)


def arrow(ax, p0, p1, **kw):
    poly_arrow(ax, [p0, p1], **kw)


def line(ax, p0, p1, **kw):
    poly_arrow(ax, [p0, p1], arrow=False, **kw)


def curve_arrow(ax, p0, p1, bend, n=48, **kw):
    """Quadratic Bezier arrow whose midpoint sits `bend` inches left of p0->p1."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    nrm = np.array([-d[1], d[0]]) / np.hypot(*d)
    ctrl = (p0 + p1) / 2 + nrm * 2 * bend
    s = np.linspace(0, 1, n)[:, None]
    pts = (1 - s) ** 2 * p0 + 2 * (1 - s) * s * ctrl + s ** 2 * p1
    poly_arrow(ax, pts, **kw)


def bracket(ax, x0, x1, y, color=INK, tick=0.04, lw=0.8):
    """Downward-facing bracket under a group of slots."""
    poly_arrow(ax, [(x0, y + tick), (x0, y), (x1, y), (x1, y + tick)],
               color=color, lw=lw, arrow=False)


# ---------------------------------------------------------------- composite glyphs
def checkpoint_stack(ax, cx, cy, label, color, wash, n=3, w=0.55, h=0.42, step=0.05):
    """n offset cards (one per training seed); the front card is centered at (cx, cy)."""
    for k in reversed(range(n)):
        box(ax, cx - w / 2 + k * step, cy - h / 2 + k * step, w, h,
            fc=wash if k == 0 else WHITE, ec=color, lw=0.8, r=0.05, zorder=2 + n - k)
    text(ax, cx, cy, label, size=FS_FORMULA, color=color, zorder=10)
    return cx + w / 2 + (n - 1) * step  # right edge of the back card


def chunk_glyph(ax, x, y, w, h, curves, colors=CURVE_COLORS, pad=0.08):
    """Framed mini-plot of a few action dimensions over the 16 chunk slots (schematic)."""
    box(ax, x, y, w, h, fc=WHITE, ec=FAINT, lw=0.8, r=0.05, zorder=2)
    u = np.linspace(x + pad, x + w - pad, len(curves[0]))
    for c, col in zip(curves, colors):
        v = y + h / 2 + np.clip(c, -1, 1) * (h / 2 - pad)
        ax.plot(u, v, color=col, lw=1.0, marker="o", ms=1.8, mec=col, mfc=col, zorder=3)


def action_strip(ax, x0, y0, *, H, pitch, slot_w, slot_h, n=16, active=INK,
                 exec_label=r"execute $1\ldots H$", label_gap=0.32):
    """16-slot action chunk: index 0 past (gray), 1..H executed, the rest discarded.

    Index labels sit above the strip; group labels sit label_gap below its base.
    Returns geometry useful for attaching arrows.
    """
    lefts = x0 + pitch * np.arange(n)
    for i, xl in enumerate(lefts):
        if i == 0:
            fc, ec = PAST, PAST
        elif i <= H:
            fc, ec = active, active
        else:
            fc, ec = WHITE, FAINT
        box(ax, xl, y0, slot_w, slot_h, fc=fc, ec=ec, lw=0.7, r=0.025, zorder=2)
    centers = lefts + slot_w / 2
    for i, s in ((0, "0"), (1, "1"), (H, "$H$"), (n - 1, str(n - 1))):
        text(ax, centers[i], y0 + slot_h + 0.13, s, size=FS_SMALL, color=MUTED)

    exec_l, exec_r = lefts[1], lefts[H] + slot_w
    fut_l, fut_r = lefts[H + 1], lefts[-1] + slot_w
    bracket(ax, exec_l, exec_r, y0 - 0.09, color=active)
    ly = y0 - label_gap
    text(ax, centers[0], ly, "past", size=FS_SMALL, color=MUTED)
    text(ax, (exec_l + exec_r) / 2, ly, exec_label, size=FS_SMALL, color=INK)
    text(ax, (fut_l + fut_r) / 2, ly, "discarded", size=FS_SMALL, color=MUTED)
    return {"left": x0, "right": fut_r, "cy": y0 + slot_h / 2,
            "exec_center": (exec_l + exec_r) / 2, "label_y": ly}


def can_scene(ax, cx, base):
    """Minimal tabletop schematic: can, open bin and parallel gripper.

    Occupies x in [cx-0.85, cx+0.85] and y in [base-0.06, base+0.92].
    """
    ax.add_patch(Rectangle((cx - 0.85, base - 0.06), 1.7, 0.06, fc=HAIR, ec="none", zorder=1))
    line(ax, (cx - 0.85, base), (cx + 0.85, base), color=INK, lw=1.1)

    can_x = cx - 0.35
    box(ax, can_x - 0.1, base, 0.2, 0.3, fc="#D5DCE5", ec=INK, lw=0.8, r=0.03, zorder=3)
    ax.add_patch(Ellipse((can_x, base + 0.3), 0.2, 0.06, fc="#E8EDF2", ec=INK, lw=0.8, zorder=4))

    bin_x = cx + 0.42
    ax.add_patch(Rectangle((bin_x - 0.27, base), 0.54, 0.22, fc=WASH, ec="none", zorder=1))
    poly_arrow(ax, [(bin_x - 0.27, base + 0.22), (bin_x - 0.27, base),
                    (bin_x + 0.27, base), (bin_x + 0.27, base + 0.22)],
               color=INK, lw=1.1, arrow=False)

    g = dict(color=INK, lw=2.0, arrow=False)
    poly_arrow(ax, [(can_x, base + 0.92), (can_x, base + 0.72)], **g)
    poly_arrow(ax, [(can_x - 0.15, base + 0.5), (can_x - 0.15, base + 0.72),
                    (can_x + 0.15, base + 0.72), (can_x + 0.15, base + 0.5)], **g)

    curve_arrow(ax, (can_x + 0.24, base + 0.8), (bin_x, base + 0.34), bend=0.12,
                color=MUTED, lw=0.8, ls=(0, (3, 2)))
