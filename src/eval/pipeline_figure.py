"""Diagram of the proposed method's pipeline (results/figures/proposed_pipeline.{png,svg}).

Usage: python -m src.eval.pipeline_figure
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.core import Paths

INK, INK_2, LINE, SURFACE = "#0b0b0b", "#52514e", "#8f8e89", "#ffffff"
BLUE, BLUE_BG = "#2a78d6", "#e8f1fc"      # global matcher (U-Net encoder + TinySiamese)
AQUA, AQUA_BG = "#13875f", "#e6f6ef"      # local evidence (SIFT)
AMBER, AMBER_BG = "#a86f00", "#fdf3df"    # learned fusion / decision
GREY_BG = "#f3f2ef"


def box(ax, x, y, w, h, title, body="", edge=LINE, face=GREY_BG, title_size=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                linewidth=1.4, edgecolor=edge, facecolor=face, zorder=2))
    ty = y + h - 0.28 if body else y + h / 2
    ax.text(x + w / 2, ty, title, ha="center", va="center", fontsize=title_size, weight="bold", color=INK, zorder=3)
    if body:
        ax.text(x + w / 2, y + (h - 0.45) / 2, body, ha="center", va="center", fontsize=8.6, color=INK_2,
                linespacing=1.35, zorder=3)


def arrow(ax, x0, y0, x1, y1, color=LINE, label=None, label_pos=0.5, label_dy=0.16):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13, linewidth=1.4,
                                 color=color, zorder=1, shrinkA=2, shrinkB=2))
    if label:
        lx, ly = x0 + (x1 - x0) * label_pos, y0 + (y1 - y0) * label_pos
        ax.text(lx, ly + label_dy, label, ha="center", va="bottom", fontsize=8.2, color=INK_2, zorder=3,
                bbox=dict(boxstyle="round,pad=0.15", facecolor=SURFACE, edgecolor="none"))


def lane_label(ax, x, y, text, color):
    ax.text(x, y, text, ha="left", va="center", fontsize=9, weight="bold", color=color)


def draw():
    fig, ax = plt.subplots(figsize=(16.5, 7.4))
    ax.set_xlim(0, 16.5)
    ax.set_ylim(0, 7.4)
    ax.axis("off")
    fig.patch.set_facecolor(SURFACE)

    ax.text(0.2, 7.15, "Proposed method: enhancement-pretrained TinySiamese + learned SIFT fusion",
            fontsize=14, weight="bold", color=INK, va="center")
    ax.text(0.2, 6.8, "Verification: are two prints from the same finger?  The probe may be a partial print "
            "(100 / 70 / 50 / 30 % of the area, zero-padded, never stretched).", fontsize=9.5, color=INK_2, va="center")

    # Inputs
    box(ax, 0.2, 4.05, 2.3, 1.1, "Enrolled print  x\u2081", "full print, 256 \u00d7 256\ninverted, contrast-stretched")
    box(ax, 0.2, 2.35, 2.3, 1.1, "Probe print  x\u2082", "full or partial crop,\nzero-padded to 256 \u00d7 256")
    jx, jy = 2.95, 3.75  # junction: both prints go to both branches
    arrow(ax, 2.5, 4.6, jx, jy + 0.05)
    arrow(ax, 2.5, 2.9, jx, jy - 0.05)
    ax.plot(jx, jy, "o", color=LINE, markersize=6, zorder=3)
    ax.text(jx, jy - 0.28, "x\u2081, x\u2082", ha="center", va="top", fontsize=8.2, color=INK_2)

    # Global lane
    lane_label(ax, 3.4, 6.25, "GLOBAL MATCHER  (Papers 3 + 1)", BLUE)
    box(ax, 3.4, 4.7, 2.7, 1.35, "U-Net encoder", "Paper 3, frozen\npretrained: degraded print \u2192\nGabor-enhanced print (no labels)",
        edge=BLUE, face=BLUE_BG)
    box(ax, 6.5, 4.7, 2.3, 1.35, "Embedding", "global average pool\n512-d per print,\nstandardised", edge=BLUE, face=BLUE_BG)
    box(ax, 9.2, 4.7, 3.0, 1.35, "TinySiamese head", "Paper 1: twin MLP 512\u2192256\u2192512,\n[(v\u2081\u2212v\u2082)\u00b2, v\u2081\u2299v\u2082] \u2192 Linear\ntrained on the train split",
        edge=BLUE, face=BLUE_BG)

    # Local lane
    lane_label(ax, 3.4, 2.05, "LOCAL EVIDENCE  (Paper 2)", AQUA)
    box(ax, 3.4, 0.5, 2.7, 1.35, "SIFT", "keypoints + 128-d descriptors\non the raw 256 px views", edge=AQUA, face=AQUA_BG)
    box(ax, 6.5, 0.5, 2.3, 1.35, "Matching", "2-NN + Lowe ratio 0.75,\none-to-one matches", edge=AQUA, face=AQUA_BG)
    box(ax, 9.2, 0.5, 3.0, 1.35, "RANSAC alignment", "rotation + shift + scale\n\u2192 inliers, inlier ratio,\ndescriptor distance, overlap area",
        edge=AQUA, face=AQUA_BG)

    # Fusion + decision
    box(ax, 13.0, 2.2, 2.15, 2.45, "Learned fusion", "XGBoost, chosen on\nvalidation over logistic\nregression and MLP\n\ntrained on the fusion\nsplit, all crop sizes",
        edge=AMBER, face=AMBER_BG)
    box(ax, 15.4, 2.85, 1.0, 1.15, "Decision", "score \u2265 t\n\u2192 same\nfinger", edge=AMBER, face=AMBER_BG, title_size=9.5)

    # Arrows
    arrow(ax, jx, jy, 3.4, 5.35)
    arrow(ax, jx, jy, 3.4, 1.2)
    arrow(ax, 6.1, 5.37, 6.5, 5.37, BLUE)
    arrow(ax, 8.8, 5.37, 9.2, 5.37, BLUE)
    arrow(ax, 6.1, 1.17, 6.5, 1.17, AQUA)
    arrow(ax, 8.8, 1.17, 9.2, 1.17, AQUA)
    arrow(ax, 12.2, 5.37, 13.0, 4.1, BLUE)
    arrow(ax, 12.2, 1.17, 13.0, 2.75, AQUA)
    arrow(ax, 15.15, 3.42, 15.4, 3.42, AMBER)
    ax.text(12.4, 3.95, "global score\np_g (logit)", ha="center", va="center", fontsize=8.2, color=BLUE)
    ax.text(12.4, 2.15, "9 evidence\nfeatures s", ha="center", va="center", fontsize=8.2, color=AQUA)
    ax.text(15.9, 2.7, "t chosen on\nvalidation\n(never test)", ha="center", va="top", fontsize=7.8, color=INK_2)

    ax.text(0.2, 0.12, "Data: train = NIST SD 302 (140 people) + Neurotechnology + FVC2000 + SOCOFing  \u00b7  validation "
            "and fusion = held-out SD 302 people  \u00b7  test = FVC2002 / FVC2004 DB1\u20133 B", fontsize=8.4, color=INK_2)
    return fig


def main():
    out = Paths().results / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig = draw()
    for ext in ("png", "svg"):
        fig.savefig(out / f"proposed_pipeline.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    print(out / "proposed_pipeline.png")


if __name__ == "__main__":
    main()
