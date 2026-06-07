# -*- coding: utf-8 -*-
"""Regenerate the model flowchart (Figure 1) for the EEMD-GA-SVR pipeline.

Black-and-white academic style: white boxes, black outlines, no colour fills,
orthogonal distributor bus (no crossing diagonal arrows).
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = "DejaVu Sans"

fig, ax = plt.subplots(figsize=(10.6, 8.6))
ax.set_xlim(0, 12)
ax.set_ylim(0, 12)
ax.axis("off")

BLACK = "#000000"


def box(cx, cy, w, h, title, subtitle="", fs=11, lw=1.3):
    b = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                       boxstyle="round,pad=0.04,rounding_size=0.05",
                       linewidth=lw, edgecolor=BLACK, facecolor="white", zorder=2)
    ax.add_patch(b)
    if subtitle:
        ax.text(cx, cy + 0.5 * h - 0.27, title, ha="center", va="center",
                fontsize=fs + 0.5, fontweight="bold", color=BLACK, zorder=3)
        ax.text(cx, cy + 0.5 * h - 0.27 - 0.34, subtitle, ha="center", va="top",
                fontsize=fs - 0.5, color=BLACK, zorder=3, linespacing=1.35)
    else:
        ax.text(cx, cy, title, ha="center", va="center", fontsize=fs,
                fontweight="bold", color=BLACK, zorder=3)


def varrow(x, y1, y2):
    ax.add_patch(FancyArrowPatch((x, y1), (x, y2), arrowstyle="-|>",
                 mutation_scale=15, linewidth=1.3, color=BLACK, zorder=1))


def seg(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-",
                 mutation_scale=1, linewidth=1.3, color=BLACK, zorder=1))


xc, W = 6.0, 9.4

box(xc, 11.05, W, 1.30, "(1)  Input data",
    "Realized volatility series  +  daily technical indicators,\n"
    "macro-uncertainty (EPU) & investor-sentiment (CICSI)")
varrow(xc, 10.40, 9.98)

box(xc, 9.40, W, 1.05, "(2)  EEMD decomposition",
    "Decompose the volatility series into 12 IMFs and a residual trend")
varrow(xc, 8.875, 8.45)

box(xc, 7.90, W, 1.05, "(3)  Classify by decomposition order (frequency)",
    "high-frequency IMFs   /   mid-low-frequency IMFs   /   residual trend")

# orthogonal distributor bus
bus_y = 6.95
varrow(xc, 7.375, bus_y + 0.40)
xL, xM, xR = 2.45, 6.0, 9.55
seg(xL, bus_y, xR, bus_y)
varrow(xL, bus_y, 6.34)
varrow(xM, bus_y, 6.34)
varrow(xR, bus_y, 6.34)

bw, bh, by = 3.30, 1.30, 5.65
box(xL, by, bw, bh, "High-freq IMFs (IMF1-4)", "GA-SVR with daily\ntechnical factors", fs=10)
box(xM, by, bw, bh, "Mid/low-freq IMFs", "GA-SVR with own\nlagged value", fs=10)
box(xR, by, bw, bh, "Residual trend", "GA-SVR with EPU &\nCICSI factors", fs=10)

merge_y = 4.45
varrow(xL, by - bh / 2, merge_y + 0.03)
varrow(xM, by - bh / 2, merge_y + 0.03)
varrow(xR, by - bh / 2, merge_y + 0.03)
seg(xL, merge_y, xR, merge_y)
varrow(xc, merge_y, 4.13)

box(xc, 3.45, W, 1.25, "(4)  GA hyperparameter optimization",
    "GA (5-fold CV, MSE fitness) tunes each SVR's (C, γ, ε);\n"
    "forecast every component over the test set")
varrow(xc, 2.825, 2.40)

box(xc, 1.85, W, 1.05, "(5)  Reconstruction",
    "Linearly sum the component forecasts → final volatility prediction")

fig.tight_layout(pad=0.3)
fig.savefig("outputs/paper_figs/Fig1_flowchart.png", dpi=200, bbox_inches="tight")
fig.savefig("tex_build/figs/fig1_flowchart.png", dpi=200, bbox_inches="tight")
print("B&W flowchart saved")
