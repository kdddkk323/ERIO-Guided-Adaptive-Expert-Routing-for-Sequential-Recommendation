# -*- coding: utf-8 -*-
"""Clean ERIO-ABSM architecture diagram -> SVG (editable source) + PDF (embed).
Layout: input -> embedded -> 4 experts (horizontal row) -> evidence router -> sparse fusion -> predict.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib import font_manager

FIG = r"F:\OpenScience\sessions\2026-08-16-2244\deliverables\figures"
for fp in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"]:
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
        prop = font_manager.FontProperties(fname=fp)
        plt.rcParams["font.sans-serif"] = [prop.get_name()] + plt.rcParams.get("font.sans-serif", [])
        break
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(9.8, 5.4))
ax.set_xlim(0, 12)
ax.set_ylim(0, 7)
ax.axis("off")


def box(x, y, w, h, text, fc="#eef2f7", fs=9.5, bold=False, sub=None):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                       linewidth=1.3, edgecolor="#37474f", facecolor=fc)
    ax.add_patch(b)
    if sub:
        ax.text(x + w / 2, y + h * 0.62, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal")
        ax.text(x + w / 2, y + h * 0.26, sub, ha="center", va="center", fontsize=fs - 2.5,
                color="#455a64")
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal")


def arrow(x1, y1, x2, y2, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=15,
                                 linewidth=1.4, color="#37474f",
                                 connectionstyle=f"arc3,rad={rad}"))

# ---- input / interaction
box(0.4, 5.6, 3.0, 1.3, "Behavior sequence  X", fc="#fff3e0", bold=True,
    sub="+ Time  (ERIO Interaction = R + Time + Context)")
box(0.4, 3.9, 3.0, 1.1, "Embedded input  x", fc="#fff3e0", sub="$\\mathbb{R}^{B\\times L\\times D}$")
arrow(1.9, 5.6, 1.9, 5.0)

# ---- evidence (left)
box(0.4, 0.8, 2.6, 1.9, "Behavioral evidence $\\Phi$", fc="#fce4ec", bold=True,
    sub="continuity / periodicity / change")
arrow(1.7, 3.9, 1.7, 2.7, rad=-0.12)

# ---- four experts (horizontal row)
ex = [(3.7, 4.4), (5.7, 4.4), (7.7, 4.4), (9.7, 4.4)]
names = ["Mamba", "Transformer", "FFT", "Wavelet"]
subs = ["continuity", "global profile", "periodicity", "local change"]
for (x, y), nm, sb in zip(ex, names, subs):
    box(x, y, 1.9, 1.6, nm, fc="#e3f2fd", bold=True, sub=sb)
arrow(3.4, 4.6, 3.7, 5.2, rad=0.1)
arrow(3.4, 4.6, 5.7, 5.2, rad=0.05)
arrow(3.4, 4.6, 7.7, 5.2, rad=-0.05)
arrow(3.4, 4.6, 9.7, 5.2, rad=-0.1)

# ---- router
box(3.7, 2.0, 7.9, 1.3, "Evidence router    $r_k = \\mathbf{1}[E_k > \\theta]$", fc="#ede7f6", bold=True,
    sub="activate only experts whose premise is supported")
for x in [4.65, 6.65, 8.65, 10.65]:
    arrow(x, 4.4, x, 3.3)

# ---- fusion + predict
box(3.7, 0.5, 3.6, 1.2, "Sparse fusion  $\\sum_k r_k E_k(x)$", fc="#e8f5e9", bold=True)
box(7.8, 0.5, 3.8, 1.2, "Predict next behavior", fc="#fff3e0", bold=True)
arrow(5.5, 2.0, 5.5, 1.7)
arrow(7.6, 2.0, 7.6, 1.7)

fig.tight_layout()
out_svg = os.path.join(FIG, "fig_arch.svg")
out_pdf = os.path.join(FIG, "fig_arch.pdf")
fig.savefig(out_svg, bbox_inches="tight")
fig.savefig(out_pdf, bbox_inches="tight")
print("written", out_svg, out_pdf)
