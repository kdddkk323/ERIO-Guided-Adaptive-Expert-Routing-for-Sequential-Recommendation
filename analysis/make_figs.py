# -*- coding: utf-8 -*-
"""Figures for ERIO-ABSM paper:
  fig_arch.png     - architecture diagram (schematic)
  fig_evidence.png - mean router evidence per dataset (measured numbers)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib import font_manager

FIG = r"F:\OpenScience\sessions\2026-08-16-2244\deliverables\figures"
os.makedirs(FIG, exist_ok=True)

for fp in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"]:
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
        prop = font_manager.FontProperties(fname=fp)
        plt.rcParams["font.sans-serif"] = [prop.get_name()] + plt.rcParams.get("font.sans-serif", [])
        break
plt.rcParams["axes.unicode_minus"] = False

# ---------------- Figure 1: architecture ----------------
fig, ax = plt.subplots(figsize=(9.5, 5.2))
ax.set_xlim(0, 10)
ax.set_ylim(0, 6)
ax.axis("off")


def box(x, y, w, h, text, fc="#eef2f7", ec="#37474f", fs=9, bold=False):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                       linewidth=1.2, edgecolor=ec, facecolor=fc)
    ax.add_patch(b)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=14, linewidth=1.3, color="#37474f"))


# input
box(0.3, 4.9, 1.9, 0.8, "Behavior\nsequence $X_{1:t}$", fc="#fff3e0")
box(0.3, 3.7, 1.9, 0.8, "Time\n$\\Delta t$ / calendar", fc="#fff3e0")
# time embed
box(0.3, 2.5, 1.9, 0.8, "ERIO\nInteraction\n(R+Time+Context)", fc="#e8f5e9")
arrow(1.25, 4.9, 1.25, 4.5); arrow(1.25, 4.5, 1.25, 3.3); arrow(1.25, 3.7, 1.25, 3.3)
arrow(1.25, 2.5, 1.25, 2.1)
# embedded input
box(0.3, 1.3, 1.9, 0.8, "Embedded input\n$\\mathbf{x}\\in\\mathbb{R}^{L\\times D}$", fc="#fff3e0")

# evidence
box(2.7, 0.2, 1.6, 2.4, "Behavioral evidence\ncontinuity /\nperiodicity /\nchange", fc="#fce4ec")
arrow(1.25, 1.3, 2.7, 1.3)
arrow(1.25, 1.7, 2.7, 1.9)

# four experts
ex = [(2.8, 3.4, "Mamba", "(continuity)"),
      (4.4, 3.4, "Transformer", "(global profile)"),
      (6.0, 3.4, "FFT", "(periodicity)"),
      (7.6, 3.4, "Wavelet", "(local change)")]
for x, y, name, sub in ex:
    box(x, y, 1.5, 1.7, f"{name}\n{sub}", fc="#e3f2fd", fs=9)
arrow(2.2, 1.7, 3.5, 3.4); arrow(2.2, 1.7, 5.1, 3.4)
arrow(2.2, 1.7, 6.7, 3.4); arrow(2.2, 1.7, 8.3, 3.4)

# router
box(5.0, 5.0, 2.6, 0.9, "Evidence router  $r_k=\\mathbf{1}[E_k>\\theta]$", fc="#ede7f6", bold=True)
for x, _, _, _ in ex:
    arrow(x + 0.75, 5.1, 5.0, 5.3)
# fusion
box(8.0, 2.0, 1.6, 1.4, "Sparse fusion\n$\\sum_k r_k E_k(x)$", fc="#e8f5e9")
arrow(5.0, 5.0, 8.8, 3.4)
arrow(8.35, 3.4, 8.8, 3.4)
# prediction
box(8.0, 0.3, 1.6, 1.2, "Predict next\nbehavior", fc="#fff3e0")
arrow(8.8, 2.0, 8.8, 1.5)

ax.set_title("ERIO-ABSM: ERIO-guided adaptive expert routing (cont.=continuity, per.=periodicity, chg.=change)",
             fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_arch.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIG, "fig_arch.png"), dpi=170, bbox_inches="tight")
print("fig_arch.pdf/.png written")

# ---------------- Figure: evidence by dataset (checkpoint-consistent) ----------------
datasets = ["MovieLens-1M", "Amazon-Beauty", "Amazon-Video-Games"]
ev = {
    "FFT":    [0.071, 0.537, 0.526],
    "Wavelet": [1.97, 1.96, 1.97],
    "Mamba":  [0.069, 0.375, 0.370],
    "Global": [0.002, 0.003, 0.005],
}
x = range(3)
fig, ax = plt.subplots(figsize=(7.5, 3.6))
w = 0.2
for i, (k, v) in enumerate(ev.items()):
    ax.bar([xi + (i - 1.5) * w for xi in x], v, w, label=k)
ax.set_xticks(list(x))
ax.set_xticklabels(datasets)
ax.set_ylabel("Mean router evidence")
ax.set_title("Router input-domain evidence per dataset (best checkpoint, measured)")
ax.legend(frameon=False, fontsize=8, ncol=2)
ax.grid(axis="y", alpha=0.3)
ax.axhline(0.30, color="#c62828", linestyle="--", lw=1)
ax.text(0.15, 0.34, "threshold $\\theta$=0.30", fontsize=8, color="#c62828", va="bottom")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_evidence.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIG, "fig_evidence.png"), dpi=170, bbox_inches="tight")
print("fig_evidence.pdf/.png written")
