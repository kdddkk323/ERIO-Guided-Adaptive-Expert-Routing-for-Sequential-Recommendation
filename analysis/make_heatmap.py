# -*- coding: utf-8 -*-
"""Routing heatmap from measured per-user evidence (users x 4 experts)."""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

FIG = r"F:\OpenScience\sessions\2026-08-16-2244\deliverables\figures"
for fp in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"]:
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
        prop = font_manager.FontProperties(fname=fp)
        plt.rcParams["font.sans-serif"] = [prop.get_name()] + plt.rcParams.get("font.sans-serif", [])
        break
plt.rcParams["axes.unicode_minus"] = False

experts = ["Mamba\n(continuity)", "Transformer\n(global)", "FFT\n(periodicity)", "Wavelet\n(local change)"]
# evidence_stats column order is [fft, wave, mamba, global]; reorder to labels:
ORDER = [2, 3, 0, 1]   # mamba, global, fft, wave

fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.2), sharey=True)
for ax, (name, f) in zip(axes, [
        ("MovieLens-1M", "heatmap_ml1m.npz"),
        ("Amazon-Beauty", "heatmap_beauty.npz"),
        ("Amazon-Video-Games", "heatmap_video.npz")]):
    d = np.load(os.path.join(FIG, f))
    ev, act = d["ev"][:, ORDER], d["active"][:, ORDER]
    im = ax.imshow(ev, aspect="auto", cmap="Blues")
    # mark active experts with a white dot
    yy, xx = np.nonzero(act)
    ax.scatter(xx, yy, s=34, c="white", marker="o", edgecolors="#c62828", linewidths=1.2)
    ax.set_title(name, fontsize=13)
    ax.set_xticks(range(4))
    ax.set_xticklabels([e.split("\n")[0] for e in experts], fontsize=11)
    ax.set_yticks([])
    if ax is axes[0]:
        ax.set_ylabel("User (first 60)", fontsize=11)
fig.suptitle("Per-user expert routing (evidence, threshold $\\theta$=0.30; red-ringed cells active)",
             fontsize=14)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(os.path.join(FIG, "fig_routing_heatmap.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIG, "fig_routing_heatmap.png"), dpi=200, bbox_inches="tight")
print("fig_routing_heatmap.pdf/.png written (column-fixed)")
