# -*- coding: utf-8 -*-
"""
Pareto-frontier plot built ONLY from numbers already reported in the
manuscript (Table: Efficiency comparison on MovieLens-1M + NDCG@10 column
of the performance table). No new experiments are simulated.

Models (MovieLens-1M):
  SASRec       NDCG@10=0.1473  train=131.24s  mem=14.98G  inf=0.27s
  BERT4Rec     NDCG@10=0.1372  train=207.6s   mem=15.48G  inf=0.92s
  Mamba4Rec    NDCG@10=0.1647  train=56.13s   mem=5.64G   inf=0.11s
  WEMaTr4Rec   NDCG@10=0.1806  train=191.46s  mem=20.95G  inf=0.39s

Output: F:\OpenScience\WEMaTr4Rec\pareto_efficiency.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for fp in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"]:
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
        prop = font_manager.FontProperties(fname=fp)
        plt.rcParams["font.sans-serif"] = [prop.get_name()] + plt.rcParams.get("font.sans-serif", [])
        break
plt.rcParams["axes.unicode_minus"] = False

models = {
    "SASRec":      {"ndcg": 0.1473, "train": 131.24, "mem": 14.98, "inf": 0.27},
    "BERT4Rec":    {"ndcg": 0.1372, "train": 207.6,  "mem": 15.48, "inf": 0.92},
    "Mamba4Rec":   {"ndcg": 0.1647, "train": 56.13,  "mem": 5.64,  "inf": 0.11},
    "WEMaTr4Rec":  {"ndcg": 0.1806, "train": 191.46, "mem": 20.95, "inf": 0.39},
}

C_WEM = "#c62828"
C_OTH = "#37474f"


def pareto_frontier(points):
    """points: list of (cost, value). Minimize cost, maximize value.
    Returns indices of non-dominated points (naive O(n^2))."""
    nd = []
    for i, (c1, v1) in enumerate(points):
        dominated = False
        for j, (c2, v2) in enumerate(points):
            if i == j:
                continue
            if c2 <= c1 and v2 >= v1 and (c2 < c1 or v2 > v1):
                dominated = True
                break
        if not dominated:
            nd.append(i)
    return nd


fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
fig.suptitle("Efficiency-Accuracy Trade-off on MovieLens-1M (from manuscript-reported numbers)",
             fontsize=12, fontweight="bold", y=1.0)

panels = [
    ("Training time (s)", "train"),
    ("GPU memory (GB)", "mem"),
]
for ax, (xlabel, key) in zip(axes, panels):
    pts = [(models[m][key], models[m]["ndcg"]) for m in models]
    names = list(models)
    for (x, y), nm in zip(pts, names):
        is_wem = (nm == "WEMaTr4Rec")
        ax.scatter(x, y, s=110 if is_wem else 70,
                   color=C_WEM if is_wem else C_OTH,
                   zorder=5, edgecolor="white", linewidth=0.8)
        ax.annotate(nm, (x, y), textcoords="offset points",
                    xytext=(7, 5 if not is_wem else -14), fontsize=9,
                    fontweight="bold" if is_wem else "normal")
    nd = pareto_frontier(pts)
    # sorted staircase
    nd_sorted = sorted(nd, key=lambda i: pts[i][0])
    for i in nd_sorted:
        x, y = pts[i]
        if xlabel == "Training time (s)":
            ax.hlines(y, x, 220, colors="#b0bec5", linestyles="--", lw=1.0, zorder=1)
        else:
            ax.hlines(y, x, 23, colors="#b0bec5", linestyles="--", lw=1.0, zorder=1)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel("NDCG@10", fontsize=10)
    ax.set_title("NDCG@10 vs " + xlabel, fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0.130, 0.190)

out = r"F:\OpenScience\WEMaTr4Rec\pareto_efficiency.png"
fig.tight_layout()
fig.savefig(out, dpi=170, bbox_inches="tight")
print("written:", out)
