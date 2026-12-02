# -*- coding: utf-8 -*-
"""Bar chart of measured degradation (routing probe v5, real run data)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "results", "routing-probe-v5", "20260817-0101", "results.json")
OUT = os.path.join(BASE, "figures", "routing_probe_degradation.png")

for fp in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"]:
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
        prop = font_manager.FontProperties(fname=fp)
        plt.rcParams["font.sans-serif"] = [prop.get_name()] + plt.rcParams.get("font.sans-serif", [])
        break
plt.rcParams["axes.unicode_minus"] = False

d = json.load(open(RES, encoding="utf-8"))
labels = {"no_periodic": "no-periodic", "no_transient": "no-transient",
          "no_longrange": "no-longrange", "no_global": "no-global"}
names = [labels[k] for k in d["degradation"]]
vals = {h: [d["degradation"][k][h] for k in d["degradation"]] for h in ("dense", "gated", "routed")}

x = range(len(names))
w = 0.26
fig, ax = plt.subplots(figsize=(9, 4.6))
colors = {"dense": "#c62828", "gated": "#f9a825", "routed": "#2e7d32"}
for i, h in enumerate(("dense", "gated", "routed")):
    ax.bar([xi + (i - 1) * w for xi in x], vals[h], w, label=h,
           color=colors[h], edgecolor="white")
ax.axhline(0, color="#37474f", lw=0.8)
ax.set_xticks(list(x))
ax.set_xticklabels(names, fontsize=10)
ax.set_ylabel("degradation vs all-hold (norm MSE ratio - 1)", fontsize=10)
ax.set_title("Measured on RTX 3090 (routing probe v5, 50 epochs, real run)\n"
             "lower = more robust to the broken assumption", fontsize=11)
ax.legend(fontsize=10, frameon=False)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT, dpi=170, bbox_inches="tight")
print("written:", OUT)
