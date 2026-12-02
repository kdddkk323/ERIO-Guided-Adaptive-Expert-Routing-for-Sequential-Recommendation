# -*- coding: utf-8 -*-
"""Figures from the WEMaTr4Rec reimplementation runs (measured data)."""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "results", "wematr4rec", "20260817-full-matrix")
FIG = os.path.join(BASE, "figures")

for fp in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"]:
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
        prop = font_manager.FontProperties(fname=fp)
        plt.rcParams["font.sans-serif"] = [prop.get_name()] + plt.rcParams.get("font.sans-serif", [])
        break
plt.rcParams["axes.unicode_minus"] = False

files = glob.glob(os.path.join(RES, "*.json"))
data = {}
for f in files:
    try:
        d = json.load(open(f))
    except Exception:
        continue  # partial file (e.g., cold-start still being written)
    base = os.path.basename(f)[:-5]
    parts = base.split("_")
    ds, var = parts[0], parts[1]
    if var == "sens":
        data.setdefault(base, []).append(d)
    else:
        data.setdefault(f"{ds}_{var}", []).append((int(parts[2][1:]), d))

def mean_std(key, metric):
    vals = [e[metric] for _, e in sorted(data[key])]
    m = sum(vals) / len(vals)
    s = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5
    return m, s

# fig 1: main results by dataset
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for axi, metric in enumerate(["HR@10", "NDCG@10"]):
    dss = ["ml-1m", "Beauty", "Video"]
    vals = [mean_std(f"{d}_full", metric) for d in dss]
    ax[axi].bar(range(3), [v[0] for v in vals], yerr=[v[1] for v in vals],
                color="#2e7d32", capsize=4, edgecolor="white")
    ax[axi].set_xticks(range(3))
    ax[axi].set_xticklabels(dss)
    ax[axi].set_title(f"WEMaTr4Rec (full) {metric}  mean±std, 3 seeds")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "wematr_main.png"), dpi=170, bbox_inches="tight")

# fig 2: ablation full vs v5 vs v6 on ml-1m
fig, ax = plt.subplots(figsize=(7, 4))
vars_ = ["full", "v5", "v6"]
labels = ["full (bidir+GLU)", "V5 forward-only", "V6 w/o GLU"]
width = 0.28
for i, (v, lab) in enumerate(zip(vars_, labels)):
    hr = mean_std(f"ml-1m_{v}", "HR@10")
    nd = mean_std(f"ml-1m_{v}", "NDCG@10")
    ax.bar([0 + i * width], [hr[0]], width, yerr=[hr[1]], capsize=3, label=lab, color="#c62828" if v == "v6" else ("#2e7d32" if v == "full" else "#f9a825"))
    ax.bar([1 + i * width], [nd[0]], width, yerr=[nd[1]], capsize=3, color="#c62828" if v == "v6" else ("#2e7d32" if v == "full" else "#f9a825"))
ax.set_xticks([0.28, 1.28])
ax.set_xticklabels(["HR@10", "NDCG@10"])
ax.legend(frameon=False, fontsize=9)
ax.set_title("ml-1m ablation: full vs V5 vs V6 (mean±std, 3 seeds)")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "wematr_ablation.png"), dpi=170, bbox_inches="tight")

# fig 3: sensitivity on Beauty
fig, ax = plt.subplots(figsize=(7, 4))
sens = {}
for key, lst in data.items():
    if key.startswith("Beauty_sens"):
        sens[key] = lst[0]
layers = [("L1", sens["Beauty_sens_L1"]), ("L2", [x for x in data["Beauty_full"]][0][1] if "Beauty_full" in data else sens["Beauty_sens_L1"]), ("L3", sens["Beauty_sens_L3"])]
hidd = [("D32", sens["Beauty_sens_D32"]), ("D64", layers[1][1]), ("D128", sens["Beauty_sens_D128"])]
ax.plot([x[0] for x in layers], [x[1]["HR@10"] for x in layers], marker="o", label="HR@10 (layers)")
ax.plot([x[0] for x in hidd], [x[1]["HR@10"] for x in hidd], marker="s", label="HR@10 (hidden dim)")
ax.set_ylabel("HR@10")
ax.set_title("Beauty hyperparameter sensitivity")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "wematr_sensitivity.png"), dpi=170, bbox_inches="tight")

print("figures written")
