# -*- coding: utf-8 -*-
"""Aggregate WEMaTr4Rec experiment jsons into mean±std tables."""
import glob
import json
import os

RES = "/home/cy/data/wematr4rec/exp_results"
files = sorted(glob.glob(os.path.join(RES, "*.json")))

groups = {}
for f in files:
    base = os.path.basename(f)[:-5]
    parts = base.split("_")          # e.g. ['ml-1m','full','s0'] / ['Beauty','sens','L1']
    ds, var = parts[0], parts[1]
    if var == "sens":
        groups.setdefault(base, []).append(json.load(open(f)))
        continue
    key = f"{ds}_{var}"
    seed = int(parts[2][1:])
    groups.setdefault(key, []).append((seed, json.load(open(f))))

KS = ["HR@1", "HR@5", "HR@10", "HR@20", "NDCG@1", "NDCG@5", "NDCG@10", "NDCG@20", "MRR@10"]
print("=" * 96)
for key in sorted(groups):
    entries = groups[key]
    if not entries or not isinstance(entries[0], tuple):
        continue
    entries.sort()
    print(f"\n## {key}  ({len(entries)} seeds)")
    for k in KS:
        vals = [e[k] for _, e in entries]
        mean = sum(vals) / len(vals)
        std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
        print(f"  {k:9s} mean={mean:.4f}  std={std:.4f}   [" + " ".join(f"{v:.4f}" for v in vals) + "]")

print("\n## Sensitivity (Beauty)")
for key in sorted(groups):
    if not key.startswith("Beauty_sens"):
        continue
    d = groups[key][0]
    print(f"  {key:16s} HR@10={d['HR@10']:.4f} NDCG@10={d['NDCG@10']:.4f} epochs={d['epochs_run']}")
