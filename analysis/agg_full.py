# -*- coding: utf-8 -*-
"""Aggregate full metrics (mean±std) for the main comparison models."""
import glob
import json
import os

dirs = [r"F:\OpenScience\sessions\2026-08-16-2244\results\wematr4rec\20260817-aar",
        r"F:\OpenScience\sessions\2026-08-16-2244\results\wematr4rec\20260817-extra-seeds",
        r"F:\OpenScience\sessions\2026-08-16-2244\results\wematr4rec\20260817-sasrec"]

data = {}
for d in dirs:
    for f in glob.glob(os.path.join(d, "*.json")):
        try:
            j = json.load(open(f))
        except Exception:
            continue
        base = os.path.basename(f)[:-5]
        ds = j.get("dataset")
        if j.get("model") == "SASRec":
            key = f"SASRec|{ds}"
        else:
            var = j.get("variant")
            if var not in ("dense", "routed"):
                continue
            key = f"AAR-{var}|{ds}"
        data.setdefault(key, []).append(j)

KS = ["HR@1", "HR@5", "HR@10", "HR@20", "NDCG@1", "NDCG@5", "NDCG@10", "NDCG@20", "MRR@10"]
print(f"{'model|dataset':20s} " + " ".join(f"{k:>9s}" for k in KS))
for key in sorted(data):
    js = data[key]
    row = []
    for k in KS:
        vs = [j[k] for j in js]
        m = sum(vs) / len(vs)
        s = (sum((v - m) ** 2 for v in vs) / len(vs)) ** 0.5
        row.append(f"{m:.4f}±{s:.4f}")
    print(f"{key:20s} " + " ".join(f"{r:>12s}" for r in row))
