#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""聚合 RQ4 2×2 多种子结果：Scratch/Transfer × Dense/Routed, 3 seeds.

数据来源（服务器路径）:
  scratch: extra_seeds/{DS}_{var}_s{0,1,2}.json  (Video 用 2x2_results/Video_{var}_scratch.json 作为 s0)
  transfer: 2x2_seeds/{DS}_{var}_ft_s{1,2}.json + 2x2_results/{DS}_{var}_ft.json (s0)
"""
import json
import os

BASE = "/home/cy/data/wematr4rec"
extra = os.path.join(BASE, "extra_seeds")
x2 = os.path.join(BASE, "2x2_results")
x2s = os.path.join(BASE, "2x2_seeds")

datasets = ["Beauty", "Video"]
vars_ = ["dense", "routed"]


def load(p):
    with open(p) as f:
        return json.load(f)


def mean(vals):
    return sum(vals) / len(vals)


def stdev(vals):
    m = mean(vals)
    return (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5 if len(vals) > 1 else 0.0


print("RQ4 2x2 (HR@10), 3 seeds, mean ± std")
print("=" * 66)
for ds in datasets:
    print(f"\n### {ds}")
    for mode, label in [("scratch", "Scratch"), ("transfer", "Transfer")]:
        for v in vars_:
            hrs, ndcgs = [], []
            for s in (0, 1, 2):
                if mode == "scratch":
                    if ds == "Video" and s == 0:
                        p = os.path.join(x2, f"Video_{v}_scratch.json")
                    else:
                        p = os.path.join(extra, f"{ds}_{v}_s{s}.json")
                else:
                    if s == 0:
                        p = os.path.join(x2, f"{ds}_{v}_ft.json")
                    else:
                        p = os.path.join(x2s, f"{ds}_{v}_ft_s{s}.json")
                if not os.path.exists(p):
                    print(f"  [MISSING] {p}")
                    continue
                d = load(p)
                hrs.append(d["HR@10"])
                ndcgs.append(d["NDCG@10"])
            hm, hs = mean(hrs), stdev(hrs)
            nm, ns = mean(ndcgs), stdev(ndcgs)
            print(f"  {label:9s} {v:7s}: HR@10={hm:.4f}±{hs:.4f}  "
                  f"NDCG@10={nm:.4f}±{ns:.4f}  raw={[round(h,4) for h in hrs]}")
