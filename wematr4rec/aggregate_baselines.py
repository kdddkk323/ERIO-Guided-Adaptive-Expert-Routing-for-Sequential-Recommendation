#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""聚合 Mamba4Rec/MATRRec/SASRec 的多种子结果，计算 mean±std，输出 LaTeX 表格行。

用法：
  python aggregate_baselines.py --dir <results_dir>
"""
import argparse
import glob
import json
import os
import re
import sys


def load_json(path):
    with open(path) as f:
        return json.load(f)


def mean_std(vals):
    import statistics
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s


def fmt(m, s, nd=4):
    return f"{m:.4f}$\\pm${s:.4f}".replace("0.", "0.") if s > 0 else f"{m:.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="Results directory")
    args = ap.parse_args()

    datasets = ["ml-1m", "Beauty", "Video"]
    models = ["sasrec", "mamba4rec", "matrrec"]

    print("=" * 72)
    print("External baseline aggregation (mean ± std over available seeds)")
    print("=" * 72)

    for ds in datasets:
        print(f"\n### {ds}")
        for model in models:
            pat = os.path.join(args.dir, f"{model}_{ds}_s*.json")
            # Also match SASRec_{ds}_s*.json pattern
            if not glob.glob(pat):
                pat = os.path.join(args.dir, f"SASRec_{ds}_s*.json")
            files = sorted(glob.glob(pat))
            if not files:
                print(f"  {model}: NO RESULTS")
                continue
            hrs, ndcgs, mrr10 = [], [], []
            for fp in files:
                d = load_json(fp)
                hrs.append(d["HR@10"])
                ndcgs.append(d["NDCG@10"])
                mrr10.append(d.get("MRR@10", d.get("MRR@10", 0)))
            hm, hs = mean_std(hrs)
            nm, ns = mean_std(ndcgs)
            mm, ms = mean_std(mrr10)
            print(f"  {model:12s} HR@10={fmt(hm,hs)}  NDCG@10={fmt(nm,ns)}  MRR@10={fmt(mm,ms)}  (n={len(files)})")
            # Raw values
            print(f"              raw HR@10: {[round(h,4) for h in hrs]}")

    print("\n### LaTeX-ready rows (for Table 6)")
    for ds in datasets:
        print(f"\n% {ds}")
        for model in models:
            pat = os.path.join(args.dir, f"{model}_{ds}_s*.json")
            if not glob.glob(pat):
                pat = os.path.join(args.dir, f"SASRec_{ds}_s*.json")
            files = sorted(glob.glob(pat))
            if not files:
                continue
            hrs, ndcgs, mrr10 = [], [], []
            for fp in files:
                d = load_json(fp)
                hrs.append(d["HR@10"])
                ndcgs.append(d["NDCG@10"])
                mrr10.append(d.get("MRR@10", 0))
            hm, hs = mean_std(hrs)
            nm, ns = mean_std(ndcgs)
            mm, ms = mean_std(mrr10)
            label = {"sasrec": "SASRec", "mamba4rec": "Mamba4Rec",
                     "matrrec": "MATRRec"}[model]
            print(f"\\hspace{{4pt}}{label} & "
                  f"{hm:.4f}$\\pm$.{hs*10000:.0f} & "
                  f"{nm:.4f}$\\pm$.{ns*10000:.0f} & "
                  f"{mm:.4f}$\\pm$.{ms*10000:.0f}\\\\")


if __name__ == "__main__":
    main()
