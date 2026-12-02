# -*- coding: utf-8 -*-
"""Adaptive-threshold routing: sweep the routing threshold theta on a saved
checkpoint and report HR@10 / NDCG@10 per theta. Demonstrates whether
re-calibrating the routing threshold to the target domain recovers the
routing benefit after transfer (assumption-aware adaptation).

Usage: tune_theta.py <ckpt.pt> <dataset> [--maxlen M] [--use_time]
"""
import argparse
import json
import os

import numpy as np
import torch

from aar import AARRec, evaluate, evaluate_ts

device = "cuda" if torch.cuda.is_available() else "cpu"
BASE = "/home/cy/data/wematr4rec/processed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("dataset")
    ap.add_argument("--maxlen", type=int, default=50)
    ap.add_argument("--use_time", action="store_true")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    n_items = ck["n_items"]
    model = AARRec(n_items, max_len=ck.get("maxlen", args.maxlen), variant="routed",
                   theta=0.30, use_time=ck.get("use_time", args.use_time)).to(device)
    model.load_state_dict(ck["state_dict"])
    model.variant = "routed"
    model.eval()

    d = np.load(os.path.join(BASE, f"{args.dataset}.npz"), allow_pickle=True)
    train_seqs = [list(map(int, s)) for s in d["train_seqs"]]
    valid = [int(v) for v in d["valid"]]
    test = [int(t) for t in d["test"]]
    if args.use_time or ck.get("use_time"):
        td = np.load("/home/cy/data/wematr4rec/processed/ml-1m-ts.npz", allow_pickle=True)
        train_times = [list(map(int, s)) for s in td["train_times"]]
        valid_times = [int(v) for v in td["valid_times"]]
        valid_cal = [list(map(int, c)) for c in td["valid_cal"]]
        train_cal = [[list(map(int, v)) for v in c] for c in td["train_cal"]]

    print(f"ckpt={os.path.basename(args.ckpt)} dataset={args.dataset} use_time={args.use_time}")
    for th in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
        model.theta = th
        if args.use_time or ck.get("use_time"):
            m = evaluate_ts(model, train_seqs, train_times, train_cal, valid,
                            valid_times, valid_cal, test, n_items, device,
                            max_len=args.maxlen)
        else:
            m = evaluate(model, train_seqs, valid, test, n_items, device,
                         max_len=args.maxlen)
        print(f"  theta={th:.2f}  HR@10={m['HR@10']:.4f}  NDCG@10={m['NDCG@10']:.4f}")


if __name__ == "__main__":
    main()
