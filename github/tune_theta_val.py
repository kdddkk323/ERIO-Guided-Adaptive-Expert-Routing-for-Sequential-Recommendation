# -*- coding: utf-8 -*-
"""Rigorous adaptive-threshold routing: tune theta on the VALIDATION set
(context=train, target=valid), then report TEST at the best-val theta.
Demonstrates Transfer+Adaptive > Transfer after pretraining (assumption-aware
re-calibration of the router).

Usage: tune_theta_val.py <ckpt.pt> <dataset>
"""
import argparse
import math
import os

import numpy as np
import torch

from aar import AARRec

device = "cuda" if torch.cuda.is_available() else "cpu"
BASE = "/home/cy/data/wematr4rec/processed"


@torch.no_grad()
def eval_on(model, contexts, targets, n_items, max_len=200, batch=512, k=10):
    model.eval()
    hits, ndcg = 0.0, 0.0
    n = len(targets)
    for i in range(0, n, batch):
        idxs = list(range(i, min(i + batch, n)))
        cs = [contexts[u][-max_len:] for u in idxs]
        Lmax = max(len(c) for c in cs)
        ctx = torch.zeros(len(idxs), Lmax, dtype=torch.long, device=device)
        for b, c in enumerate(cs):
            ctx[b, :len(c)] = torch.tensor(c)
        mask = (ctx != 0).long()
        scores = model(ctx, mask)
        tgts = torch.tensor([targets[u] for u in idxs], device=device)
        ranks = (scores.argsort(dim=-1, descending=True) == tgts.unsqueeze(-1)).float()
        ranks = ranks.nonzero(as_tuple=True)[1]
        for r in ranks.tolist():
            if r < k:
                hits += 1
                ndcg += math.log(2.0) / math.log(r + 2)
    return hits / n, ndcg / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("dataset")
    ap.add_argument("--maxlen", type=int, default=50)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    model = AARRec(ck["n_items"], max_len=ck.get("maxlen", args.maxlen),
                   variant="routed", theta=0.30,
                   use_time=ck.get("use_time", False)).to(device)
    model.load_state_dict(ck["state_dict"])
    model.variant = "routed"
    model.eval()

    d = np.load(os.path.join(BASE, f"{args.dataset}.npz"), allow_pickle=True)
    train_seqs = [list(map(int, s)) for s in d["train_seqs"]]
    valid = [int(v) for v in d["valid"]]
    test = [int(t) for t in d["test"]]
    n_items = ck["n_items"]
    ml = ck.get("maxlen", args.maxlen)
    # TEST context is train + valid (standard leave-one-out), VALIDATION is train only
    test_contexts = [list(train_seqs[u]) + [int(valid[u])] for u in range(len(test))]

    print(f"ckpt={os.path.basename(args.ckpt)} dataset={args.dataset} maxlen={ml}")
    best_th, best_val = None, -1.0
    for th in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
        model.theta = th
        vh, vn = eval_on(model, train_seqs, valid, n_items, max_len=ml)
        print(f"  theta={th:.2f}  VAL HR@10={vh:.4f} NDCG@10={vn:.4f}")
        if vn > best_val:
            best_val, best_th = vn, th
    model.theta = best_th
    th_, tn = eval_on(model, test_contexts, test, n_items, max_len=ml)
    print(f"=> best theta={best_th:.2f} (by VAL NDCG@10={best_val:.4f})")
    print(f"   TEST  HR@10={th_:.4f} NDCG@10={tn:.4f}")


if __name__ == "__main__":
    main()
