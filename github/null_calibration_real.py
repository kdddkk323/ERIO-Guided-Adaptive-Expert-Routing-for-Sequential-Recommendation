#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""REAL-data null-calibrated routing (C3), the non-synthetic counterpart of
null_calibration.py.

For each test context of a trained routed checkpoint:
  1. compute the RAW per-expert evidence stats s -> ev (B,4)
     (identical formulas to aar.evidence_stats),
  2. build the position-shuffled NULL pool (positions exchangeable under H0),
  3. calibrate: ev_cal[b,j] = empirical CDF of raw ev[b,j] under the null,
  4. report activation rates raw vs calibrated, and the hit/miss separation
     (test item ranked top-10 vs not) — the reviewer's request: 'report what
     each statistic looks like under a simple null (positions shuffled)'.

Usage:
  python null_calibration_real.py --ckpt <routed .pt> --dataset ml-1m --maxlen 200
"""
import argparse
import json
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, HERE)
from aar import AARRec

NAMES = ["fft", "wave", "mamba", "global"]
THETA = 0.30


def evidence_from_s(s):
    """s:(B,L) energy seq -> (B,4). Mirrors aar.evidence_stats exactly."""
    B, L = s.shape
    sc = s - s.mean(-1, keepdims=True)
    mag = np.abs(np.fft.rfft(sc, axis=-1))
    fft = (mag.max(-1) / mag.sum(-1).clip(1e-8)).clip(0, 1)
    diff2 = ((s[:, 1:] - s[:, :-1]) ** 2).mean(-1)
    var = s.var(-1).clip(1e-8)
    wave = (diff2 / var).clip(0, 3)
    half = max(1, L // 2)
    a = s[:, :half] - s[:, :half].mean(-1, keepdims=True)
    b = s[:, -half:] - s[:, -half:].mean(-1, keepdims=True)
    corr = (a * b).sum(-1) / np.sqrt((a ** 2).sum(-1) * (b ** 2).sum(-1)).clip(1e-8)
    glob = (s.var(-1) / ((s ** 2).mean(-1) + 1e-8)).clip(0, 1)
    return np.stack([fft, wave, corr, glob], -1)


@torch.no_grad()
def collect(model, train_seqs, valid, test, max_len, batch=512, pool_mult=50, seed=7):
    """Per test user: raw evidence ev (4,) and null-calibrated ev_cal (4,).

    Per batch: compute ev from the context's energy sequence; build the null by
    per-row shuffling of that row's VALID positions (length Lmax of that batch);
    calibrate via empirical CDF within the batch pool. Pools are combined per
    expert across batches (equal weight per pool sample)."""
    model.eval()
    rng = np.random.default_rng(seed)
    EV, CAL, RANKS = [], [], []
    n = len(test)
    for i in range(0, n, batch):
        idxs = list(range(i, min(i + batch, n)))
        contexts = [list(train_seqs[u]) + [int(valid[u])] for u in idxs]
        Lmax = min(max(len(c) for c in contexts), max_len)
        ctx = torch.zeros(len(idxs), Lmax, dtype=torch.long)
        for b, c in enumerate(contexts):
            cc = c[-Lmax:]
            ctx[b, :len(cc)] = torch.tensor(cc)
        mask = (ctx != 0).long()
        x = model.ln_emb(model.item_emb(ctx))   # dropout OFF in eval
        s_all = x.pow(2).mean(-1).cpu().numpy()  # (B,Lmax) energy
        ev = evidence_from_s(s_all)              # (B,4)
        # per-row null: shuffle each row's VALID entries only
        validlen = mask.sum(1).tolist()          # per-row valid length
        raws_by_rep = [ev]
        for r in range(pool_mult):
            snull = s_all.copy()
            for b in range(s_all.shape[0]):
                vl = int(validlen[b])
                snull[b, :vl] = s_all[b, rng.permutation(vl)]
            raws_by_rep.append(evidence_from_s(snull))
        pool = np.concatenate(raws_by_rep, 0)     # (pool_mult+1)*B, 4
        q = np.stack([(col[:, None] < ev[:, j][None, :]).mean(0)
                      for j, col in enumerate(pool.T)], -1)
        sc = model(ctx, mask)
        tgts = torch.tensor([int(test[u]) for u in idxs])
        ranks = (sc.argsort(dim=-1, descending=True) == tgts.unsqueeze(-1)).nonzero(as_tuple=True)[1]
        EV.append(ev); CAL.append(q); RANKS.append(ranks.numpy())
    return (np.concatenate(EV, 0), np.concatenate(CAL, 0), np.concatenate(RANKS, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--maxlen", type=int, default=200)
    ap.add_argument("--pool_mult", type=int, default=50, help="null replicates per position-perm")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    d = np.load(f"/home/cy/data/wematr4rec/processed/{args.dataset}.npz", allow_pickle=True)
    train_seqs = [list(map(int, s)) for s in d["train_seqs"]]
    valid = [int(v) for v in d["valid"]]
    test = [int(t) for t in d["test"]]
    n_items = max([i for s in train_seqs for i in s] + valid + test) + 1

    ck = torch.load(args.ckpt, map_location="cpu")
    model = AARRec(ck["n_items"], max_len=ck.get("maxlen", args.maxlen),
                   variant="routed", theta=THETA, use_time=ck.get("use_time", False))
    model.load_state_dict(ck["state_dict"])
    model.eval()

    ev, cal, ranks = collect(model, train_seqs, valid, test, args.maxlen,
                             pool_mult=args.pool_mult)
    hit = ranks < 10

    out = {"dataset": args.dataset, "ckpt": os.path.basename(args.ckpt),
           "theta": THETA, "n_test": int(len(ranks)), "synthetic_demo": False,
           "null": "per-row position-shuffled replicas (51 per row)"}
    raw_rate, cal_rate = {}, {}
    for j, nm in enumerate(NAMES):
        raw_act = ev[:, j] > THETA
        cal_act = cal[:, j] > THETA
        raw_rate[nm] = round(float(raw_act.mean()), 4)
        cal_rate[nm] = round(float(cal_act.mean()), 4)
        out[f"{nm}_hit_raw_act"] = round(float(raw_act[hit].mean()), 4)
        out[f"{nm}_miss_raw_act"] = round(float(raw_act[~hit].mean()), 4)
        out[f"{nm}_hit_cal_act"] = round(float(cal_act[hit].mean()), 4)
        out[f"{nm}_miss_cal_act"] = round(float(cal_act[~hit].mean()), 4)
    out["raw_activation"] = raw_rate
    out["calibrated_activation"] = cal_rate

    dest = args.out or f"null_calibration_real_{args.dataset}.json"
    with open(dest, "w") as f:
        json.dump(out, f, indent=2)
    print("WROTE", dest)
    print(json.dumps(out, indent=2)[:1200])


if __name__ == "__main__":
    main()
