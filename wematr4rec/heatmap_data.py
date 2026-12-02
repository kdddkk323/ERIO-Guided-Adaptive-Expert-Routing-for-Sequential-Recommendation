# -*- coding: utf-8 -*-
"""Compute per-user routing evidence (heatmap data) from a trained AAR model.
Usage: heatmap_data.py <ckpt.pt> <dataset> <out.npz> [--maxlen M] [--users K]
Output: npz with ev (K,4) per-user evidence and active (K,4) threshold mask.
"""
import argparse
import os

import numpy as np
import torch

from aar import AARRec, evidence_stats

device = "cuda" if torch.cuda.is_available() else "cpu"
BASE = "/home/cy/data/wematr4rec/processed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("dataset")
    ap.add_argument("out")
    ap.add_argument("--maxlen", type=int, default=200)
    ap.add_argument("--users", type=int, default=60)
    ap.add_argument("--theta", type=float, default=0.30)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    model = AARRec(ck["n_items"], max_len=ck.get("maxlen", args.maxlen),
                   variant="routed", theta=args.theta,
                   use_time=ck.get("use_time", False)).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    d = np.load(os.path.join(BASE, f"{args.dataset}.npz"), allow_pickle=True)
    train_seqs = [list(map(int, s)) for s in d["train_seqs"]]
    valid = [int(v) for v in d["valid"]]
    K = min(args.users, len(train_seqs))
    evs, actives = [], []
    with torch.no_grad():
        for u in range(K):
            ctx = list(train_seqs[u]) + [int(valid[u])]
            seq = torch.tensor(ctx[-ck.get("maxlen", args.maxlen):],
                               dtype=torch.long, device=device).unsqueeze(0)
            xe = model.dropout(model.ln_emb(model.item_emb(seq)))
            ev = evidence_stats(xe)[0]          # (4,)
            evs.append(ev.cpu().numpy())
            actives.append((ev > args.theta).cpu().numpy())
    np.savez(args.out, ev=np.array(evs), active=np.array(actives),
             theta=args.theta)
    print(f"saved {args.out}: {K} users x 4 experts (theta={args.theta})")


if __name__ == "__main__":
    main()
