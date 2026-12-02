# -*- coding: utf-8 -*-
"""
SOTA baselines requested by reviewers (Round 1 M5 / Round 2 M1):
  - Mamba4Rec: selective SSM for sequential recommendation (Liu et al. 2024)
  - MATRRec: serial Mamba → Transformer hybrid (Zhang et al. 2024)

Both use the same MambaBlock from wematr4rec.py and the same training/eval
protocol (predict-last-item, full-corpus ranking) to ensure fair comparison.

Usage:
  python baselines.py --model mamba4rec --dataset Beauty --seed 0
  python baselines.py --model matrrec   --dataset Beauty --seed 0
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wematr4rec import (MambaBlock, evaluate, make_mask, train_one_epoch)


class Mamba4Rec(nn.Module):
    """Selective SSM for sequential recommendation (Liu et al. 2024).
    Architecture: embedding → N × Mamba blocks → LayerNorm → gather last → predict.
    """
    def __init__(self, n_items, D=64, num_layers=2, max_len=200,
                 d_state=16, d_conv=4, expand=2, dropout=0.2):
        super().__init__()
        self.item_emb = nn.Embedding(n_items, D, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.ln_emb = nn.LayerNorm(D)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(nn.Sequential(
                MambaBlock(D, d_state=d_state, d_conv=d_conv, expand=expand),
                nn.LayerNorm(D),
            ))
        self.final_ln = nn.LayerNorm(D)

    def forward(self, seq, mask):
        x = self.item_emb(seq)
        x = self.dropout(x)
        x = self.ln_emb(x)
        for layer in self.layers:
            x = layer(x) + x  # residual around each block's internal processing
            x = self._ln_step(x)
        x = self.final_ln(x)
        lengths = mask.sum(dim=1).long() - 1
        idx = torch.arange(x.shape[1], device=x.device)
        last = lengths.clamp(min=0).unsqueeze(-1)
        h_final = x.gather(1, last.unsqueeze(-1).expand(-1, -1, x.shape[-1])).squeeze(1)
        scores = h_final @ self.item_emb.weight.t()
        return scores

    def _ln_step(self, x):
        # LayerNorm is already in the Sequential, this is a no-op passthrough
        return x


class MATRRec(nn.Module):
    """Serial Mamba → Transformer hybrid (Zhang et al. 2024).
    Architecture: embedding → [Mamba block → Transformer block] × N layers
    → gather last → predict.
    """
    def __init__(self, n_items, D=64, num_layers=2, num_heads=4, max_len=200,
                 d_state=16, d_conv=4, expand=2, dropout=0.2):
        super().__init__()
        self.item_emb = nn.Embedding(n_items, D, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.ln_emb = nn.LayerNorm(D)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(nn.ModuleDict({
                "mamba": nn.Sequential(
                    MambaBlock(D, d_state=d_state, d_conv=d_conv, expand=expand),
                    nn.LayerNorm(D),
                ),
                "attn": nn.Sequential(
                    nn.MultiheadAttention(D, num_heads, batch_first=True,
                                          dropout=dropout),
                    nn.LayerNorm(D),
                ),
            }))
        self.final_ln = nn.LayerNorm(D)

    def forward(self, seq, mask):
        x = self.item_emb(seq)
        x = self.dropout(x)
        x = self.ln_emb(x)
        for layer in self.layers:
            # Mamba step (with residual)
            mamba_out = layer["mamba"](x)
            x = x + mamba_out
            # Attention step (with residual)
            attn_out = layer["attn"][0](x, x, x, need_weights=False)[0]
            x = layer["attn"][1](x + attn_out)
        x = self.final_ln(x)
        lengths = mask.sum(dim=1).long() - 1
        last = lengths.clamp(min=0).unsqueeze(-1)
        h_final = x.gather(1, last.unsqueeze(-1).expand(-1, -1, x.shape[-1])).squeeze(1)
        scores = h_final @ self.item_emb.weight.t()
        return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["mamba4rec", "matrrec"])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--maxlen", type=int, default=200)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="")
    ap.add_argument("--save", default="")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    base = "/home/cy/data/wematr4rec/processed"
    d = np.load(os.path.join(base, f"{args.dataset}.npz"), allow_pickle=True)
    train_seqs = [list(map(int, s)) for s in d["train_seqs"]]
    valid = [int(v) for v in d["valid"]]
    test = [int(t) for t in d["test"]]
    all_items = [i for s in train_seqs for i in s] + valid + test
    n_items = max(all_items) + 1
    print(f"model={args.model} dataset={args.dataset} users={len(train_seqs)} "
          f"items={n_items} seed={args.seed} device={dev}", flush=True)

    if args.model == "mamba4rec":
        model = Mamba4Rec(n_items, D=args.hidden, num_layers=args.layers,
                          max_len=args.maxlen).to(dev)
    else:
        model = MATRRec(n_items, D=args.hidden, num_layers=args.layers,
                        max_len=args.maxlen).to(dev)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    t0 = time.time()
    best = None
    best_ep = 0
    for ep in range(args.epochs):
        loss = train_one_epoch(model, opt, train_seqs, args.batch, n_items, dev,
                               max_len=args.maxlen)
        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1:
            m = evaluate(model, train_seqs, valid, test, n_items, dev,
                         max_len=args.maxlen, batch=args.batch)
            print(f"  ep{ep+1} loss={loss:.4f} " + " ".join(
                f"{k}={v:.4f}" for k, v in m.items()), flush=True)
            if best is None or m["NDCG@10"] > best["NDCG@10"]:
                best = dict(m)
                best_ep = ep + 1
                if args.save:
                    torch.save({"state_dict": model.state_dict(),
                                "n_items": n_items, "layers": args.layers,
                                "hidden": args.hidden, "maxlen": args.maxlen,
                                "model": args.model}, args.save)
            elif ep + 1 - best_ep >= args.patience:
                print(f"  early stop at ep{ep+1} (best ep{best_ep})", flush=True)
                break

    best["model"] = args.model
    best["dataset"] = args.dataset
    best["seed"] = args.seed
    best["time_s"] = round(time.time() - t0, 1)
    out_path = args.out or f"{args.model}_{args.dataset}_s{args.seed}.json"
    with open(out_path, "w") as f:
        json.dump(best, f, indent=2)
    print(f"[+] saved {out_path}")


if __name__ == "__main__":
    main()
