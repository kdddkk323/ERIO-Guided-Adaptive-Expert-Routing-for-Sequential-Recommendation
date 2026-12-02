# -*- coding: utf-8 -*-
"""SASRec baseline (causal self-attention) under the SAME protocol as ERIO-ABSM:
predict-last-item training, full-corpus ranking. Reuses train/eval helpers.
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

from wematr4rec import evaluate, make_mask, train_one_epoch


class SASRec(nn.Module):
    def __init__(self, n_items, D=64, num_layers=2, num_heads=4, max_len=200,
                 dropout=0.2):
        super().__init__()
        self.D = D
        self.item_emb = nn.Embedding(n_items, D, padding_idx=0)
        self.pos_emb = nn.Parameter(torch.zeros(1, max_len, D))
        nn.init.normal_(self.pos_emb, std=0.02)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=D, nhead=num_heads, dim_feedforward=2 * D, dropout=dropout,
            batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.ln = nn.LayerNorm(D)

    def forward(self, seq, mask, time=None):
        B, L = seq.shape
        x = self.item_emb(seq) + self.pos_emb[:, :L]
        x = self.drop(x)
        causal = torch.triu(torch.full((L, L), float("-inf"), device=seq.device), 1)
        x = self.encoder(x, mask=causal)
        lengths = mask.sum(dim=1).long() - 1
        last = lengths.clamp(min=0).unsqueeze(-1).unsqueeze(-1)
        h = self.ln(x).gather(1, last.expand(-1, -1, self.D)).squeeze(1)
        return h @ self.item_emb.weight.t()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--maxlen", type=int, default=200)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--save", default="", help="Save best model checkpoint to this path")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    base = "/home/cy/data/wematr4rec/processed"
    d = np.load(os.path.join(base, f"{args.dataset}.npz"), allow_pickle=True)
    train_seqs = [list(map(int, s)) for s in d["train_seqs"]]
    valid = [int(v) for v in d["valid"]]
    test = [int(t) for t in d["test"]]
    all_items = [i for s in train_seqs for i in s] + valid + test
    n_items = max(all_items) + 1
    print(f"SASRec dataset={args.dataset} users={len(train_seqs)} items={n_items} "
          f"device={device}", flush=True)

    model = SASRec(n_items, num_layers=args.layers, max_len=args.maxlen).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    t0 = time.time()
    best = None
    best_ep = 0
    for ep in range(args.epochs):
        loss = train_one_epoch(model, opt, train_seqs, args.batch, n_items, device,
                               max_len=args.maxlen)
        if not math.isfinite(loss):
            print("aborting: non-finite loss", flush=True)
            break
        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1:
            m = evaluate(model, train_seqs, valid, test, n_items, device,
                         max_len=args.maxlen, batch=args.batch)
            print(f"  ep{ep+1} loss={loss:.4f} HR@10={m['HR@10']:.4f} "
                  f"NDCG@10={m['NDCG@10']:.4f}", flush=True)
            if best is None or m["NDCG@10"] > best["NDCG@10"]:
                best = dict(m)
                best_ep = ep + 1
                if args.save:
                    torch.save({"state_dict": model.state_dict(),
                                "n_items": n_items, "layers": args.layers,
                                "hidden": 64, "maxlen": args.maxlen,
                                "model": "SASRec"}, args.save)
            elif ep + 1 - best_ep >= args.patience:
                print(f"  early stop at ep{ep+1} (best ep{best_ep})", flush=True)
                break
    best["loss"] = loss
    best["epochs_run"] = ep + 1
    best["time_s"] = round(time.time() - t0, 1)
    best["model"] = "SASRec"
    best["dataset"] = args.dataset
    best["seed"] = args.seed
    with open(args.out, "w") as f:
        json.dump(best, f, indent=2)
    print("BEST", json.dumps(best), flush=True)


if __name__ == "__main__":
    main()
