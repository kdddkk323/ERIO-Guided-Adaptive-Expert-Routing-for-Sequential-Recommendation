# -*- coding: utf-8 -*-
"""Cold-start / long-tail analysis.

Loads a saved WEMaTr4Rec checkpoint, recomputes each test user's rank of the
target (full-corpus), bins items by training popularity (head / mid / tail),
and reports HR@10 / NDCG@10 per bin.

Usage: cold_start.py <dataset> <checkpoint.pt>
"""
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wematr4rec import WEMaTr4Rec  # noqa: E402

device = "cuda" if torch.cuda.is_available() else "cpu"
BASE = "/home/cy/data/wematr4rec/processed"


def main():
    dataset = sys.argv[1]
    ckpt_path = sys.argv[2]
    ck = torch.load(ckpt_path, map_location="cpu")
    n_items = ck["n_items"]
    model = WEMaTr4Rec(n_items, D=ck["hidden"], num_layers=ck["layers"],
                       max_len=ck["maxlen"], variant=ck["variant"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    d = np.load(os.path.join(BASE, f"{dataset}.npz"), allow_pickle=True)
    train_seqs = [list(map(int, s)) for s in d["train_seqs"]]
    valid = [int(v) for v in d["valid"]]
    test = [int(t) for t in d["test"]]

    # popularity of each item = train count
    pop = np.bincount([i for s in train_seqs for i in s], minlength=n_items)
    bins = {"head": (pop >= np.quantile(pop, 0.8)),
            "mid": ((pop < np.quantile(pop, 0.8)) & (pop >= np.quantile(pop, 0.4))),
            "tail": (pop < np.quantile(pop, 0.4))}
    out = {}
    max_len = ck["maxlen"]
    with torch.no_grad():
        for name, m in bins.items():
            hits, ndcg, n = 0, 0.0, 0
            for u in range(len(test)):
                if not m[test[u]]:
                    continue
                ctx = list(train_seqs[u]) + [valid[u]]
                seq = torch.tensor(ctx[-max_len:], dtype=torch.long, device=device).unsqueeze(0)
                mask = (seq != 0).long()
                scores = model(seq, mask)[0]
                tgt = test[u]
                rank = int((scores.argsort(descending=True) == tgt).nonzero(as_tuple=True)[0])
                if rank < 10:
                    hits += 1
                    ndcg += math.log(2.0) / math.log(rank + 2)
                n += 1
            out[name] = {"n": n, "HR@10": round(hits / n, 4), "NDCG@10": round(ndcg / n, 4)}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
