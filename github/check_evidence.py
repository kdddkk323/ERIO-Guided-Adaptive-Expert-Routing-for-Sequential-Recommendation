# -*- coding: utf-8 -*-
"""Recompute mean evidence from a checkpoint over ALL test users and compare."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/cy/data/wematr4rec")
from aar import AARRec, evidence_stats

device = "cuda" if torch.cuda.is_available() else "cpu"
BASE = "/home/cy/data/wematr4rec/processed"


def main():
    ckpt = sys.argv[1]
    dataset = sys.argv[2]
    maxlen = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    ck = torch.load(ckpt, map_location="cpu")
    model = AARRec(ck["n_items"], max_len=ck.get("maxlen", maxlen),
                   variant="routed", theta=0.30,
                   use_time=ck.get("use_time", False)).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    d = np.load(os.path.join(BASE, f"{dataset}.npz"), allow_pickle=True)
    train_seqs = [list(map(int, s)) for s in d["train_seqs"]]
    valid = [int(v) for v in d["valid"]]
    evs = []
    with torch.no_grad():
        for u in range(len(train_seqs)):
            ctx = list(train_seqs[u]) + [int(valid[u])]
            seq = torch.tensor(ctx[-ck.get("maxlen", maxlen):], dtype=torch.long,
                               device=device).unsqueeze(0)
            xe = model.dropout(model.ln_emb(model.item_emb(seq)))
            evs.append(evidence_stats(xe).mean(0).cpu().numpy())
    ev = np.mean(evs, axis=0)
    names = ["fft", "wave", "mamba", "global"]
    print(os.path.basename(ckpt), dataset,
          {k: round(float(v), 3) for k, v in zip(names, ev)})


if __name__ == "__main__":
    main()
