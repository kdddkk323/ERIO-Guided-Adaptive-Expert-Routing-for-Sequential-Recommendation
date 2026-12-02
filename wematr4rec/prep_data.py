# -*- coding: utf-8 -*-
"""
Preprocess sequential-recommendation interaction files:
  user item   (time-ordered, one interaction per line, group by user)

Pipeline (must reproduce the paper's Table 1 stats):
  1. group lines by user in file order -> per-user sequence
  2. 5-core filter (users/items with <5 interactions) iterated to fixed point
  3. leave-one-out split: last = test, second-last = valid, rest = train
  4. remap user/item ids to contiguous 0-based ids
  5. save train/valid/test and report stats

Usage: python prep_data.py <name> <input.txt>
  e.g. python prep_data.py ml-1m /home/cy/data/wematr4rec/ml-1m.txt
"""
import json
import os
import sys
from collections import Counter

import numpy as np

sys.setrecursionlimit(100000)


def load_sequences(path):
    seqs = {}
    order = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            u = int(parts[0])
            i = int(parts[1])
            if u not in seqs:
                seqs[u] = []
                order.append(u)
            seqs[u].append(i)
    return seqs, order


def five_core(seqs):
    changed = True
    while changed:
        changed = False
        item_cnt = Counter(i for s in seqs.values() for i in s)
        bad_items = {i for i, c in item_cnt.items() if c < 5}
        if bad_items:
            for u in list(seqs):
                seqs[u] = [i for i in seqs[u] if i not in bad_items]
            changed = True
        user_cnt = Counter(u for u, s in seqs.items() if len(s) >= 5)
        drop = {u for u, s in list(seqs.items()) if len(s) < 5}
        if drop:
            for u in drop:
                del seqs[u]
            changed = True
    return seqs


def main():
    name = sys.argv[1]
    path = sys.argv[2]
    seqs, order = load_sequences(path)
    print(f"raw users={len(seqs)} interactions={sum(len(s) for s in seqs.values())}")

    seqs = five_core(seqs)
    users = sorted(seqs.keys())
    item_set = sorted({i for s in seqs.values() for i in s})
    user_map = {u: j for j, u in enumerate(users)}
    # 1-based item ids so id 0 is free as the padding token
    item_map = {i: j + 1 for j, i in enumerate(item_set)}
    n_users = len(users)
    n_items = len(item_set) + 1  # +1 for padding token 0

    train = {}
    valid = {}
    test = {}
    for u in users:
        s = [item_map[i] for i in seqs[u]]
        test[u] = s[-1]
        valid[u] = s[-2]
        train[u] = s[:-2]

    avg_len = sum(len(s) for s in seqs.values()) / n_users
    avg_train = sum(len(t) for t in train.values()) / n_users
    stats = {
        "name": name,
        "n_users": n_users,
        "n_items": n_items,
        "avg_len": round(avg_len, 2),
        "avg_train_len": round(avg_train, 2),
        "n_train_seq": sum(len(t) for t in train.values()),
        "n_val": len(valid),
        "n_test": len(test),
    }

    outdir = "/home/cy/data/wematr4rec/processed"
    os.makedirs(outdir, exist_ok=True)
    npz = os.path.join(outdir, f"{name}.npz")
    with open(npz, "wb") as f:
        np.savez(f, **{
            "users": np.array(users),
            "train_seqs": np.array([train[u] for u in users], dtype=object),
            "valid": np.array([valid[u] for u in users]),
            "test": np.array([test[u] for u in users]),
        })
    with open(os.path.join(outdir, f"{name}.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
    print("saved", npz)


if __name__ == "__main__":
    main()
