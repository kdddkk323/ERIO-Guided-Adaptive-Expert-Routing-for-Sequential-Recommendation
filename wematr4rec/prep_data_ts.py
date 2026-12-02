# -*- coding: utf-8 -*-
"""Timestamped preprocessing for MovieLens-1M raw ratings.dat.

Pipeline mirrors prep_data.py (5-core + leave-one-out, same user/item sets)
but additionally records per-interaction Unix timestamps AND calendar features
(ERIO Time component: periodic cycles at daily/weekly/monthly scale, holidays).

Usage: prep_data_ts.py <ratings.dat> <out.npz>
Output keys: train_seqs, valid, test,
             train_times, valid_times, test_times,
             train_cal, valid_cal, test_cal   (per-interaction [month, wday, hour, seg, holiday])
"""
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone

import numpy as np

sys.setrecursionlimit(100000)

FIXED_HOLIDAYS = {(1, 1), (12, 25), (12, 31), (5, 1)}  # month, day (simple intl. set)


def cal_feats(t):
    """Calendar features from a Unix timestamp (UTC):
    [month(0-11), weekday(0-6), hour(0-23), day-seg(0-3), holiday(0/1)].
    day-seg: 0 night(0-5) 1 morning(6-11) 2 afternoon(12-17) 3 evening(18-23).
    holiday: 1 if weekend or fixed-date holiday (Jan 1, Dec 25/31, May 1)."""
    dt = datetime.fromtimestamp(t, tz=timezone.utc)
    wday = dt.weekday()
    seg = dt.hour // 6
    hol = 1 if (wday >= 5 or (dt.month, dt.day) in FIXED_HOLIDAYS) else 0
    return [dt.month - 1, wday, dt.hour, seg, hol]


def load_ratings(path):
    seqs, times, cals = {}, {}, {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.strip().split("::")
            if len(parts) < 4:
                continue
            u, i, t = int(parts[0]), int(parts[1]), int(parts[3])
            seqs.setdefault(u, []).append(i)
            times.setdefault(u, []).append(t)
            cals.setdefault(u, []).append(cal_feats(t))
    return seqs, times, cals


def five_core(seqs, times, cals):
    changed = True
    while changed:
        changed = False
        item_cnt = Counter(i for s in seqs.values() for i in s)
        bad = {i for i, c in item_cnt.items() if c < 5}
        if bad:
            for u in list(seqs):
                keep = [idx for idx, it in enumerate(seqs[u]) if it not in bad]
                seqs[u] = [seqs[u][k] for k in keep]
                times[u] = [times[u][k] for k in keep]
                cals[u] = [cals[u][k] for k in keep]
            changed = True
        drop = {u for u, s in list(seqs.items()) if len(s) < 5}
        if drop:
            for u in drop:
                del seqs[u], times[u], cals[u]
            changed = True
    return seqs, times, cals


def main():
    src = sys.argv[1]
    out = sys.argv[2]
    seqs, times, cals = load_ratings(src)
    print(f"raw users={len(seqs)} interactions={sum(len(s) for s in seqs.values())}")

    for u in list(seqs):
        order = sorted(range(len(seqs[u])), key=lambda k: (times[u][k], seqs[u][k]))
        seqs[u] = [seqs[u][k] for k in order]
        times[u] = [times[u][k] for k in order]
        cals[u] = [cals[u][k] for k in order]

    seqs, times, cals = five_core(seqs, times, cals)
    users = sorted(seqs.keys())
    item_set = sorted({i for s in seqs.values() for i in s})
    item_map = {i: j + 1 for j, i in enumerate(item_set)}
    n_users = len(users)
    n_items = len(item_set) + 1

    train, valid, test = {}, {}, {}
    train_t, valid_t, test_t = {}, {}, {}
    train_c, valid_c, test_c = {}, {}, {}
    for u in users:
        s = [item_map[i] for i in seqs[u]]
        ts, cs = times[u], cals[u]
        test[u] = s[-1]
        test_t[u] = ts[-1]
        test_c[u] = cs[-1]
        valid[u] = s[-2]
        valid_t[u] = ts[-2]
        valid_c[u] = cs[-2]
        train[u] = s[:-2]
        train_t[u] = ts[:-2]
        train_c[u] = cs[:-2]

    avg_len = sum(len(s) for s in seqs.values()) / n_users
    stats = {"n_users": n_users, "n_items": n_items, "avg_len": round(avg_len, 2)}
    with open(out.replace(".npz", ".json"), "w") as f:
        json.dump(stats, f, indent=2)

    np.savez(out,
             train_seqs=np.array([train[u] for u in users], dtype=object),
             valid=np.array([valid[u] for u in users]),
             test=np.array([test[u] for u in users]),
             train_times=np.array([train_t[u] for u in users], dtype=object),
             valid_times=np.array([valid_t[u] for u in users]),
             test_times=np.array([test_t[u] for u in users]),
             train_cal=np.array([train_c[u] for u in users], dtype=object),
             valid_cal=np.array([valid_c[u] for u in users], dtype=object),
             test_cal=np.array([test_c[u] for u in users], dtype=object))
    print(json.dumps(stats, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
