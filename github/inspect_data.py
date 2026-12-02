# -*- coding: utf-8 -*-
"""Inspect the downloaded sequential-recommendation data files."""
import os

DATA = "/home/cy/data/wematr4rec"
for name in ["ml-1m.txt", "Beauty.txt", "Video.txt"]:
    path = os.path.join(DATA, name)
    n = 0
    max_tokens = 0
    first = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i < 4:
                first.append(line.rstrip()[:60])
            tok = line.split()
            if len(tok) > max_tokens:
                max_tokens = len(tok)
            n += 1
    print(f"== {name} ==")
    print("  lines:", n)
    for l in first:
        print("   ", l)
    print("  max tokens in a line:", max_tokens)

# ml-20m
p20 = os.path.join(DATA, "ml-20m")
files = [f for f in os.listdir(p20) if f.endswith(".txt")]
print("== ml-20m dir ==", files)
for f in files:
    path = os.path.join(p20, f)
    n = 0
    first = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            if i < 3:
                first.append(line.rstrip()[:60])
            n += 1
            if n > 2000000:
                break
    print(f"  {f}: lines(sampled)={n}")
    for l in first:
        print("   ", l)
