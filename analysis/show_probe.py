# -*- coding: utf-8 -*-
"""Pretty-print the routing probe results for the report."""
import json
import sys

path = sys.argv[1]
d = json.load(open(path, encoding="utf-8"))

print(f"device={d['device']} torch={d['torch']} params={d['params']} "
      f"train={d['train_samples']} epochs={d['epochs']} time_s={d['time_s']}")
print(f"energy_norm={ {k: round(v,3) for k,v in d['energy_norm'].items()} }")

names = list(d["test_sets"].keys())
print("\n{:16s} | {:>8s} {:>8s} {:>8s}".format("test set", "dense", "gated", "routed"))
print("-" * 52)
for name in names:
    e = d["test_sets"][name]
    row = [e["norm_mse"][h] for h in ("dense", "gated", "routed")]
    print("{:16s} | {:8.4f} {:8.4f} {:8.4f}".format(name, *row))

print("\nDegradation vs allhold (norm MSE ratio - 1):")
for name, dd in d["degradation"].items():
    print("  {:14s} dense={:+.3f} gated={:+.3f} routed={:+.3f}".format(
        name, dd["dense"], dd["gated"], dd["routed"]))

print("\nRouter evidence (normalized per-branch reconstruction energy, mean):")
print("  {:16s} | {:>8s} {:>8s} {:>9s} {:>7s}".format("test set", "per", "tran", "long", "glob"))
for name in names:
    e = d["test_sets"][name]
    ev = e["router_evidence"]
    print("  {:16s} | {:8.2f} {:8.2f} {:9.2f} {:7.2f}".format(
        name, ev["periodic"], ev["transient"], ev["longrange"], ev["global"]))

print("\nRouter invocation rate (fraction of samples each branch is active):")
print("  {:16s} | {:>8s} {:>8s} {:>9s} {:>7s}".format("test set", "per", "tran", "long", "glob"))
for name in names:
    e = d["test_sets"][name]
    m = e["active_mask"]
    print("  {:16s} | {:8.2f} {:8.2f} {:9.2f} {:7.2f}".format(
        name, m["periodic"], m["transient"], m["longrange"], m["global"]))
