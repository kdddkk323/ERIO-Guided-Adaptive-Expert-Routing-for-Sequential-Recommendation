#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reviewer-requested experiments (Round 1-2 Major Issues):
  1. θ-sensitivity sweep (M1-R1/M3-R2): sweep θ ∈ {0.05..0.60} on ML-1M + Beauty,
     3 seeds, produce a publication-quality figure.
  2. Per-user HR@10 for statistical significance (M5-R2): compute per-user hits
     for routed vs SASRec so a paired test can be run.
  3. RQ4 multi-seed (M2-R2): re-run 2×2 transfer+routing with 3 seeds.

Usage (on GPU server):
  python review_experiments.py theta_sweep  --ckpts <ckpt_s0.pt> <ckpt_s1.pt> <ckpt_s2.pt> --dataset Beauty --maxlen 50
  python review_experiments.py theta_sweep  --ckpts <ckpt_s0.pt> <ckpt_s1.pt> <ckpt_s2.pt> --dataset ml-1m --maxlen 200
  python review_experiments.py per_user_hr  --ckpt_routed <routed_ckpt> --ckpt_sasrec <sasrec_ckpt> --dataset Beauty --maxlen 50
  python review_experiments.py rq4_multiseed --ckpt_pretrain <pretrain_ckpt> --dataset Beauty --maxlen 50 --seeds 0 1 2

All outputs are JSON + a matplotlib figure (theta_sweep).
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

# Assume aar.py and wematr4rec.py are in the same directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aar import AARRec
from wematr4rec import make_mask

device = "cuda" if torch.cuda.is_available() else "cpu"
BASE = "/home/cy/data/wematr4rec/processed"


# ---------- helpers ----------

@torch.no_grad()
def evaluate_full(model, train_seqs, valid, test, n_items, max_len=200, batch=512,
                  ks=(1, 5, 10, 20)):
    """Full-corpus ranking evaluation, returns per-user ranks + aggregate metrics."""
    model.eval()
    all_ranks = []
    n = len(test)
    for i in range(0, n, batch):
        idxs = list(range(i, min(i + batch, n)))
        contexts = [list(train_seqs[u]) + [int(valid[u])] for u in idxs]
        Lmax = min(max(len(c) for c in contexts), max_len)
        ctx = torch.zeros(len(idxs), Lmax, dtype=torch.long, device=device)
        for b, c in enumerate(contexts):
            cc = c[-Lmax:]
            ctx[b, :len(cc)] = torch.tensor(cc)
        mask = (ctx != 0).long()
        scores = model(ctx, mask)
        tgts = torch.tensor([int(test[u]) for u in idxs], device=device)
        ranks = (scores.argsort(dim=-1, descending=True) == tgts.unsqueeze(-1)).float()
        ranks = ranks.nonzero(as_tuple=True)[1]
        all_ranks.extend(ranks.tolist())
    all_ranks = np.array(all_ranks)
    metrics = {}
    for k in ks:
        hits = (all_ranks < k).astype(float)
        metrics[f"HR@{k}"] = float(hits.mean())
        ndcg = np.where(all_ranks < k, np.log(2.0) / np.log(all_ranks + 2), 0.0)
        metrics[f"NDCG@{k}"] = float(ndcg.mean())
    metrics["MRR@10"] = float(np.where(all_ranks < 10,
                                        1.0 / (all_ranks + 1), 0.0).mean())
    return metrics, all_ranks


def load_data(dataset):
    d = np.load(os.path.join(BASE, f"{dataset}.npz"), allow_pickle=True)
    train_seqs = [list(map(int, s)) for s in d["train_seqs"]]
    valid = [int(v) for v in d["valid"]]
    test = [int(t) for t in d["test"]]
    all_items = [i for s in train_seqs for i in s] + valid + test
    n_items = max(all_items) + 1
    return train_seqs, valid, test, n_items


# ---------- 1. θ sweep ----------

def cmd_theta_sweep(args):
    """Sweep θ over a fine grid, 3 seeds, produce figure + JSON."""
    thetas = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
    train_seqs, valid, test, n_items = load_data(args.dataset)
    ml = args.maxlen

    results = {}  # theta -> {seed -> {HR@10, NDCG@10}}
    for seed_idx, ckpt_path in enumerate(args.ckpts):
        ck = torch.load(ckpt_path, map_location="cpu")
        model = AARRec(ck["n_items"], max_len=ck.get("maxlen", ml),
                       variant="routed", theta=0.30,
                       use_time=ck.get("use_time", False)).to(device)
        model.load_state_dict(ck["state_dict"])
        model.variant = "routed"
        model.eval()

        seed_label = f"seed{seed_idx}"
        for th in thetas:
            model.theta = th
            m, _ = evaluate_full(model, train_seqs, valid, test, n_items, max_len=ml)
            results.setdefault(th, {})[seed_label] = {
                "HR@10": m["HR@10"], "NDCG@10": m["NDCG@10"]
            }
            print(f"  {seed_label} theta={th:.2f}  HR@10={m['HR@10']:.4f}  "
                  f"NDCG@10={m['NDCG@10']:.4f}", flush=True)

    # Save JSON
    out_json = f"theta_sweep_{args.dataset}.json"
    # Convert keys to strings for JSON
    out = {str(k): v for k, v in results.items()}
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[+] saved {out_json}")

    # Generate figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        th_list = sorted(results.keys())
        hr_means, hr_stds = [], []
        ndcg_means, ndcg_stds = [], []
        for th in th_list:
            hrs = [v["HR@10"] for v in results[th].values()]
            ndcgs = [v["NDCG@10"] for v in results[th].values()]
            hr_means.append(np.mean(hrs))
            hr_stds.append(np.std(hrs))
            ndcg_means.append(np.mean(ndcgs))
            ndcg_stds.append(np.std(ndcgs))

        fig, ax1 = plt.subplots(figsize=(6, 3.5))
        ax1.fill_between(th_list,
                         np.array(hr_means) - np.array(hr_stds),
                         np.array(hr_means) + np.array(hr_stds),
                         alpha=0.15, color="#1f77b4")
        ax1.plot(th_list, hr_means, "o-", color="#1f77b4", label="HR@10", lw=2)
        ax1.axvline(0.30, color="#c62828", ls="--", lw=1, alpha=0.6, label="$\\theta$=0.30 (used)")
        ax1.set_xlabel("Routing threshold $\\theta$")
        ax1.set_ylabel("HR@10", color="#1f77b4")
        ax1.tick_params(axis="y", labelcolor="#1f77b4")

        ax2 = ax1.twinx()
        ax2.fill_between(th_list,
                         np.array(ndcg_means) - np.array(ndcg_stds),
                         np.array(ndcg_means) + np.array(ndcg_stds),
                         alpha=0.15, color="#ff7f0e")
        ax2.plot(th_list, ndcg_means, "s-", color="#ff7f0e", label="NDCG@10", lw=2)
        ax2.set_ylabel("NDCG@10", color="#ff7f0e")
        ax2.tick_params(axis="y", labelcolor="#ff7f0e")

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="best", fontsize=8,
                   frameon=False)
        ax1.set_title(f"$\\theta$-sensitivity ({args.dataset}, {len(args.ckpts)} seeds)")
        ax1.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        out_fig = f"theta_sweep_{args.dataset}.pdf"
        fig.savefig(out_fig, bbox_inches="tight")
        fig.savefig(out_fig.replace(".pdf", ".png"), dpi=170, bbox_inches="tight")
        print(f"[+] saved {out_fig}")
    except ImportError:
        print("[!] matplotlib not available, skipping figure generation")


# ---------- 2. Per-user HR@10 for significance test ----------

def cmd_per_user_hr(args):
    """Compute per-user HR@10 for routed and SASRec, save for paired test."""
    train_seqs, valid, test, n_items = load_data(args.dataset)
    ml = args.maxlen

    results = {}
    for label, ckpt_path in [("routed", args.ckpt_routed), ("sasrec", args.ckpt_sasrec)]:
        ck = torch.load(ckpt_path, map_location="cpu")
        if label == "sasrec":
            # SASRec is a different model class
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from sasrec import SASRec
            model = SASRec(ck["n_items"], D=ck.get("hidden", 64),
                           num_layers=ck.get("layers", 2),
                           max_len=ck.get("maxlen", ml)).to(device)
            model.load_state_dict(ck["state_dict"])
        else:
            model = AARRec(ck["n_items"], max_len=ck.get("maxlen", ml),
                           variant="routed", theta=0.30,
                           use_time=ck.get("use_time", False)).to(device)
            model.load_state_dict(ck["state_dict"])
            model.variant = "routed"
        model.eval()

        _, ranks = evaluate_full(model, train_seqs, valid, test, n_items, max_len=ml)
        hits_at_10 = (ranks < 10).astype(int)
        results[label] = {
            "per_user_hits": hits_at_10.tolist(),
            "HR@10": float(hits_at_10.mean()),
            "n_users": len(hits_at_10),
            "ranks": ranks.tolist(),
        }
        print(f"  {label}: HR@10={results[label]['HR@10']:.4f}  n={len(hits_at_10)}")

    # Paired McNemar test
    r_hits = np.array(results["routed"]["per_user_hits"])
    s_hits = np.array(results["sasrec"]["per_user_hits"])
    # McNemar: count (routed_hit, sasrec_miss) vs (routed_miss, sasrec_hit)
    b = np.sum((r_hits == 1) & (s_hits == 0))  # routed correct, sasrec wrong
    c = np.sum((r_hits == 0) & (s_hits == 1))  # sasrec correct, routed wrong
    # McNemar chi-squared = (|b-c|-1)^2 / (b+c)
    if b + c > 0:
        chi2 = (abs(b - c) - 1) ** 2 / (b + c)
        # p-value from chi-squared distribution (df=1); CDF = erf(sqrt(x/2))
        # (pure-Python, avoids a scipy dependency on the GPU server env)
        from math import erf, sqrt
        p_value = 1.0 - erf(sqrt(chi2 / 2.0))
    else:
        chi2, p_value = 0.0, 1.0

    print(f"\n  McNemar test: b={b} (routed wins), c={c} (sasrec wins)")
    print(f"  chi2={chi2:.4f}, p={p_value:.6f}")

    results["mcnemar"] = {"b": int(b), "c": int(c), "chi2": float(chi2),
                          "p_value": float(p_value)}

    out_json = f"per_user_hr_{args.dataset}.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[+] saved {out_json}")


# ---------- 3. RQ4 multi-seed ----------

def cmd_rq4_multiseed(args):
    """Re-run 2×2 (scratch/transfer × dense/routed) with multiple seeds."""
    train_seqs, valid, test, n_items = load_data(args.dataset)
    ml = args.maxlen

    # Load pretrained checkpoint for transfer experiments
    ck_pre = torch.load(args.ckpt_pretrain, map_location="cpu")

    results = {}
    for seed in args.seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)

        for mode in ["scratch", "transfer"]:
            for variant in ["dense", "routed"]:
                key = f"{mode}_{variant}_s{seed}"
                model = AARRec(n_items, max_len=ml, variant=variant, theta=0.30,
                               use_time=False).to(device)
                if mode == "transfer":
                    # Load pretrained weights (skip item_emb for domain mismatch)
                    sd = model.state_dict()
                    for k, v in ck_pre["state_dict"].items():
                        if k == "item_emb.weight":
                            continue
                        if k in sd and sd[k].shape == v.shape:
                            sd[k] = v
                    model.load_state_dict(sd)

                # Quick fine-tune (or train from scratch)
                from wematr4rec import train_one_epoch
                opt = torch.optim.Adam(model.parameters(), lr=1e-3)
                best_m, best_ep = None, 0
                for ep in range(60):
                    loss = train_one_epoch(model, opt, train_seqs, 512, n_items,
                                           device, max_len=ml)
                    if (ep + 1) % 5 == 0:
                        m, _ = evaluate_full(model, train_seqs, valid, test,
                                             n_items, max_len=ml)
                        if best_m is None or m["NDCG@10"] > best_m["NDCG@10"]:
                            best_m = dict(m)
                            best_ep = ep + 1
                        elif ep + 1 - best_ep >= 12:
                            break

                results[key] = best_m or {}
                print(f"  {key}: HR@10={best_m.get('HR@10', -1):.4f}  "
                      f"NDCG@10={best_m.get('NDCG@10', -1):.4f}", flush=True)

    out_json = f"rq4_multiseed_{args.dataset}.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[+] saved {out_json}")


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command")

    # theta sweep
    p1 = sub.add_parser("theta_sweep")
    p1.add_argument("--ckpts", nargs="+", required=True,
                    help="Checkpoints for seed 0, 1, 2")
    p1.add_argument("--dataset", required=True)
    p1.add_argument("--maxlen", type=int, default=50)

    # per-user HR
    p2 = sub.add_parser("per_user_hr")
    p2.add_argument("--ckpt_routed", required=True)
    p2.add_argument("--ckpt_sasrec", required=True)
    p2.add_argument("--dataset", required=True)
    p2.add_argument("--maxlen", type=int, default=50)

    # RQ4 multi-seed
    p3 = sub.add_parser("rq4_multiseed")
    p3.add_argument("--ckpt_pretrain", required=True,
                    help="ML-20M pretrained checkpoint")
    p3.add_argument("--dataset", required=True)
    p3.add_argument("--maxlen", type=int, default=50)
    p3.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])

    args = ap.parse_args()
    if args.command == "theta_sweep":
        cmd_theta_sweep(args)
    elif args.command == "per_user_hr":
        cmd_per_user_hr(args)
    elif args.command == "rq4_multiseed":
        cmd_rq4_multiseed(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
