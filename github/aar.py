# -*- coding: utf-8 -*-
"""
AAR: Assumption-Aware Routing for Sequential Recommendation (Phase 1).

Parallel expert bank + evidence-based sparse routing.
  experts : FFT(periodic) | Wavelet(local) | Mamba(long-range) | Attention(global)
  evidence: input-domain statistics per expert (no assumption labels needed):
      E_fft   = spectral concentration of the activation sequence
      E_wave  = local detail energy ratio (jumpiness)
      E_mamba = long-lag autocorrelation (long-range persistence)
      E_glob  = normalized variance (global structure)
  routing : threshold on normalized evidence -> sparse r_k
      f(x) = sum_k r_k(x) * E_k(x),  r_k ~= 0 when assumption of k is violated
  variants (three-way fusion ablation):
      dense  : static equal weights (all experts always on)
      gated  : input-conditioned soft gate (learned, like a GLU gate)
      routed : evidence-threshold sparse routing
Prediction: gather last valid step, inner product with item embedding.
Training/eval reused from wematr4rec.py (predict-last-item + full-corpus ranking).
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
import torch.nn.functional as F

from wematr4rec import (MambaBlock, evaluate, haar_approx_2level, make_mask,
                        train_one_epoch)


# ------------------------------------------------------------- experts
class FFTExpert(nn.Module):
    def __init__(self, D, max_len=200):
        super().__init__()
        self.D = D
        self.cfilter = nn.Parameter(torch.randn(max_len // 2 + 1, D) * 0.05)

    def forward(self, x):
        B, L, D = x.shape
        Ff = torch.fft.rfft(x, dim=1)
        Ff = Ff * self.cfilter[:L // 2 + 1].unsqueeze(0)
        xf = torch.fft.irfft(Ff, n=L, dim=1)
        return xf + x  # residual


class WaveletExpert(nn.Module):
    def __init__(self, D):
        super().__init__()
        self.conv = nn.Conv1d(D, D, 3, padding=1)
        self.proj = nn.Linear(D, D)

    def forward(self, x):
        B, L, D = x.shape
        xw = haar_approx_2level(x.transpose(1, 2))          # (B,D,L')
        xw = F.gelu(self.conv(xw))
        xw = F.interpolate(xw, size=L, mode="linear", align_corners=False)
        return self.proj(xw.transpose(1, 2)) + x


class AttentionExpert(nn.Module):
    def __init__(self, D, num_heads=4):
        super().__init__()
        self.mha = nn.MultiheadAttention(D, num_heads, batch_first=True)

    def forward(self, x):
        a = self.mha(x, x, x, need_weights=False)[0]
        return a + x


# ------------------------------------------------------------- evidence
def evidence_stats(x):
    """x: (B,L,D) embedded. Returns dict of per-sample evidence (B,)."""
    s = x.pow(2).mean(-1)                        # (B,L) activation energy per step
    B, L = s.shape
    ev = {}
    # FFT spectral concentration (periodicity strength)
    sf = torch.fft.rfft(s - s.mean(-1, keepdim=True), dim=-1)
    mag = sf.abs()
    total = mag.sum(-1).clamp_min(1e-8)
    peak = mag.max(-1).values
    ev["fft"] = (peak / total).clamp(0, 1)
    # Wavelet local detail energy ratio (jumpiness)
    if L >= 2:
        diff2 = (s[:, 1:] - s[:, :-1]).pow(2).mean(-1)
        var = s.var(-1).clamp_min(1e-8)
        ev["wave"] = (diff2 / var).clamp(0, 3)
    else:
        ev["wave"] = torch.zeros(B, device=x.device)
    # Mamba long-lag autocorrelation (long-range persistence)
    half = max(1, L // 2)
    a, b = s[:, :half], s[:, -half:]
    am = a - a.mean(-1, keepdim=True)
    bm = b - b.mean(-1, keepdim=True)
    denom = (am.pow(2).sum(-1) * bm.pow(2).sum(-1)).sqrt().clamp_min(1e-8)
    corr = (am * bm).sum(-1) / denom
    ev["mamba"] = corr.clamp(0, 1)
    # global normalized variance
    ev["global"] = (var / (s.pow(2).mean(-1) + 1e-8)).clamp(0, 1)
    return torch.stack([ev[k] for k in ["fft", "wave", "mamba", "global"]], -1)  # (B,4)


# ------------------------------------------------------------- time support
TIME_CHANNELS = [("month", 12), ("weekday", 7), ("hour", 24), ("seg", 4),
                 ("holiday", 2), ("gap", 32)]


def time_bucket(gap):
    """Quantize inter-event time gaps (seconds) into log buckets."""
    return torch.log10(gap.clamp(min=0).float() + 1.0).mul(4.0).long().clamp(0, 31)


def build_tfeat(cal_rows, times_rows, Lmax, device):
    """Build (B, Lmax, 6) time-feature tensor from context-aligned calendar
    (5 channels) + inter-event gap bucket (channel 5)."""
    B = len(cal_rows)
    tfeat = torch.zeros(B, Lmax, 6, dtype=torch.long, device=device)
    for b in range(B):
        cal = cal_rows[b]
        ts = times_rows[b]
        L = min(len(cal), Lmax)
        for k in range(5):
            tfeat[b, :L, k] = torch.tensor([c[k] for c in cal[:L]])
        g = [0] + [max(0, ts[i] - ts[i - 1]) for i in range(1, len(ts))]
        tfeat[b, :L, 5] = time_bucket(torch.tensor(g[:L]))
    return tfeat


def train_one_epoch_ts(model, opt, train_seqs, train_times, train_cal, batch_size,
                       n_items, device, max_len=200):
    model.train()
    total = 0.0
    n = 0
    order = list(range(len(train_seqs)))
    random.shuffle(order)
    for i in range(0, len(order), batch_size):
        idxs = order[i:i + batch_size]
        seqs = [train_seqs[j] for j in idxs]
        times = [train_times[j] for j in idxs]
        cals = [train_cal[j] for j in idxs]
        Lmax = min(max(len(s) for s in seqs), max_len)
        pad = torch.zeros(len(idxs), Lmax, dtype=torch.long, device=device)
        tgt = torch.zeros(len(idxs), dtype=torch.long, device=device)
        cal_ctx, time_ctx = [], []
        for b, s in enumerate(seqs):
            s = s[-Lmax:]
            if len(s) > 1:
                pad[b, :len(s) - 1] = torch.tensor(s[:-1])
                tgt[b] = s[-1]
                cal_ctx.append(cals[b][-Lmax:][:len(s) - 1])
                time_ctx.append(times[b][-Lmax:][:len(s) - 1])
            else:
                cal_ctx.append([])
                time_ctx.append([])
        mask = make_mask(pad, n_items)
        tfeat = build_tfeat(cal_ctx, time_ctx, Lmax, device)
        scores = model(pad, mask, time=tfeat)
        loss = F.cross_entropy(scores, tgt)
        if not torch.isfinite(loss):
            print("  WARN non-finite loss, skip", flush=True)
            continue
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            print("  WARN non-finite params, abort", flush=True)
            return float("nan")
        total += loss.item()
        n += 1
    return total / max(n, 1)


@torch.no_grad()
def evaluate_ts(model, train_seqs, train_times, train_cal, valid, valid_times,
                valid_cal, test, n_items, device, ks=(1, 5, 10, 20), max_len=200,
                batch=512):
    model.eval()
    metrics = {f"HR@{k}": [] for k in ks}
    metrics.update({f"NDCG@{k}": [] for k in ks})
    metrics.update({f"MRR@{k}": [] for k in ks})
    n = len(test)
    for i in range(0, n, batch):
        idxs = list(range(i, min(i + batch, n)))
        contexts = [list(train_seqs[u]) + [int(valid[u])] for u in idxs]
        ctimes = [list(train_times[u]) + [int(valid_times[u])] for u in idxs]
        ccals = [list(train_cal[u]) + [list(valid_cal[u])] for u in idxs]
        Lmax = min(max(len(c) for c in contexts), max_len)
        ctx = torch.zeros(len(idxs), Lmax, dtype=torch.long, device=device)
        cal_ctx, time_ctx = [], []
        for b, c in enumerate(contexts):
            cc = c[-Lmax:]
            ctx[b, :len(cc)] = torch.tensor(cc)
            cal_ctx.append(ccals[b][-Lmax:])
            time_ctx.append(ctimes[b][-Lmax:])
        mask = (ctx != 0).long()
        tfeat = build_tfeat(cal_ctx, time_ctx, Lmax, device)
        scores = model(ctx, mask, time=tfeat)
        tgts = torch.tensor([int(test[u]) for u in idxs], device=device)
        ranks = (scores.argsort(dim=-1, descending=True) == tgts.unsqueeze(-1)).float()
        ranks = ranks.nonzero(as_tuple=True)[1]
        for b, r in enumerate(ranks.tolist()):
            for k in ks:
                hit = 1 if r < k else 0
                metrics[f"HR@{k}"].append(hit)
                ndcg = math.log(2.0) / math.log(r + 2) if r < k else 0.0
                metrics[f"NDCG@{k}"].append(ndcg)
                metrics[f"MRR@{k}"].append((1.0 / (r + 1)) if r < k else 0.0)
    return {k: float(np.mean(v)) for k, v in metrics.items()}


# ------------------------------------------------------------- router / fusion
class AARRec(nn.Module):
    def __init__(self, n_items, D=64, num_heads=4, max_len=200, variant="routed",
                 theta=0.30, use_time=False, subset=None, p_random=0.25):
        super().__init__()
        self.D = D
        self.variant = variant
        self.theta = theta
        self.use_time = use_time
        self.p_random = p_random
        self.item_emb = nn.Embedding(n_items, D, padding_idx=0)
        if use_time:
            # cyclic sinusoidal calendar (month/weekday/hour/seg) + holiday emb + gap emb
            self.cal_proj = nn.Linear(2 * 4, D)      # 4 cyclic channels x (sin, cos)
            self.holiday_emb = nn.Embedding(2, D)
            self.gap_emb = nn.Embedding(32, D)
        self.dropout = nn.Dropout(0.2)
        self.ln_emb = nn.LayerNorm(D)
        self.experts = nn.ModuleDict({
            "fft": FFTExpert(D, max_len),
            "wave": WaveletExpert(D),
            "mamba": MambaBlock(D),
            "global": AttentionExpert(D, num_heads),
        })
        self.order = ["fft", "wave", "mamba", "global"]
        if variant == "subset":
            names = subset.split(",") if subset else self.order
            assert all(n in self.order for n in names), subset
            self.register_buffer(
                "subset_mask",
                torch.tensor([1.0 if n in names else 0.0 for n in self.order]))
        if variant == "gated":
            self.gate = nn.Sequential(nn.Linear(4 * D, 64), nn.ReLU(), nn.Linear(64, 4))
        self.out_ln = nn.LayerNorm(D)

    def expert_outputs(self, x):
        return [self.experts[k](x) for k in self.order]

    def weights(self, outs, evidence=None):
        if self.variant == "dense":
            r = torch.ones(outs[0].shape[0], 4, device=outs[0].device) / 4.0
            return r, evidence
        if self.variant == "gated":
            z = torch.cat(outs, -1).mean(1)      # (B,4D)
            r = torch.softmax(self.gate(z), -1)
            return r, evidence
        if self.variant == "subset":
            # fixed expert subset, uniform weight over members (evidence ignored)
            m = self.subset_mask.to(outs[0].device).float()
            r = m / m.sum().clamp_min(1e-8)
            r = r.expand(outs[0].shape[0], 4)
            return r, evidence
        if self.variant == "random":
            # random routing control: per-sample independent Bernoulli(p_random) mask,
            # empty-mask fallback + normalization IDENTICAL to routed below.
            # p_random default 0.25 => E[mask size]=1, matching the degenerate routed
            # mask (one expert on) it is compared against.
            r = (torch.rand(outs[0].shape[0], 4, device=outs[0].device)
                 < self.p_random).float()
            has = r.any(-1)
            fb = torch.ones_like(r) / 4.0
            r = torch.where(has.unsqueeze(-1), r, fb)
            r = r / r.sum(-1, keepdim=True).clamp_min(1e-8)
            return r, evidence
        # routed: evidence-threshold sparse
        r = (evidence > self.theta).float()
        has = r.any(-1)
        fb = torch.ones_like(r) / 4.0
        r = torch.where(has.unsqueeze(-1), r, fb)
        r = r / r.sum(-1, keepdim=True).clamp_min(1e-8)
        return r, evidence

    def forward(self, seq, mask, time=None, return_evidence=False):
        x = self.item_emb(seq)
        if self.use_time and time is not None:
            x = x + self._time_encoding(time)
        x = self.dropout(x)
        x = self.ln_emb(x)
        ev = evidence_stats(x)
        outs = self.expert_outputs(x)            # list of (B,L,D)
        r, _ = self.weights(outs, ev)            # (B,4)
        h = sum(ri.unsqueeze(-1).unsqueeze(-1) * o for ri, o in zip(r.unbind(-1), outs))
        h = self.out_ln(h)
        lengths = mask.sum(dim=1).long() - 1
        last = lengths.clamp(min=0).unsqueeze(-1).unsqueeze(-1)
        h_final = h.gather(1, last.expand(-1, -1, self.D)).squeeze(1)
        scores = h_final @ self.item_emb.weight.t()
        if return_evidence:
            return scores, r, ev
        return scores

    def _time_encoding(self, t):
        """t: (B,L,6) = [month, weekday, hour, seg, holiday, gap_bucket].
        Cyclic sinusoidal encoding for the 4 periodic channels (expresses
        periodic-frequency relationships), plus holiday and gap embeddings."""
        periods = torch.tensor([12.0, 7.0, 24.0, 4.0], device=t.device)
        cyc = t[..., :4].float()
        ang = 2.0 * math.pi * cyc / periods
        cyclic = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)  # (B,L,8)
        return (self.cal_proj(cyclic)
                + self.holiday_emb(t[..., 4])
                + self.gap_emb(t[..., 5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--variant", default="routed",
                    choices=["dense", "gated", "routed", "subset", "random"])
    ap.add_argument("--subset", default="",
                    help="comma list from fft,wave,mamba,global for variant=subset")
    ap.add_argument("--p-random", type=float, default=0.25,
                    help="per-expert Bernoulli p for variant=random")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--maxlen", type=int, default=200)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--theta", type=float, default=0.30)
    ap.add_argument("--use_time", action="store_true")
    ap.add_argument("--from_ts", action="store_true",
                    help="load item sequences from ts_npz too (same data as use_time)")
    ap.add_argument("--ts_npz", default="/home/cy/data/wematr4rec/processed/ml-1m-ts.npz")
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--save", default="")
    ap.add_argument("--load", default="")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    base = "/home/cy/data/wematr4rec/processed"
    train_times = valid_times = test_times = None
    train_cal = valid_cal = test_cal = None
    if args.use_time or args.from_ts:
        # item sequences AND times come from the same timestamped source
        d = np.load(args.ts_npz, allow_pickle=True)
        train_seqs = [list(map(int, s)) for s in d["train_seqs"]]
        valid = [int(v) for v in d["valid"]]
        test = [int(t) for t in d["test"]]
        if args.use_time:
            train_times = [list(map(int, s)) for s in d["train_times"]]
            valid_times = [int(v) for v in d["valid_times"]]
            test_times = [int(t) for t in d["test_times"]]
            train_cal = [[list(map(int, v)) for v in c] for c in d["train_cal"]]
            valid_cal = [list(map(int, c)) for c in d["valid_cal"]]
            test_cal = [list(map(int, c)) for c in d["test_cal"]]
    else:
        d = np.load(os.path.join(base, f"{args.dataset}.npz"), allow_pickle=True)
        train_seqs = [list(map(int, s)) for s in d["train_seqs"]]
        valid = [int(v) for v in d["valid"]]
        test = [int(t) for t in d["test"]]
    all_items = [i for s in train_seqs for i in s] + valid + test
    n_items = max(all_items) + 1
    print(f"dataset={args.dataset} variant={args.variant} seed={args.seed} "
          f"use_time={args.use_time} users={len(train_seqs)} items={n_items} "
          f"device={device}", flush=True)

    model = AARRec(n_items, max_len=args.maxlen, variant=args.variant,
                   theta=args.theta, use_time=args.use_time,
                   subset=(args.subset or None), p_random=args.p_random).to(device)
    if args.load:
        ck = torch.load(args.load, map_location="cpu")
        sd = model.state_dict()
        for k, v in ck["state_dict"].items():
            if k in sd and sd[k].shape == v.shape and k != "item_emb.weight":
                sd[k] = v
        model.load_state_dict(sd)
        print("transfer-load ok (skip item_emb)", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    t0 = time.time()
    best = None
    best_ep = 0
    for ep in range(args.epochs):
        if args.use_time:
            loss = train_one_epoch_ts(model, opt, train_seqs, train_times, train_cal,
                                      args.batch, n_items, device, max_len=args.maxlen)
        else:
            loss = train_one_epoch(model, opt, train_seqs, args.batch, n_items, device,
                                   max_len=args.maxlen)
        if not math.isfinite(loss):
            print("aborting: non-finite loss", flush=True)
            break
        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1:
            if args.use_time:
                m = evaluate_ts(model, train_seqs, train_times, train_cal, valid,
                                valid_times, valid_cal, test, n_items, device,
                                max_len=args.maxlen, batch=args.batch)
            else:
                m = evaluate(model, train_seqs, valid, test, n_items, device,
                             max_len=args.maxlen, batch=args.batch)
            print(f"  ep{ep+1} loss={loss:.4f} " + " ".join(
                f"{k}={v:.4f}" for k, v in m.items()), flush=True)
            if best is None or m["NDCG@10"] > best["NDCG@10"]:
                best = dict(m)
                best_ep = ep + 1
                if args.save:
                    torch.save({"state_dict": model.state_dict(), "n_items": n_items,
                                "maxlen": args.maxlen, "variant": args.variant,
                                "theta": args.theta, "use_time": args.use_time}, args.save)
            elif ep + 1 - best_ep >= args.patience:
                print(f"  early stop at ep{ep+1} (best ep{best_ep})", flush=True)
                break
    best["loss"] = loss
    best["epochs_run"] = ep + 1
    best["time_s"] = round(time.time() - t0, 1)
    best["variant"] = args.variant
    best["dataset"] = args.dataset
    best["seed"] = args.seed
    if args.variant == "subset":
        best["subset"] = args.subset
    if args.variant == "random":
        best["p_random"] = args.p_random

    # evidence report over all test contexts
    model.eval()
    evs = []
    with torch.no_grad():
        for u in range(0, len(test), 512):
            idxs = list(range(u, min(u + 512, len(test))))
            contexts = [list(train_seqs[i]) + [valid[i]] for i in idxs]
            Lmax = min(max(len(c) for c in contexts), args.maxlen)
            ctx = torch.zeros(len(idxs), Lmax, dtype=torch.long, device=device)
            for b, c in enumerate(contexts):
                cc = c[-Lmax:]
                ctx[b, :len(cc)] = torch.tensor(cc)
            mask = (ctx != 0).long()
            xe = model.dropout(model.ln_emb(model.item_emb(ctx)))
            evs.append(evidence_stats(xe).mean(0).cpu())
    ev_mean = torch.stack(evs).mean(0).tolist()
    best["evidence_mean"] = {k: round(v, 3) for k, v in zip(model.order, ev_mean)}
    print("EVIDENCE", json.dumps(best["evidence_mean"]), flush=True)

    with open(args.out, "w") as f:
        json.dump(best, f, indent=2)
    print("BEST", json.dumps(best), flush=True)


if __name__ == "__main__":
    main()
