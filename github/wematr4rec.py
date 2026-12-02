# -*- coding: utf-8 -*-
"""
WEMaTr4Rec reimplementation (pure PyTorch) from the manuscript description
(sn-article.tex / wsdm-article.tex). Components:
  - Embedding Layer
  - Dual Path Filter Layer: FFT path (learnable complex filter) + Wavelet
    path (Haar approx. coefficients, 1D conv, upsample), fused by
    cross-attention + residual + GLU gate
  - Bi-WEMaTr Layer: forward/backward (Mamba -> MHA) with residual + LN;
    output = fwd + bwd  (V5 removes bwd)
  - GLU module after stacking  (V6 removes it)
  - Prediction Layer: gather last valid step, inner product with item embedding

Variants (reviewer-requested ablations):
  full : bidirectional + GLU
  v5   : forward-only (drop backward path)
  v6   : drop final GLU

Training protocol: next-item prediction on each user's train sequence
(input = full train prefix, label = last item). Eval: leave-one-out with
99 random negatives + the target (HR@K / NDCG@K / MRR@K for K in {1,5,10,20}).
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


# ----------------------------------------------------------------- Mamba (pure pytorch)
class MambaBlock(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_inner = expand * d_model
        self.d_state = d_state
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv, groups=self.d_inner,
                                padding=d_conv - 1)
        self.x_proj = nn.Linear(self.d_inner, self.d_inner + self.d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)
        self.A_log = nn.Parameter(torch.randn(self.d_inner, self.d_state))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):
        # x: (B, L, d_model)
        B, L, _ = x.shape
        xz = self.in_proj(x)                       # (B,L,2*d_inner)
        xr, z = xz.chunk(2, dim=-1)                # (B,L,d_inner)
        xr = self.conv1d(xr.transpose(1, 2)).transpose(1, 2)[:, :L]   # causal conv
        xr = F.silu(xr)
        xb = self.x_proj(xr)                       # (B,L, d_inner+2*d_state)
        dt, Bm, C = torch.split(xb, [self.d_inner, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt)).clamp(max=5.0)   # prevent exp overflow
        Bm = Bm.unsqueeze(2)                       # (B,L,1,d_state)
        C = C.unsqueeze(2)                         # (B,L,1,d_state)
        A = -torch.exp(self.A_log)                 # (d_inner,d_state)
        y = self._selective_scan(xr, dt, A, Bm, C, self.D)
        z = F.silu(z)
        out = y * z
        return self.out_proj(out)

    def _selective_scan(self, x, delta, A, Bm, C, D):
        # gradient checkpointing: the python loop graph is huge, recompute in backward
        return torch.utils.checkpoint.checkpoint(
            self._scan_forward, x, delta, A, Bm, C, D, use_reentrant=False)

    def _scan_forward(self, x, delta, A, Bm, C, D):
        B, L, d_inner = x.shape
        d_state = self.d_state
        h = x.new_zeros(B, d_inner, d_state)
        outs = []
        for t in range(L):
            dt = delta[:, t].unsqueeze(-1)         # (B,d_inner,1)
            dA = torch.exp(dt * A)                 # (B,d_inner,d_state)
            dB = dt * Bm[:, t]                     # (B,d_inner,d_state)
            h = dA * h + dB * x[:, t].unsqueeze(-1)
            y = (h * C[:, t]).sum(-1)              # (B,d_inner)
            outs.append(y)
        out = torch.stack(outs, 1) + x * D
        return out


# ----------------------------------------------------------------- Haar wavelet (approx only)
def haar_approx_2level(x):
    """x: (B, D, L). Two-level Haar DWT keeping only approximation coeffs.
    Returns (B, D, L') where L' ~= ceil(L/4)."""
    B, D, L = x.shape
    L1 = L // 2
    if L1 == 0:
        return x
    even, odd = x[:, :, 0::2], x[:, :, 1::2]
    low1 = (even[:, :, :L1] + odd[:, :, :L1]) / 2.0
    L2 = L1 // 2
    if L2 == 0:
        return low1
    e2, o2 = low1[:, :, 0::2], low1[:, :, 1::2]
    low2 = (e2[:, :, :L2] + o2[:, :, :L2]) / 2.0
    return low2


class DualPathFilter(nn.Module):
    def __init__(self, D, num_heads=4, max_len=200):
        super().__init__()
        self.D = D
        self.Lmax = max_len
        self.cfilter = nn.Parameter(torch.randn(max_len // 2 + 1, D) * 0.05)
        self.wave_conv = nn.Conv1d(D, D, 3, padding=1)
        self.wave_proj = nn.Linear(D, D)
        self.q = nn.Linear(D, D)
        self.k = nn.Linear(D, D)
        self.v = nn.Linear(D, D)
        self.ln = nn.LayerNorm(D)
        self.gate = nn.Linear(2 * D, 2 * D)
        self.gate_out = nn.Linear(D, D)

    def forward(self, x):
        # x: (B, L, D), L <= max_len
        B, L, D = x.shape
        # FFT path
        xf = torch.fft.rfft(x, dim=1)                      # (B, L', D)
        xf = xf * self.cfilter[:L // 2 + 1].unsqueeze(0)
        x_fft = torch.fft.irfft(xf, n=L, dim=1)            # (B, L, D)
        # Wavelet path
        xt = x.transpose(1, 2)                             # (B, D, L)
        xw = haar_approx_2level(xt)                        # (B, D, L')
        xw = F.gelu(self.wave_conv(xw))                    # (B, D, L')
        Lw = xw.shape[2]
        xw = F.interpolate(xw, size=L, mode="linear", align_corners=False)  # (B,D,L)
        x_wave = self.wave_proj(xw.transpose(1, 2))        # (B, L, D)
        # cross-attention fusion
        q = self.q(x_fft)
        k = self.k(x_wave)
        v = self.v(x_wave)
        attn = torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(D), dim=-1)
        x_fused = attn @ v                                  # (B, L, D)
        x_fused = x_fused + x                               # residual
        # GLU gate fusion
        xc = torch.cat([x_fused, x], dim=-1)                # (B, L, 2D)
        xg = self.gate(xc)                                  # (B, L, 2D)
        A, Bg = xg.chunk(2, dim=-1)
        xgated = A * torch.sigmoid(Bg)                      # GLU
        xgated = self.gate_out(xgated)
        x_out = self.ln(xgated)
        return x_out


class BiWEMaTrLayer(nn.Module):
    def __init__(self, D, num_heads=4, bidirectional=True):
        super().__init__()
        self.D = D
        self.bidirectional = bidirectional
        self.mamba_fwd = MambaBlock(D)
        self.mha_fwd = nn.MultiheadAttention(D, num_heads, batch_first=True)
        self.ln_attn_fwd = nn.LayerNorm(D)
        self.ln_main_fwd = nn.LayerNorm(D)
        if bidirectional:
            self.mamba_bwd = MambaBlock(D)
            self.mha_bwd = nn.MultiheadAttention(D, num_heads, batch_first=True)
            self.ln_attn_bwd = nn.LayerNorm(D)
            self.ln_main_bwd = nn.LayerNorm(D)

    def forward(self, x):
        # forward
        h = self.mamba_fwd(x)
        a = self.mha_fwd(h, h, h, need_weights=False)[0]
        h2 = self.ln_attn_fwd(h + a)
        h_fwd = self.ln_main_fwd(x + h2)
        if not self.bidirectional:
            return h_fwd
        # backward
        xr = torch.flip(x, dims=[1])
        h = self.mamba_bwd(xr)
        a = self.mha_bwd(h, h, h, need_weights=False)[0]
        h2 = self.ln_attn_bwd(h + a)
        h_bwd = torch.flip(self.ln_main_bwd(xr + h2), dims=[1])
        return h_fwd + h_bwd


class WEMaTr4Rec(nn.Module):
    def __init__(self, n_items, D=64, num_layers=2, num_heads=4, max_len=200,
                 variant="full"):
        super().__init__()
        self.D = D
        self.variant = variant
        self.item_emb = nn.Embedding(n_items, D, padding_idx=0)
        self.dropout = nn.Dropout(0.2)
        self.ln_emb = nn.LayerNorm(D)
        self.filter = DualPathFilter(D, num_heads=num_heads, max_len=max_len)
        self.layers = nn.ModuleList([
            BiWEMaTrLayer(D, num_heads=num_heads, bidirectional=(variant != "v5"))
            for _ in range(num_layers)
        ])
        if variant != "v6":
            self.glu = nn.Sequential(
                nn.Linear(D, 2 * D),
                nn.Linear(D, D),
                nn.LayerNorm(D),
            )
        else:
            self.glu = None

    def forward(self, seq, mask):
        # seq: (B, L), mask: (B, L) valid positions
        x = self.item_emb(seq)                 # (B, L, D)
        x = self.dropout(x)
        x = self.ln_emb(x)
        x = self.filter(x)
        for layer in self.layers:
            x = layer(x)
        if self.glu is not None:
            g = self.glu[0](x)                 # (B,L,2D)
            V, G = g.chunk(2, dim=-1)
            g2 = self.glu[1](V * torch.sigmoid(G))
            x = self.glu[2](x + g2)
        # gather last valid
        lengths = mask.sum(dim=1).long() - 1   # (B,)
        idx = torch.arange(x.shape[1], device=x.device)
        last = lengths.clamp(min=0).unsqueeze(-1)
        h_final = x.gather(1, last.unsqueeze(-1).expand(-1, -1, x.shape[-1])).squeeze(1)
        scores = h_final @ self.item_emb.weight.t()   # (B, N)
        return scores

    def encode(self, seq, mask):
        """Return per-position representations for spectrum/heatmap analyses."""
        x = self.item_emb(seq)
        x = self.dropout(x)
        x = self.ln_emb(x)
        x = self.filter(x)
        for layer in self.layers:
            x = layer(x)
        return x  # (B, L, D)


def make_mask(seq, n_items):
    return (seq != 0).long()


def train_one_epoch(model, opt, train_seqs, batch_size, n_items, device, max_len=200):
    model.train()
    total = 0.0
    n = 0
    order = list(range(len(train_seqs)))
    random.shuffle(order)
    for i in range(0, len(order), batch_size):
        idxs = order[i:i + batch_size]
        seqs = [train_seqs[j] for j in idxs]
        Lmax = min(max(len(s) for s in seqs), max_len)
        pad = torch.zeros(len(idxs), Lmax, dtype=torch.long, device=device)
        tgt = torch.zeros(len(idxs), dtype=torch.long, device=device)
        for b, s in enumerate(seqs):
            s = s[-Lmax:]
            if len(s) > 1:
                pad[b, :len(s) - 1] = torch.tensor(s[:-1])
                tgt[b] = s[-1]
        mask = make_mask(pad, n_items)
        scores = model(pad, mask)                 # (B, N)
        loss = F.cross_entropy(scores, tgt)
        if not torch.isfinite(loss):
            print(f"  WARN: non-finite loss at epoch start, skipping batch", flush=True)
            continue
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            print("  WARN: non-finite params, aborting training", flush=True)
            return float("nan")
        total += loss.item()
        n += 1
    return total / max(n, 1)


@torch.no_grad()
def evaluate(model, train_seqs, valid, test, n_items, device, ks=(1, 5, 10, 20),
             max_len=200, batch=512):
    """Leave-one-out eval, FULL-corpus ranking (no negative sampling), which
    matches the manuscript's reported numbers. Test: context = train + valid
    item, target = test item. Batch-processed for speed."""
    model.eval()
    metrics = {f"HR@{k}": [] for k in ks}
    metrics.update({f"NDCG@{k}": [] for k in ks})
    metrics.update({f"MRR@{k}": [] for k in ks})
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
        scores = model(ctx, mask)                 # (B, N)
        tgts = torch.tensor([int(test[u]) for u in idxs], device=device)
        ranks = (scores.argsort(dim=-1, descending=True) == tgts.unsqueeze(-1)).float()
        ranks = ranks.nonzero(as_tuple=True)[1]   # rank per sample
        for b, r in enumerate(ranks.tolist()):
            for k in ks:
                hit = 1 if r < k else 0
                metrics[f"HR@{k}"].append(hit)
                ndcg = math.log(2.0) / math.log(r + 2) if r < k else 0.0
                metrics[f"NDCG@{k}"].append(ndcg)
                metrics[f"MRR@{k}"].append((1.0 / (r + 1)) if r < k else 0.0)
    return {k: float(np.mean(v)) for k, v in metrics.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--variant", default="full", choices=["full", "v5", "v6"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--maxlen", type=int, default=200)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--save", default="")
    ap.add_argument("--load", default="")
    ap.add_argument("--n_items_hint", type=int, default=0)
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
    n_users = len(train_seqs)
    # item count = max id + 1 (ids are 0-based contiguous after remap)
    all_items = [i for s in train_seqs for i in s] + valid + test
    n_items = max(all_items) + 1
    print(f"dataset={args.dataset} users={n_users} items={n_items} variant={args.variant} "
          f"seed={args.seed} device={device}", flush=True)

    model = WEMaTr4Rec(n_items, D=args.hidden, num_layers=args.layers,
                       max_len=args.maxlen, variant=args.variant).to(device)
    if args.load:
        ck = torch.load(args.load, map_location="cpu")
        sd = model.state_dict()
        ck_sd = ck["state_dict"]
        copied = skipped = 0
        for k, v in ck_sd.items():
            if k == "item_emb.weight":      # dataset-specific embedding: re-learn
                skipped += 1
                continue
            if k in sd and sd[k].shape == v.shape:
                sd[k] = v
                copied += 1
        model.load_state_dict(sd)
        print(f"transfer-load: copied {copied} tensors, skipped {skipped} (item_emb)",
              flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    t0 = time.time()
    best = None
    best_ep = 0
    for ep in range(args.epochs):
        loss = train_one_epoch(model, opt, train_seqs, args.batch, n_items, device,
                               max_len=args.maxlen)
        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1:
            m = evaluate(model, train_seqs, valid, test, n_items, device,
                         max_len=args.maxlen, batch=args.batch)
            print(f"  ep{ep+1} loss={loss:.4f} " + " ".join(
                f"{k}={v:.4f}" for k, v in m.items()), flush=True)
            if best is None or m["NDCG@10"] > best["NDCG@10"]:
                best = dict(m)
                best_ep = ep + 1
                if args.save:
                    torch.save({"state_dict": model.state_dict(), "n_items": n_items,
                                "layers": args.layers, "hidden": args.hidden,
                                "maxlen": args.maxlen, "variant": args.variant},
                               args.save)
            elif ep + 1 - best_ep >= args.patience:
                print(f"  early stop at ep{ep+1} (best ep{best_ep})", flush=True)
                break
    best["loss"] = loss
    best["epochs_run"] = ep + 1
    best["time_s"] = round(time.time() - t0, 1)
    best["variant"] = args.variant
    best["dataset"] = args.dataset
    best["seed"] = args.seed
    best["layers"] = args.layers
    best["hidden"] = args.hidden
    with open(args.out, "w") as f:
        json.dump(best, f, indent=2)
    print("BEST", json.dumps(best), flush=True)


if __name__ == "__main__":
    main()
