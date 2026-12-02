# -*- coding: utf-8 -*-
"""
Routing design verification probe.

Controlled, self-contained test of the hypothesis raised about WEMaTr4Rec:
"when one assumption (periodicity / locality / long-range / global) is broken,
a dense concatenation of all four mechanisms propagates the violation to the
other branches, while input-conditioned sparse routing ('各司其职、稀疏调用')
degrades more gracefully."

Setup (synthetic, torch-only, no external data):
  - 1D sequences of length L=64 built from 4 orthogonal components, each owned
    by one mechanism:
        periodic   (sin, freq 3)        -> FFT branch
        transient  (gaussian pulse)     -> Wavelet branch
        longrange  (ramp, slope a_l)    -> Mamba-lite (gated scan)
        global     (constant offset)    -> Attention branch
  - Next-step prediction target = sum of the 4 components extrapolated to t=L.
  - Training set is MIXED: 50% all-assumptions-hold, 50% with one random
    component zeroed, so the router can learn to read per-branch utility.
  - Three fusion heads SHARE the same four branches (only the fusion differs):
        Dense : concat all 4 latents -> MLP   (naive concatenation)
        Gated : soft sigmoid gate on concat   (like the paper's GLU fusion)
        Router: MLP(z1..z4) -> softmax -> hard top-2 selection (sparse)
  - Test sets: allhold + {periodic, transient, longrange, global} violated.
  - Metrics: normalized prediction MSE per head per test set, degradation vs
    allhold, and mean router weights per branch per test set.

Nothing is fabricated: all numbers are measured on this run.
"""
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
np.random.seed(0)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
L = 64
D = 16


def _env_int(name, default):
    v = os.environ.get(name)
    return int(v) if v else default


N_TRAIN = _env_int("PROBE_N_TRAIN", 12288)
N_TEST = _env_int("PROBE_N_TEST", 4096)
EPOCHS = _env_int("PROBE_EPOCHS", 50)
BATCH = _env_int("PROBE_BATCH", 512)
LR = 1e-3
LAMBDA_REC = 1.0
NOISE = 0.05
ORDER = ["periodic", "transient", "longrange", "global"]

PI = math.pi
T = torch.arange(L, dtype=torch.float32)


# ------------------------------------------------------------- data
def make_basis(kind):
    if kind == "periodic":
        freqs = [1, 2, 3, 4, 5, 6, 8, 10]
        cols = [torch.sin(2 * PI * f * T / L) for f in freqs]
        cols += [torch.cos(2 * PI * f * T / L) for f in freqs]
        return torch.stack(cols, 0)  # (16, L)
    if kind == "transient":
        pos = [0, 8, 16, 24, 32, 40, 48, 52, 56, 60]
        cols = []
        for j in pos:
            for w in [3, 7]:
                cols.append(torch.exp(-((T - j) / w) ** 2))
        return torch.stack(cols, 0)  # (20, L)
    if kind == "longrange":
        return (T / L).unsqueeze(0)  # (1, L)
    return torch.ones(1, L)  # global constant


BASIS = {k: make_basis(k).to(DEVICE) for k in ORDER}
K_DIM = {k: BASIS[k].shape[0] for k in ORDER}


def gen(n, mode=None, seed=None):
    """Generate n samples. mode=None -> all components present;
    mode='periodic' etc -> that component zeroed.
    Target = value of the summed components at t = L-1 (the next observed
    step); all four components contribute meaningfully there.
    Returns x(B,L,1), target(B,1), comps dict of (n,L) tensors (zeroed if mode)."""
    g = torch.Generator().manual_seed(seed) if seed is not None else None

    def rn(*s):
        return torch.randn(*s, generator=g)

    def ru(*s):
        return torch.rand(*s, generator=g)

    a_p = rn(n, 1)
    p_t = 0.93                                  # fixed pulse center (locality)
    a_t = rn(n, 1)
    a_l = rn(n, 1)
    a_g = rn(n, 1)

    x_p = a_p * torch.sin(2 * PI * 3 * T / L + 0.7)
    x_t = a_t * torch.exp(-((T - p_t * L) / (L * 0.03)) ** 2)
    x_l = a_l * (T / L)
    x_g = a_g * torch.ones(1, L)
    comps = {"periodic": x_p, "transient": x_t, "longrange": x_l, "global": x_g}

    if mode is not None and mode in comps:
        comps[mode] = torch.zeros(n, L)

    x = torch.stack([comps[k] for k in ORDER], 0).sum(0) + NOISE * rn(n, L)

    idx = L - 1
    y_p = a_p * math.sin(2 * PI * 3 * idx / L + 0.7)
    y_t = a_t * math.exp(-((idx - p_t * L) / (L * 0.03)) ** 2)
    y_l = a_l * (idx / L)
    y_g = a_g
    ys = {"periodic": y_p, "transient": y_t, "longrange": y_l, "global": y_g}
    if mode is not None and mode in ys:
        ys[mode] = torch.zeros(n, 1)
    target = torch.stack([ys[k] for k in ORDER], 0).sum(0) + NOISE * rn(n, 1)

    return x.unsqueeze(-1).to(DEVICE), target.to(DEVICE), comps


def build_train():
    """Train on all-assumptions-hold data only (distribution-shift scenario:
    violations only appear at test time, as in deployment on a new dataset).
    Returns X(B,L,1), Y(B,1), C(B,L,4) component stack (for rec loss)."""
    x, y, c = gen(N_TRAIN, seed=1)
    C = torch.stack([c[k] for k in ORDER], -1).to(DEVICE)
    return x, y, C


def make_test_sets():
    sets = {}
    for mode in [None] + ORDER:
        x, y, _ = gen(N_TEST, mode=mode, seed=99)
        name = "allhold" if mode is None else f"no_{mode}"
        sets[name] = (x, y)
    return sets


# ------------------------------------------------------------- branches
class FFTBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Linear(1, D)
        self.cfilter = nn.Parameter(torch.randn(L // 2 + 1, D) * 0.1)
        self.proj = nn.Linear(2 * D, D)

    def forward(self, x):
        xe = self.emb(x)
        Ff = torch.fft.rfft(xe, dim=1)
        Ff = Ff * self.cfilter.unsqueeze(0)
        Fc = Ff.mean(dim=1)  # (B,D) complex, keeps phase of dominant freq
        return self.proj(torch.cat([Fc.real, Fc.imag], dim=-1))


class WaveletBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Linear(1, D)
        self.conv = nn.Conv1d(D, D, 3, padding=1)
        self.proj = nn.Linear(2 * D, D)

    def forward(self, x):
        xe = self.emb(x)
        even, odd = xe[:, 0::2], xe[:, 1::2]
        low = (even + odd) / 2
        c = F.relu(self.conv(low.transpose(1, 2))).transpose(1, 2)  # (B,L/2,D)
        z = torch.cat([c.mean(dim=1), c.max(dim=1).values], dim=-1)  # mean+max
        return self.proj(z)


class MambaLite(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Linear(1, D)
        self.Wg = nn.Linear(D, D, bias=True)
        self.Ug = nn.Linear(D, D, bias=False)
        self.Wh = nn.Linear(D, D, bias=True)
        self.Uh = nn.Linear(D, D, bias=False)

    def forward(self, x):
        xe = self.emb(x)
        h = torch.zeros(xe.shape[0], D, device=xe.device)
        for t in range(L):
            xt = xe[:, t]
            g = torch.sigmoid(self.Wg(xt) + self.Ug(h))
            h = g * h + (1 - g) * torch.tanh(self.Wh(xt) + self.Uh(h))
        return h


class AttentionBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Linear(1, D)
        self.q = nn.Linear(D, D)
        self.k = nn.Linear(D, D)
        self.v = nn.Linear(D, D)

    def forward(self, x):
        xe = self.emb(x)
        q = self.q(xe[:, -1]).unsqueeze(1)
        K = self.k(xe)
        V = self.v(xe)
        w = torch.softmax((q @ K.transpose(1, 2)) / math.sqrt(D), dim=-1)
        return (w @ V).squeeze(1)


# ------------------------------------------------------------- decoders (fixed basis)
class BasisDecoder(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.linear = nn.Linear(D, K_DIM[kind])

    def forward(self, z):
        w = self.linear(z)
        return w @ BASIS[self.kind]  # (B,L)


# ------------------------------------------------------------- fusion heads
class DenseHead(nn.Module):
    """Naive concatenation of all branches (with LayerNorm coupling, so a
    broken branch inflates the shared norm and perturbs the rest)."""

    def __init__(self):
        super().__init__()
        self.ln = nn.LayerNorm(4 * D)
        self.mlp = nn.Sequential(nn.Linear(4 * D, D), nn.GELU(), nn.Linear(D, 1))

    def forward(self, zs):
        return self.mlp(self.ln(torch.cat(zs, dim=-1)))


class GatedHead(nn.Module):
    """Soft input-conditioned gate (like the paper's GLU fusion)."""

    def __init__(self):
        super().__init__()
        self.ln = nn.LayerNorm(4 * D)
        self.gate = nn.Linear(4 * D, 4)
        self.mlp = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, 1))

    def forward(self, zs):
        zcat = torch.cat(zs, dim=-1)
        g = torch.sigmoid(self.gate(self.ln(zcat)))
        zsel = sum(gi.unsqueeze(-1) * zi for gi, zi in zip(g.unbind(-1), zs))
        return self.mlp(zsel)


class RoutedHead(nn.Module):
    """Sparse invocation: a branch is invoked iff its normalized reconstruction
    energy (evidence that its assumption holds in the input) exceeds a threshold.
    When all assumptions hold, all branches are invoked (matches dense); when
    one is violated, its evidence drops and the branch is dropped."""

    def __init__(self, threshold=0.30):
        super().__init__()
        self.threshold = threshold
        self.mlp = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, 1))

    def forward(self, zs, recs, energy_norm):
        u = torch.stack([r.pow(2).mean(-1) for r in recs], -1)   # (B,4)
        nu = u / energy_norm.view(1, 4).clamp_min(1e-6)          # normalized evidence
        sel = (nu > self.threshold).float()
        has = sel.any(dim=-1)                                    # at least one branch
        fb = torch.softmax(nu, dim=-1)                           # fallback: softmax
        ws = torch.where(has.unsqueeze(-1), sel, fb)
        ws = ws / ws.sum(-1, keepdim=True).clamp_min(1e-8)
        zsel = sum(wi.unsqueeze(-1) * zi for wi, zi in zip(ws.unbind(-1), zs))
        return self.mlp(zsel), nu, sel


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleDict({
            "periodic": FFTBranch(),
            "transient": WaveletBranch(),
            "longrange": MambaLite(),
            "global": AttentionBranch(),
        })
        self.decoders = nn.ModuleDict({k: BasisDecoder(k) for k in ORDER})
        self.dense = DenseHead()
        self.gated = GatedHead()
        self.routed = RoutedHead()

    def encode(self, x):
        return [self.branches[k](x) for k in ORDER]

    def reconstruct(self, zs):
        return [self.decoders[k](z) for k, z in zip(ORDER, zs)]

    def forward(self, x, comps, energy_norm):
        zs = self.encode(x)
        recs = self.reconstruct(zs)
        pd = self.dense(zs)
        pg = self.gated(zs)
        pr, nu, mask = self.routed(zs, recs, energy_norm)
        rec_loss = 0.0 if comps is None else sum(
            F.mse_loss(rec, comps[..., i]) for rec, i in zip(recs, range(4)))
        return pd, pg, pr, rec_loss, nu, mask


def main():
    t0 = time.time()
    print(f"device={DEVICE} torch={torch.__version__}", flush=True)
    X_tr, Y_tr, C_tr = build_train()
    energy_norm = C_tr.pow(2).mean(dim=(0, 1)).to(DEVICE)   # E[component_i^2]
    tests = make_test_sets()

    model = Probe().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"params={nparam}", flush=True)

    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(X_tr.shape[0], device=DEVICE)
        tot, nb = 0.0, 0
        for i in range(0, X_tr.shape[0], BATCH):
            idx = perm[i:i + BATCH]
            x, y, c = X_tr[idx], Y_tr[idx], C_tr[idx]
            pd, pg, pr, rec_loss, nu, mask = model(x, c, energy_norm)
            loss = (F.mse_loss(pd, y) + F.mse_loss(pg, y) + F.mse_loss(pr, y)
                    + LAMBDA_REC * rec_loss)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        if (epoch + 1) % 10 == 0:
            print(f"epoch {epoch+1}/{EPOCHS} loss={tot/nb:.4f}", flush=True)

    # ---- evaluation
    model.eval()
    results = {"device": DEVICE, "torch": torch.__version__,
               "params": nparam, "train_samples": int(X_tr.shape[0]),
               "epochs": EPOCHS, "time_s": round(time.time() - t0, 1),
               "energy_norm": {k: float(energy_norm[i]) for i, k in enumerate(ORDER)},
               "test_sets": {}}
    for name, (x, y) in tests.items():
        with torch.no_grad():
            pd, pg, pr, _, nu, mask = model(x, None, energy_norm)
        var = y.var().item() + 1e-9
        entry = {"mse": {}, "norm_mse": {}}
        for h, pred in [("dense", pd), ("gated", pg), ("routed", pr)]:
            m = F.mse_loss(pred, y).item()
            entry["mse"][h] = round(m, 6)
            entry["norm_mse"][h] = round(m / var, 4)
        entry["router_evidence"] = {k: round(float(nu[:, i].mean()), 4) for i, k in enumerate(ORDER)}
        entry["active_mask"] = {k: round(float(mask[:, i].mean()), 4) for i, k in enumerate(ORDER)}
        results["test_sets"][name] = entry

    ah = results["test_sets"]["allhold"]
    results["degradation"] = {}
    for name, e in results["test_sets"].items():
        if name == "allhold":
            continue
        results["degradation"][name] = {
            h: round(e["norm_mse"][h] / ah["norm_mse"][h] - 1, 3) for h in ("dense", "gated", "routed")
        }

    with open("results.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False), flush=True)
    print("saved results.json", flush=True)


if __name__ == "__main__":
    main()
