# -*- coding: utf-8 -*-
"""Branch-evidence diagnostic.

Loads a trained WEMaTr4Rec checkpoint and measures how much the FFT path vs
the Wavelet path of the Dual Path Filter contributes on a given dataset
(energy ratio). Expectation from the transfer/routing hypothesis: on long /
dense sequences (ML-20M) the FFT (periodic) path carries substantial energy;
on short sequences (Beauty / Video) it carries much less, i.e. its assumption
is weak and an evidence-based router would down-weight it.

Usage: diag_branches.py <checkpoint.pt> [dataset1 dataset2 ...]
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wematr4rec import WEMaTr4Rec, haar_approx_2level  # noqa: E402

device = "cuda" if torch.cuda.is_available() else "cpu"
BASE = "/home/cy/data/wematr4rec/processed"


def path_energies(model, seqs, max_len, n_samples=2000):
    rng = np.random.default_rng(0)
    if len(seqs) > n_samples:
        idx = rng.choice(len(seqs), n_samples, replace=False)
        seqs = [seqs[i] for i in idx]
    Lmax = min(max_len, max(len(s) for s in seqs))
    pad = torch.zeros(len(seqs), Lmax, dtype=torch.long, device=device)
    for b, s in enumerate(seqs):
        cc = s[-Lmax:]
        pad[b, :len(cc)] = torch.tensor(cc)
    with torch.no_grad():
        x = model.item_emb(pad)
        x = model.dropout(x)
        x = model.ln_emb(x)
        f = model.filter
        xf = torch.fft.rfft(x, dim=1)
        xf = xf * f.cfilter[:x.shape[1] // 2 + 1].unsqueeze(0)
        x_fft = torch.fft.irfft(xf, n=x.shape[1], dim=1)
        xt = x.transpose(1, 2)
        xw = haar_approx_2level(xt)
        xw = F.gelu(f.wave_conv(xw))
        xw = F.interpolate(xw, size=x.shape[1], mode="linear", align_corners=False)
        x_wave = f.wave_proj(xw.transpose(1, 2))
    E_fft = x_fft.pow(2).mean().item()
    E_wave = x_wave.pow(2).mean().item()
    return E_fft, E_wave


def main():
    ckpt = sys.argv[1]
    datasets = sys.argv[2:] or ["ml-20m", "ml-1m", "Beauty", "Video"]
    ck = torch.load(ckpt, map_location="cpu")
    model = WEMaTr4Rec(ck["n_items"], D=ck["hidden"], num_layers=ck["layers"],
                       max_len=ck["maxlen"], variant=ck["variant"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    print(f"ckpt={os.path.basename(ckpt)} arch=D{ck['hidden']} L{ck['layers']} "
          f"maxlen{ck['maxlen']} variant={ck['variant']}")
    print(f"{'dataset':10s} {'E_fft':>10s} {'E_wave':>10s} {'fft_ratio':>10s}")
    for ds in datasets:
        if not os.path.exists(os.path.join(BASE, f"{ds}.npz")):
            continue
        d = np.load(os.path.join(BASE, f"{ds}.npz"), allow_pickle=True)
        seqs = [list(map(int, s)) for s in d["train_seqs"]]
        ef, ew = path_energies(model, seqs, ck["maxlen"])
        ratio = ef / (ef + ew + 1e-9)
        print(f"{ds:10s} {ef:10.4f} {ew:10.4f} {ratio:10.4f}")


if __name__ == "__main__":
    main()
