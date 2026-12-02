# -*- coding: utf-8 -*-
"""CPU mechanism probe for the ERIO-ABSM router collapse (root-cause evidence).

Mirrors the EXACT evidence-statistics in aar.py:evidence_stats (numpy, no
training, no GPU). Purpose: show from first principles why a single shared
theta=0.30 makes the router degenerate -- which is the 4/4-reviewer P0 concern
(Wave evidence ~1.97 on every dataset, Global/Transformer ~0.002-0.005).

Formulas (s = per-step activation energy = x.pow(2).mean(-1), x after LayerNorm):
  wave   = mean_t( (s[t+1]-s[t])^2 ) / var(s)          ~2 for zero autocorr
  global = var(s) / mean(s^2)                          ~0 when per-step energy ~constant
  fft    = max|FFT(s-mean)| / sum|FFT(s-mean)|         grows as #freq bins shrinks
  mamba  = corr(first half, last half)                 long-lag persistence (>=0 clamp)
"""
import numpy as np


def layernorm(x):
    m = x.mean(-1, keepdims=True)
    v = x.var(-1, keepdims=True)
    return (x - m) / np.sqrt(v + 1e-5)


def energy(x):
    # aar.py: s = x.pow(2).mean(-1)  -> (B, L)
    return (x ** 2).mean(-1)


def wave_stat(s):
    diff2 = ((s[:, 1:] - s[:, :-1]) ** 2).mean(-1)
    var = s.var(-1).clip(1e-8)
    return (diff2 / var)


def global_stat(s):
    return s.var(-1) / ((s ** 2).mean(-1) + 1e-8)


def fft_stat(s):
    sc = s - s.mean(-1, keepdims=True)
    mag = np.abs(np.fft.rfft(sc, axis=-1))
    return mag.max(-1) / mag.sum(-1).clip(1e-8)


def main():
    print("ERIO-ABSM root-cause probe (CPU / numpy, mirrors aar.py evidence_stats)\n")

    # 1) White-noise embedding (zero local autocorr) -> wave ~ 2 by construction
    rng = np.random.default_rng(0)
    B, L, D = 20000, 12, 64
    x = layernorm(rng.standard_normal((B, L, D)))
    s = energy(x)
    w = wave_stat(s)
    g = global_stat(s)
    print("=== A. zero-autocorr (white) embedding, L=12, D=64, N=20000 ===")
    print(f"  wave   mean={w.mean():.3f} std={w.std():.3f}   (reviewer: ~1.97 every dataset)")
    print(f"  global mean={g.mean():.4f} std={g.std():.4f}   (reviewer: ~0.002-0.005)")
    print(f"  -> P(wave>0.30)={(w > 0.30).mean():.3f}   P(global>0.30)={(g > 0.30).mean():.3f}")
    print("  INTERPRET: wave is a structural constant (~2) for any zero-autocorr sequence,")
    print("             so it is ALWAYS above 0.30; global is near 0, so Attn is NEVER on.\n")

    # 2) Show wave drops only when there is strong local autocorrelation (AR(1))
    print("=== B. wave vs local autocorrelation (AR(1) per-step energy) ===")
    for phi in [0.0, 0.3, 0.6, 0.9]:
        e = np.empty((B, L))
        e[:, 0] = rng.standard_normal(B)
        for t in range(1, L):
            e[:, t] = phi * e[:, t - 1] + np.sqrt(max(0, 1 - phi ** 2)) * rng.standard_normal(B)
        s2 = e ** 2  # energy proxy with controlled autocorr
        print(f"  phi={phi:.1f}: wave mean={wave_stat(s2).mean():.3f}")
    print("  -> wave only varies when local autocorrelation is strong; for typical")
    print("     (weakly-correlated) behavior it sits ~2 and cannot discriminate.\n")

    # 3) FFT length dependence (reviewer R6: peak/total grows as #bins shrinks)
    print("=== C. FFT peak/total vs sequence length (same process, different L) ===")
    for L in [8, 12, 50, 200]:
        s3 = energy(layernorm(rng.standard_normal((B, L, D))))
        print(f"  L={L:3d}: fft mean={fft_stat(s3).mean():.4f}  (fewer bins -> higher)")
    print("  -> shorter (Amazon) sequences get artificially higher FFT evidence;")
    print("     cross-dataset comparison at a shared theta is unfair.\n")

    print("CONCLUSION (grounded in the code):")
    print("  * wave ~ constant 2  => Wave expert always on")
    print("  * global ~ 0         => Attn/Transformer expert never on")
    print("  * fft biased by length=> FFT evidence not comparable across datasets")
    print("  => a single shared theta=0.30 CANNOT make sequence-specific decisions;")
    print("     'routed vs dense' ~= 'drop a fixed subset'.  Needs null-calibration (C3).")


if __name__ == "__main__":
    main()
