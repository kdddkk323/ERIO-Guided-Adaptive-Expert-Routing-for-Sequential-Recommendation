# ERIO-Guided Adaptive Expert Routing — Code (paper support)

Reference implementation of the method in
**"ERIO-Guided Adaptive Expert Routing for Sequential Recommendation"**
(model code name **WEMaTr4Rec**): a sequential recommender with
embedding + dual-path FFT/Wavelet filtering + a Bi-directional
WEMaTr Mamba→MHA layer + GLU, plus **evidence-based expert routing**
(gate the experts by signal evidence, with a **null-calibrated** variant
that removes the spurious-evidence bias).

This folder is a **curated, self-contained** release meant to support the
paper: the core model, the calibration method, the baselines, the
diagnostics, and data preparation. It does **not** include the result
aggregation scripts or the manuscript figure generators (those live in the
full session tree, not here).

## What is included
| File | Role |
|---|---|
| `wematr4rec.py` | **Main model** — WEMaTr4Rec (variants `full` / `v5` / `v6`). Entry point. |
| `aar.py` | AARRec model variant + shared evidence statistics. |
| `null_calibration.py` | Controlled (synthetic) null-calibration. |
| `null_calibration_real.py` | **Null-calibration on real data** — the paper's key de-biasing variant. |
| `check_evidence.py` | Computes the routing evidence (spectral concentration, detail energy, autocorrelation). |
| `diag_branches.py` | Branch / expert diagnostics (e.g. routing degeneracy). |
| `probe_routing.py` | **Routing probe** — checks that evidence-based routing actually changes which expert fires. |
| `tune_theta.py`, `tune_theta_val.py` | Routing-threshold θ tuning (train / val split). |
| `cold_start.py` | Cold-start evaluation. |
| `baselines.py`, `sasrec.py` | Baseline recommenders (incl. SASRec) for the comparison claims. |
| `prep_data.py`, `prep_data_ts.py` | Dataset preparation. |
| `inspect_data.py` | Data inspection utilities. |

All files are self-contained: the only in-repo imports are `wematr4rec`
and `aar` (both present here).

## Dependencies
- Python 3, **PyTorch**, **NumPy**. No SciPy (the wavelet path is a
  hand-written Haar approximation). See `requirements.txt`.

## Datasets
ML-1M, Beauty, Video — prepared by `prep_data.py` / `prep_data_ts.py`.
Point the scripts at your own data directory (see `run.sh`).

## Reproduce
```bash
# one dataset / seed / variant
python wematr4rec.py --dataset ml-1m --variant full --seed 0 \
    --maxlen 200 --epochs 60 --out out.json --save out.pt
```
or `bash run.sh` (edit the `PY` and `DATA` paths at the top of `run.sh`
first — they are placeholders).

## Notes / limitations (honest)
- `run.sh` and the data-prep scripts assume a data layout you must adapt
  to your machine.
- `requirements.txt` gives conservative lower bounds, not the exact tested
  versions.
- Only the method/model/calibration/diagnostic code is released here;
  per-run result files and the paper's figure generators are intentionally
  left out of this package.

## License
See `LICENSE` (default MIT — replace with your institution's preferred
license before public release).
