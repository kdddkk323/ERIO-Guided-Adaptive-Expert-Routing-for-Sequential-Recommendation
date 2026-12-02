# ERIO-Guided Adaptive Expert Routing — Source Code

Code for the paper *"ERIO-Guided Adaptive Expert Routing for Sequential
Recommendation"* (model code name **WEMaTr4Rec**: embedding + dual-path
FFT/Wavelet filter + Bi-directional WEMaTr Mamba→MHA layer + GLU, with
evidence-based expert routing).

## Dependencies
- Python 3, **PyTorch**, **NumPy** (the wavelet path is a hand-written Haar
  approximation — no SciPy required).
- Datasets: ML-1M, Beauty, Video (prepared by `prep_data.py` / `prep_data_ts.py`).

> **Note:** the `run_*.sh` scripts contain **machine-specific paths** (a
> conda env and a data dir on the original run host). Point them at your own
> Python and data directory before running.

## Layout
```
wematr4rec/      # main experiment (model + baselines + calibration + probes + run scripts)
routing_probe/   # routing probe (does evidence-based routing actually change expert activation?)
analysis/        # figure-generation scripts for the paper
```

### `wematr4rec/`
| File | Role |
|---|---|
| `wematr4rec.py` | **Main model** — WEMaTr4Rec; variants `full` / `v5` (forward-only) / `v6` (no GLU). Entry point for a single run. |
| `aar.py` | AARRec model variant (imported by ablation scripts). |
| `baselines.py` | Baseline recommender models. |
| `sasrec.py` | SASRec baseline. |
| `prep_data.py`, `prep_data_ts.py` | Dataset preparation. |
| `inspect_data.py` | Data inspection. |
| `null_calibration.py` | Null-calibration (controlled/synthetic calibration). |
| `null_calibration_real.py` | Null-calibration applied to real data (the paper's "null-calibrated" variant). |
| `diag_branches.py` | Branch / expert diagnostics. |
| `mechanism_probe.py` | Mechanism probe. |
| `check_evidence.py` | Evidence-statistic checks (spectral concentration, detail energy, autocorrelation). |
| `cold_start.py` | Cold-start experiment. |
| `tune_theta.py`, `tune_theta_val.py` | Routing threshold θ tuning. |
| `agg_results.py`, `aggregate_2x2.py`, `aggregate_baselines.py` | Result aggregation. |
| `review_experiments.py` | Reviewer-requested experiments. |
| `heatmap_data.py` | Routing-heatmap data. |
| `run_all.sh` | **Full experiment matrix** (datasets × seeds × variants/ablations). |
| `run_*.sh` | Individual experiments (baselines, calibration, seeds, transfer, significance, …). |
| `EXPERIMENT_REPORT.md` | Experiment report. |

### `routing_probe/`
| File | Role |
|---|---|
| `probe_routing.py` | Routing probe: verifies evidence-based routing changes which expert fires. |
| `run.sh` | Launcher for the probe. |

### `analysis/`
Figure-generation and formatting scripts for the manuscript:
`make_arch.py` (architecture figure), `make_figs.py`, `make_wematr_figs.py`,
`make_routing_fig.py` (routing heatmap), `make_heatmap.py`,
`make_pareto.py` (θ sweep / Pareto), `convert_acmart.py`, `renumber_refs.py`,
`count_abstract.py`, `show_probe.py`, `agg_full.py`, `check_review.py`,
`check_ts.py`.

## Quick start (single run)
```bash
# from wematr4rec/ — one dataset / seed / variant
python wematr4rec.py --dataset ml-1m --variant full --seed 0 \
    --maxlen 200 --epochs 60 --out out.json --save out.pt
```
The full matrix is driven by `run_all.sh` (adjust its `PY` and data paths first).
