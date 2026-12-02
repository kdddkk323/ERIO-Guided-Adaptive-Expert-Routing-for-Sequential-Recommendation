#!/usr/bin/env bash
# Clean entry point for the curated paper-support release.
# EDIT THE TWO PLACEHOLDERS BELOW for your machine, then run: bash run.sh
set -euo pipefail

# ---- placeholder paths (edit these) ----
PY="python"                 # e.g. /path/to/your/venv/bin/python
DATA="$HOME/data/wematr4rec"  # directory holding ml-1m / beauty / video datasets
# ------------------------------------------

cd "$(dirname "$0")"

# one dataset / seed / variant (full = the main model)
"$PY" wematr4rec.py --dataset ml-1m --variant full --seed 0 \
    --maxlen 200 --epochs 60 --out out_ml1m_full_s0.json --save out_ml1m_full_s0.pt
