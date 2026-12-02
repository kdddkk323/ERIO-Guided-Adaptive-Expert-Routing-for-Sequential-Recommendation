#!/bin/bash
# run_video_baselines.sh — 追加 Amazon-Video-Games 的 Mamba4Rec/MATRRec 基线（3 seeds）
set -e
PY=/home/cy/miniconda3/envs/ocrautoscore/bin/python
cd /home/cy/data/wematr4rec
OUT=./review_results
mkdir -p "$OUT"

echo "===== VIDEO BASELINES START $(date) ====="

for MODEL in mamba4rec matrrec; do
  for SEED in 0 1 2; do
    echo "--- $MODEL / Video / seed=$SEED ---"
    $PY baselines.py --model "$MODEL" --dataset Video \
        --seed "$SEED" --maxlen 50 \
        --out "$OUT/${MODEL}_Video_s${SEED}.json"
  done
done

echo "===== ALL DONE $(date) ====="
ls -lh "$OUT/"*Video_s*.json
