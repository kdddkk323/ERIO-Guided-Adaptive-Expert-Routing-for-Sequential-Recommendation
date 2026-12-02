#!/bin/bash
# run_significance_video.sh — 显著性测试（per_user_hr, 已修 scipy 依赖）+ Video 基线
set -e
PY=/home/cy/miniconda3/envs/ocrautoscore/bin/python
cd /home/cy/data/wematr4rec
OUT=./review_results

echo "===== SIG+VIDEO START $(date) ====="

echo "--- ML-1M per_user_hr ---"
$PY review_experiments.py per_user_hr \
    --ckpt_routed aar_results/ml-1m_routed_s0.pt \
    --ckpt_sasrec "$OUT/sasrec_ml-1m_s0.pt" \
    --dataset ml-1m --maxlen 200
mv -f per_user_hr_ml-1m.json "$OUT/"

echo "--- Beauty per_user_hr ---"
$PY review_experiments.py per_user_hr \
    --ckpt_routed aar_results/Beauty_routed_s0.pt \
    --ckpt_sasrec "$OUT/sasrec_Beauty_s0.pt" \
    --dataset Beauty --maxlen 50
mv -f per_user_hr_Beauty.json "$OUT/"

echo "--- Video baselines ---"
bash run_video_baselines.sh

echo "===== ALL DONE $(date) ====="
ls -lh "$OUT/"per_user_hr_*.json "$OUT/"*Video_s*.json
