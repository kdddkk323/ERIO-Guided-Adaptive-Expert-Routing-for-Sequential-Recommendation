#!/bin/bash
# run_missing_v2.sh — 修正版：使用正确的 AARRec checkpoints
set -e
PY=/home/cy/miniconda3/envs/ocrautoscore/bin/python
cd /home/cy/data/wematr4rec
OUT=./review_results
mkdir -p "$OUT"

echo "===== START $(date) ====="

# =====================================================================
# 1. θ-sweep: ML-1M seed 0 (已有 checkpoint)
# =====================================================================
echo "=== 1/5  θ-sweep ML-1M (seed 0) ==="
$PY review_experiments.py theta_sweep \
    --ckpts aar_results/ml-1m_routed_s0.pt \
    --dataset ml-1m --maxlen 200
mv -f theta_sweep_ml-1m.json "$OUT/theta_sweep_ml-1m_v2.json"
mv -f theta_sweep_ml-1m.pdf  "$OUT/theta_sweep_ml-1m_v2.pdf"  2>/dev/null || true
mv -f theta_sweep_ml-1m.png  "$OUT/theta_sweep_ml-1m_v2.png"  2>/dev/null || true

# =====================================================================
# 2. θ-sweep: Beauty seed 0
# =====================================================================
echo "=== 2/5  θ-sweep Beauty (seed 0) ==="
$PY review_experiments.py theta_sweep \
    --ckpts aar_results/Beauty_routed_s0.pt \
    --dataset Beauty --maxlen 50
mv -f theta_sweep_Beauty.json "$OUT/"
mv -f theta_sweep_Beauty.pdf  "$OUT/" 2>/dev/null || true
mv -f theta_sweep_Beauty.png  "$OUT/" 2>/dev/null || true

# =====================================================================
# 3. Mamba4Rec baselines: ML-1M + Beauty × 3 seeds
# =====================================================================
echo "=== 3/5  Mamba4Rec baselines ==="
for DS in ml-1m Beauty; do
    MAXLEN=50; [ "$DS" = "ml-1m" ] && MAXLEN=200
    for SEED in 0 1 2; do
        echo "--- mamba4rec / $DS / seed=$SEED ---"
        $PY baselines.py --model mamba4rec --dataset "$DS" \
            --seed "$SEED" --maxlen "$MAXLEN" \
            --out "$OUT/mamba4rec_${DS}_s${SEED}.json"
    done
done

# =====================================================================
# 4. MATRRec baselines: ML-1M + Beauty × 3 seeds
# =====================================================================
echo "=== 4/5  MATRRec baselines ==="
for DS in ml-1m Beauty; do
    MAXLEN=50; [ "$DS" = "ml-1m" ] && MAXLEN=200
    for SEED in 0 1 2; do
        echo "--- matrrec / $DS / seed=$SEED ---"
        $PY baselines.py --model matrrec --dataset "$DS" \
            --seed "$SEED" --maxlen "$MAXLEN" \
            --out "$OUT/matrrec_${DS}_s${SEED}.json"
    done
done

# =====================================================================
# 5. SASRec checkpoints + per-user significance
# =====================================================================
echo "=== 5/5  Per-user HR significance ==="
$PY sasrec.py --dataset ml-1m --seed 0 --maxlen 200 \
    --out "$OUT/sasrec_ml-1m_s0.json" \
    --save "$OUT/sasrec_ml-1m_s0.pt"

$PY sasrec.py --dataset Beauty --seed 0 --maxlen 50 \
    --out "$OUT/sasrec_Beauty_s0.json" \
    --save "$OUT/sasrec_Beauty_s0.pt"

$PY review_experiments.py per_user_hr \
    --ckpt_routed aar_results/ml-1m_routed_s0.pt \
    --ckpt_sasrec "$OUT/sasrec_ml-1m_s0.pt" \
    --dataset ml-1m --maxlen 200
mv -f per_user_hr_ml-1m.json "$OUT/" 2>/dev/null || true

$PY review_experiments.py per_user_hr \
    --ckpt_routed aar_results/Beauty_routed_s0.pt \
    --ckpt_sasrec "$OUT/sasrec_Beauty_s0.pt" \
    --dataset Beauty --maxlen 50
mv -f per_user_hr_Beauty.json "$OUT/" 2>/dev/null || true

echo "===== ALL DONE $(date) ====="
ls -lh "$OUT/"*.json "$OUT/"*.pdf 2>/dev/null
