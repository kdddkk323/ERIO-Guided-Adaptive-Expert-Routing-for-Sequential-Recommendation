#!/bin/bash
# =====================================================================
# run_missing_experiments.sh — 补全审稿要求的全部缺失实验
# =====================================================================
set -e

PY=/home/cy/miniconda3/envs/ocrautoscore/bin/python
cd /home/cy/data/wematr4rec
OUT=./review_results
mkdir -p "$OUT"

echo "===== START $(date) ====="

# =====================================================================
# 1. θ-sweep: Beauty (3 seeds)
# =====================================================================
echo "=========================================="
echo "  1/5  θ-sweep Beauty (3 seeds)"
echo "=========================================="
$PY review_experiments.py theta_sweep \
    --ckpts exp_results/Beauty_full_s0.pt exp_results/Beauty_full_s1.pt exp_results/Beauty_full_s2.pt \
    --dataset Beauty --maxlen 50
mv -f theta_sweep_Beauty.json "$OUT/" 2>/dev/null || true
mv -f theta_sweep_Beauty.pdf "$OUT/" 2>/dev/null || true
mv -f theta_sweep_Beauty.png "$OUT/" 2>/dev/null || true

# =====================================================================
# 2. θ-sweep: ML-1M seeds 1,2 (seed 0 已有)
# =====================================================================
echo "=========================================="
echo "  2/5  θ-sweep ML-1M seeds 1,2"
echo "=========================================="
$PY review_experiments.py theta_sweep \
    --ckpts exp_results/ml-1m_full_s1.pt exp_results/ml-1m_full_s2.pt \
    --dataset ml-1m --maxlen 200
mv -f theta_sweep_ml-1m.json "$OUT/theta_sweep_ml-1m_s1s2.json" 2>/dev/null || true
mv -f theta_sweep_ml-1m.pdf  "$OUT/theta_sweep_ml-1m_s1s2.pdf"  2>/dev/null || true
mv -f theta_sweep_ml-1m.png  "$OUT/theta_sweep_ml-1m_s1s2.png"  2>/dev/null || true

# =====================================================================
# 3. Mamba4Rec baselines: ML-1M + Beauty × 3 seeds
# =====================================================================
echo "=========================================="
echo "  3/5  Mamba4Rec baselines (6 runs)"
echo "=========================================="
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
echo "=========================================="
echo "  4/5  MATRRec baselines (6 runs)"
echo "=========================================="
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
# 5. Per-user HR@10 + McNemar significance
#    先训 SASRec 并保存 checkpoint，再对比 routed
# =====================================================================
echo "=========================================="
echo "  5/5  Per-user HR@10 significance"
echo "=========================================="

echo "--- Train SASRec ML-1M (save ckpt) ---"
$PY sasrec.py --dataset ml-1m --seed 0 --maxlen 200 \
    --out "$OUT/sasrec_ml-1m_s0.json" \
    --save "$OUT/sasrec_ml-1m_s0.pt"

echo "--- Train SASRec Beauty (save ckpt) ---"
$PY sasrec.py --dataset Beauty --seed 0 --maxlen 50 \
    --out "$OUT/sasrec_Beauty_s0.json" \
    --save "$OUT/sasrec_Beauty_s0.pt"

echo "--- ML-1M significance test ---"
$PY review_experiments.py per_user_hr \
    --ckpt_routed exp_results/ml-1m_full_s0.pt \
    --ckpt_sasrec "$OUT/sasrec_ml-1m_s0.pt" \
    --dataset ml-1m --maxlen 200
mv -f per_user_hr_ml-1m.json "$OUT/" 2>/dev/null || true

echo "--- Beauty significance test ---"
$PY review_experiments.py per_user_hr \
    --ckpt_routed exp_results/Beauty_full_s0.pt \
    --ckpt_sasrec "$OUT/sasrec_Beauty_s0.pt" \
    --dataset Beauty --maxlen 50
mv -f per_user_hr_Beauty.json "$OUT/" 2>/dev/null || true

echo "=========================================="
echo "  全部完成！$(date)"
echo "=========================================="
ls -lh "$OUT/"
echo "===== ALL DONE ====="
