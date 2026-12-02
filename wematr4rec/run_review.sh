#!/bin/bash
# =====================================================================
# run_review.sh — 一键跑完审稿第1-2轮要求的全部补充实验
#
# 在 GPU 服务器上执行：
#   cd /home/cy/data/wematr4rec  (或你的工作目录)
#   bash run_review.sh
#
# 前置条件：
#   1. aar.py, wematr4rec.py, sasrec.py, baselines.py, review_experiments.py
#      都已放在同一目录下
#   2. 已有的 checkpoint 路径已正确设置（见下方 CKPT_* 变量）
# =====================================================================
set -e

# ---- 路径配置（请根据实际修改） ----
CODE_DIR="/home/cy/data/wematr4rec"       # 代码目录
DATA_DIR="/home/cy/data/wematr4rec/processed"  # 数据目录
OUT_DIR="./review_results"                # 输出目录
mkdir -p "$OUT_DIR"

# 已有的 checkpoint 路径（请替换为实际路径）
CKPT_ROUTED_ML1M_S0="$CODE_DIR/checkpoints/ml-1m_routed_s0.pt"
CKPT_ROUTED_ML1M_S1="$CODE_DIR/checkpoints/ml-1m_routed_s1.pt"
CKPT_ROUTED_ML1M_S2="$CODE_DIR/checkpoints/ml-1m_routed_s2.pt"

CKPT_ROUTED_BEAUTY_S0="$CODE_DIR/checkpoints/Beauty_routed_s0.pt"
CKPT_ROUTED_BEAUTY_S1="$CODE_DIR/checkpoints/Beauty_routed_s1.pt"
CKPT_ROUTED_BEAUTY_S2="$CODE_DIR/checkpoints/Beauty_routed_s2.pt"

CKPT_SASREC_ML1M="$CODE_DIR/checkpoints/ml-1m_sasrec_s0.pt"
CKPT_SASREC_BEAUTY="$CODE_DIR/checkpoints/Beauty_sasrec_s0.pt"

CKPT_PRETRAIN="$CODE_DIR/checkpoints/ml20m_pretrain.pt"

# =====================================================================
# 1. θ-sensitivity sweep (M1-R1 / M3-R2)
#    θ ∈ {0.05..0.60}，3 seeds，ML-1M + Beauty
# =====================================================================
echo "=========================================="
echo "  1/4  θ-sensitivity sweep"
echo "=========================================="

cd "$CODE_DIR"

echo "--- ML-1M ---"
python review_experiments.py theta_sweep \
    --ckpts "$CKPT_ROUTED_ML1M_S0" "$CKPT_ROUTED_ML1M_S1" "$CKPT_ROUTED_ML1M_S2" \
    --dataset ml-1m --maxlen 200
mv theta_sweep_ml-1m.* "$OUT_DIR/"

echo "--- Beauty ---"
python review_experiments.py theta_sweep \
    --ckpts "$CKPT_ROUTED_BEAUTY_S0" "$CKPT_ROUTED_BEAUTY_S1" "$CKPT_ROUTED_BEAUTY_S2" \
    --dataset Beauty --maxlen 50
mv theta_sweep_Beauty.* "$OUT_DIR/"

# =====================================================================
# 2. Per-user HR@10 + McNemar test (M5-R2)
# =====================================================================
echo "=========================================="
echo "  2/4  Per-user HR@10 + significance test"
echo "=========================================="

echo "--- ML-1M ---"
python review_experiments.py per_user_hr \
    --ckpt_routed "$CKPT_ROUTED_ML1M_S0" \
    --ckpt_sasrec "$CKPT_SASREC_ML1M" \
    --dataset ml-1m --maxlen 200
mv per_user_hr_ml-1m.json "$OUT_DIR/"

echo "--- Beauty ---"
python review_experiments.py per_user_hr \
    --ckpt_routed "$CKPT_ROUTED_BEAUTY_S0" \
    --ckpt_sasrec "$CKPT_SASREC_BEAUTY" \
    --dataset Beauty --maxlen 50
mv per_user_hr_Beauty.json "$OUT_DIR/"

# =====================================================================
# 3. SOTA baselines: Mamba4Rec + MATRRec (M5-R1 / M1-R2)
#    每个数据集 × 3 seeds
# =====================================================================
echo "=========================================="
echo "  3/4  SOTA baselines (Mamba4Rec + MATRRec)"
echo "=========================================="

for MODEL in mamba4rec matrrec; do
    for DS in Beauty ml-1m; do
        MAXLEN=50
        [ "$DS" = "ml-1m" ] && MAXLEN=200
        for SEED in 0 1 2; do
            echo "--- $MODEL / $DS / seed=$SEED ---"
            python baselines.py --model "$MODEL" --dataset "$DS" \
                --seed "$SEED" --maxlen "$MAXLEN" \
                --out "$OUT_DIR/${MODEL}_${DS}_s${SEED}.json" \
                --save "$OUT_DIR/${MODEL}_${DS}_s${SEED}.pt"
        done
    done
done

# =====================================================================
# 4. RQ4 multi-seed (M2-R2)
#    2×2 (scratch/transfer × dense/routed) × 3 seeds
# =====================================================================
echo "=========================================="
echo "  4/4  RQ4 multi-seed (2×2 × 3 seeds)"
echo "=========================================="

for DS in Beauty Video; do
    MAXLEN=50
    echo "--- $DS ---"
    python review_experiments.py rq4_multiseed \
        --ckpt_pretrain "$CKPT_PRETRAIN" \
        --dataset "$DS" --maxlen "$MAXLEN" --seeds 0 1 2
    mv rq4_multiseed_${DS}.json "$OUT_DIR/"
done

echo "=========================================="
echo "  全部完成！结果在 $OUT_DIR/"
echo "=========================================="
ls -la "$OUT_DIR/"
