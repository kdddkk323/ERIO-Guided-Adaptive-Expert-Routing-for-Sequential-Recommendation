#!/bin/bash
# Full WEMaTr4Rec experiment matrix (sequential, single 3090)
cd /home/cy/data/wematr4rec
PY=/home/cy/miniconda3/envs/ocrautoscore/bin/python
OUT=/home/cy/data/wematr4rec/exp_results
mkdir -p $OUT
echo "START $(date)" > $OUT/_run.log

run() {
  name=$1
  shift
  echo "== $name ==" >> $OUT/_run.log
  $PY wematr4rec.py "$@" > $OUT/$name.log 2>&1
  rc=$?
  echo "   done $(date +%H:%M) exit=$rc" >> $OUT/_run.log
}

# ---- main full model: 3 seeds x 3 datasets (significance + HR@1/5/20)
for ds in ml-1m Beauty Video; do
  ml=200
  if [ "$ds" != "ml-1m" ]; then ml=50; fi
  for seed in 0 1 2; do
    run "${ds}_full_s${seed}" --dataset $ds --variant full --seed $seed --maxlen $ml --epochs 60 --out $OUT/${ds}_full_s${seed}.json --save $OUT/${ds}_full_s${seed}.pt
  done
done

# ---- V5 (forward-only) / V6 (w/o GLU) ablations on ml-1m, 3 seeds
for var in v5 v6; do
  for seed in 0 1 2; do
    run "ml-1m_${var}_s${seed}" --dataset ml-1m --variant $var --seed $seed --maxlen 200 --epochs 60 --out $OUT/ml-1m_${var}_s${seed}.json
  done
done

# ---- sensitivity on Beauty (layers / hidden)
run "Beauty_sens_L1" --dataset Beauty --variant full --seed 0 --layers 1 --hidden 64 --maxlen 50 --epochs 40 --out $OUT/Beauty_sens_L1.json
run "Beauty_sens_L3" --dataset Beauty --variant full --seed 0 --layers 3 --hidden 64 --maxlen 50 --epochs 40 --out $OUT/Beauty_sens_L3.json
run "Beauty_sens_D32" --dataset Beauty --variant full --seed 0 --layers 2 --hidden 32 --maxlen 50 --epochs 40 --out $OUT/Beauty_sens_D32.json
run "Beauty_sens_D128" --dataset Beauty --variant full --seed 0 --layers 2 --hidden 128 --maxlen 50 --epochs 40 --out $OUT/Beauty_sens_D128.json

echo "ALL_DONE $(date)" >> $OUT/_run.log
