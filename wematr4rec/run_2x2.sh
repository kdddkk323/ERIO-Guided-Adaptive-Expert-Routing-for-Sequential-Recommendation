#!/bin/bash
# 2x2 transfer x routing: Scratch/Transfer x Dense/Routed, on Beauty + Video
cd /home/cy/data/wematr4rec
PY=/home/cy/miniconda3/envs/ocrautoscore/bin/python
OUT=/home/cy/data/wematr4rec/2x2_results
mkdir -p $OUT
echo "START $(date)" > $OUT/_run.log

run() {
  name=$1
  shift
  echo "== $name ==" >> $OUT/_run.log
  $PY aar.py "$@" > $OUT/$name.log 2>&1
  rc=$?
  echo "   done $(date +%H:%M) exit=$rc" >> $OUT/_run.log
}

# ---- pretrain AAR (dense) on ML-20M
run "ml20m_aar_pretrain" --dataset ml-20m --variant dense --seed 0 --maxlen 50 \
  --epochs 15 --out $OUT/ml20m_aar_pretrain.json --save $OUT/ml20m_aar_pretrain.pt

# ---- fine-tune from pretrain: dense (Transfer) and routed (Transfer+Routing)
for ds in Beauty Video; do
  for var in dense routed; do
    run "${ds}_${var}_ft" --dataset $ds --variant $var --seed 0 --maxlen 50 \
      --load $OUT/ml20m_aar_pretrain.pt --epochs 40 --out $OUT/${ds}_${var}_ft.json \
      --save $OUT/${ds}_${var}_ft.pt
  done
done

# ---- Video from scratch (AAR): dense (Scratch) and routed (Scratch+Routing)
for var in dense routed; do
  run "Video_${var}_scratch" --dataset Video --variant $var --seed 0 --maxlen 50 \
    --epochs 60 --out $OUT/Video_${var}_scratch.json
done

echo "ALL_DONE $(date)" >> $OUT/_run.log
