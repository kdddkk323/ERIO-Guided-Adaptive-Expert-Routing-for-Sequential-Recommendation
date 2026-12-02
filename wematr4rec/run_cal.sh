#!/bin/bash
cd /home/cy/data/wematr4rec
PY=/home/cy/miniconda3/envs/ocrautoscore/bin/python
OUT=/home/cy/data/wematr4rec/aar_results
for s in 0 1 2; do
  $PY aar.py --dataset ml-1m --variant routed --seed $s --maxlen 200 --use_time --epochs 60 --out $OUT/ml-1m_routed_cal_s$s.json 2>&1 | tail -1
done
echo ALL_DONE
