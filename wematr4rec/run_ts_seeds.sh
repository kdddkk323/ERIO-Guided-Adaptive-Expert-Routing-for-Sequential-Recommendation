#!/bin/bash
cd /home/cy/data/wematr4rec
PY=/home/cy/miniconda3/envs/ocrautoscore/bin/python
for s in 1 2; do
  $PY aar.py --dataset ml-1m --variant routed --seed $s --maxlen 200 --from_ts --epochs 60 --out aar_results/ml-1m_routed_notime_ts_s$s.json 2>&1 | tail -1
  $PY aar.py --dataset ml-1m --variant routed --seed $s --maxlen 200 --use_time --epochs 60 --out aar_results/ml-1m_routed_ts_s$s.json 2>&1 | tail -1
done
echo ALL_DONE
