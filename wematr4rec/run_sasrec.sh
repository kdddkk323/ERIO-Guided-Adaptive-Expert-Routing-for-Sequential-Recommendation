#!/bin/bash
# SASRec baseline: 3 seeds x {ml-1m, Beauty, Video} + timestamped ml-1m
cd /home/cy/data/wematr4rec
PY=/home/cy/miniconda3/envs/ocrautoscore/bin/python
OUT=/home/cy/data/wematr4rec/sasrec_results
mkdir -p $OUT
echo "START $(date)" > $OUT/_run.log
for ds in ml-1m Beauty Video; do
  ml=200
  if [ "$ds" != "ml-1m" ]; then ml=50; fi
  for s in 0 1 2; do
    echo "== SASRec_${ds}_s$s ==" >> $OUT/_run.log
    $PY sasrec.py --dataset $ds --seed $s --maxlen $ml --epochs 60 --out $OUT/SASRec_${ds}_s$s.json > $OUT/SASRec_${ds}_s$s.log 2>&1
    echo "   done $(date +%H:%M)" >> $OUT/_run.log
  done
done
echo ALL_DONE >> $OUT/_run.log
