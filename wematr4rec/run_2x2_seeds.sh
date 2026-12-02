#!/bin/bash
cd /home/cy/data/wematr4rec
PY=/home/cy/miniconda3/envs/ocrautoscore/bin/python
OUT=/home/cy/data/wematr4rec/2x2_seeds
mkdir -p $OUT
echo "START $(date)" > $OUT/_run.log
for ds in Beauty Video; do
  for var in dense routed; do
    for s in 1 2; do
      echo "== ${ds}_${var}_ft_s$s ==" >> $OUT/_run.log
      $PY aar.py --dataset $ds --variant $var --seed $s --maxlen 50 \
        --load 2x2_results/ml20m_aar_pretrain.pt --epochs 40 \
        --out $OUT/${ds}_${var}_ft_s$s.json > $OUT/${ds}_${var}_ft_s$s.log 2>&1
      echo "   done $(date +%H:%M)" >> $OUT/_run.log
    done
  done
done
echo ALL_DONE >> $OUT/_run.log
