#!/bin/bash
# Rebuttal controls: fixed-subset + random-routing controls vs routed/dense.
# SAME config as main runs (epochs 60, patience 12, dataset maxlen: ml-1m=200, Beauty=50).
cd /home/cy/data/wematr4rec
PY=/home/cy/miniconda3/envs/ocrautoscore/bin/python
OUT=/home/cy/data/wematr4rec/controls_results
mkdir -p $OUT
echo "START $(date)" > $OUT/_run.log

run() {
  name=$1
  shift
  echo "== $name ==" >> $OUT/_run.log
  $PY aar.py "$@" --epochs 60 --out $OUT/$name.json --save $OUT/$name.pt > $OUT/$name.log 2>&1
  rc=$?
  echo "   done $(date +%H:%M) exit=$rc" >> $OUT/_run.log
}

for ds in Beauty ml-1m; do
  ml=200
  if [ "$ds" != "ml-1m" ]; then ml=50; fi
  for s in 0 1 2; do
    run "${ds}_subsetwave_s$s"  --dataset $ds --variant subset --subset wave       --seed $s --maxlen $ml
    run "${ds}_subset3_s$s"     --dataset $ds --variant subset --subset fft,wave,mamba --seed $s --maxlen $ml
    run "${ds}_random_s$s"      --dataset $ds --variant random                       --seed $s --maxlen $ml
  done
done
echo "CONTROLS_DONE $(date)" >> $OUT/_run.log
