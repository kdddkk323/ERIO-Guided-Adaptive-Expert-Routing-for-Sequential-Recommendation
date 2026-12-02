#!/bin/bash
cd /home/cy/data/wematr4rec
PY=/home/cy/miniconda3/envs/ocrautoscore/bin/python
OUT=/home/cy/data/wematr4rec/extra_seeds
mkdir -p $OUT
echo "START $(date)" > $OUT/_run.log
run() {
  name=$1; shift
  echo "== $name ==" >> $OUT/_run.log
  $PY aar.py "$@" > $OUT/$name.log 2>&1
  echo "   done $(date +%H:%M)" >> $OUT/_run.log
}
# ml-1m / Beauty: dense+routed, seeds 1,2
for ds in ml-1m Beauty; do
  ml=200; [ "$ds" = "Beauty" ] && ml=50
  for var in dense routed; do
    for s in 1 2; do
      run "${ds}_${var}_s$s" --dataset $ds --variant $var --seed $s --maxlen $ml --epochs 60 --out $OUT/${ds}_${var}_s$s.json
    done
  done
done
# Video: dense+routed, seeds 0,1,2
for var in dense routed; do
  for s in 0 1 2; do
    run "Video_${var}_s$s" --dataset Video --variant $var --seed $s --maxlen 50 --epochs 60 --out $OUT/Video_${var}_s$s.json
  done
done
echo ALL_DONE >> $OUT/_run.log
