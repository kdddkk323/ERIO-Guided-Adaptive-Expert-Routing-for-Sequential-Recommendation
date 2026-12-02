#!/bin/bash
# AAR Phase-1 validation: three fusion variants x {ml-1m, Beauty}
cd /home/cy/data/wematr4rec
PY=/home/cy/miniconda3/envs/ocrautoscore/bin/python
OUT=/home/cy/data/wematr4rec/aar_results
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

# validation: 3 variants x ml-1m + Beauty (seed 0), maxlen dataset-aware
for ds in ml-1m Beauty; do
  ml=200
  if [ "$ds" != "ml-1m" ]; then ml=50; fi
  for var in dense gated routed; do
    run "${ds}_${var}_s0" --dataset $ds --variant $var --seed 0 --maxlen $ml \
      --epochs 60 --out $OUT/${ds}_${var}_s0.json --save $OUT/${ds}_${var}_s0.pt
  done
done

echo "ALL_DONE $(date)" >> $OUT/_run.log
