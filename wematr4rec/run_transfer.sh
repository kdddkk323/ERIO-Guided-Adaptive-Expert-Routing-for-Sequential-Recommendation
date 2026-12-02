#!/bin/bash
# Transfer-learning experiment: pretrain on ML-20M, fine-tune to Beauty/Video
cd /home/cy/data/wematr4rec
PY=/home/cy/miniconda3/envs/ocrautoscore/bin/python
OUT=/home/cy/data/wematr4rec/transfer
mkdir -p $OUT
echo "START $(date)" > $OUT/_run.log

echo "== pretrain ml-20m ==" >> $OUT/_run.log
$PY wematr4rec.py --dataset ml-20m --variant full --seed 0 --maxlen 50 --lr 5e-4 --epochs 15 \
  --out $OUT/ml20m_pretrain.json --save $OUT/ml20m_pretrain.pt > $OUT/ml20m_pretrain.log 2>&1
echo "   pretrain done exit=$?" >> $OUT/_run.log

echo "== fine-tune Beauty ==" >> $OUT/_run.log
$PY wematr4rec.py --dataset Beauty --variant full --seed 0 --maxlen 50 --epochs 40 \
  --load $OUT/ml20m_pretrain.pt --out $OUT/Beauty_ft.json --save $OUT/Beauty_ft.pt \
  > $OUT/Beauty_ft.log 2>&1
echo "   Beauty_ft done exit=$?" >> $OUT/_run.log

echo "== fine-tune Video ==" >> $OUT/_run.log
$PY wematr4rec.py --dataset Video --variant full --seed 0 --maxlen 50 --epochs 40 \
  --load $OUT/ml20m_pretrain.pt --out $OUT/Video_ft.json --save $OUT/Video_ft.pt \
  > $OUT/Video_ft.log 2>&1
echo "   Video_ft done exit=$?" >> $OUT/_run.log

echo "== branch evidence diag ==" >> $OUT/_run.log
$PY diag_branches.py $OUT/ml20m_pretrain.pt ml-20m ml-1m Beauty Video \
  > $OUT/diag_pretrain.txt 2>&1
$PY diag_branches.py $OUT/Beauty_ft.pt ml-1m Beauty Video \
  > $OUT/diag_beauty_ft.txt 2>&1
echo "   diag done exit=$?" >> $OUT/_run.log

echo "ALL_DONE $(date)" >> $OUT/_run.log
