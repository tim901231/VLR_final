#!/bin/bash
# Grid-unaware readout: 3 encoders x {trained on fixed, trained on follow}, each evaluated on both cameras.
set -u
cd "$(dirname "$0")"; source /venv/main/bin/activate
D=/workspace/overcook/data; L=/workspace/overcook/results3d/boxfree/logs; mkdir -p $L
for enc in raw8 cnn8 dino3; do
  for cam in fixed follow; do
    tr=$D/probe3d_224; [ $cam = follow ] && tr=$D/probe3d_224_follow
    n=${enc}_${cam}; [ -f $L/$n.done ] && continue
    python box_free.py --enc $enc --train $tr --eval $D/probe3d_224 $D/probe3d_224_follow --name $n --epochs 30 > $L/$n.log 2>&1 \
      && touch $L/$n.done || echo "FAILED $n"; echo "finished $n"
  done
done
echo ALL_DONE
