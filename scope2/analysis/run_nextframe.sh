#!/bin/bash
# Next-frame understanding: true-state reference + 4 frozen encoders.
cd "$(dirname "$0")"; source /venv/main/bin/activate
L=/workspace/overcook/results3d/nextframe/logs; mkdir -p $L
for e in state cnn_procgen raw8 cnn_rand dino3; do
  [ -f $L/$e.done ] && continue
  python nextframe.py --enc $e --epochs 15 > $L/$e.log 2>&1 && touch $L/$e.done || echo "FAILED $e"; echo "finished $e"
done
