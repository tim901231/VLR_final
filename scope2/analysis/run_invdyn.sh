#!/bin/bash
set -u
cd "$(dirname "$0")"; source /venv/main/bin/activate
L=/workspace/overcook/results_rel/logs; mkdir -p $L
run(){ n=$(echo "$@" | tr ' :' '__' | tr -d '-'); [ -f "$L/$n.done" ] && return; python rel_probe.py "$@" > $L/$n.log 2>&1 && touch $L/$n.done || echo "FAILED $n"; echo "finished $n"; }
for inp in feats:dinov3_vitb16_3 feats:dinov3_vitb16_last feats:resnet18_layer3 feats:resnet18_last; do
  for h in grid pool; do run --task invdyn --input $inp --head $h; done
done
run --task invdyn --input e2e:cnn --head grid
echo ALL_DONE
