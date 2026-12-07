#!/bin/bash
# Main comparison (timer ON). Logs -> /workspace/overcook/results/logs/
set -u
cd "$(dirname "$0")"; source /venv/main/bin/activate
L=/workspace/overcook/results/logs; mkdir -p $L
run(){ n=$(echo "$@" | tr ' ' '_' | tr -d '-'); [ -f "$L/$n.done" ] && return; python probe.py "$@" > $L/$n.log 2>&1 && touch $L/$n.done || echo "FAILED $n"; echo "finished $n"; }
# 1) frozen probes
for enc in dinov3_vits16 dinov3_vitb16 resnet18 resnet18_rand; do
  for head in linear mlp conv3; do run --encoder $enc --mode frozen --head $head; done
done
for head in linear mlp; do run --encoder resnet18 --layer layer3 --mode frozen --head $head; done
# 2) end-to-end
run --encoder cnn --mode finetune --head linear
run --encoder resnet18_rand --mode finetune --head linear
run --encoder resnet18 --mode finetune --head linear
run --encoder dinov3_vits16 --mode finetune --head linear
run --encoder dinov3_vitb16 --mode finetune --head linear
echo ALL_DONE
