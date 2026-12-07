#!/bin/bash
# Follow-up ablations; waits for run_main.sh to finish first.
set -u
cd "$(dirname "$0")"; source /venv/main/bin/activate
L=/workspace/overcook/results/logs; mkdir -p $L
until grep -q ALL_DONE /workspace/overcook/results/run_main.out; do sleep 60; done
run(){ n=$(echo "$@" | tr ' ' '_' | tr -d '-'); [ -f "$L/$n.done" ] && return; python probe.py "$@" > $L/$n.log 2>&1 && touch $L/$n.done || echo "FAILED $n"; echo "finished $n"; }
# A) DINOv3 layer-wise probing (granularity of semantics)
for l in 3 6 9 12; do for h in linear mlp; do run --encoder dinov3_vitb16 --layer $l --mode frozen --head $h; done; done
# B) DINOv3 finer patches: 2x input upsample -> 4x4 patches per tile
for h in linear mlp; do run --encoder dinov3_vitb16 --upsample 2 --mode frozen --head $h; done
for h in linear mlp; do run --encoder dinov3_vits16 --upsample 2 --mode frozen --head $h; done
# C) timer ablation (is cooking status readable without the text?)
run --encoder dinov3_vitb16 --mode frozen --head mlp --no_timer
run --encoder resnet18 --layer layer3 --mode frozen --head mlp --no_timer
run --encoder cnn --mode finetune --head linear --no_timer
run --encoder resnet18 --mode finetune --head linear --no_timer
# D) data efficiency (fraction of training trials)
for f in 0.05 0.1 0.25 0.5; do
  run --encoder dinov3_vitb16 --mode frozen --head mlp --train_frac $f
  run --encoder resnet18 --layer layer3 --mode frozen --head mlp --train_frac $f
  run --encoder cnn --mode finetune --head linear --train_frac $f
done
echo ALL_DONE
