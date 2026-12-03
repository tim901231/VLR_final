#!/bin/bash
# Phase 2: procedural-layout probes, relational probes, shift/scale augmentation.
set -u
cd "$(dirname "$0")"; source /venv/main/bin/activate
P=/workspace/overcook/data/procgen_v1; FP=/workspace/overcook/data/feats_procgen
L=/workspace/overcook/results_rel/logs; mkdir -p $L
run(){ n=$(echo "$@" | tr ' :/' '___' | tr -d '-'); [ -f "$L/$n.done" ] && return; "$@" > $L/$n.log 2>&1 && touch $L/$n.done || echo "FAILED $n"; echo "finished $n"; }
# 1) state probes on procedural layouts (+ feature caching)
for e in "dinov3_vitb16 --layer 3" "dinov3_vitb16" "resnet18 --layer layer3" "resnet18"; do
  run python probe.py --data $P --cache_dir $FP --out /workspace/overcook/results_procgen --encoder $e --mode frozen --head mlp
done
run python probe.py --data $P --out /workspace/overcook/results_procgen --encoder cnn --mode finetune
# 2) oracle check  3) relational probes on procedural layouts
R="python rel_probe.py --task rel --data $P --feats $FP --out /workspace/overcook/results_rel_procgen"
run $R --input oracle --head grid
run $R --input oracle --head pool
for t in dinov3_vitb16_3 dinov3_vitb16_last resnet18_layer3 resnet18_last; do
  for h in grid pool; do run $R --input feats:$t --head $h; done
done
run $R --input e2e:cnn --head grid
# 4) shift/scale augmentation (human data) + misalignment eval
run python probe.py --encoder cnn --mode finetune --aug
run python probe.py --encoder resnet18 --layer layer3 --mode frozen --head mlp --aug
run python probe.py --encoder dinov3_vitb16 --layer 3 --mode frozen --head mlp --aug
run python probe.py --encoder dinov3_vits16 --mode finetune --aug
run python shift_eval.py --runs cnn_last_finetune_linear_timer_aug resnet18_layer3_frozen_mlp_timer_aug dinov3_vitb16_3_frozen_mlp_timer_aug dinov3_vits16_last_finetune_linear_timer_aug
# 5) relational probes on human data (seen layouts; secondary)
H="python rel_probe.py --task rel --out /workspace/overcook/results_rel"
for inp in oracle feats:dinov3_vitb16_3 feats:dinov3_vitb16_last feats:resnet18_layer3 feats:resnet18_last e2e:cnn; do run $H --input $inp --head grid; done
echo ALL_DONE
