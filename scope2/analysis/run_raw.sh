#!/bin/bash
# Raw-pixel baseline: no vision encoder, each tile's own RGB pixels (avg-pooled to r x r) -> probe head.
set -u
cd "$(dirname "$0")"; source /venv/main/bin/activate
P=/workspace/overcook/data/procgen_v1; FP=/workspace/overcook/data/feats_procgen
L=/workspace/overcook/results/logs_raw; mkdir -p $L
run(){ n=$(echo "$@" | tr ' :/' '___' | tr -d '-'); [ -f "$L/$n.done" ] && return; "$@" > $L/$n.log 2>&1 && touch $L/$n.done || echo "FAILED $n"; echo "finished $n"; }
# 1) state probes, human data: resolution x head
for r in 1 2 4 8 16 32; do for h in linear mlp conv3; do
  run python probe.py --encoder raw --layer $r --head $h
done; done
# 2) shift/scale augmentation + misalignment eval
for r in 8 32; do run python probe.py --encoder raw --layer $r --head mlp --aug; done
run python probe.py --encoder raw --layer 8 --head conv3 --aug
run python shift_eval.py --runs raw_1_frozen_mlp_timer raw_4_frozen_mlp_timer raw_8_frozen_mlp_timer raw_32_frozen_mlp_timer raw_8_frozen_conv3_timer raw_8_frozen_mlp_timer_aug raw_32_frozen_mlp_timer_aug raw_8_frozen_conv3_timer_aug
# 3) procedural layouts
for r in 8 32; do for h in mlp conv3; do
  run python probe.py --data $P --out /workspace/overcook/results_procgen --encoder raw --layer $r --head $h
done; done
R="python rel_probe.py --task rel --data $P --feats $FP --out /workspace/overcook/results_rel_procgen"
run $R --input feats:raw_8 --head grid
run $R --input feats:raw_8 --head pool
# 4) inverse dynamics (human data)
for h in grid pool; do run python rel_probe.py --task invdyn --input feats:raw_8 --head $h --out /workspace/overcook/results_rel; done
echo ALL_DONE
