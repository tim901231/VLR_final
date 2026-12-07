#!/bin/bash
set -u
cd "$(dirname "$0")"; source /venv/main/bin/activate
L=/workspace/overcook/results/logs
until grep -q ALL_DONE /workspace/overcook/results/run_extra.out 2>/dev/null; do sleep 60; done
run(){ n=$(echo "$@" | tr ' ' '_' | tr -d '-'); [ -f "$L/$n.done" ] && return; python probe.py "$@" > $L/$n.log 2>&1 && touch $L/$n.done || echo "FAILED $n"; echo "finished $n"; }
for s in 1 2; do for h in linear mlp; do run --encoder dinov3_vitb16 --layer 3 --mode frozen --head $h --seed $s; done; done
run --encoder dinov3_vitb16 --layer 3 --mode frozen --head mlp --no_timer
echo ALL_DONE
