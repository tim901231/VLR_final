#!/bin/bash
set -u
cd "$(dirname "$0")"; source /venv/main/bin/activate
L=/workspace/overcook/results/logs
until grep -q ALL_DONE /workspace/overcook/results/run_extra2.out 2>/dev/null; do sleep 30; done
run(){ n=$(echo "$@" | tr ' ' '_' | tr -d '-'); [ -f "$L/$n.done" ] && return; python probe.py "$@" > $L/$n.log 2>&1 && touch $L/$n.done || echo "FAILED $n"; echo "finished $n"; }
for f in 0.05 0.1 0.25 0.5; do run --encoder dinov3_vitb16 --layer 3 --mode frozen --head mlp --train_frac $f; done
echo ALL_DONE
