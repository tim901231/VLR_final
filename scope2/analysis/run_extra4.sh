#!/bin/bash
set -u
cd "$(dirname "$0")"; source /venv/main/bin/activate
L=/workspace/overcook/results/logs
until grep -q ALL_DONE /workspace/overcook/results/run_extra3.out 2>/dev/null; do sleep 30; done
run(){ n=$(echo "$@" | tr ' ' '_' | tr -d '-'); [ -f "$L/$n.done" ] && return; python probe.py "$@" > $L/$n.log 2>&1 && touch $L/$n.done || echo "FAILED $n"; echo "finished $n"; }
run --encoder resnet18 --mode finetune --head linear --enc_lr 1e-3 --no_timer --name resnet18_last_finetune_linear_notimer_enclr1e-3
for s in 1 2; do run --encoder resnet18 --mode finetune --head linear --enc_lr 1e-3 --seed $s --name resnet18_last_finetune_linear_timer_enclr1e-3_s$s; done
echo ALL_DONE
