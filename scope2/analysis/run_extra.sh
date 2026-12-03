#!/bin/bash
# Extra runs for the report: fair pretrained-ResNet18 fine-tuning LR, and seeds for error bars.
set -u
cd "$(dirname "$0")"; source /venv/main/bin/activate
L=/workspace/overcook/results/logs
until grep -q ALL_DONE /workspace/overcook/results/run_rerun.out 2>/dev/null; do sleep 60; done
run(){ n=$(echo "$@" | tr ' ' '_' | tr -d '-'); [ -f "$L/$n.done" ] && return; python probe.py "$@" > $L/$n.log 2>&1 && touch $L/$n.done || echo "FAILED $n"; echo "finished $n"; }
# fair LR for pretrained ResNet18 fine-tuning
run --encoder resnet18 --mode finetune --head linear --enc_lr 3e-4 --name resnet18_last_finetune_linear_timer_enclr3e-4
run --encoder resnet18 --mode finetune --head linear --enc_lr 1e-3 --name resnet18_last_finetune_linear_timer_enclr1e-3
# seeds (main configs)
for s in 1 2; do
  for e in dinov3_vits16 dinov3_vitb16 resnet18 resnet18_rand; do run --encoder $e --mode frozen --head mlp --seed $s; done
  run --encoder resnet18 --layer layer3 --mode frozen --head mlp --seed $s
  run --encoder cnn --mode finetune --head linear --seed $s
  run --encoder resnet18_rand --mode finetune --head linear --seed $s
  run --encoder dinov3_vits16 --mode finetune --head linear --seed $s
done
echo ALL_DONE
