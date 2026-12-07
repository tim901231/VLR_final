#!/bin/bash
# Timed random orders on soup_rush: order-aware expert demos -> BC (CNN from the state CNN) -> PPO (order reward),
# probing every checkpoint, then 10-game returns. Tickets are drawn on the policy's follow-camera frames.
set -o pipefail
source /venv/main/bin/activate
R=/workspace/overcook/rl_soup_rush; D=$R/demos_orders; BC=$R/bc_cnn8_orders; PPO=$R/ppo_cnn8_orders; OUT=$R/probe_orders.json
SP=/workspace/overcook/overcooked_ai/state_probe; VF=/workspace/overcook/VLR_final
probe() { (cd $SP && PYTHONPATH=.:/workspace/overcook/overcooked_ai/src python rl_ckpt_probe.py --ckpts "$@" --episodes 3 --out $OUT 2>&1 | grep -v Warn | grep -v "^\s*x = "); }
python -c "
import json; r = json.load(open('$R/probe_follow.json'))
json.dump({'reference/procgen_cnn': r['reference/procgen_cnn']}, open('$OUT', 'w'))"
cd $VF
echo "== collect $(date +%T)"
PYTHONPATH=src python -m overcooked_rl.collect --policy scripted_orders --orders --layout soup_rush --episodes 100 \
  --epsilon 0 0.05 0.1 0.2 --seed 7 --out $D > $R/collect_orders.log 2>&1 || { echo collect failed; exit 1; }
tail -1 $R/collect_orders.log
echo "== BC $(date +%T)"
PYTHONPATH=src:. python -m overcooked_rl.bc --data $D --out $BC --obs-type pixels --pixel-size 224 --camera follow --arch cnn8 \
  --init-encoder scope2_encoder/cnn8_procgen3d_224.pt --epochs 15 --batch-size 256 --lr 1e-3 --amp --eval-episodes 0 \
  --save-steps 0 100 1000 2000 3000 > $R/bc_cnn8_orders.log 2>&1 || { echo BC failed; exit 1; }
grep "^epoch 15" $R/bc_cnn8_orders.log
echo "== PPO $(date +%T)"
PYTHONPATH=src nohup python -m overcooked_rl.ppo --layout soup_rush --orders true --obs-type pixels --pixel-size 224 --camera follow \
  --arch cnn8 --init-from $BC/bc.pt --critic-warmup 5 --num-envs 32 --num-workers 32 --num-steps 200 --num-minibatches 32 \
  --update-epochs 4 --lr 1e-4 --ent-coef 0.003 --total-timesteps 1000000 --keep-every 10 --save-every 5 --video false \
  --out-dir $R --run-name ppo_cnn8_orders > $R/ppo_cnn8_orders.log 2>&1 &
probe $BC/bc_step0.pt $BC/bc_step100.pt $BC/bc_step1000.pt $BC/bc_step2000.pt $BC/bc_step3000.pt $BC/bc.pt
sleep 30
while true; do
  running=$(pgrep -f "run-name ppo_cnn8_orders" >/dev/null && echo 1 || echo 0)
  new=$(python -c "
import glob, json
res = json.load(open('$OUT'))
print(' '.join(c for c in sorted(glob.glob('$PPO/ppo_u*.pt')) if c not in res))")
  if [ -n "$new" ]; then sleep 5; probe $new
  elif [ "$running" = 0 ]; then break; fi
  sleep 30
done
echo "== PPO done, probes done $(date +%T)"
cd $SP && PYTHONPATH=.:/workspace/overcook/overcooked_ai/src python rl_ckpt_play.py --ckpts $BC/bc_step*.pt $BC/bc.pt $PPO/ppo_u*.pt \
  --episodes 10 --out $R/play10_orders.json 2>&1 | grep -v Warn
echo "== ALL DONE $(date +%T)"
