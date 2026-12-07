#!/bin/bash
# "Rush hour + premium dish": orders every 15 ticks, patience 60, tomato soup pays 60 (onion 20).
# Teacher = "cook nonstop, serve only ordered soups" expert (best scripted rule). BC -> PPO 3M -> 20-game returns.
set -o pipefail
source /venv/main/bin/activate
R=/workspace/overcook/rl_soup_rush; D=$R/demos_hold; BC=$R/bc_cnn8_hold; PPO=$R/ppo_cnn8_hold
VF=/workspace/overcook/VLR_final; SP=/workspace/overcook/overcooked_ai/state_probe
RULES="--order-interval 15 --order-patience 60 --order-values tomato=60 --order-expire-penalty 10 --order-tip-step 4"
cd $VF
echo "== collect $(date +%T)"
PYTHONPATH=src python -m overcooked_rl.collect --policy scripted_orders_hold --orders $RULES --layout soup_rush --episodes 100 \
  --epsilon 0 0.05 0.1 0.2 --seed 11 --out $D > $R/collect_hold.log 2>&1 || { echo collect failed; exit 1; }
tail -1 $R/collect_hold.log
echo "== BC $(date +%T)"
PYTHONPATH=src:. python -m overcooked_rl.bc --data $D --out $BC --obs-type pixels --pixel-size 224 --camera follow --arch cnn8 \
  --init-encoder scope2_encoder/cnn8_procgen3d_224.pt --epochs 15 --batch-size 256 --lr 1e-3 --amp --eval-episodes 0 \
  --save-steps 0 100 1000 2000 3000 > $R/bc_cnn8_hold.log 2>&1 || { echo BC failed; exit 1; }
grep "^epoch 15" $R/bc_cnn8_hold.log
echo "== PPO $(date +%T)"
PYTHONPATH=src python -m overcooked_rl.ppo --layout soup_rush --orders true $RULES --obs-type pixels --pixel-size 224 --camera follow \
  --arch cnn8 --init-from $BC/bc.pt --critic-warmup 5 --num-envs 32 --num-workers 32 --num-steps 200 --num-minibatches 32 \
  --update-epochs 4 --lr 1e-4 --ent-coef 0.003 --total-timesteps 3000000 --keep-every 10 --save-every 5 --video false \
  --out-dir $R --run-name ppo_cnn8_hold > $R/ppo_cnn8_hold.log 2>&1 || { echo PPO failed; exit 1; }
echo "== eval $(date +%T)"
cd $SP && PYTHONPATH=.:/workspace/overcook/overcooked_ai/src python rl_ckpt_play.py --ckpts $BC/bc.pt $(ls $PPO/ppo_u*.pt | awk "NR%2==0") \
  --episodes 20 --out $R/play20_hold.json 2>&1 | grep -v Warn
LAST=$(ls $PPO/ppo_u*.pt | sort | tail -1)
python rush_behaviour.py --ckpts $LAST --episodes 20 --out $R/rush_behaviour_hold.json 2>&1 | grep -v Warn | tail -3
echo "== ALL DONE $(date +%T)"
