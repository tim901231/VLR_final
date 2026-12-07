#!/bin/bash
# Rush hour, continued: PPO from ppo_cnn8_value/ppo_u0235.pt for another 1.5M steps (score was still rising at 1.5M).
source /venv/main/bin/activate
R=/workspace/overcook/rl_soup_rush; VF=/workspace/overcook/VLR_final; SP=/workspace/overcook/overcooked_ai/state_probe
RULES="--order-interval 15 --order-patience 60 --order-values tomato=60 --order-expire-penalty 10 --order-tip-step 4"
cd $VF
echo "== PPO2 $(date +%T)"
PYTHONPATH=src python -m overcooked_rl.ppo --layout soup_rush --orders true $RULES --obs-type pixels --pixel-size 224 --camera follow \
  --arch cnn8 --init-from $R/ppo_cnn8_value/ppo_u0235.pt --critic-warmup 0 --num-envs 32 --num-workers 32 --num-steps 200 \
  --num-minibatches 32 --update-epochs 4 --lr 1e-4 --ent-coef 0.003 --total-timesteps 1500000 --keep-every 10 --save-every 5 \
  --video false --seed 2 --out-dir $R --run-name ppo_cnn8_value2 > $R/ppo_cnn8_value2.log 2>&1 || { echo PPO2 failed; exit 1; }
echo "== eval $(date +%T)"
cd $SP && PYTHONPATH=.:/workspace/overcook/overcooked_ai/src python rl_ckpt_play.py --ckpts $R/ppo_cnn8_value2/ppo_u*.pt \
  --episodes 20 --out $R/play20_value.json 2>&1 | grep -v Warn
LAST=$(ls $R/ppo_cnn8_value2/ppo_u*.pt | sort | tail -1)
python rush_behaviour.py --ckpts $LAST --episodes 20 --out $R/rush_behaviour.json 2>&1 | grep -v Warn | tail -3
echo "== ALL DONE $(date +%T)"
