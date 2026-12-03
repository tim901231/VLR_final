#!/bin/bash
# Rush hour with the TRUE state (lossless grid + order-ticket planes) instead of pixels: same teacher demos, same
# BC -> PPO 3M recipe as the pixel run. Separates "pixels are the bottleneck" from "the best rule is near optimal".
set -o pipefail
source /venv/main/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=/workspace/overcook/rl_soup_rush; D=$R/demos_value; BC=$R/bc_state_rush; PPO=$R/ppo_state_rush
VF=/workspace/overcook/VLR_final; SP=/workspace/overcook/overcooked_ai/state_probe
RULES="--order-interval 15 --order-patience 60 --order-values tomato=60 --order-expire-penalty 10 --order-tip-step 4"
cd $VF
echo "== BC $(date +%T)"
[ -f $BC/bc.pt ] || PYTHONPATH=src python -m overcooked_rl.bc --data $D --out $BC --obs-type lossless --arch cnn --epochs 15 \
  --batch-size 256 --lr 1e-3 --eval-episodes 0 > $R/bc_state_rush.log 2>&1 || { echo BC failed; exit 1; }
grep "^epoch 15" $R/bc_state_rush.log
echo "== PPO $(date +%T)"
PYTHONPATH=src python -m overcooked_rl.ppo --layout soup_rush --orders true $RULES --obs-type lossless --arch cnn \
  --init-from $BC/bc.pt --critic-warmup 5 --num-envs 32 --num-workers 16 --num-steps 200 --num-minibatches 32 \
  --update-epochs 4 --lr 1e-4 --ent-coef 0.003 --total-timesteps 3000000 --keep-every 20 --save-every 5 --video false \
  --out-dir $R --run-name ppo_state_rush > $R/ppo_state_rush.log 2>&1 || { echo PPO failed; exit 1; }
echo "== eval $(date +%T)"
cd $SP && PYTHONPATH=.:/workspace/overcook/overcooked_ai/src python rl_ckpt_play.py --ckpts $BC/bc.pt $PPO/ppo_u*.pt \
  --episodes 20 --out $R/play20_state_rush.json 2>&1 | grep -v Warn
LAST=$(ls $PPO/ppo_u*.pt | sort | tail -1)
PYTHONPATH=.:/workspace/overcook/overcooked_ai/src python rl_ckpt_play.py --ckpts $LAST --episodes 20 --deterministic \
  --out $R/play20_rush_argmax.json 2>&1 | grep -v Warn
echo "== ALL DONE $(date +%T)"
