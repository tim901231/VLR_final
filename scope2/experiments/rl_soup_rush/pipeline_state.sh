#!/bin/bash
# Experiment 1: privileged-state upper bound. Same demos and BC -> PPO recipe as the pixel run (ppo_cnn8_follow),
# but the policy sees the lossless symbolic grid state (GridCNN) instead of follow-camera frames.
set -o pipefail
source /venv/main/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=/workspace/overcook/rl_soup_rush; D=$R/demos; BC=$R/bc_state; PPO=$R/ppo_state
VF=/workspace/overcook/VLR_final; SP=/workspace/overcook/overcooked_ai/state_probe
cd $VF
echo "== BC $(date +%T)"
[ -f $BC/bc.pt ] || PYTHONPATH=src python -m overcooked_rl.bc --data $D --out $BC --obs-type lossless --arch cnn --epochs 15 --batch-size 256 \
  --lr 1e-3 --eval-episodes 0 > $R/bc_state.log 2>&1 || { echo BC failed; exit 1; }
grep "^epoch 15" $R/bc_state.log
echo "== PPO $(date +%T)"
PYTHONPATH=src python -m overcooked_rl.ppo --layout soup_rush --obs-type lossless --arch cnn --init-from $BC/bc.pt \
  --critic-warmup 5 --num-envs 32 --num-workers 16 --num-steps 200 --num-minibatches 32 --update-epochs 4 --lr 1e-4 \
  --ent-coef 0.003 --total-timesteps 1000000 --keep-every 10 --save-every 5 --video false --seed 1 \
  --out-dir $R --run-name ppo_state > $R/ppo_state.log 2>&1 || { echo PPO failed; exit 1; }
echo "== eval $(date +%T)"
cd $SP && PYTHONPATH=.:/workspace/overcook/overcooked_ai/src python rl_ckpt_play.py --ckpts $BC/bc.pt $PPO/ppo_u*.pt \
  --episodes 10 --out $R/play10_state.json 2>&1 | grep -v Warn
echo "== ALL DONE $(date +%T)"
