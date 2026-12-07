#!/bin/bash
# PPO without BC: CNN from the scope-2 state CNN, random policy/value heads, shaped reward annealed to sparse.
# Starts when the pretrained BC->PPO run's PPO exits; probes every checkpoint; 10-game returns at the end.
source /venv/main/bin/activate
R=/workspace/overcook/rl_soup_rush; PPO=$R/ppo_cnn8_follow_nobc; OUT=$R/probe_follow_nobc.json
SP=/workspace/overcook/overcooked_ai/state_probe
probe() { (cd $SP && PYTHONPATH=.:/workspace/overcook/overcooked_ai/src python rl_ckpt_probe.py --ckpts "$@" --episodes 3 --out $OUT 2>&1 | grep -v Warn | grep -v "^\s*x = "); }
python -c "
import json; r = json.load(open('$R/probe_follow.json'))
json.dump({'reference/procgen_cnn': r['reference/procgen_cnn']}, open('$OUT', 'w'))"
sleep 60
while pgrep -f "run-name ppo_cnn8_follow_pre" >/dev/null; do sleep 15; done
echo "== start $(date +%T)"
cd /workspace/overcook/VLR_final
PYTHONPATH=src nohup python -m overcooked_rl.ppo --layout soup_rush --obs-type pixels --pixel-size 224 --camera follow --arch cnn8 \
  --init-encoder scope2_encoder/cnn8_procgen3d_224.pt --reward shaped --shaping-anneal-steps 1500000 \
  --num-envs 32 --num-workers 32 --num-steps 200 --num-minibatches 32 --update-epochs 4 \
  --lr 2.5e-4 --ent-coef 0.01 --total-timesteps 2000000 --keep-every 10 --save-every 5 --video false \
  --out-dir $R --run-name ppo_cnn8_follow_nobc > $R/ppo_cnn8_follow_nobc.log 2>&1 &
sleep 60
while true; do
  running=$(pgrep -f "run-name ppo_cnn8_follow_nobc" >/dev/null && echo 1 || echo 0)
  new=$(python -c "
import glob, json
res = json.load(open('$OUT'))
print(' '.join(c for c in sorted(glob.glob('$PPO/ppo_u*.pt')) if c not in res))")
  if [ -n "$new" ]; then sleep 5; probe $new
  elif [ "$running" = 0 ]; then break; fi
  sleep 30
done
echo "== PPO done, probes done $(date +%T)"
cd $SP && PYTHONPATH=.:/workspace/overcook/overcooked_ai/src python rl_ckpt_play.py --ckpts $PPO/ppo_u*.pt \
  --episodes 10 --out $R/play10_nobc.json 2>&1 | grep -v Warn
echo "== ALL DONE $(date +%T)"
