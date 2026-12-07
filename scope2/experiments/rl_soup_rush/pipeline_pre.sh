#!/bin/bash
# Pretrained-init run: wait for BC -> probe BC ckpts -> PPO (probing each ckpt as it lands) -> 10-game returns.
source /venv/main/bin/activate
R=/workspace/overcook/rl_soup_rush; BC=$R/bc_cnn8_follow_pre; PPO=$R/ppo_cnn8_follow_pre; OUT=$R/probe_follow_pre.json
SP=/workspace/overcook/overcooked_ai/state_probe
probe() { (cd $SP && PYTHONPATH=.:/workspace/overcook/overcooked_ai/src python rl_ckpt_probe.py --ckpts "$@" --episodes 3 --out $OUT 2>&1 | grep -v Warn | grep -v "^\s*x = "); }
cp $R/probe_follow.json /tmp/ref.json 2>/dev/null
python - <<'PY'   # carry the reference (state-trained CNN) score over
import json; r = json.load(open("/workspace/overcook/rl_soup_rush/probe_follow.json"))
json.dump({"reference/procgen_cnn": r["reference/procgen_cnn"]}, open("/workspace/overcook/rl_soup_rush/probe_follow_pre.json", "w"))
PY
until [ -f $BC/bc.pt ]; do sleep 15; done; sleep 5
echo "== BC done $(date +%T)"
cd /workspace/overcook/VLR_final
PYTHONPATH=src nohup python -m overcooked_rl.ppo --layout soup_rush --obs-type pixels --pixel-size 224 --camera follow --arch cnn8 \
  --init-from $BC/bc.pt --critic-warmup 5 --num-envs 32 --num-workers 32 --num-steps 200 --num-minibatches 32 --update-epochs 4 \
  --lr 1e-4 --ent-coef 0.003 --total-timesteps 1000000 --keep-every 10 --save-every 5 --video false \
  --out-dir $R --run-name ppo_cnn8_follow_pre > $R/ppo_cnn8_follow_pre.log 2>&1 &
echo "== PPO started $(date +%T)"
probe $(for s in 0 10 25 50 100 200 400 700 1000 1500 2000 3000; do echo $BC/bc_step$s.pt; done) $BC/bc.pt
sleep 20
while true; do
  running=$(pgrep -f "run-name ppo_cnn8_follow_pre" >/dev/null && echo 1 || echo 0)
  new=$(python -c "
import glob, json
res = json.load(open('$OUT'))
print(' '.join(c for c in sorted(glob.glob('$PPO/ppo_u*.pt')) if c not in res))")
  if [ -n "$new" ]; then sleep 5; probe $new
  elif [ "$running" = 0 ]; then break; fi
  sleep 30
done
echo "== PPO done, probes done $(date +%T)"
cd $SP && PYTHONPATH=.:/workspace/overcook/overcooked_ai/src python rl_ckpt_play.py --ckpts \
  $(for s in 0 10 25 50 100 200 400 700 1000 1500 2000 3000; do echo $BC/bc_step$s.pt; done) $BC/bc.pt $PPO/ppo_u*.pt \
  --episodes 10 --out $R/play10_pre.json 2>&1 | grep -v Warn
echo "== ALL DONE $(date +%T)"
