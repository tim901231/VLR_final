#!/bin/bash
# Order-probe every PPO checkpoint of the order run as it appears; stop when PPO has exited and all are done.
source /venv/main/bin/activate; cd /workspace/overcook/overcooked_ai/state_probe
export PYTHONPATH=.:/workspace/overcook/overcooked_ai/src
R=/workspace/overcook/rl_soup_rush; OUT=$R/order_probe.json
while true; do
  running=$(ps aux | grep "run-name ppo_cnn8_orders" | grep -v grep >/dev/null && echo 1 || echo 0)
  new=$(python -c "
import glob, json
res = json.load(open('$OUT'))
print(' '.join(c for c in sorted(glob.glob('$R/ppo_cnn8_orders/ppo_u*.pt')) if c not in res))")
  if [ -n "$new" ]; then sleep 5; python order_probe.py probe --ckpts $new --out $OUT 2>&1 | grep -v Warn | grep -v "^\s*x = "
  elif [ "$running" = 0 ]; then echo "order probes done"; break; fi
  sleep 30
done
