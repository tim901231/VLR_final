#!/bin/bash
# After the rush-hour run: kitchen-state probe on its checkpoints, encoder drift / CKA for the order and rush runs.
source /venv/main/bin/activate
R=/workspace/overcook/rl_soup_rush; SP=/workspace/overcook/overcooked_ai/state_probe
while pgrep -f pipeline_value.sh >/dev/null; do sleep 60; done
cd $SP; export PYTHONPATH=.:/workspace/overcook/overcooked_ai/src
python -c "
import json; r = json.load(open('$R/probe_follow.json'))
json.dump({'reference/procgen_cnn': r['reference/procgen_cnn']}, open('$R/probe_rush.json', 'w'))"
echo "== probe $(date +%T)"
python rl_ckpt_probe.py --ckpts $R/bc_cnn8_value/bc_step*.pt $R/bc_cnn8_value/bc.pt $R/ppo_cnn8_value/ppo_u*.pt --episodes 0 \
  --out $R/probe_rush.json 2>&1 | grep -v Warn | grep -v "^\s*x = " | tail -5
echo "== drift $(date +%T)"
python rl_encoder_drift.py --runs orders rush --out $R/drift_orders_rush.json 2>&1 | grep -v Warn | tail -4
echo "== ALL DONE $(date +%T)"
