#!/bin/bash
source /venv/main/bin/activate
R=/workspace/overcook/rl_soup_rush
while pgrep -f "pipeline_value.sh|pipeline_rush_analysis.sh" >/dev/null; do sleep 60; done
cd /workspace/overcook/overcooked_ai/state_probe
LAST=$(ls $R/ppo_cnn8_value/ppo_u*.pt | sort | tail -1)
python rush_behaviour.py --ckpts $R/bc_cnn8_value/bc.pt $LAST --episodes 20 --out $R/rush_behaviour.json 2>&1 | grep -v Warn
echo "== ALL DONE $(date +%T)"
