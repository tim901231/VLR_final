#!/bin/bash
# Probe every PPO checkpoint as it appears; stop once PPO has exited and all are probed.
source /venv/main/bin/activate
cd /workspace/overcook/overcooked_ai/state_probe
export PYTHONPATH=.:/workspace/overcook/overcooked_ai/src
R=/workspace/overcook/rl_soup_rush
while true; do
  running=$(pgrep -f "overcooked_rl.ppo" >/dev/null && echo 1 || echo 0)
  new=$(python - <<'PY'
import glob, json, os
res = json.load(open("/workspace/overcook/rl_soup_rush/probe_follow.json"))
print(" ".join(c for c in sorted(glob.glob("/workspace/overcook/rl_soup_rush/ppo_cnn8_follow/ppo_u*.pt")) if c not in res))
PY
)
  if [ -n "$new" ]; then
    sleep 5  # let torch.save finish
    python rl_ckpt_probe.py --ckpts $new --episodes 5 --out $R/probe_follow.json 2>&1 | grep -v Warn | grep -v "^\s*x = "
  elif [ "$running" = 0 ]; then
    echo "PPO finished; all checkpoints probed"; break
  fi
  sleep 30
done
