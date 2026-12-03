#!/bin/bash
# Re-run runs that finished before state_exact_dec was added (after ablations finish).
set -u
cd "$(dirname "$0")"; source /venv/main/bin/activate
L=/workspace/overcook/results/logs
until grep -q ALL_DONE /workspace/overcook/results/run_ablations.out 2>/dev/null; do sleep 60; done
for f in /workspace/overcook/results/*/results.json; do
  grep -q state_exact_dec "$f" && continue
  python - "$f" > /tmp/claude-0/rerun_args.txt <<'PY'
import json,sys; a=json.load(open(sys.argv[1]))["args"]
s=f"--encoder {a['encoder']} --mode {a['mode']} --head {a['head']}"
if a['layer']: s+=f" --layer {a['layer']}"
if not a['timer']: s+=" --no_timer"
if a.get('upsample',1)>1: s+=f" --upsample {a['upsample']}"
if a.get('train_frac',1)<1: s+=f" --train_frac {a['train_frac']}"
print(s)
PY
  args=$(cat /tmp/claude-0/rerun_args.txt); n=rerun_$(echo $args | tr ' ' '_' | tr -d '-')
  python probe.py $args > $L/$n.log 2>&1 && echo "finished $n" || echo "FAILED $n"
done
echo ALL_DONE
