#!/bin/bash
set -u
cd "$(dirname "$0")"; source /venv/main/bin/activate
D=/workspace/overcook/data
python render3d.py --src $D/probe_v1 --out $D/probe3d_224 --res 224 --camera fixed --next || echo FAILED 224
python render3d.py --src $D/probe_v1 --out $D/probe3d_224_follow --res 224 --camera follow || echo FAILED follow
python render3d.py --src $D/probe_v1 --out $D/probe3d_128 --res 128 --camera fixed || echo FAILED 128
python render3d.py --src $D/procgen_v1 --out $D/procgen3d_224 --res 224 --camera fixed || echo FAILED procgen
echo RENDER_DONE
