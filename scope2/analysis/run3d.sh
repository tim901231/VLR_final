#!/bin/bash
# Rerun of the scope-2 study on the teammate's 3D renderer (VLR_final). Frames rendered by run_render3d.sh.
set -u
cd "$(dirname "$0")"; source /venv/main/bin/activate
D=/workspace/overcook/data; O=/workspace/overcook/results3d
L=$O/logs; mkdir -p $L
run(){ n=$(echo "$@" | tr ' :/' '___' | tr -d '-' | cut -c1-200); [ -f "$L/$n.done" ] && return; "$@" > $L/$n.log 2>&1 && touch $L/$n.done || echo "FAILED $n"; echo "finished $n"; }
FROZEN=("dinov3_vitb16 --layer 3" "dinov3_vitb16 --layer 6" "dinov3_vitb16 --layer 9" "dinov3_vitb16" "resnet18 --layer layer3" "resnet18")

# 1) state probes, fixed camera 224
P="python probe.py --data $D/probe3d_224 --cache_dir $D/feats3d_224 --out $O/s224"
for e in "${FROZEN[@]}"; do run $P --encoder $e --mode frozen --head mlp; done
for r in 4 8 16; do run $P --encoder raw --layer $r --head mlp; done
run $P --encoder raw --layer 8 --head linear
run $P --encoder cnn8 --mode finetune
run $P --encoder dinov3_vits16 --mode finetune
run $P --encoder resnet18 --mode finetune --enc_lr 1e-3
rm -f $D/feats3d_224/dinov3_vitb16_6_timer.npy $D/feats3d_224/dinov3_vitb16_9_timer.npy

until grep -q RENDER_DONE $D/render3d.out; do sleep 30; done; grep FAILED $D/render3d.out
# 2) follow camera: zero-shot transfer of fixed-camera probes, then probes trained on follow frames
RUNS=$(ls $O/s224 | grep -v logs | tr '\n' ' ')
run python eval3d.py --results $O/s224 --runs $RUNS --data $D/probe3d_224_follow
P="python probe.py --data $D/probe3d_224_follow --cache_dir $D/feats3d_224_follow --out $O/s224_follow"
for e in "dinov3_vitb16 --layer 3" "dinov3_vitb16" "resnet18 --layer layer3"; do run $P --encoder $e --mode frozen --head mlp; done
run $P --encoder raw --layer 8 --head mlp
run $P --encoder cnn8 --mode finetune
rm -rf $D/feats3d_224_follow

# 3) agent-sized observations, 128x128
P="python probe.py --data $D/probe3d_128 --cache_dir $D/feats3d_128 --out $O/s128"
for e in "dinov3_vitb16 --layer 3" "dinov3_vitb16" "resnet18 --layer layer3"; do run $P --encoder $e --mode frozen --head mlp; done
for r in 4 8; do run $P --encoder raw --layer $r --head mlp; done
run $P --encoder cnn8 --mode finetune
rm -rf $D/feats3d_128

# 4) inverse dynamics (fixed 224; next-frame caches built on demand, deleted after)
R="python rel_probe.py --task invdyn --data $D/probe3d_224 --feats $D/feats3d_224 --out $O/rel"
for t in dinov3_vitb16_3 dinov3_vitb16_last resnet18_layer3 raw_8; do run $R --input feats:$t --head grid; done
run $R --input e2e:cnn --head grid
rm -f $D/feats3d_224/*_next.npy

# 5) procedural layouts (fixed 224): state probes on unseen layouts + relational probes
P="python probe.py --data $D/procgen3d_224 --cache_dir $D/feats_procgen3d --out $O/procgen"
for e in "dinov3_vitb16 --layer 3" "dinov3_vitb16" "resnet18 --layer layer3" "resnet18"; do run $P --encoder $e --mode frozen --head mlp; done
run $P --encoder raw --layer 8 --head mlp
run $P --encoder cnn8 --mode finetune
R="python rel_probe.py --task rel --data $D/procgen3d_224 --feats $D/feats_procgen3d --out $O/rel_procgen"
for t in dinov3_vitb16_3 dinov3_vitb16_last resnet18_layer3 resnet18_last raw_8; do run $R --input feats:$t --head grid; done
run $R --input e2e:cnn --head grid
echo ALL_DONE
