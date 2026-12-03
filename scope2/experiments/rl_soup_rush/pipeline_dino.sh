#!/bin/bash
# Experiment 2: frozen DINOv3 policies (BC only), same 100 demos and BC recipe as the pixel CNN run (bc_cnn8_follow).
# Waits for the rush-hour pipeline to free the GPU.
set -o pipefail
source /venv/main/bin/activate
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
R=/workspace/overcook/rl_soup_rush; D=$R/demos
VF=/workspace/overcook/VLR_final; SP=/workspace/overcook/overcooked_ai/state_probe
while pgrep -f pipeline_value.sh >/dev/null; do sleep 60; done
cd $VF
for A in dino3_patch dino_patch dino_cls; do
  echo "== BC $A $(date +%T)"
  PYTHONPATH=src python -m overcooked_rl.bc --data $D --out $R/bc_$A --obs-type pixels --pixel-size 224 --camera follow --arch $A \
    --epochs 15 --batch-size 256 --lr 1e-3 --amp --eval-episodes 0 > $R/bc_$A.log 2>&1 || { echo BC $A failed; continue; }
  grep "^epoch 15" $R/bc_$A.log
done
echo "== eval $(date +%T)"
cd $SP && PYTHONPATH=.:/workspace/overcook/overcooked_ai/src python rl_ckpt_play.py \
  --ckpts $R/bc_dino3_patch/bc.pt $R/bc_dino_patch/bc.pt $R/bc_dino_cls/bc.pt --episodes 10 --out $R/play10_dino.json 2>&1 | grep -v Warn
echo "== ALL DONE $(date +%T)"
