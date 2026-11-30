# Scope 2 visual encoder (3D renderer)

A small CNN (1.25M parameters, 5 MB) trained from scratch to read the Overcooked game state from frames rendered by
`overcooked_ai_py/visualization/renderer_3d.py`. Intended as the visual front end of a pixel policy (Scope 3).

| File | What it is |
|---|---|
| `cnn8_procgen3d_224.pt` | weights: encoder + the per-tile state probe head + config |
| `encoder.py` | standalone model definition, `load_encoder`, `to_input`, and an optional per-tile state decoder |
| `example.py` | renders a state, runs the encoder, prints the decoded per-tile state |
| `cnn8_follow_boxfree_224.pt` | **follow-camera, grid-unaware** model: same CNN + a query head that finds the tiles itself |
| `example_follow.py` | renders a follow-camera frame and decodes it from the image alone (no camera, no boxes) |

```bash
PYTHONPATH=src:. python scope2_encoder/example.py      # needs torch, torchvision, moderngl
```

```python
from scope2_encoder.encoder import load_encoder, to_input
enc = load_encoder("scope2_encoder/cnn8_procgen3d_224.pt").eval()
fmap = enc(to_input(img))   # img: (224, 224, 3) or (B, 224, 224, 3) uint8 from Renderer3D(mdp, 224, 224, ss=2)
                            # fmap: (B, 256, 28, 28) -> feed to the policy (fine-tune or freeze the encoder)
```

## Input it expects
- `Renderer3D(mdp, width=224, height=224, ss=2, camera="fixed")`, default pitch/fov, no HUD.
- RGB uint8, converted by `to_input` (scale to [0,1], ImageNet mean/std).
- Other resolutions run (the network is fully convolutional, output = input / 8) but were not trained on; for
  128x128 or the follow camera, retrain (about 5 minutes with the scope-2 scripts).

## Architecture
5 stages of two 3x3 conv + BatchNorm + ReLU, channels 32-64-64-128-256, strides 2,2,2,1,1 (total stride 8).
1.22 GMACs per 224x224 frame (0.40 at 128x128). For comparison: ResNet18 11.7M params, DINOv3-B ~86M.

## How it was trained
- Data: 24,000 frames from **400 procedurally generated kitchens** (repo `LayoutGenerator`, width 5-13, height 4-5)
  with **random valid states** (2 chefs, random positions/facing/held items, objects on counters, pots at every stage),
  rendered at 224x224 with the fixed camera.
- Task: per-tile state readout (terrain, chef, facing, held object, counter object, pot contents, pot status, cooking
  progress), features ROI-pooled in each tile's projected box; encoder trained end-to-end, 20 epochs.

## How good it is
State score = mean of 8 per-label metrics (macro-F1 / chef localisation).

| Test set | Score |
|---|---|
| 100 unseen random kitchens | **0.971** (80% of frames fully correct) |
| Held-out human-gameplay kitchens (`coordination_ring`, `counter_circuit`, `you_shall_not_pass`), never seen | **0.908** |
| Same CNN architecture trained on the human-gameplay kitchens instead, same held-out kitchens | 0.565 |

Per kitchen on human-gameplay frames (300 frames each): chefs are found in 91-100% of cases; held objects are the
weakest label (79-99%, 61% on `you_shall_not_pass`, where it also reports about one phantom chef per frame).
Held items are small and are hidden when a chef faces away from the camera.

## Follow-camera, grid-unaware model (`cnn8_follow_boxfree_224.pt`)
The first checkpoint pools features inside each tile's box, computed from the renderer's camera. A policy is never told
where tiles are, so this second model learns to find them itself: one learned query per grid cell (5x13) attends over the
CNN's feature map, with no camera or box input. It was trained end to end on **follow-camera** frames
(`Renderer3D(mdp, 224, 224, ss=2, camera="follow", follow_smooth=0.0)`) of the 10 human-gameplay training kitchens.

```python
from scope2_encoder.encoder import load_boxfree, decode_state_boxfree, to_input
enc, head = load_boxfree("scope2_encoder/cnn8_follow_boxfree_224.pt")
fmap = enc.eval()(to_input(img))                     # (B, 256, 28, 28) -> policy input
state = decode_state_boxfree(enc, head.eval(), img, grid)   # optional per-tile readout from the image alone
```

| Test (no boxes given) | Score | Chefs on the right tile |
|---|---|---|
| Follow camera, training kitchens (new games) | **0.975** | 100% |
| Fixed camera (never seen), training kitchens | 0.796 | 78% |
| Follow camera, held-out kitchens | 0.599 | 43% |

(These are the scores of this file. The run in report v3 used the same settings and scored 0.968 / 0.817 / 0.620; the
difference is GPU run-to-run noise. 18 MB: the 1.25M-param CNN plus a 3-layer transformer query head.)

Why it matters: a grid-unaware model trained on the *fixed* camera collapses on follow frames (CNN 0.375, raw pixels
0.339), because it learns where tiles sit in its training view. Training on the moving camera fixes this, and the CNN
learns the most camera-general localisation (0.817 on the fixed camera, vs. DINOv3 0.626, raw pixels 0.497).
Limit: only 10 training kitchens, so unseen kitchens are weak (~0.6). Train with procedural kitchens before relying
on it for new layouts. Report v3, section 5.

## Known limits
- Trained with 2 chefs: the per-tile "player" output only knows p0/p1. The feature map itself should still be useful
  with 4 chefs, but it has not been tested on 4-chef frames.
- `cnn8_procgen3d_224.pt`: fixed camera, 224x224 only (see above). `cnn8_follow_boxfree_224.pt`: follow camera, 10 kitchens.
- Random states are evenly distributed, unlike real play; fine-tuning on gameplay frames should help.

Source: scope-2 study, branch `scope2-state-probe` of the scope-2 fork (`state_probe/`, run
`results3d/procgen/cnn8_last_finetune_linear_timer`), report v2 section 4.
