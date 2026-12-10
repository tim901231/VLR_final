# Scope 2: what does a vision agent learn? (state probing + RL on pixels)

Read this before running or changing anything under `scope2/`, `src/overcooked_rl/` (the RL parts listed below),
`report/` or `docs/`. It explains the research question, every experiment, how to rerun it, and where each number
in the report comes from.

## The question (this is the story of the final report)
Agents given the game state play Overcooked well, but a VLM that sees only the screen scores 0. What does a vision
agent need to learn to cook?
1. **Can a vision encoder read the game state from frames?** Yes, but only when trained with a moving (follow) camera.
   With a fixed camera every encoder memorises screen positions. (Report Sec. 4)
2. **Does a policy need the full state?** No. A pixel policy (BC, then PPO) plays at expert level, but its CNN keeps a
   *compact* state: chefs, pots, soups, the next orders. Spare counter items fade even when it starts from a full state
   reader. PPO raises the score 5x while barely changing the features. (Secs. 5–6)
3. **Can RL beat its teacher?** In "rush hour" the scripted teacher is far from the best rule. PPO from pixels beats the
   teacher by 39% and ties the best hand-written rule. It finds the rule's routine itself (one pot per recipe), and it
   changes the encoder only by trading details. PPO on the true state ends exactly at the best rule (735 vs 734), so
   that rule is near the ceiling of this kitchen; pixel PPO gets within 2% with argmax actions (724). (Secs. 7 and 9)
4. **How solid is what it learns?** With random starts the win holds over seeds, but what it cooks is fragile, and
   the way out of a jammed kitchen is a habit (each pot filled from the box on its side). (Secs. 7–8)

## Layout
```
src/overcooked_rl/          RL library (envs, PPO, BC, scripted experts, models). Scope-2 additions:
  envs.py                   rush-hour order rules (order_values / expire penalty / tip step); lossless obs gets
                            order-ticket planes when orders are on (ORDER_SLOTS x [onion, tomato, time left])
  scripted.py               ScriptedJointPolicy(priority = fifo | value | hold)
  collect.py                policies scripted_orders, scripted_orders_value, scripted_orders_hold; rush flags
  models.py                 cnn8 policy encoder (the scope-2 CNN), frozen DINOv3 encoders (dino_patch, dino3_patch, dino_cls)
  ppo.py / trajectory.py    order-rule flags; BC loader adds ticket planes for lossless obs
src/overcooked_ai_py/mdp/order_queue.py   per-recipe pay (values=...)
scope2_encoder/             the "state CNN" (cnn8_procgen3d_224.pt) + loader, trained to read the state (Q1)
scope2/analysis/            probing / evaluation / figure scripts (copied from the scope-2 fork, see below)
scope2/experiments/rl_soup_rush/   pipeline_*.sh (exact commands of every run) + all result JSONs
report/                     CVPR-template final report (has its own CLAUDE.md: page limit, style, TODOs)
docs/                       GitHub Pages project page (docs/README.md: how to publish, where videos come from)
```

## Paths: the scripts assume the original GPU-box layout
Every script has absolute paths. To rerun as is, recreate this layout (or edit the constants at the top of each script):
```
/workspace/overcook/VLR_final        this repo
/workspace/overcook/overcooked_ai    the scope-2 fork (state_probe/ = scope2/analysis here); its src/ is on PYTHONPATH
/workspace/overcook/data/soup_rush_224   probe frames + per-tile labels (make with analysis/soup_rush_data.py)
/workspace/overcook/rl_soup_rush     run outputs: demos, checkpoints, logs (pipelines write here)
/workspace/overcook/report/cvpr_final    the report (copy of report/ here)
```
Environment: `source /venv/main/bin/activate`. RL commands run from the repo root with `PYTHONPATH=src`. Analysis
scripts run from `scope2/analysis` (the fork's `state_probe/`) with `PYTHONPATH=.:/workspace/overcook/overcooked_ai/src`.
On boxes with few threads, export `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` for PPO with many workers
(otherwise "OpenBLAS pthread_create failed"); DINOv3 BC needs `OMP_NUM_THREADS=4`.
Checkpoints and demos are not in git (too large). Rerun a pipeline to regenerate them.

## Experiments (all on the `soup_rush` kitchen, follow camera, 224 px, one policy for both chefs)
| Run (folder in rl_soup_rush) | What | Pipeline | Results |
|---|---|---|---|
| `bc_cnn8_follow` -> `ppo_cnn8_follow` | pixel policy, random-init CNN, BC 100 expert games -> PPO 1M | (first run, commands in `collect.log` / `probe_watch.sh`) | `probe_follow.json`, `play10.json`, `drift.json` |
| `*_pre` | same, CNN starts from the state CNN | `pipeline_pre.sh` | `probe_follow_pre.json`, `play10_pre.json` |
| `ppo_cnn8_follow_nobc` | PPO without BC (never delivers a soup) | `pipeline_nobc.sh` | `probe_follow_nobc.json` |
| `bc_state` -> `ppo_state` | true-state input (lossless grid) upper bound | `pipeline_state.sh` | `play10_state.json` |
| `bc_dino*` | frozen DINOv3 (last layer / block 3 / CLS), BC only | `pipeline_dino.sh` | `play10_dino.json` |
| `*_orders` | timed orders (every 30 steps, patience 150) | `pipeline_orders.sh` | `order_probe.json`, `ticket_test.json`, `play10_orders.json` |
| `*_value`, `ppo_cnn8_value2` | rush hour (every 15, patience 60, tomato pays 60), teacher = oldest order first, PPO 1.5M + 1.5M | `pipeline_value.sh`, `pipeline_value2.sh` | `experts_value.json`, `play20_value.json`, `probe_rush.json`, `drift_orders_rush.json`, `rush_behaviour.json` |
| `*_hold` | rush hour, BC from the best rule, PPO 3M | `pipeline_hold.sh` | `play20_hold.json`, `rush_behaviour_hold.json` |
| `bc_state_rush` -> `ppo_state_rush` | rush hour with the true state + ticket planes, PPO 3M | `pipeline_rush_state.sh` | `play20_state_rush.json`, `play20_rush_argmax.json` |
| best-action eval | final pixel PPO policies scored with argmax actions | `analysis/rl_ckpt_play.py --deterministic` | `play20_rush_argmax_pixel.json` |
| rush hour, 3 seeds + random starts (OmniReset), ablations, recovery test, box swap | run on Pang-Chi's machine in `runs/rush_omni/` (gitignored; `jobs_*.txt`, `compile_results.py`, `recovery_test.py`, `swap_eval.py`, `probe_study.py`) | -- | copied to `scope2/experiments/rush_omni/`: `results.json`, `recovery.json`, `swap.json`, `swap_scripted.json` (scripted cooks in both kitchens), `general.json` (six-kitchen policy), `probes.json`, `probe_corr.json` (report Secs. 7–8 and the appendix) |

Rush-hour rule flags (all rush runs): `--order-interval 15 --order-patience 60 --order-values tomato=60 --order-expire-penalty 10 --order-tip-step 4`.

## Analysis scripts (scope2/analysis)
| Script | Does |
|---|---|
| `rl_ckpt_probe.py` | linear per-tile state probe on a policy CNN at each checkpoint (ROI-pool tile boxes, BN + 1x1 conv) |
| `rl_ckpt_play.py` | game score of checkpoints over N seeds (`--deterministic` for argmax) |
| `rl_encoder_drift.py` | linear CKA / weight drift of the policy CNN vs end of BC and vs the state CNN |
| `order_probe.py`, `ticket_test.py` | order probes on the policy's last 256-d vector; real / fake / no tickets test |
| `rush_behaviour.py` | what each player serves in rush hour (tomato share, expired, wrong) |
| `make_report_figs.py` | paper figures: `attr_probe`, `probe_curve`, `rush` |
| `make_rush_omni_figs.py` | paper figures from the rush-hour seeds / recovery results: `rush_combined` (Fig. 4), appendix `app_probe_score`, `app_swap`, `app_tasks` (every task vs its best scripted cook), `app_onion`; paths are relative to the repo |
| `make_stuck_strip.py` | real recovery-test cases rendered as annotated frames. `render` (needs the rush_omni checkpoints) caches them; `combined` draws Fig. 6 `recovery_combined` (Sec. 8: jam-test chart from `recovery.json`/`swap.json` + three frames); `draw --long` draws the appendix strip (`draw` alone redraws the old, unused `stuck_strip`) |
| `make_app_figs.py` | appendix kitchen maps and random-start examples (`render` with the project venv, then `draw`) |
| `make_web_data.py` | data for the project page's interactive charts (`docs/assets/data/charts.js`): training curves, score per seed, jam test |
| `make_qual_figs.py` | Fig. qual (`combined`) + the Sec. 9 numbers (`readout`, `timeline`) |
| `make_teaser.py` | Fig. 1 |
| `make_web_videos.py`, `make_rl_videos.py`, `make_render_compare.py` | videos for the project page |
| `procgen.py`, `render_dataset.py`, `soup_rush_data.py`, `probe.py`, `eval3d.py`, `box_free.py`, `run*.sh` | Q1: generated kitchens, labelled 3D datasets, state readers, camera experiments (Sec. 4 table) |

## Rules when continuing
- Report numbers must come from the JSONs in `scope2/experiments/rl_soup_rush/` (or rerun output). Do not round differently in different places.
- Do not claim the teacher loses by holding soups too long: measured carry time is the same as PPO's. The real gain is the pot routine.
- Keep `report/` within 6 pages (see `report/CLAUDE.md`).
