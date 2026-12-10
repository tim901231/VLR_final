# Final report: "Let Him Cook: Is the Vision Agent Ready to Cook?"

CMU 16-824 final project report, CVPR 2027 template (author kit release `CVPR2027-v1`, compiled in
`[pagenumbers]` mode, so there are no review line numbers). If you are an agent helping a team member, read this whole file
before editing.

**In the VLR_final repo** this folder is `report/`. The result JSONs and pipelines mentioned below are in
`scope2/experiments/rl_soup_rush/`, and the figure scripts are in `scope2/analysis/` (see `scope2/CLAUDE.md`).
The `/workspace/overcook/...` paths are where the files live on the original GPU box.

## Hard rules
- **Length: at most 6 pages, references excluded.** Check after every change (see Build). As of 2026-12-10 the main
  text fits 6 pages: the conclusion ends on page 6, after the team on Overleaf commented out "Who did what" (Sec. 1)
  and shrank Fig. 5 (`qual.pdf`) to 0.94 of the text width. The Acknowledgements (`sec/10_ack.tex`, the AI-use
  disclosure) then take the top of page 7, before the references; if acknowledgements count toward the limit, that
  is about 13 lines over. Every addition must come with an equal cut. Candidates: shorten the intro findings list,
  the DINOv3 paragraph in Sec. 5, the Setup paragraph in Sec. 6, the last sentences of "How PPO beats its teacher"
  in Sec. 9 (they repeat Sec. 7), or move "Recipes" (Sec. 7) to the appendix.
- **Appendix is commented out** (team decision on Overleaf, 2026-12-10: `\appendix` and
  `\input{sec/A_rush_ablations}` in `main.tex`). Four main-text references still point into it and print "??":
  `sec:app_settings` (Sec. 3), `fig:naturecnn` (Sec. 5), `sec:appendix` (Sec. 7 "Training", Sec. 8 "Jam test").
  Either reword them or put the appendix back.
  Float layout: Table 5 with Fig. 4 (`rush_combined`, inside the table float) lands on page 5 next to Sec. 7; both
  full-width figures, `fig/qual.pdf` (Fig. 5) and `fig/recovery_combined.pdf` (Fig. 6), are defined at the top of
  `sec/7b_recovery.tex` so that they land at the top of page 6 next to Sec. 9. If Sec. 7 or 8 moves by a column, check
  this again (defining `qual` in `sec/7_rush.tex` puts it on page 5 and pushes Table 5 to page 6).
- **Paragraph titles** are short topic labels ("Setup.", "Order probe.", "Score.", "Jam test."); the claim goes in the
  paragraph's first sentence, not in the title.
- **Few numbers in the text.** Numbers live in tables and figures. In the text, say it in words ("more than three times
  higher", "about a quarter") and keep only the one or two numbers that carry the claim.
- **Writing style: plain student writing.** Use short sentences, everyday words, and no fancy vocabulary ("utilise",
  "leverage", "elucidate"). It should still be precise and professional. Explain every number in words the first time it appears.
- **Every section must serve the one story** below. If a result does not help answer one of the two questions, leave it out
  or move it to the appendix.
- Numbers must come from the result files listed below. Don't round them differently in different places.
- Authors: Chung-Ting Tsai, Hao-Tang Tsui, Pang-Chi Lo, Yu-Rou Tuan (Andrew IDs only, no personal emails).

## The story (keep the writing smooth around it)
Agents given the game state cook well, but a VLM that sees only the screen scores 0. *What does a vision agent need to learn to cook?*
1. **Can a vision encoder learn the game state from frames?** Yes, but only with a moving camera. With a fixed camera, encoders
   memorise screen positions (Sec. 4).
2. **Is the full state what a policy needs?** No. A pixel policy (BC, then PPO) plays at expert level, but its encoder keeps a
   *compact* state: chef position, pot status and the next order. It drops details it doesn't need, even when it starts from a full
   state reader. PPO improves the score 5x while barely changing the features (Secs. 5–6).
3. **Can RL go beyond its teacher?** In a "rush hour" setting where the scripted expert is far from optimal, does PPO beat it,
   and does that require new visual features? PPO beats its teacher by 39% and roughly ties the best scripted rule. It finds
   the best rule's routine on its own (one pot per recipe, Sec. 9). Starting BC from the best rule gives a better start but
   the same end. PPO on the true state ends exactly at the best rule (735), so that rule is near the ceiling; pixel PPO
   reaches 724 with argmax actions. PPO trades features (held item up, counter item down) but never recovers the full state (Sec. 7).
   Over three seeds with random starts (Sec. 7, App. D) every demo-trained policy ties the best rule, but what it cooks is
   fragile (64 px or harsher settings: tomato only, though the encoder reads as well), and the routine is a habit: from
   stuck states (the jam test, Sec. 8) it fills each pot with "its" ingredient even when the pot holds the other one;
   swapping the boxes in training only makes it "use the nearest box".

## Files
```
main.tex            frame (title, authors, section order)
preamble.tex        template preamble; \TODO{} prints red. Disable \TODO for the final version (see comment in file)
sec/0_abstract.tex  sec/1_intro.tex  sec/2_related.tex  sec/3_env.tex
sec/4_state.tex     Q1: reading the state, camera table
sec/5_policy.tex    Q2: policy comparison table, probe-over-training curve, per-attribute probe
sec/6_orders.tex    orders: probe on the policy's last feature vector, ticket test
sec/7_rush.tex      Sec. 7, rush hour: setting, training (random starts defined here), score over seeds, features,
                    recipes (Table 5 + Fig. 4)
sec/7b_recovery.tex Sec. 8, "Can the Policy Get Unstuck?": jam test, random starts, wrong ingredients (Fig. 6);
                    also holds the fig/qual figure* (Fig. 5, used by Secs. 7 and 9) so that it lands on page 6
sec/8_qual.tex      Sec. 9, qualitative results: probe readout, occlusion maps, pot timeline (Fig. qual)
sec/9_conclusion.tex  Sec. 10 (file names keep the old numbers)
sec/10_ack.tex      Acknowledgements (unnumbered, before the references): use of AI tools
sec/A_rush_ablations.tex  appendix after the references (does not count toward the 6 pages; currently commented out in main.tex): A game settings and kitchen
                    maps, B performance on every task, C PPO without BC (Nature CNN), D rush hour with 3 seeds, random
                    starts (OmniReset), ablations, recovery test, box swap. Uses \usepackage{float} ([H]) and \raggedbottom
fig/                figures (see provenance below)
main.bib            references (check new entries carefully, with real authors/venues only)
```

## Build
`main.pdf` is committed so everyone can read the current draft: rebuild it before committing report changes.
```
pdflatex main && bibtex main && pdflatex main && pdflatex main
# page where references start (content must end by page 6):
for p in 1 2 3 4 5 6 7; do pdftotext -f $p -l $p main.pdf - | grep -q "^References" && echo $p; done
```

## Open TODOs (search for `\TODO` in the .tex files)
| Where | What | Owner |
|---|---|---|
| Fig. 2 `fig/motivation_teammates.png` + Sec. 1 | VLM baseline: check numbers, explain the `*` on IPPO 273, give the model / prompt / number of episodes | VLM team |
| Sec. 10 | limitations / future work for the web-demo part (the `\TODO` is commented out since 2026-12-10, the text is still not written) | team |

**Open question for the team:** slide 11 says the teammates' pixel PPO uses a **Nature CNN**, but the team policy code
(`VLR_final/src/overcooked_rl/models.py`) also has IMPALA. State which one each result uses.

## Where the numbers come from (GPU box, `/workspace/overcook`)
- Camera table (Sec. 4): `overcooked_ai/state_probe/make_slide1_camera.py` (values hard-coded from the box-free runs in
  `results3d/boxfree/`).
- Policy runs: `rl_soup_rush/` (one folder per run, `pipeline_*.sh` shows the exact commands):
  - `bc_cnn8_follow` → `ppo_cnn8_follow`: random-init CNN. `*_pre`: init from the state CNN. Probe results in
    `probe_follow.json`, `probe_follow_pre.json`, scores in `play10*.json`, feature similarity in `drift.json`.
  - `*_orders`: timed orders. Order probe `order_probe.json`, ticket test `ticket_test.json`.
  - `bc_state` / `ppo_state`: true-state input (`play10_state.json`).
  - `bc_dino3_patch`, `bc_dino_patch`, `bc_dino_cls`: frozen DINOv3 BC (`play10_dino.json`).
  - `*_value`: rush hour. Scripted experts in `experts_value.json`, PPO scores `play20_value.json` (20 games), state probe
    `probe_rush.json`, feature similarity `drift_orders_rush.json` (CKA table in Sec. 7 also uses `drift.json`), behaviour
    counts (tomato/onion served) `rush_behaviour.json`. Continuation run: `ppo_cnn8_value2` (updates offset by 235).
  - `*_hold`: BC from the best rule (`scripted_orders_hold`) then PPO 3M (`pipeline_hold.sh`): `play20_hold.json`
    (BC 267), `rush_behaviour_hold.json` (final ppo_u0469: 715, served 16.8, expired 8.3).
- Qualitative numbers (Sec. 9): `make_qual_figs.py readout` prints per-item recall (spare onions on counters: state CNN
  0.98, policy 0.01; counter soups 0.86 vs 0.85). `timeline` prints pot time (cooking 0.33 teacher vs 0.42 PPO) and
  stay actions (0.19 vs 0.05). PPO cooks 100% of soups in "its" pot vs 68% for the teacher; filling takes 10.5 vs 16
  steps (computed from `fig/qual_cache/rush_games.pkl`).
- Appendix (rush hour, seeds and random starts): these runs live in the VLR_final repo under `runs/rush_omni/`
  (the whole `runs/` folder is gitignored, scripts included, so it is only on Pang-Chi's machine; commands in
  `jobs_*.txt`). The result files below are copied into `scope2/experiments/rush_omni/` (tracked).
  Scores (20 games, normal rules): `results.json` from `compile_results.py`. Probes: `probes.json`, `probe_corr.json`
  (`probe_study.py`). Recovery test: `recovery.json` (`recovery_test.py`, `natural_stuck.py`, `recovery_export.py`).
  Crate swap: `swap.json` (`swap_eval.py`). These are separate reruns from the same 100 teacher games, so their BC-only
  numbers differ from the rush table in Sec. 7.
- Figure scripts: `overcooked_ai/state_probe/make_report_figs.py` (paper-sized figures → `fig/`),
  `make_probe_curve.py`, `make_order_curve.py`, `make_render_compare.py` (slide-sized PNGs in `report/slides/`).

## Figure provenance
| File | Made by |
|---|---|
| `teaser.pdf` (Fig. 1) | `make_teaser.py` (state from the soup_rush probe games, tickets from a rush game; compact map follows Sec. 5/9: soups kept, spare items faded) |
| `render_compare_still.png` | `make_render_compare.py` (old Fig. 1, no longer used) |
| `attr_probe.pdf`, `probe_curve.pdf` | `make_report_figs.py` |
| `rush.pdf` | `make_report_figs.py rush` (no longer in the paper; its probe panel is panel (a) of `rush_combined.pdf`) |
| `rush_combined.pdf` (Fig. 4), `app_probe_score.pdf`, `app_swap.pdf`, `app_tasks.pdf`, `app_onion.pdf` (appendix) | `scope2/analysis/make_rush_omni_figs.py` (needs matplotlib; reads `scope2/experiments/rl_soup_rush/` and `scope2/experiments/rush_omni/`). Fig. 4 sits inside the Table 5 float (`\captionof`) so it does not leave a float-only column on page 6 |
| `recovery_combined.pdf` (Fig. 6, Sec. 8), `stuck_strip_long.pdf` (appendix) | `scope2/analysis/make_stuck_strip.py render` (project venv + the checkpoints in `runs/rush_omni`, Pang-Chi's machine), then `combined` / `draw --long` (matplotlib). `stuck_strip.pdf` (old Fig. 4 d-f) is no longer used |
| `app_kitchens.pdf`, `app_random_starts.pdf` (appendix) | `scope2/analysis/make_app_figs.py render`, then `draw` |
| `qual.pdf` (Fig. 5) | `make_qual_figs.py combined` (caches probe predictions and 20 rush games in `fig/qual_cache/`; `readout`, `saliency`, `timeline` make single panels and print the numbers used in Sec. 9) |
| `rl_probe_curve.png`, `rl_order_curve.png` | old slide versions, no longer used in the paper |
| `motivation_teammates.png`, `nature_cnn_probe_teammates.png` | extracted from the team slides. Teammates should replace them with their own source figures. `nature_cnn_probe_teammates.png` is Fig. 9 in App. C (PPO without BC); its run folder kept only the final checkpoint (`checkpoints/nature_sparse_cramped_room.pt`), so the probe curve cannot be recomputed from this repo |
