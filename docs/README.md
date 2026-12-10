# Project page

Static page for GitHub Pages: `index.html` + `assets/` (no build step, no external dependencies).

## Publish
1. Merge this folder into the branch you want to serve (usually `main`).
2. Repo owner: Settings → Pages → Source "Deploy from a branch" → branch `main`, folder `/docs` → Save.
3. The page appears at https://tim901231.github.io/VLR_final/ after a minute.

## Preview locally
```
cd docs && python -m http.server 8000   # then open http://localhost:8000
```

## Where the media come from (GPU box, /workspace/overcook)
| File | Made by |
|---|---|
| `images/teaser.png`, `images/qual.png` | `overcooked_ai/state_probe/make_teaser.py`, `make_qual_figs.py combined` (copied from `report/cvpr_final/fig/`) |
| `videos/env.mp4` | `make_render_compare.py` (`report/slides/render_compare.mp4`) |
| `videos/camera.mp4` | `report/slides/slide1_camera.gif` |
| `videos/expert_bc_ppo.mp4` | `make_rl_videos.py` (`compare_expert_bc_ppo.mp4`) |
| `videos/probe_curve.mp4` | `make_probe_curve.py --gif` |
| `videos/rush_compare.mp4`, `videos/policy_attention.mp4` | `make_web_videos.py compare attention` |
| `videos/rush_training.mp4`, `videos/tickets.mp4`, `videos/two_views.mp4` | `make_web_videos.py training tickets two_views` |
| `videos/px224_vs_px64.mp4`, `videos/demos_vs_scratch.mp4`, `videos/six_kitchens.mp4`, `videos/jam_test.mp4` and their `images/poster_*.jpg` | rush-hour results videos from Pang-Chi's machine: `runs/rush_omni/make_videos.py` (`report/videos/pixels.mp4`, `state.mp4`, `general.mp4`) and `runs/rush_omni/recovery_video.py` (`recovery.mp4`), with their `.jpg` stills (`runs/` is gitignored) |
| `images/random_starts.jpg` | `report/fig/app_random_starts.png` (`scope2/analysis/make_app_figs.py`), saved as JPEG |
| `data/charts.js` | `python scope2/analysis/make_web_data.py` (training curves, score per seed, jam test; from `scope2/experiments/rush_omni/` and `runs/rush_omni/report/curves.json`) |

`assets/charts.js` draws the three interactive charts (training curves, score per seed, jam test) as plain SVG from
`data/charts.js`: no libraries, hover or keyboard focus shows a tooltip, and "Show the numbers" opens a table. Rerun
`make_web_data.py` after new results; the chart code does not need to change.

All videos are re-encoded for the web, keeping files small (the whole page is about 30 MB):
```
ffmpeg -i IN -vf "scale='min(1280,iw)':-2:flags=lanczos,format=yuv420p" -c:v libx264 -preset slow -crf 28 -an -movflags +faststart OUT.mp4
```
