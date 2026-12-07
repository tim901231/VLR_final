# VLR_final: Let Him Cook (CMU 16-824)

Team repo for "Let Him Cook: Is the Vision Agent Ready to Cook?". Based on Overcooked-AI (`src/overcooked_ai_py`),
with our RL library in `src/overcooked_rl`, a 3D renderer, and a web demo (`web_play/`).

Where to start, by task:
- **Understand / rerun the scope-2 experiments** (state probing, BC/PPO on pixels, rush hour): read `scope2/CLAUDE.md`.
- **Edit the final report** (CVPR template, 6-page limit, plain writing style, open TODOs per teammate): read
  `report/CLAUDE.md`. Build with `cd report && pdflatex main && bibtex main && pdflatex main && pdflatex main`.
- **Edit the project page** (GitHub Pages, served from `docs/`): read `docs/README.md`.
- Trained checkpoints from the policy team: `checkpoints/README.md`.

Do not commit secrets or tokens. Large files (checkpoints, demos, datasets) stay out of git; rerun the pipelines.
