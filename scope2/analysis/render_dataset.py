"""Render Overcooked human-human trajectories to RGB frames + dense per-tile state labels.

Output (in --out):
  imgs_timer.npy    uint8 [N, H_px, W_px, 3]  frames with cooking-timer text (default renderer)
  imgs_notimer.npy  uint8 [N, H_px, W_px, 3]  same frames, timer text disabled (ablation)
  labels.npy        int8  [N, C, MAX_H, MAX_W] per-tile labels, -1 = ignore (see LABEL_SPECS)
  meta.parquet      one row per frame: layout, trial_id, timestep, split, grid_h, grid_w, state json
  spec.json         label channel names / class names / render config

Every frame is placed top-left on a fixed canvas of MAX_H x MAX_W tiles, so tile (y, x)
always occupies pixels [y*T:(y+1)*T, x*T:(x+1)*T]. This makes per-tile probing trivial.
"""

import argparse
import ast
import json
import os
from multiprocessing import Pool

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pandas as pd

HUMAN_DATA = os.path.join(
    os.path.dirname(__file__), "..", "src", "human_aware_rl", "static", "human_data", "cleaned"
)

MAX_H, MAX_W = 5, 13  # largest layout in the human data (you_shall_not_pass / marshmallow*)
TERRAIN_CHARS = " XPODTS"  # floor, counter, pot, onion disp., dish disp., tomato disp., serve
OBJ_CLASSES = ["none", "onion", "tomato", "dish", "soup"]
ORIENTS = {(0, -1): 0, (0, 1): 1, (1, 0): 2, (-1, 0): 3}  # N S E W

# channel name -> class names. Value -1 in labels.npy means "not applicable / ignore".
LABEL_SPECS = {
    "terrain": ["floor", "counter", "pot", "onion_disp", "dish_disp", "tomato_disp", "serve"],
    "player": ["none", "p0", "p1"],  # every in-grid tile
    "orient": ["N", "S", "E", "W"],  # player tiles only
    "held": OBJ_CLASSES,  # player tiles only
    "counter_obj": OBJ_CLASSES,  # counter (X) tiles only
    "pot_n": ["0", "1", "2", "3"],  # pot tiles: #ingredients
    "pot_tomato": ["0", "1", "2", "3"],  # pot tiles: #tomatoes
    "pot_status": ["empty", "idle", "cooking", "ready"],  # pot tiles
    "cook_prog": ["0-25%", "25-50%", "50-75%", "75-100%"],  # cooking pots only
}
CH = {k: i for i, k in enumerate(LABEL_SPECS)}

DEFAULT_HELDOUT = ["coordination_ring", "counter_circuit", "you_shall_not_pass"]


def parse_grid(layout_str):
    rows = ast.literal_eval(layout_str)
    # digits mark player start positions -> floor
    return [[" " if c.isdigit() else c for c in r] for r in rows]


def make_labels(state, grid):
    lab = np.full((len(LABEL_SPECS), MAX_H, MAX_W), -1, dtype=np.int8)
    H, W = len(grid), len(grid[0])
    for y in range(H):
        for x in range(W):
            t = grid[y][x]
            lab[CH["terrain"], y, x] = TERRAIN_CHARS.index(t)
            lab[CH["player"], y, x] = 0
            if t == "X":
                lab[CH["counter_obj"], y, x] = 0
            if t == "P":
                lab[CH["pot_n"], y, x] = 0
                lab[CH["pot_tomato"], y, x] = 0
                lab[CH["pot_status"], y, x] = 0

    for i, p in enumerate(state.players):
        x, y = p.position
        lab[CH["player"], y, x] = i + 1
        lab[CH["orient"], y, x] = ORIENTS[tuple(p.orientation)]
        h = p.held_object
        lab[CH["held"], y, x] = OBJ_CLASSES.index(h.name) if h is not None else 0

    for obj in state.objects.values():
        x, y = obj.position
        t = grid[y][x]
        if t == "P" and obj.name == "soup":
            ings = obj.ingredients
            lab[CH["pot_n"], y, x] = len(ings)
            lab[CH["pot_tomato"], y, x] = ings.count("tomato")
            if obj.is_ready:
                status = 3
            elif obj.is_cooking:
                status = 2
                frac = obj._cooking_tick / max(obj.cook_time, 1)
                lab[CH["cook_prog"], y, x] = min(int(frac * 4), 3)
            elif len(ings) > 0:
                status = 1
            else:
                status = 0
            lab[CH["pot_status"], y, x] = status
        elif t == "X":
            lab[CH["counter_obj"], y, x] = OBJ_CLASSES.index(obj.name)
    return lab


_VIS = {}


def _visualizers(tile):
    if tile not in _VIS:
        from overcooked_ai_py.mdp.overcooked_mdp import Recipe
        from overcooked_ai_py.visualization.state_visualizer import StateVisualizer

        Recipe.configure({})
        _VIS[tile] = (
            StateVisualizer(tile_size=tile, is_rendering_hud=False, is_rendering_cooking_timer=True),
            StateVisualizer(tile_size=tile, is_rendering_hud=False, is_rendering_cooking_timer=False),
        )
    return _VIS[tile]


def render(vis, state, grid, tile):
    import pygame

    surf = vis.render_state(state, grid)
    a = pygame.surfarray.array3d(surf).transpose(1, 0, 2)  # (h, w, 3)
    canvas = np.zeros((MAX_H * tile, MAX_W * tile, 3), dtype=np.uint8)
    canvas[:] = vis.background_color
    canvas[: a.shape[0], : a.shape[1]] = a
    return canvas


def process_trial(args):
    rows, tile = args
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedState

    vis_t, vis_n = _visualizers(tile)
    imgs_t, imgs_n, labs = [], [], []
    for state_json, layout_str in rows:
        grid = parse_grid(layout_str)
        state = OvercookedState.from_dict(json.loads(state_json))
        imgs_t.append(render(vis_t, state, grid, tile))
        imgs_n.append(render(vis_n, state, grid, tile))
        labs.append(make_labels(state, grid))
    return np.stack(imgs_t), np.stack(imgs_n), np.stack(labs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/workspace/overcook/data/probe_v1")
    ap.add_argument("--tile", type=int, default=32)
    ap.add_argument("--stride", type=int, default=5, help="keep every k-th timestep of each trial")
    ap.add_argument("--heldout", nargs="*", default=DEFAULT_HELDOUT)
    ap.add_argument("--max_trials_per_layout", type=int, default=None, help="debug")
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count()))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.RandomState(args.seed)

    dfs = []
    for y in ["2019", "2020"]:
        df = pd.read_pickle(os.path.join(HUMAN_DATA, f"{y}_hh_trials_all.pickle"))
        df["year"] = y
        dfs.append(df[["state", "layout", "layout_name", "trial_id", "cur_gameloop", "year"]])
    df = pd.concat(dfs, ignore_index=True)
    df["trial_id"] = df["year"] + "_" + df["trial_id"].astype(str)

    # trial-level split: held-out layouts -> test_layout; others 70/10/20 train/val/test
    split_of = {}
    for ln, g in df.groupby("layout_name"):
        trials = sorted(g["trial_id"].unique())
        rng.shuffle(trials)
        if args.max_trials_per_layout:
            trials = trials[: args.max_trials_per_layout]
        if ln in args.heldout:
            for t in trials:
                split_of[t] = "test_layout"
            continue
        n = len(trials)
        n_tr, n_va = int(round(0.7 * n)), max(1, int(round(0.1 * n)))
        for i, t in enumerate(trials):
            split_of[t] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
    df = df[df["trial_id"].isin(split_of)]

    jobs, metas = [], []
    for tid, g in df.groupby("trial_id", sort=True):
        g = g.sort_values("cur_gameloop").iloc[:: args.stride]
        jobs.append((list(zip(g["state"], g["layout"])), args.tile))
        grid = parse_grid(g["layout"].iloc[0])
        metas.append(
            pd.DataFrame(
                dict(
                    layout=g["layout_name"].values,
                    trial_id=tid,
                    timestep=g["cur_gameloop"].values,
                    split=split_of[tid],
                    grid_h=len(grid),
                    grid_w=len(grid[0]),
                    state=g["state"].values,
                )
            )
        )
    meta = pd.concat(metas, ignore_index=True)
    N = len(meta)
    Hp, Wp = MAX_H * args.tile, MAX_W * args.tile
    print(f"{N} frames from {len(jobs)} trials; canvas {Hp}x{Wp}")
    print(meta.groupby(["split"]).size())

    it = np.lib.format.open_memmap(os.path.join(args.out, "imgs_timer.npy"), "w+", np.uint8, (N, Hp, Wp, 3))
    iN = np.lib.format.open_memmap(os.path.join(args.out, "imgs_notimer.npy"), "w+", np.uint8, (N, Hp, Wp, 3))
    lab = np.lib.format.open_memmap(
        os.path.join(args.out, "labels.npy"), "w+", np.int8, (N, len(LABEL_SPECS), MAX_H, MAX_W)
    )
    from tqdm import tqdm

    i = 0
    with Pool(args.workers) as pool:
        for a, b, l in tqdm(pool.imap(process_trial, jobs), total=len(jobs)):
            n = len(l)
            it[i : i + n], iN[i : i + n], lab[i : i + n] = a, b, l
            i += n
    assert i == N
    it.flush(), iN.flush(), lab.flush()
    meta.to_parquet(os.path.join(args.out, "meta.parquet"))
    with open(os.path.join(args.out, "spec.json"), "w") as f:
        json.dump(
            dict(labels=LABEL_SPECS, tile=args.tile, max_h=MAX_H, max_w=MAX_W, stride=args.stride,
                 heldout=args.heldout, seed=args.seed),
            f,
            indent=1,
        )
    print("done ->", args.out)


if __name__ == "__main__":
    main()
