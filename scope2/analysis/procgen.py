"""Procedurally generated layouts + random valid states, rendered and labelled exactly like probe_v1
(per-tile state labels + relational labels), for testing generalization to many unseen layouts.

Splits by LAYOUT: train / val / test_layout (unseen layouts); 'test' = new states on train layouts.
Writes DATA_DIR/{imgs_timer.npy, labels.npy, rel_labels.npy, meta.parquet, spec.json, rel_spec.json}
"""
import argparse, json, os, random
from multiprocessing import Pool

os.environ.setdefault("SDL_VIDEODRIVER", "dummy"); os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np, pandas as pd

import render_dataset as rd
import rel_labels as rl


def make_layout(rng):
    from overcooked_ai_py.mdp import layout_generator as lg
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
    while True:
        W = int(rng.integers(5, 14)); H = int(rng.choice([4, 5], p=[0.25, 0.75]))
        if W * H < 24:
            continue
        params = dict(inner_shape=(W, H), prop_empty=float(rng.uniform(0.55, 0.85)), prop_feats=float(rng.uniform(0.08, 0.18)),
                      start_all_orders=[{"ingredients": ["onion", "onion", "onion"]}], display=False)
        random.seed(int(rng.integers(1 << 30))); np.random.seed(int(rng.integers(1 << 30)))
        try:
            m = lg.LayoutGenerator.mdp_gen_fn_from_dict(params, outer_shape=(W, H))({})
        except Exception:
            continue
        grid = [list(r) for r in m.terrain_mtx]
        # with prob 0.5 turn a reachable border counter into a tomato dispenser
        if rng.random() < 0.5:
            cand = [(x, y) for y in range(H) for x in range(W) if grid[y][x] == "X" and any(
                0 <= x + dx < W and 0 <= y + dy < H and grid[y + dy][x + dx] == " " for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)))]
            if cand:
                x, y = cand[int(rng.integers(len(cand)))]; grid[y][x] = "T"
        floor = [(x, y) for y in range(H) for x in range(W) if grid[y][x] == " "]
        if len(floor) < 4 or not any("P" in r for r in grid):
            continue
        g2 = [r[:] for r in grid]; (x1, y1), (x2, y2) = floor[0], floor[1]
        g2[y1][x1], g2[y2][x2] = "1", "2"  # start markers required by from_grid (unused)
        mdp = OvercookedGridworld.from_grid(["".join(r) for r in g2])
        return mdp, grid


def random_state(rng, grid, cook_time_of):
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedState, PlayerState, ObjectState, SoupState
    H, W = len(grid), len(grid[0])
    has_t = any("T" in r for r in grid)
    ings_pool = ["onion", "tomato"] if has_t else ["onion"]
    floor = [(x, y) for y in range(H) for x in range(W) if grid[y][x] == " "]
    i, j = rng.choice(len(floor), 2, replace=False)
    dirs = [(0, -1), (0, 1), (1, 0), (-1, 0)]

    def soup(pos, n, status):
        ings = [ObjectState(str(rng.choice(ings_pool)), pos) for _ in range(n)]
        ct = cook_time_of(ings)
        tick = -1 if status == "idle" else (int(rng.integers(0, ct)) if status == "cooking" else ct)
        return SoupState(pos, ingredients=ings, cooking_tick=tick, cook_time=ct)

    def held_obj(pos):
        r = rng.random()
        if r < 0.45:
            return None
        k = str(rng.choice(["onion", "tomato", "dish", "soup"] if has_t else ["onion", "dish", "soup"]))
        return soup(pos, int(rng.integers(1, 4)), "ready") if k == "soup" else ObjectState(k, pos)

    players = []
    for p in (floor[i], floor[j]):
        players.append(PlayerState(p, dirs[int(rng.integers(4))], held_object=held_obj(p)))
    objects = {}
    for y in range(H):
        for x in range(W):
            if grid[y][x] == "X" and rng.random() < 0.08:
                objects[(x, y)] = held_obj((x, y)) or ObjectState("onion", (x, y))
            elif grid[y][x] == "P":
                r = rng.random()
                if r < 0.35:
                    continue
                n = int(rng.integers(1, 4))
                status = "idle" if r < 0.6 else ("cooking" if r < 0.85 else "ready")
                objects[(x, y)] = soup((x, y), n, status)
    return OvercookedState(players, objects, all_orders=[{"ingredients": ["onion", "onion", "onion"]}])


def work(args):
    seed, n_states, tile = args
    rng = np.random.default_rng(seed)
    from overcooked_ai_py.mdp.overcooked_mdp import Recipe
    mdp, grid = make_layout(rng)

    def cook_time_of(ings):
        return Recipe([o.name for o in ings]).time

    vis = rd._visualizers(tile)[0]
    I, Y, R, S = [], [], [], []
    for _ in range(n_states):
        st = random_state(rng, grid, cook_time_of)
        I.append(rd.render(vis, st, grid, tile)); Y.append(rd.make_labels(st, grid))
        lab, _, _ = rl.labels_for(st, st, ((0, 0), (0, 0)), mdp, grid)
        R.append(lab); S.append(json.dumps(st.to_dict()))
    return np.stack(I), np.stack(Y), np.stack(R), S, ["".join(r) for r in grid]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/workspace/overcook/data/procgen_v1")
    ap.add_argument("--n_train", type=int, default=400); ap.add_argument("--n_val", type=int, default=50)
    ap.add_argument("--n_test", type=int, default=100); ap.add_argument("--per_layout", type=int, default=60)
    ap.add_argument("--test_states_on_train", type=int, default=10)
    ap.add_argument("--tile", type=int, default=32); ap.add_argument("--workers", type=int, default=48)
    A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
    jobs, splits = [], []
    for k in range(A.n_train + A.n_val + A.n_test):
        sp = "train" if k < A.n_train else ("val" if k < A.n_train + A.n_val else "test_layout")
        n = A.per_layout + (A.test_states_on_train if sp == "train" else 0)
        jobs.append((10_000 + k, n, A.tile)); splits.append(sp)
    N = sum(j[1] for j in jobs); Hp, Wp = rd.MAX_H * A.tile, rd.MAX_W * A.tile
    IMG = np.lib.format.open_memmap(os.path.join(A.out, "imgs_timer.npy"), "w+", np.uint8, (N, Hp, Wp, 3))
    LAB = np.lib.format.open_memmap(os.path.join(A.out, "labels.npy"), "w+", np.int8, (N, len(rd.LABEL_SPECS), rd.MAX_H, rd.MAX_W))
    REL = np.zeros((N, len(rl.COLS)), np.int8); meta = []
    from tqdm import tqdm
    i = 0
    with Pool(A.workers) as pool:
        for (seed, n, _), sp, (im, y, r, s, g) in tqdm(zip(jobs, splits, pool.imap(work, jobs)), total=len(jobs)):
            IMG[i:i + n], LAB[i:i + n], REL[i:i + n] = im, y, r
            for k in range(n):
                spk = "test" if (sp == "train" and k >= A.per_layout) else sp
                meta.append(dict(layout=f"gen{seed}", trial_id=f"gen{seed}", timestep=k, split=spk,
                                 grid_h=len(g), grid_w=len(g[0]), state=s[k], grid="|".join(g)))
            i += n
    IMG.flush(); LAB.flush(); np.save(os.path.join(A.out, "rel_labels.npy"), REL)
    meta = pd.DataFrame(meta); meta.to_parquet(os.path.join(A.out, "meta.parquet"))
    json.dump(dict(labels=rd.LABEL_SPECS, tile=A.tile, max_h=rd.MAX_H, max_w=rd.MAX_W, procgen=vars(A)),
              open(os.path.join(A.out, "spec.json"), "w"), indent=1)
    json.dump(dict(cols=rl.SPEC, actions=rl.ACT_NAMES), open(os.path.join(A.out, "rel_spec.json"), "w"), indent=1)
    print(N, "frames;", meta.groupby("split").size().to_dict())
    for k, col in enumerate(rl.COLS):
        v = REL[:, k]; v = v[v >= 0]
        print(f"{col:28s}", dict(zip(*[x.tolist() for x in np.unique(v, return_counts=True)])))


if __name__ == "__main__":
    main()
