"""Relational / decision-relevant / temporal labels for every frame of an existing probe dataset.

Writes into DATA_DIR:
  rel_labels.npy   int8 [N, K]   (-1 = not applicable), columns described in rel_spec.json
  act_mask.npy     uint8 [N, 2]  6-bit mask per player: actions consistent with the observed t -> t+1 transition
  act.npy          int8 [N, 2]   action actually taken at t (index into ACTIONS)
  imgs_next.npy    uint8 [N, H, W, 3]  rendered frame t+1 (timer on)          [--render_next]
Order of rows = meta.parquet order.
"""
import argparse, ast, json, os
from collections import deque
from multiprocessing import Pool

os.environ.setdefault("SDL_VIDEODRIVER", "dummy"); os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np, pandas as pd

HUMAN = os.path.join(os.path.dirname(__file__), "..", "src", "human_aware_rl", "static", "human_data", "cleaned")
ACTIONS = [(0, -1), (0, 1), (1, 0), (-1, 0), (0, 0), "interact"]  # N S E W STAY INTERACT (= Action.ALL_ACTIONS)
ACT_NAMES = ["N", "S", "E", "W", "stay", "interact"]
OBJ = ["none", "onion", "tomato", "dish", "soup"]
TARGETS = {"onion_disp": "O", "tomato_disp": "T", "dish_disp": "D", "pot": "P", "serve": "S"}
DIST_BINS = ["0", "1", "2", "3-4", "5-7", "8+", "unreachable"]
FACE = ["floor", "counter", "pot", "onion_disp", "dish_disp", "tomato_disp", "serve", "partner"]
TERR = {" ": 0, "X": 1, "P": 2, "O": 3, "D": 4, "T": 5, "S": 6}


def build_spec():
    cols = {}
    for i in (0, 1):
        for t in TARGETS:
            cols[f"p{i}_dist_{t}"] = DIST_BINS
        cols[f"p{i}_partner_blocks"] = ["no", "yes"]  # some reachable target becomes unreachable if partner is an obstacle
        cols[f"p{i}_facing"] = FACE
        cols[f"p{i}_interact_held"] = OBJ  # held object after pressing INTERACT (partner stays)
        cols[f"p{i}_interact_effect"] = ["no", "yes"]  # does INTERACT change the state at all?
    for t in ["onion_disp", "dish_disp", "pot", "serve"]:
        cols[f"closer_{t}"] = ["p0", "p1", "tie"]
    cols["players_adjacent"] = ["no", "yes"]
    cols["players_connected"] = ["no", "yes"]  # can the players reach each other's region?
    cols["n_counter_objs"] = ["0", "1", "2", "3", "4+"]
    cols["n_ready_soups"] = ["0", "1", "2+"]
    cols["n_cooking"] = ["0", "1", "2+"]
    return cols


SPEC = build_spec()
COLS = list(SPEC)


def bfs(grid, start, blocked=()):
    H, W = len(grid), len(grid[0]); dist = {start: 0}; q = deque([start])
    while q:
        x, y = q.popleft()
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < W and 0 <= ny < H and grid[ny][nx] == " " and (nx, ny) not in dist and (nx, ny) not in blocked:
                dist[(nx, ny)] = dist[(x, y)] + 1; q.append((nx, ny))
    return dist


def dist_to(grid, dist, ch):
    """min BFS distance to a floor tile adjacent to any tile of type ch; None if unreachable, -1 if no such tile."""
    H, W = len(grid), len(grid[0]); found = False; best = None
    for y in range(H):
        for x in range(W):
            if grid[y][x] != ch:
                continue
            found = True
            for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                d = dist.get((x + dx, y + dy))
                if d is not None and (best is None or d < best):
                    best = d
    return -1 if not found else best


def dbin(d):
    if d is None:
        return 6
    return 0 if d == 0 else 1 if d == 1 else 2 if d == 2 else 3 if d <= 4 else 4 if d <= 7 else 5


def held(p):
    return OBJ.index(p.held_object.name) if p.held_object is not None else 0


def labels_for(state, s_next, ja, mdp, grid):
    lab = np.full(len(COLS), -1, np.int8); c = {k: i for i, k in enumerate(COLS)}
    pos = [tuple(p.position) for p in state.players]
    dists_static = [bfs(grid, pos[i]) for i in (0, 1)]
    dists_block = [bfs(grid, pos[i], blocked={pos[1 - i]}) for i in (0, 1)]
    raw = {}
    for i in (0, 1):
        blocks = False
        for t, ch in TARGETS.items():
            d = dist_to(grid, dists_static[i], ch); raw[(i, t)] = d
            if d == -1:
                continue
            lab[c[f"p{i}_dist_{t}"]] = dbin(d)
            if d is not None and dist_to(grid, dists_block[i], ch) is None:
                blocks = True
        lab[c[f"p{i}_partner_blocks"]] = int(blocks)
        p = state.players[i]; fx, fy = p.position[0] + p.orientation[0], p.position[1] + p.orientation[1]
        lab[c[f"p{i}_facing"]] = 7 if (fx, fy) == pos[1 - i] else TERR[grid[fy][fx]]
        a = [(0, 0), (0, 0)]; a[i] = "interact"
        ns, _ = mdp.get_state_transition(state, tuple(a))
        lab[c[f"p{i}_interact_held"]] = held(ns.players[i])
        lab[c[f"p{i}_interact_effect"]] = int(ns.players != state.players or ns.objects != state.objects)
    for t in ["onion_disp", "dish_disp", "pot", "serve"]:
        d0, d1 = raw[(0, t)], raw[(1, t)]
        if d0 == -1 or (d0 is None and d1 is None):
            continue
        d0 = 1e9 if d0 is None else d0; d1 = 1e9 if d1 is None else d1
        lab[c[f"closer_{t}"]] = 0 if d0 < d1 else 1 if d1 < d0 else 2
    lab[c["players_adjacent"]] = int(abs(pos[0][0] - pos[1][0]) + abs(pos[0][1] - pos[1][1]) == 1)
    lab[c["players_connected"]] = int(any(
        (pos[1][0] + dx, pos[1][1] + dy) in dists_static[0] for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0))))
    objs = list(state.objects.values())
    lab[c["n_counter_objs"]] = min(sum(grid[o.position[1]][o.position[0]] == "X" for o in objs), 4)
    pots = [o for o in objs if o.name == "soup" and grid[o.position[1]][o.position[0]] == "P"]
    lab[c["n_ready_soups"]] = min(sum(o.is_ready for o in pots), 2)
    lab[c["n_cooking"]] = min(sum(o.is_cooking for o in pots), 2)

    # inverse dynamics: actions consistent with the observed transition, per player
    act = [ACTIONS.index(a) for a in ja]; mask = [0, 0]
    for i in (0, 1):
        for k, a in enumerate(ACTIONS):
            jj = list(ja); jj[i] = a
            try:
                ns, _ = mdp.get_state_transition(state, tuple(jj))
            except Exception:
                continue
            if ns.players == s_next.players and ns.objects == s_next.objects:
                mask[i] |= 1 << k
        if mask[i] == 0:  # should not happen (transitions verified 100%); fall back to the taken action
            mask[i] = 1 << act[i]
    return lab, act, mask


def parse_ja(s):
    ja = ast.literal_eval(s) if isinstance(s, str) else s
    return tuple("interact" if isinstance(a, str) else tuple(a) for a in ja)


_MDP = {}


def work(args):
    layout, rows, render, tile = args
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld, OvercookedState, Recipe
    if layout not in _MDP:
        _MDP[layout] = OvercookedGridworld.from_layout_name(layout)
    mdp = _MDP[layout]; grid = [list(r) for r in mdp.terrain_mtx]
    if render:
        import render_dataset as rd
        vis = rd._visualizers(tile)[0]
    L, A, M, I = [], [], [], []
    for s, s2, ja in rows:
        st = OvercookedState.from_dict(json.loads(s)); st2 = OvercookedState.from_dict(json.loads(s2))
        lab, act, mask = labels_for(st, st2, parse_ja(ja), mdp, grid)
        L.append(lab); A.append(act); M.append(mask)
        if render:
            I.append(rd.render(vis, st2, grid, tile))
    return np.stack(L), np.array(A, np.int8), np.array(M, np.uint8), (np.stack(I) if render else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/workspace/overcook/data/probe_v1")
    ap.add_argument("--render_next", action="store_true")
    ap.add_argument("--workers", type=int, default=48)
    A = ap.parse_args()
    meta = pd.read_parquet(os.path.join(A.data, "meta.parquet"))
    spec = json.load(open(os.path.join(A.data, "spec.json")))
    # attach joint action at t and state at t+1 from the raw data
    raw = []
    for y in ["2019", "2020"]:
        df = pd.read_pickle(os.path.join(HUMAN, f"{y}_hh_trials_all.pickle"))
        df["trial_id"] = y + "_" + df["trial_id"].astype(str)
        df = df.sort_values(["trial_id", "cur_gameloop"])
        df["state_next"] = df.groupby("trial_id")["state"].shift(-1)
        raw.append(df[["trial_id", "cur_gameloop", "joint_action", "state_next"]])
    raw = pd.concat(raw).rename(columns={"cur_gameloop": "timestep"})
    m = meta.merge(raw, on=["trial_id", "timestep"], how="left")
    assert len(m) == len(meta)
    last = m["state_next"].isna()
    m.loc[last, "state_next"] = m.loc[last, "state"]  # final step of a trial: no next state -> treat as stay
    m.loc[last, "joint_action"] = "[[0, 0], [0, 0]]"
    print(f"{len(m)} rows ({last.sum()} trial-final rows treated as no-op)")

    jobs, order = [], []
    for (tid, lay), g in m.groupby(["trial_id", "layout"], sort=False):
        jobs.append((lay, list(zip(g["state"], g["state_next"], g["joint_action"])), A.render_next, spec["tile"]))
        order.append(g.index.values)
    N = len(m)
    L = np.full((N, len(COLS)), -1, np.int8); ACT = np.zeros((N, 2), np.int8); MASK = np.zeros((N, 2), np.uint8)
    if A.render_next:
        Hp, Wp = spec["max_h"] * spec["tile"], spec["max_w"] * spec["tile"]
        IMG = np.lib.format.open_memmap(os.path.join(A.data, "imgs_next.npy"), "w+", np.uint8, (N, Hp, Wp, 3))
    from tqdm import tqdm
    import sys; sys.path.insert(0, os.path.dirname(__file__))
    with Pool(A.workers) as pool:
        for ix, (l, a, mk, im) in tqdm(zip(order, pool.imap(work, jobs)), total=len(jobs)):
            L[ix], ACT[ix], MASK[ix] = l, a, mk
            if A.render_next:
                IMG[ix] = im
    np.save(os.path.join(A.data, "rel_labels.npy"), L); np.save(os.path.join(A.data, "act.npy"), ACT)
    np.save(os.path.join(A.data, "act_mask.npy"), MASK)
    if A.render_next:
        IMG.flush()
    json.dump(dict(cols=SPEC, actions=ACT_NAMES), open(os.path.join(A.data, "rel_spec.json"), "w"), indent=1)
    # summary
    for k, col in enumerate(COLS):
        v = L[:, k]; v = v[v >= 0]
        print(f"{col:28s}", dict(zip(*[x.tolist() for x in np.unique(v, return_counts=True)])))
    amb = np.array([[bin(x).count("1") for x in r] for r in MASK])
    print("actions:", np.bincount(ACT.ravel(), minlength=6), "| mean #consistent actions", amb.mean().round(2),
          "| frac unambiguous", (amb == 1).mean().round(3))


if __name__ == "__main__":
    main()
