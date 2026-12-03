"""Re-render an existing probe dataset (probe_v1 human data or procgen_v1) with the teammate's 3D renderer
(VLR_final/src/overcooked_ai_py/visualization/renderer_3d.py). Same frames, same splits, same labels.

Because the 3D view is perspective, tiles no longer sit on a pixel grid. For every frame we project each tile's
3D box ([x+-0.5] x [0, h] x [y+-0.5], h = 1.0, or 1.9 for pots so the floating progress bar is included) with the
renderer's camera matrix and store its 2D bounding box; probes ROI-pool features inside these boxes
(analogue of "the probe knows where the tile is" in the 2D study).

Writes OUT/{imgs_timer.npy, boxes.npy, labels.npy, meta.parquet, spec.json} (+ imgs_next.npy, boxes_next.npy with
--next) and symlinks rel_labels.npy / act*.npy / rel_spec.json from the source.

Label changes vs 2D: pot_n / pot_tomato are masked (-1) for cooking/ready pots (the 3D soup only shows the tomato
ratio as a colour); with the follow camera, tiles whose box is mostly off-screen are masked.
"""
import argparse, importlib.util, json, os, shutil
from multiprocessing import Pool

import numpy as np, pandas as pd

R3D_PATH = "/workspace/overcook/VLR_final/src/overcooked_ai_py/visualization/renderer_3d.py"
LAB = ["terrain", "player", "orient", "held", "counter_obj", "pot_n", "pot_tomato", "pot_status", "cook_prog"]
CH = {k: i for i, k in enumerate(LAB)}


def load_r3d():
    spec = importlib.util.spec_from_file_location("renderer_3d", R3D_PATH)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def tile_boxes_3d(vp, grid, W, H, max_h, max_w, pot_h=1.9, h=1.0):
    """(max_h*max_w, 4) pixel boxes x0,y0,x1,y1 (clipped) + visible fraction per tile (0 outside the layout)."""
    gh, gw = len(grid), len(grid[0])
    out = np.zeros((max_h, max_w, 4), np.float32); vis = np.zeros((max_h, max_w), np.float32)
    out[..., 2:] = 1.0
    for y in range(gh):
        for x in range(gw):
            top = pot_h if grid[y][x] == "P" else h
            c = np.array([[x + dx, hy, y + dz, 1.0] for dx in (-.5, .5) for dz in (-.5, .5) for hy in (0.0, top)])
            clip = c @ vp.T
            ndc = clip[:, :3] / clip[:, 3:4]
            px = (ndc[:, 0] + 1) / 2 * W; py = (1 - ndc[:, 1]) / 2 * H
            b = np.array([px.min(), py.min(), px.max(), py.max()])
            area = (b[2] - b[0]) * (b[3] - b[1])
            bc = np.array([np.clip(b[0], 0, W), np.clip(b[1], 0, H), np.clip(b[2], 0, W), np.clip(b[3], 0, H)])
            vis[y, x] = max(bc[2] - bc[0], 0) * max(bc[3] - bc[1], 0) / max(area, 1e-6)
            if vis[y, x] > 0:
                out[y, x] = bc
    return out.reshape(-1, 4), vis


def mdp_for(layout, grid):
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
    if not layout.startswith("gen"):
        return OvercookedGridworld.from_layout_name(layout)
    g2 = [list(r) for r in grid]
    floor = [(x, y) for y in range(len(g2)) for x in range(len(g2[0])) if g2[y][x] == " "]
    (x1, y1), (x2, y2) = floor[0], floor[1]; g2[y1][x1], g2[y2][x2] = "1", "2"
    return OvercookedGridworld.from_grid(["".join(r) for r in g2])


_CTX = None


def work(job):
    global _CTX
    layout, grid, rows, states, W, H, camera, max_h, max_w = job
    import moderngl
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedState, Recipe
    Recipe.configure({})
    r3d = load_r3d()
    if _CTX is None:
        _CTX = moderngl.create_standalone_context(backend="egl"); _CTX.gc_mode = "auto"
    mdp = mdp_for(layout, grid)
    r = r3d.Renderer3D(mdp, width=W, height=H, ss=2, camera=camera, follow_smooth=0.0, ctx=_CTX)
    imgs, boxes, vis = [], [], []
    fixed = None
    for s in states:
        st = OvercookedState.from_dict(json.loads(s))
        imgs.append(r.render(st))
        if camera == "fixed" and fixed is not None:
            b, v = fixed
        else:
            b, v = tile_boxes_3d(r.vp, grid, W, H, max_h, max_w); fixed = (b, v)
        boxes.append(b); vis.append(v)
    del r
    return rows, np.stack(imgs), np.stack(boxes), np.stack(vis)


def next_states(meta):
    """state at t+1 for each probe_v1 row (same merge as rel_labels.py; trial-final rows -> same state)."""
    import rel_labels as rl
    raw = []
    for y in ["2019", "2020"]:
        df = pd.read_pickle(os.path.join(rl.HUMAN, f"{y}_hh_trials_all.pickle"))
        df["trial_id"] = y + "_" + df["trial_id"].astype(str)
        df = df.sort_values(["trial_id", "cur_gameloop"])
        df["state_next"] = df.groupby("trial_id")["state"].shift(-1)
        raw.append(df[["trial_id", "cur_gameloop", "state_next"]])
    raw = pd.concat(raw).rename(columns={"cur_gameloop": "timestep"})
    m = meta.merge(raw, on=["trial_id", "timestep"], how="left"); assert len(m) == len(meta)
    return m["state_next"].fillna(m["state"]).values


def pwrite_rows(path, arr_rows, data):
    """write rows `arr_rows` (sorted unique ints) of an existing .npy with plain writes (mmap is slow here)."""
    m = np.load(path, mmap_mode="r"); off, row = m.offset, int(np.prod(m.shape[1:])) * m.dtype.itemsize; del m
    brk = np.where(np.diff(arr_rows) != 1)[0] + 1; pos = 0
    with open(path, "r+b") as f:
        for run in np.split(arr_rows, brk):
            f.seek(off + int(run[0]) * row); f.write(np.ascontiguousarray(data[pos:pos + len(run)]).tobytes())
            pos += len(run)


def render_set(meta, states, out_img, out_box, W, H, camera, max_h, max_w, workers, chunk=400):
    N = len(meta)
    np.lib.format.open_memmap(out_img, "w+", np.uint8, (N, H, W, 3)).flush()
    BOX = np.zeros((N, max_h * max_w, 4), np.float32); VIS = np.zeros((N, max_h, max_w), np.float32)
    jobs = []
    for (lay, g), d in meta.groupby(["layout", "grid"], sort=False):
        ix = d.index.values
        grid = [[" " if c.isdigit() else c for c in r] for r in g.split("|")]
        for s in range(0, len(ix), chunk):
            rr = np.sort(ix[s:s + chunk])
            jobs.append((lay, grid, rr, [states[i] for i in rr], W, H, camera, max_h, max_w))
    from tqdm import tqdm
    with Pool(workers) as pool:
        for rows, im, b, v in tqdm(pool.imap_unordered(work, jobs), total=len(jobs)):
            pwrite_rows(out_img, rows, im); BOX[rows] = b; VIS[rows] = v
    np.save(out_box, BOX)
    return VIS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/workspace/overcook/data/probe_v1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=224)
    ap.add_argument("--camera", choices=["fixed", "follow"], default="fixed")
    ap.add_argument("--next", action="store_true", help="also render frame t+1 (inverse dynamics)")
    ap.add_argument("--workers", type=int, default=12)
    A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
    meta = pd.read_parquet(os.path.join(A.src, "meta.parquet")).reset_index(drop=True)
    spec = json.load(open(os.path.join(A.src, "spec.json")))
    mh, mw = spec["max_h"], spec["max_w"]
    if "grid" not in meta.columns:  # human data: terrain from the layout definition (as in rel_labels.py)
        from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
        g = {l: "|".join("".join(r) for r in OvercookedGridworld.from_layout_name(l).terrain_mtx) for l in meta.layout.unique()}
        meta["grid"] = meta.layout.map(g)
    vis = render_set(meta, meta["state"].values, os.path.join(A.out, "imgs_timer.npy"), os.path.join(A.out, "boxes.npy"),
                     A.res, A.res, A.camera, mh, mw, A.workers)
    if A.next:
        render_set(meta, next_states(meta), os.path.join(A.out, "imgs_next.npy"), os.path.join(A.out, "boxes_next.npy"),
                   A.res, A.res, A.camera, mh, mw, A.workers)
    lab = np.load(os.path.join(A.src, "labels.npy")).copy()
    cooking_or_ready = np.isin(lab[:, CH["pot_status"]], [2, 3])
    for c in ("pot_n", "pot_tomato"):
        lab[:, CH[c]][cooking_or_ready] = -1
    offscreen = (vis < 0.5)[:, None].repeat(lab.shape[1], 1) & (lab >= 0)
    lab[offscreen] = -1
    np.save(os.path.join(A.out, "labels.npy"), lab)
    meta.to_parquet(os.path.join(A.out, "meta.parquet"))
    spec.update(tile=None, render3d=dict(res=A.res, camera=A.camera, src=A.src, box_h=1.0, pot_box_h=1.9, ss=2))
    json.dump(spec, open(os.path.join(A.out, "spec.json"), "w"), indent=1)
    for f in ["rel_labels.npy", "act.npy", "act_mask.npy", "rel_spec.json"]:
        p = os.path.join(A.src, f)
        if os.path.exists(p) and not os.path.exists(os.path.join(A.out, f)):
            shutil.copy(p, A.out)
    print("done", A.out, "| tiles masked off-screen:", int(offscreen.sum()), "| tile vis<1 frac:",
          float(((vis > 0) & (vis < 1)).mean()))


if __name__ == "__main__":
    main()
