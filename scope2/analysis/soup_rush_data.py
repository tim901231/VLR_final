"""Gameplay on the new soup_rush kitchen (VLR_final), rendered + labelled like probe3d_224, for testing the
frozen scope-2 models on a kitchen none of them has seen.

No human games exist for soup_rush, so two scripted chefs play: a GreedyHumanModel that cooks either onion or
tomato soup (picked per chef per episode), with eps-random actions so items also land on counters.
Writes OUT/{imgs_timer.npy, imgs_next.npy, boxes.npy, boxes_next.npy, imgs_follow.npy, labels.npy, labels_next.npy,
act.npy, meta.parquet, spec.json}; every row has split 'soup_rush'.
"""
import argparse, json, os, random
import numpy as np, pandas as pd

from render_dataset import make_labels, CH
from render3d import load_r3d, tile_boxes_3d

LAYOUT_FILE = "/workspace/overcook/VLR_final/src/overcooked_ai_py/data/layouts/soup_rush.layout"
SRC = "/workspace/overcook/data/probe3d_224"


def soup_rush_mdp():
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
    from overcooked_ai_py.utils import load_dict_from_file
    d = load_dict_from_file(LAYOUT_FILE)
    rows = [r.strip() for r in d.pop("grid").split("\n")]
    mdp = OvercookedGridworld.from_grid(rows, base_layout_params=d)
    mdp.layout_name = "soup_rush"
    return mdp, rows


def make_agent(mdp, mlam, idx, ingredient, eps, seed):
    from overcooked_ai_py.agents.agent import GreedyHumanModel
    from overcooked_ai_py.mdp.actions import Action
    from overcooked_ai_py.mdp.overcooked_mdp import Recipe

    class Chef(GreedyHumanModel):
        def ml_action(self, state):
            st = state.deepcopy(); st._all_orders = [Recipe(("onion",) * 3)]  # planner only accepts this order
            if ingredient == "tomato":  # same plan, but fetch tomatoes
                orig = self.mlam.pickup_onion_actions
                self.mlam.pickup_onion_actions = self.mlam.pickup_tomato_actions
                try:
                    return super().ml_action(st)
                finally:
                    self.mlam.pickup_onion_actions = orig
            return super().ml_action(st)

        def action(self, state):
            p = state.players[self.agent_index]; dx, dy = p.orientation; f = (p.position[0] + dx, p.position[1] + dy)
            if self.mdp.get_terrain_type_at_pos(f) == "X":  # facing a counter: sometimes put down / pick up
                full = state.has_object(f)
                if (p.has_object() and not full and self.rng.random() < 0.25) or (not p.has_object() and full and self.rng.random() < 0.6):
                    return Action.INTERACT, {}
            if self.rng.random() < eps:
                a = Action.ALL_ACTIONS[self.rng.integers(6)]
                return a, {}
            return super().action(state)

    ag = Chef(mlam); ag.rng = np.random.default_rng(seed)
    ag.set_agent_index(idx); ag.set_mdp(mdp)
    return ag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/workspace/overcook/data/soup_rush_224")
    ap.add_argument("--episodes", type=int, default=16); ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--eps", type=float, default=0.15)
    ap.add_argument("--layout", default="soup_rush", help="soup_rush, or a stock layout name as a control")
    A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from overcooked_ai_py.mdp.actions import Action
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedState
    from overcooked_ai_py.planning.planners import NO_COUNTERS_PARAMS, MediumLevelActionManager

    if A.layout == "soup_rush":
        mdp, rows = soup_rush_mdp()
    else:
        from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
        mdp = OvercookedGridworld.from_layout_name(A.layout); rows = ["".join(r) for r in mdp.terrain_mtx]
    grid = [[" " if c.isdigit() else c for c in r] for r in rows]
    mlam = MediumLevelActionManager(mdp, NO_COUNTERS_PARAMS)
    spec = json.load(open(os.path.join(SRC, "spec.json"))); mh, mw = spec["max_h"], spec["max_w"]
    assert len(grid) <= mh and len(grid[0]) <= mw

    # ---- play
    S, S2, ACT, meta = [], [], [], []
    ing_pairs = [("onion", "onion"), ("tomato", "tomato"), ("onion", "tomato"), ("tomato", "onion")]
    for ep in range(A.episodes):
        random.seed(ep); ings = ing_pairs[ep % 4]
        agents = [make_agent(mdp, mlam, i, ings[i], A.eps, 1000 * ep + i) for i in range(2)]
        s = mdp.get_standard_start_state()
        for t in range(A.steps):
            ja = tuple(ag.action(s)[0] for ag in agents)
            s2, _ = mdp.get_state_transition(s, ja)
            S.append(json.dumps(s.to_dict())); S2.append(json.dumps(s2.to_dict()))
            ACT.append([Action.ACTION_TO_INDEX[a] for a in ja])
            meta.append(dict(layout=A.layout, trial_id=f"{A.layout}_ep{ep}_{ings[0]}-{ings[1]}", timestep=t,
                             split=A.layout, grid="|".join("".join(r) for r in grid), grid_h=len(grid), grid_w=len(grid[0])))
            s = s2
        print("episode", ep, ings, flush=True)
    meta = pd.DataFrame(meta); meta["state"] = S
    N = len(meta)

    # ---- labels (same masking as render3d.py / nextframe_labels.py)
    Lt = np.stack([make_labels(OvercookedState.from_dict(json.loads(x)), grid) for x in S])
    Ln = np.stack([make_labels(OvercookedState.from_dict(json.loads(x)), grid) for x in S2])
    for L in (Lt, Ln):
        cr = np.isin(L[:, CH["pot_status"]], [2, 3])
        for c in ("pot_n", "pot_tomato"):
            L[:, CH[c]][cr] = -1

    # ---- render (fixed camera t, t+1; follow camera t)
    import moderngl
    r3d = load_r3d(); ctx = moderngl.create_standalone_context(backend="egl")
    out = {}
    for name, cam, states in (("imgs_timer", "fixed", S), ("imgs_next", "fixed", S2), ("imgs_follow", "follow", S)):
        r = r3d.Renderer3D(mdp, width=224, height=224, ss=2, camera=cam, follow_smooth=0.0, ctx=ctx)
        ims = np.empty((N, 224, 224, 3), np.uint8); bx = np.empty((N, mh * mw, 4), np.float32); vis = np.empty((N, mh, mw), np.float32)
        for i, x in enumerate(states):
            ims[i] = r.render(OvercookedState.from_dict(json.loads(x)))
            bx[i], vis[i] = tile_boxes_3d(r.vp, grid, 224, 224, mh, mw)
        np.save(os.path.join(A.out, name + ".npy"), ims); out[name] = (bx, vis); del r
        print("rendered", name)
    np.save(os.path.join(A.out, "boxes.npy"), out["imgs_timer"][0]); np.save(os.path.join(A.out, "boxes_next.npy"), out["imgs_next"][0])
    np.save(os.path.join(A.out, "boxes_follow.npy"), out["imgs_follow"][0])
    vis = out["imgs_timer"][1]
    off = (vis < 0.5)[:, None].repeat(Lt.shape[1], 1) & (Lt >= 0)
    print("fixed-camera tiles off-screen:", int(off.sum()))
    Lt[off] = -1; Ln[Lt[:, CH["terrain"]][:, None].repeat(Ln.shape[1], 1) < 0] = -1
    np.save(os.path.join(A.out, "labels.npy"), Lt); np.save(os.path.join(A.out, "labels_next.npy"), Ln)
    np.save(os.path.join(A.out, "act.npy"), np.array(ACT, np.int8))
    meta.to_parquet(os.path.join(A.out, "meta.parquet"))
    spec.update(render3d=dict(res=224, camera="fixed", src=f"{A.layout} scripted play", box_h=1.0, pot_box_h=1.9, ss=2))
    json.dump(spec, open(os.path.join(A.out, "spec.json"), "w"), indent=1)

    both = (Ln >= 0) & (Lt >= 0); ch = both & (Ln != Lt)
    print(f"frames {N} | changed tiles/frame {ch.reshape(N, -1).sum(1).mean():.2f} | frames with change {ch.reshape(N, -1).any(1).mean():.3f}")
    for k, c in CH.items():
        print(f"  {k:12s} changes {int(ch[:, c].sum()):5d}")
    for k in ("held", "counter_obj"):
        v = Lt[:, CH[k]]; names = spec["labels"][k]
        print(f"  {k} class counts:", {names[j]: int((v == j).sum()) for j in range(len(names))})


if __name__ == "__main__":
    main()
