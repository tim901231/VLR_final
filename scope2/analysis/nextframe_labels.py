"""labels_next.npy for a 3D human-data set rendered with --next: per-tile labels of the state at t+1 (same masking)."""
import json, os, sys
import numpy as np, pandas as pd
from render_dataset import make_labels, CH
from render3d import next_states

def main(d):
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedState, Recipe
    Recipe.configure({})
    meta = pd.read_parquet(os.path.join(d, "meta.parquet")).reset_index(drop=True)
    lab_t = np.load(os.path.join(d, "labels.npy"))
    nxt = next_states(meta)
    out = np.empty_like(lab_t); chk = 0
    for i, (s, s2, g) in enumerate(zip(meta.state.values, nxt, meta.grid.values)):
        grid = [list(r) for r in g.split("|")]; grid = [[" " if c.isdigit() else c for c in r] for r in grid]
        out[i] = make_labels(OvercookedState.from_dict(json.loads(s2)), grid)
        if i % 4000 == 0:  # sanity: recomputed labels at t agree with the stored ones where stored is valid
            lt = make_labels(OvercookedState.from_dict(json.loads(s)), grid); v = lab_t[i] >= 0
            chk += int((lt[v] != lab_t[i][v]).sum())
    cr = np.isin(out[:, CH["pot_status"]], [2, 3])
    for c in ("pot_n", "pot_tomato"):
        out[:, CH[c]][cr] = -1
    out[lab_t[:, CH["terrain"]][:, None].repeat(out.shape[1], 1) < 0] = -1  # same grid support as t
    np.save(os.path.join(d, "labels_next.npy"), out)
    both = (out >= 0) & (lab_t >= 0); ch = both & (out != lab_t)
    print("mismatches in sanity check:", chk, "| changed tiles per frame:", ch.reshape(len(out), -1).sum(1).mean().round(2),
          "| frames with any change:", ch.reshape(len(out), -1).any(1).mean().round(3))
    for k, c in CH.items():
        print(f"  {k:12s} changed frac of valid tiles {ch[:, c].sum() / max(both[:, c].sum(), 1):.4f}  frames {ch[:, c].reshape(len(out), -1).any(1).mean():.3f}")

if __name__ == "__main__":
    main(sys.argv[1])
