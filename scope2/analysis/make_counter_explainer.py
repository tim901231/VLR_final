"""Explainer figure: what the 'counter item' label is, with real put-down / pick-up transitions."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.patches as pa
from probe import Data, NpyRows
from render_dataset import CH, LABEL_SPECS
D = "/workspace/overcook/data/probe3d_224"; OUT = "/workspace/overcook/report/explainers/counter_item.png"
d = Data(D); Lt = np.load(D + "/labels.npy"); Ln = np.load(D + "/labels_next.npy"); A = np.load(D + "/act.npy")
BX = d.boxes.reshape(len(Lt), 5, 13, 4); BXn = np.load(D + "/boxes_next.npy").reshape(len(Lt), 5, 13, 4)
IN = NpyRows(D + "/imgs_next.npy"); OBJ = LABEL_SPECS["counter_obj"]; ACT = ["N", "S", "E", "W", "stay", "interact"]
k = CH["counter_obj"]; ix = d.idx("test")
import json
from render3d import load_r3d, mdp_for
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedState, Recipe
Recipe.configure({}); R3D = load_r3d(); _VP = {}
def vp_for(i):
    lay = d.meta.layout.values[i]
    if lay not in _VP:
        grid = [[" " if c.isdigit() else c for c in r] for r in d.meta.grid.values[i].split("|")]
        r = R3D.Renderer3D(mdp_for(lay, grid), width=224, height=224, ss=2, camera="fixed")
        r.render(OvercookedState.from_dict(json.loads(d.meta.state.values[i]))); _VP[lay] = r.vp.copy(); del r
    return _VP[lay]
def top_face(i, y, x, h=1.0):
    vp = vp_for(i); c = np.array([[x - .5, h, y - .5, 1], [x + .5, h, y - .5, 1], [x + .5, h, y + .5, 1], [x - .5, h, y + .5, 1]])
    clip = c @ vp.T; ndc = clip[:, :3] / clip[:, 3:4]
    return np.stack([(ndc[:, 0] + 1) / 2 * 224, (1 - ndc[:, 1]) / 2 * 224], 1)
COL = {"onion": "#e8b400", "dish": "#2f8cff", "soup": "#ff6b3d", "tomato": "#e0304a"}

# panel A: a frame with several items on counters
cnt = ((Lt[ix, k] > 0).reshape(len(ix), -1).sum(1))
a_i = ix[np.argmax(cnt)]
# panel B: transitions (put down onion, pick up onion, put down dish)
def find(before, after):
    m = (Lt[ix, k] == OBJ.index(before)) & (Ln[ix, k] == OBJ.index(after))
    n = np.where(m.reshape(len(ix), -1).any(1))[0]; i = ix[n[len(n) // 2]]
    y, x = np.argwhere((Lt[i, k] == OBJ.index(before)) & (Ln[i, k] == OBJ.index(after)))[0]
    return i, y, x
cases = [("none", "onion", "chef puts an onion down on the counter"), ("onion", "none", "chef picks the onion up from the counter"),
         ("none", "dish", "chef puts a dish down on the counter")]

fig = plt.figure(figsize=(11, 8.6))
gs = fig.add_gridspec(3, 3, width_ratios=[1.35, 1, 1], hspace=0.28, wspace=0.1)
ax = fig.add_subplot(gs[:, 0]); img = d.imgs[int(a_i)]; ax.imshow(img); ax.set_axis_off()
ax.set_title("What 'counter item' means\nOne label per counter tile: what lies on it", fontsize=11, loc="left")
for y in range(5):
    for x in range(13):
        v = Lt[a_i, k, y, x]
        if v < 0: continue  # not a counter
        q = top_face(a_i, y, x)
        if v == 0:
            ax.add_patch(pa.Polygon(q, closed=True, fill=False, ec="white", lw=0.9, ls=":", alpha=0.9))
        else:
            c = COL[OBJ[v]]; ax.add_patch(pa.Polygon(q, closed=True, fill=False, ec=c, lw=2.4))
            ax.text(q[:, 0].mean(), q[:, 1].min() - 2, OBJ[v], color="white", fontsize=8.5, ha="center", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.15", fc=c, ec="none"))
ax.text(0, 1.0, "", transform=ax.transAxes)
ax.text(0.0, -0.05, "dotted white outline = empty counter tile (label 'none')\n"
        "coloured outline = counter tile holding an item\n   (label onion / dish / soup / tomato)\n"
        "floor, pots, dispensers and serving spots have no\n   counter-item label (the plate stacks are dish dispensers)",
        transform=ax.transAxes, fontsize=8.5, va="top", color="#333")

for r, (b, a, title) in enumerate(cases):
    i, y, x = find(b, a)
    q = top_face(i, y, x); cx, cy = q[:, 0].mean(), q[:, 1].mean(); h = 52
    cx0, cy0 = int(np.clip(cx - h, 0, 224 - 2 * h)), int(np.clip(cy - h, 0, 224 - 2 * h))
    for c, (im, lab, ttl) in enumerate([(d.imgs[int(i)], b, "frame t"), (IN[int(i)], a, "frame t+1")]):
        ax = fig.add_subplot(gs[r, 1 + c]); ax.imshow(im[cy0:cy0 + 2 * h, cx0:cx0 + 2 * h]); ax.set_xticks([]); ax.set_yticks([])
        col = COL.get(lab, "white")
        ax.add_patch(pa.Polygon(q - [cx0, cy0], closed=True, fill=False, ec=col, lw=2.6, ls="-" if lab != "none" else "--"))
        ax.set_xlabel(f"{ttl}: counter item = {lab}", fontsize=9.5, color="#222")
        if c == 0:
            ax.set_title(f"{title}:  {b}  →  {a}", fontsize=9.5, loc="left", x=0.0)
            acts = f"actions: chef0 {ACT[A[i, 0]]}, chef1 {ACT[A[i, 1]]}"
            ax.text(0.02, 0.97, acts, transform=ax.transAxes, fontsize=7.5, va="top", color="white",
                    bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.55, ec="none"))
        else:
            ax.set_title(" ", fontsize=9.5)
fig.savefig(OUT, dpi=150, bbox_inches="tight"); print(OUT, a_i)
