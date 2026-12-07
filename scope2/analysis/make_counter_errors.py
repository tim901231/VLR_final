"""Figure: how the true-state next-frame predictor gets counter-item changes wrong."""
import json, numpy as np, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.patches as pa
from probe import Data, NpyRows
from nextframe import Predictor, act_oh, onehot_state
from render_dataset import CH, LABEL_SPECS
from render3d import load_r3d, mdp_for
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedState, Recipe
D = "/workspace/overcook/data/probe3d_224"; OUT = "/workspace/overcook/report/explainers/counter_errors.png"
d = Data(D); ncls = d.ncls; C = sum(ncls); Lt = np.load(D + "/labels.npy"); Ln = np.load(D + "/labels_next.npy"); A = np.load(D + "/act.npy")
IN = NpyRows(D + "/imgs_next.npy"); k = CH["counter_obj"]; OBJ = LABEL_SPECS["counter_obj"]; ACT = ["N", "S", "E", "W", "stay", "interact"]
ck = torch.load("/workspace/overcook/results3d/nextframe/state/model.pt", map_location="cpu")
P = Predictor(C, C, residual=False); P.load_state_dict({q[4:]: v for q, v in ck["mods"].items() if q.startswith("act.")}); P = P.cuda().eval()
off = int(np.cumsum([0] + ncls)[k])
def probs(i):
    with torch.no_grad():
        lg = P(onehot_state(torch.from_numpy(Lt[[i]].astype(np.int64)).cuda(), ncls), act_oh(torch.from_numpy(A[[i]]).cuda())).float()
    return torch.softmax(lg[0, off:off + ncls[k]], 0).cpu().numpy()  # (ncls, 5, 13)
Recipe.configure({}); R3D = load_r3d(); _VP = {}
def vp_for(i):
    lay = d.meta.layout.values[i]
    if lay not in _VP:
        grid = [[" " if c.isdigit() else c for c in r] for r in d.meta.grid.values[i].split("|")]
        r = R3D.Renderer3D(mdp_for(lay, grid), width=224, height=224, ss=2, camera="fixed")
        r.render(OvercookedState.from_dict(json.loads(d.meta.state.values[i]))); _VP[lay] = r.vp.copy(); del r
    return _VP[lay]
def face(i, y, x, h):
    c = np.array([[x - .5, h, y - .5, 1], [x + .5, h, y - .5, 1], [x + .5, h, y + .5, 1], [x - .5, h, y + .5, 1]])
    clip = c @ vp_for(i).T; ndc = clip[:, :3] / clip[:, 3:4]
    return np.stack([(ndc[:, 0] + 1) / 2 * 224, (1 - ndc[:, 1]) / 2 * 224], 1)
COL = {"onion": "#e8b400", "dish": "#2f8cff", "soup": "#ff6b3d", "tomato": "#e0304a", "none": "#ffffff"}
# (frame index, counter y, x, short story)
CASES = [(761, 3, 0, "puts an onion down", "2019"), (2797, 2, 2, "picks an onion up", "2019"),
         (21148, 2, 2, "puts a dish down", "2020"), (32509, 3, 4, "puts a tomato down", "2020")]

fig = plt.figure(figsize=(13, 13))
gs = fig.add_gridspec(6, 4, height_ratios=[1, 1, 0.42, 0.42, 0.15, 1.0], hspace=0.3, wspace=0.28, top=0.875)
for col, (i, y, x, story, yr) in enumerate(CASES):
    pl = Lt[i, CH["player"]]; who = None
    for c in (1, 2):
        py, px = np.argwhere(pl == c)[0]; o = Lt[i, CH["orient"], py, px]; dx, dy = [(0, -1), (0, 1), (1, 0), (-1, 0)][o]
        if (py + dy, px + dx) == (y, x): who = (c - 1, py, px, "NSEW"[o])
    ch, py, px, ori = who; held = OBJ[Lt[i, CH["held"], py, px]]
    before, after = OBJ[Lt[i, k, y, x]], OBJ[Ln[i, k, y, x]]
    pr = probs(i)[:, y, x]; pred = OBJ[pr.argmax()]
    qc, qp = face(i, y, x, 1.0), face(i, py, px, 0.0)
    cen = np.concatenate([qc, qp]).mean(0); h = 50
    x0, y0 = int(np.clip(cen[0] - h, 0, 224 - 2 * h)), int(np.clip(cen[1] - h, 0, 224 - 2 * h))
    for r, (im, lab, ttl) in enumerate([(d.imgs[i], before, "frame t (input)"), (IN[i], after, "frame t+1 (real)")]):
        ax = fig.add_subplot(gs[r, col]); ax.imshow(im[y0:y0 + 2 * h, x0:x0 + 2 * h]); ax.set_xticks([]); ax.set_yticks([])
        ax.add_patch(pa.Polygon(qc - [x0, y0], closed=True, fill=False, ec=COL[lab], lw=2.6, ls="-" if lab != "none" else "--"))
        if r == 0:
            ax.add_patch(pa.Polygon(qp - [x0, y0], closed=True, fill=False, ec="#39d353", lw=2))
            ax.annotate("", xy=qc.mean(0) - [x0, y0], xytext=qp.mean(0) - [x0, y0],
                        arrowprops=dict(arrowstyle="->", color="#39d353", lw=2.2))
            ax.set_title(f"Case {col + 1} ({yr} trial)\nchef {ch} {story}", fontsize=9.5, loc="left")
        ax.set_xlabel(f"{ttl}: counter = {lab}", fontsize=9)
    # what the predictor saw / said
    ax = fig.add_subplot(gs[2, col]); ax.set_axis_off()
    ax.text(0, 1.0, "Predictor input (exact state):", fontsize=8.6, weight="bold", va="top", transform=ax.transAxes)
    ax.text(0, 0.80, f"• chef {ch} faces this counter ({ori})\n• chef holds: {held}\n• chef action: {ACT[A[i, ch]]}\n"
            f"• counter holds: {before}", fontsize=8.6, va="top", transform=ax.transAxes, linespacing=1.35)
    ax.text(0, -0.05, f"rule ⇒ next counter = {after}", fontsize=8.6, va="top", transform=ax.transAxes, color="#1a7f37", weight="bold")
    # probability bars
    sub = fig.add_subplot(gs[3, col]); order = [o for o in range(len(OBJ)) if pr[o] > 0.01 or OBJ[o] in (before, after)]
    cols = ["#1a7f37" if OBJ[o] == after else ("#cf222e" if OBJ[o] == pred else "#999") for o in order]
    sub.barh(np.arange(len(order)), pr[order], color=cols); sub.set_yticks(np.arange(len(order)), [OBJ[o] for o in order]); sub.set_xlim(0, 1.15); sub.invert_yaxis()
    for j, o in enumerate(order): sub.text(pr[o] + 0.02, j, f"{pr[o]:.2f}", va="center", fontsize=8)
    sub.tick_params(labelsize=8); sub.spines[["top", "right"]].set_visible(False)
    sub.set_title(f"predicted: '{pred}'" + (" (= no change)" if pred == before else ""), fontsize=9, color="#cf222e", loc="left")

# bottom: rarity vs accuracy per transition
trans = ["none->onion", "onion->none", "none->dish", "dish->none", "none->tomato", "tomato->none", "none->soup", "soup->none"]
train = {"none->soup": 10, "soup->none": 2, "onion->none": 109, "none->onion": 109, "dish->none": 51, "none->dish": 80, "none->tomato": 18, "tomato->none": 6}
test_n = {"none->onion": 49, "onion->none": 49, "none->dish": 18, "dish->none": 16, "none->tomato": 4, "tomato->none": 2, "none->soup": 1, "soup->none": 1}
wrong = {"none->onion": 6, "onion->none": 5, "none->dish": 2, "dish->none": 1, "none->tomato": 3, "tomato->none": 2, "none->soup": 1, "soup->none": 0}
ax = fig.add_subplot(gs[5, :2]); xs = np.arange(len(trans))
ax.bar(xs, [train[t] for t in trans], color="#6e7781"); ax.set_xticks(xs, [t.replace("->", "→") for t in trans], rotation=30, fontsize=8.5)
for j, t in enumerate(trans): ax.text(j, train[t] + 2, str(train[t]), ha="center", fontsize=8)
ax.set_ylabel("training examples", fontsize=9); ax.spines[["top", "right"]].set_visible(False)
ax.set_title("How rare counter changes are in training\n385 changes among 517,519 counter tiles (0.07%);\nevery other tile stays the same", fontsize=9.5, loc="left")
ax = fig.add_subplot(gs[5, 2:])
acc = [1 - wrong[t] / test_n[t] for t in trans]
ax.bar(xs, acc, color=["#cf222e" if a < 0.8 else "#2f8cff" for a in acc])
for j, t in enumerate(trans): ax.text(j, acc[j] + 0.02, f"{test_n[t] - wrong[t]}/{test_n[t]}", ha="center", fontsize=8)
ax.set_xticks(xs, [t.replace("->", "→") for t in trans], rotation=30, fontsize=8.5); ax.set_ylim(0, 1.12)
ax.set_ylabel("test accuracy", fontsize=9); ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Test accuracy per change type (120/140 right)\nrare changes (tomato, soup) are missed most", fontsize=9.5, loc="left")
fig.suptitle("Why the true-state predictor misses counter changes", fontsize=13, x=0.1, ha="left", y=0.99, weight="bold")
fig.text(0.1, 0.945, "In all 20 errors a chef faces the counter and presses interact, so the rule fully decides the answer. The model still keeps the\n"
         "old value (18 cases) or picks the more common item (2 cases).   Green box + arrow = acting chef and the counter it faces;\n"
         "outline colour = item on that counter (dashed white = empty); green bar = correct answer, red bar = model's pick.",
         fontsize=9, color="#333", va="center")
fig.savefig(OUT, dpi=140, bbox_inches="tight"); print(OUT)
