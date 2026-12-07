"""Explainer figures for the presentation: what 'procedural layouts', 'state readout', 'relational reasoning' and
'inverse dynamics' mean, rendered with the 3D renderer at high resolution. All annotations come from the real labels.

python make_explainers.py  ->  /workspace/overcook/report/explainers/*.png, invdyn.gif
"""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch

sys.path.insert(0, os.path.dirname(__file__))
import render3d as r3
import rel_labels as rl
import render_dataset as rd

W0 = "/workspace/overcook"; OUT = f"{W0}/report/explainers"; os.makedirs(OUT, exist_ok=True)
TEXT, TEXT2 = "#191919", "#555555"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
P_COL = ["#257de0", "#ec4647"]  # player 0 = blue chef, player 1 = red chef (matches the renderer's colours)
plt.rcParams.update({"font.family": "serif", "font.size": 9, "savefig.bbox": "tight", "savefig.pad_inches": 0.05})

from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld, OvercookedState, Recipe
Recipe.configure({})
R3D = r3.load_r3d()
import moderngl
CTX = moderngl.create_standalone_context(backend="egl")
RES = 512


def grid_of(layout, gstr=None):
    g = gstr or "|".join("".join(r) for r in OvercookedGridworld.from_layout_name(layout).terrain_mtx)
    return [[" " if c.isdigit() else c for c in r] for r in g.split("|")]


def renderer(layout, grid, res=RES, camera="fixed"):
    return R3D.Renderer3D(r3.mdp_for(layout, grid), width=res, height=res, ss=2, camera=camera, follow_smooth=0.0, ctx=CTX)


def proj(vp, x, y, h=0.0, res=RES):
    c = np.array([x, h, y, 1.0]) @ vp.T; n = c[:3] / c[3]
    return (n[0] + 1) / 2 * res, (1 - n[1]) / 2 * res


def clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def st_of(js):
    return OvercookedState.from_dict(json.loads(js))


meta = pd.read_parquet(f"{W0}/data/probe_v1/meta.parquet")
LAB = np.load(f"{W0}/data/probe_v1/labels.npy", mmap_mode="r")
CH = rd.CH

# ====================================================================== 1. procedural layouts
pm = pd.read_parquet(f"{W0}/data/procgen_v1/meta.parquet")
human = ["cramped_room", "asymmetric_advantages", "random3", "soup_coordination"]
gen = pm[pm.split == "test_layout"].drop_duplicates("layout")
gen = gen.iloc[np.linspace(0, len(gen) - 1, 8).astype(int)]
fig, axs = plt.subplots(3, 4, figsize=(8.4, 6.6))
for ax, lay in zip(axs[0], human):
    i = meta.index[meta.layout == lay][200]; g = grid_of(lay)
    ax.imshow(renderer(lay, g, 320).render(st_of(meta.state[i]))); clean(ax)
    ax.set_title(f"{lay}  ({len(g[0])}x{len(g)})", fontsize=7.5)
for ax, (_, row) in zip(axs[1:].ravel(), gen.iterrows()):
    g = grid_of(None, row.grid)
    ax.imshow(renderer(row.layout, g, 320).render(st_of(row.state))); clean(ax)
    ax.set_title(f"random layout {row.layout[3:]}  ({len(g[0])}x{len(g)})", fontsize=7.5)

fig.text(0.5, 0.005, "Random width 5-13, height 4-5, random walls/counters, pots, dispensers (half with tomatoes), and random"
         " valid states:\nchef positions & facing, held items, objects on counters, pots empty/filling/cooking/ready.",
         ha="center", fontsize=8, color=TEXT2)
plt.subplots_adjust(hspace=0.3, wspace=0.05, top=0.93, bottom=0.07)
fig.text(0.5, axs[0, 0].get_position().y1 + 0.04, "Human-data layouts: only 13 fixed kitchens (10 for training)", ha="center", fontsize=10, weight="bold")
fig.text(0.5, axs[1, 0].get_position().y1 + 0.04, "Procedurally generated layouts: 550 random kitchens (400 train / 50 val / 100 never seen)",
         ha="center", fontsize=10, weight="bold")
fig.savefig(f"{OUT}/procedural.png", dpi=170); plt.close(fig)

# ====================================================================== pick a rich human frame
lay_pick = "asymmetric_advantages_tomato"
cands = []
for i in meta.index[meta.layout == lay_pick]:
    L = LAB[i]
    held = (L[CH["held"]] > 0).sum(); cook = (L[CH["pot_status"]] == 2).sum(); ctr = (L[CH["counter_obj"]] > 0).sum()
    idle = (L[CH["pot_status"]] == 1).sum()
    cands.append((held >= 1) * 2 + (cook >= 1) * 2 + (idle >= 1) + min(ctr, 2) + (held == 2))
i0 = meta.index[meta.layout == lay_pick][int(np.argmax(cands))]
s0 = st_of(meta.state[i0]); g0 = grid_of(lay_pick); mdp0 = OvercookedGridworld.from_layout_name(lay_pick)
r0 = renderer(lay_pick, g0); img0 = r0.render(s0); vp0 = r0.vp.copy()
boxes0, _ = r3.tile_boxes_3d(vp0, g0, RES, RES, 5, 13)
L0 = LAB[i0]
print("state-readout frame", i0, meta.trial_id[i0], meta.timestep[i0])

# ====================================================================== 2. state readout
OBJ = rd.OBJ_CLASSES; ORI = ["north", "south", "east", "west"]; ARROW = {0: "^", 1: "v", 2: ">", 3: "<"}
TER = {" ": ("floor", "#f3efe6"), "X": ("counter", "#d9a066"), "P": ("pot", "#9aa5b1"), "O": ("onion box", "#f2d16b"),
       "D": ("dish rack", "#dfe6ee"), "T": ("tomato box", "#f19a8f"), "S": ("serving", "#7fd18b")}
gh, gw = len(g0), len(g0[0])
fig = plt.figure(figsize=(10.5, 4.3))
ax = fig.add_axes([0.0, 0.0, 0.47, 1.0]); ax.imshow(img0); clean(ax)
ax.set_title("Input: one RGB frame (3D renderer)", fontsize=10, weight="bold")
notes = []
for y in range(gh):
    for x in range(gw):
        k = y * 13 + x; x0, y0, x1, y1 = boxes0[k]
        if L0[CH["player"], y, x] > 0:
            p = L0[CH["player"], y, x] - 1
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=P_COL[p], lw=2))
        elif g0[y][x] == "P" and L0[CH["pot_status"], y, x] > 0:
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=SERIES[3], lw=2))
        elif g0[y][x] == "X" and L0[CH["counter_obj"], y, x] > 0:
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=SERIES[2], lw=2))
ax2 = fig.add_axes([0.50, 0.08, 0.50, 0.84]); ax2.set_xlim(0, gw); ax2.set_ylim(gh, 0); ax2.set_aspect("equal"); clean(ax2)
ax2.set_title("Output: per-tile game state", fontsize=10, weight="bold")
for y in range(gh):
    for x in range(gw):
        t = g0[y][x]; ax2.add_patch(Rectangle((x, y), 1, 1, fc=TER[t][1], ec="white", lw=1.5))
        lines = []
        if t != " ":
            lines.append(TER[t][0])
        if t == "X" and L0[CH["counter_obj"], y, x] > 0:
            lines.append(OBJ[L0[CH["counter_obj"], y, x]])
        if t == "P":
            stt = ["empty", "filling", "cooking", "ready"][L0[CH["pot_status"], y, x]]
            n = L0[CH["pot_n"], y, x]; tm = L0[CH["pot_tomato"], y, x]
            lines.append(stt)
            if stt in ("filling", "cooking", "ready"):
                lines.append(f"{n - tm} on, {tm} tom")
            if stt == "cooking":
                lines.append(["0-25%", "25-50%", "50-75%", "75-100%"][L0[CH["cook_prog"], y, x]])
        pl = L0[CH["player"], y, x]
        if pl > 0:
            p = pl - 1
            ax2.add_patch(Rectangle((x + 0.04, y + 0.04), 0.92, 0.92, fill=False, ec=P_COL[p], lw=2.5))
            lines = [f"chef {p} {ARROW[L0[CH['orient'], y, x]]}", f"holds {OBJ[L0[CH['held'], y, x]]}"]
        ax2.text(x + 0.5, y + 0.5, "\n".join(lines), ha="center", va="center", fontsize=5.6, color=TEXT)
fig.text(0.75, 0.06, "9 labels per tile: terrain, player, facing, held object, counter object, pot #ingredients, "
         "pot #tomatoes, pot status, cooking progress", ha="center", fontsize=7, color=TEXT2)
fig.savefig(f"{OUT}/state_readout.png", dpi=170); plt.close(fig)

# ====================================================================== 3. relational reasoning
lab, _, _ = rl.labels_for(s0, s0, ((0, 0), (0, 0)), mdp0, [list(r) for r in g0])
C = {k: i for i, k in enumerate(rl.COLS)}
V = lambda k: rl.SPEC[k][lab[C[k]]] if lab[C[k]] >= 0 else "n/a"  # noqa: E731
pos = [tuple(p.position) for p in s0.players]


def path_to(start, ch):
    dist = rl.bfs(g0, start)
    goals = [(x + dx, y + dy) for y in range(gh) for x in range(gw) if g0[y][x] == ch
             for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)) if (x + dx, y + dy) in dist]
    if not goals:
        return None
    cur = min(goals, key=lambda q: dist[q]); path = [cur]
    while dist[cur] > 0:
        cur = next(n for n in ((cur[0] + 1, cur[1]), (cur[0] - 1, cur[1]), (cur[0], cur[1] + 1), (cur[0], cur[1] - 1))
                   if dist.get(n) == dist[cur] - 1)
        path.append(cur)
    return path[::-1]


fig = plt.figure(figsize=(10.5, 4.5))
ax = fig.add_axes([0.0, 0.0, 0.5, 1.0]); ax.imshow(img0); clean(ax)
ax.set_title("Same frame: questions that need reasoning across tiles", fontsize=10, weight="bold")
TNAME = {"O": ("onion box", "onion_disp"), "T": ("tomato box", "tomato_disp"), "D": ("dish rack", "dish_disp"),
         "P": ("pot", "pot"), "S": ("serving window", "serve")}
far = []
for p in (0, 1):
    opts = [(len(path_to(pos[p], ch)) - 1, ch) for ch in TNAME if path_to(pos[p], ch)]
    far.append(max(opts)[1] if p == 0 else max(o for o in opts if o[1] != far[0])[1])
for p, ch in ((0, far[0]), (1, far[1])):
    lbl = f"chef {p} -> {TNAME[ch][0]}"
    pth = path_to(pos[p], ch)
    if pth:
        pts = np.array([proj(vp0, x, y, 0.05) for x, y in pth])
        ax.plot(pts[:, 0], pts[:, 1], "-o", color=P_COL[p], lw=3, ms=4, alpha=0.9, label=f"{lbl}: {len(pth) - 1} steps")
ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
ax2 = fig.add_axes([0.52, 0.05, 0.47, 0.86]); ax2.axis("off")
QA = [("Distance", f"How many steps is chef 0 from the {TNAME[far[0]][0]}?", V(f"p0_dist_{TNAME[far[0]][1]}") + " (bin)"),
      ("Distance", f"How many steps is chef 1 from the {TNAME[far[1]][0]}?", V(f"p1_dist_{TNAME[far[1]][1]}") + " (bin)"),
      ("Relation", "Who is closer to the serving window?", {"p0": "chef 0", "p1": "chef 1", "tie": "tie"}.get(V("closer_serve"), V("closer_serve"))),
      ("Relation", "Is chef 0's partner blocking one of its paths?", V("p0_partner_blocks")),
      ("Relation", "What tile is chef 1 facing?", V("p1_facing")),
      ("Affordance", "If chef 0 presses INTERACT, what will it hold?", V("p0_interact_held")),
      ("Affordance", "Would INTERACT change anything for chef 1?", V("p1_interact_effect")),
      ("Counting", "How many pots are cooking right now?", V("n_cooking")),
      ("Counting", "How many objects lie on counters?", V("n_counter_objs"))]
GC = {"Distance": SERIES[0], "Relation": SERIES[6], "Affordance": SERIES[2], "Counting": SERIES[1]}
y = 0.97
for grp, q, a in QA:
    ax2.add_patch(FancyBboxPatch((0.0, y - 0.075), 0.2, 0.06, boxstyle="round,pad=0.005", fc=GC[grp], ec="none", transform=ax2.transAxes))
    ax2.text(0.1, y - 0.045, grp, color="white", ha="center", va="center", fontsize=7.5, weight="bold", transform=ax2.transAxes)
    ax2.text(0.23, y - 0.045, q, ha="left", va="center", fontsize=8.2, transform=ax2.transAxes)
    ax2.text(1.0, y - 0.045, str(a), ha="right", va="center", fontsize=8.5, weight="bold", transform=ax2.transAxes)
    y -= 0.103
ax2.text(0.0, 0.0, "29 such labels per frame, computed from the game simulator (BFS paths, simulated INTERACT).\n"
         "The model must answer them from the image's tile features: no single tile contains the answer.",
         fontsize=7.2, color=TEXT2, transform=ax2.transAxes, va="bottom")
fig.savefig(f"{OUT}/relational.png", dpi=170); plt.close(fig)

# ====================================================================== 4. inverse dynamics
ACT = np.load(f"{W0}/data/probe_v1/act.npy"); MSK = np.load(f"{W0}/data/probe_v1/act_mask.npy")
nxt = None
best = None
for i in meta.index[(meta.layout == "cramped_room")]:
    a0, a1 = ACT[i]; m0, m1 = MSK[i]
    if a0 < 4 and bin(m0).count("1") == 1 and a1 == 5 and bin(m1).count("1") == 1:
        best = i; break
if best is None:
    raise SystemExit("no example")
nexts = r3.next_states(meta.loc[[best]].reset_index(drop=True))
sa, sb = st_of(meta.state[best]), st_of(nexts[0]); gi = grid_of("cramped_room")
ri = renderer("cramped_room", gi)
ia, ib = ri.render(sa), ri.render(sb)
amb = next(i for i in meta.index[meta.layout == "cramped_room"] if bin(MSK[i][0]).count("1") >= 3 and ACT[i][0] != 4)
sa2, sb2 = st_of(meta.state[amb]), st_of(r3.next_states(meta.loc[[amb]].reset_index(drop=True))[0])
ia2, ib2 = ri.render(sa2), ri.render(sb2)
AN = ["move north", "move south", "move east", "move west", "stay", "interact"]


def held_s(p):
    return p.held_object.name if p.held_object else "nothing"


fig, axs = plt.subplots(2, 3, figsize=(10.5, 6.6), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
for row, (A, B, sA, sB, i) in enumerate([(ia, ib, sa, sb, best), (ia2, ib2, sa2, sb2, amb)]):
    axs[row, 0].imshow(A); axs[row, 0].set_title("frame t", fontsize=10, weight="bold")
    axs[row, 1].imshow(B); axs[row, 1].set_title("frame t+1", fontsize=10, weight="bold")
    clean(axs[row, 0]); clean(axs[row, 1]); ax = axs[row, 2]; ax.axis("off")
    yy = 0.92
    ax.text(0, yy, "Question: what did each chef do?" if row == 0 else "Ambiguous case", fontsize=10, weight="bold", transform=ax.transAxes)
    yy -= 0.14
    for p in (0, 1):
        cons = [AN[k] for k in range(6) if MSK[i][p] >> k & 1]
        ax.text(0, yy, f"chef {p}", color=P_COL[p], fontsize=9.5, weight="bold", transform=ax.transAxes)
        ax.text(0.2, yy, f"pressed: {AN[ACT[i][p]]}", fontsize=9, transform=ax.transAxes)
        yy -= 0.09
        ax.text(0.2, yy, f"pos {tuple(sA.players[p].position)} -> {tuple(sB.players[p].position)},  holds {held_s(sA.players[p])} -> {held_s(sB.players[p])}",
                fontsize=7.3, color=TEXT2, transform=ax.transAxes)
        yy -= 0.08
        ax.text(0.2, yy, "actions consistent with the frames:", fontsize=7.5, color=TEXT2, transform=ax.transAxes)
        yy -= 0.075
        ax.text(0.2, yy, ", ".join(cons), fontsize=8, weight="bold", transform=ax.transAxes)
        yy -= 0.13
    ax.text(0, 0.0, "Answer = the action (6 options). If several actions produce the same next frame\n"
            "(e.g. walking into a wall = staying), any of them counts as correct." if row == 1 else
            "Requires noticing small changes between frames: position, facing,\nan item appearing in a hand, a pot filling.",
            fontsize=7.2, color=TEXT2, transform=ax.transAxes)
plt.subplots_adjust(wspace=0.04, hspace=0.12)
fig.savefig(f"{OUT}/inverse_dynamics.png", dpi=170); plt.close(fig)

# animated GIF of the first example: t, smooth transition, t+1 (labels drawn with PIL)
from PIL import Image, ImageDraw, ImageFont
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 18)
small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", 15)
frames = [ri.render(sa)] * 6 + ri.render_transition(sa, sb, substeps=10) + [ri.render(sb)] * 8


def annotate(im, k):
    im = Image.fromarray(im); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, RES, 34], fill=(255, 255, 255))
    d.text((10, 7), "frame t" if k < 6 else ("frame t -> t+1" if k < 16 else "frame t+1"), font=font, fill=(25, 25, 25))
    if k >= 16:
        d.rectangle([0, RES - 58, RES, RES], fill=(255, 255, 255))
        d.text((10, RES - 54), f"chef 0 (blue): {AN[ACT[best][0]]}", font=small, fill=(37, 125, 224))
        d.text((10, RES - 30), f"chef 1 (red): {AN[ACT[best][1]]}", font=small, fill=(236, 70, 71))
    return im


ims = [annotate(f, k) for k, f in enumerate(frames)]
ims[0].save(f"{OUT}/inverse_dynamics.gif", save_all=True, append_images=ims[1:], duration=120, loop=0)
print("wrote", OUT, "| invdyn example", best, "ambiguous", amb)
