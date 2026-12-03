"""Fig. 1 of the report: the whole study in one row.

  2D Overcooked-AI  ->  our 3D frame (follow camera, order tickets)  ->  vision encoder  ->
      Q1 read the state:  tile map of the full state
      Q2 learn to play:   the same map; spare ingredients and dishes on counters are faint (no longer linearly readable)

    python make_teaser.py      -> report/cvpr_final/fig/teaser.pdf / .png
"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.patches as pa
from matplotlib.patches import FancyArrowPatch, Polygon

os.environ.setdefault("SDL_VIDEODRIVER", "dummy"); os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
sys.path.insert(0, "/workspace/overcook/VLR_final/src")
import pygame  # noqa: E402
from PIL import Image  # noqa: E402
from overcooked_rl.envs import EnvConfig, OvercookedSelfPlayEnv  # noqa: E402
from overcooked_rl.scripted import ScriptedJointPolicy  # noqa: E402
from overcooked_ai_py.visualization.state_visualizer import StateVisualizer  # noqa: E402
from overcooked_ai_py.visualization.renderer_3d import Renderer3D  # noqa: E402

FIG = "/workspace/overcook/report/cvpr_final/fig"
INK, INK2 = "#222222", "#666666"
BLUE, ORANGE, RED, YEL, GREEN = "#257de0", "#f47230", "#d73027", "#e6ab02", "#1a9850"
RULES = dict(order_interval=15, order_patience=60, order_values="tomato=60", order_expire_penalty=10, order_tip_step=4)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})


def pick_state():
    """A busy moment from the soup_rush probe games (items on counters, a pot cooking, chefs carrying things), with the
    open tickets of a rush-hour game drawn on top (the tickets are only for display)."""
    import json, pandas as pd
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedState
    env = OvercookedSelfPlayEnv(EnvConfig("soup_rush", orders=True, obs_type="featurized", **RULES))
    np.random.seed(3); env.reset(); pol = ScriptedJointPolicy(seed=0, follow_orders=True); pol.reset()
    orders = None
    for t in range(200):
        if len(env.order_view()) == 4 and t > 40:
            orders = env.order_view(); break
        env.step(pol(env))
    m = pd.read_parquet("/workspace/overcook/data/soup_rush_224/meta.parquet")
    pots = env.mdp.get_pot_locations(); best, keep = -1, None
    for i in range(0, len(m), 3):
        st = OvercookedState.from_dict(json.loads(m.state.values[i]))
        n_counter = sum(1 for p, o in st.objects.items() if p not in pots)
        cooking = sum(1 for p in pots if p in st.objects and st.objects[p].is_cooking)
        held = sum(p.held_object is not None for p in st.players)
        score = min(n_counter, 4) + 2 * min(cooking, 1) + held + (cooking + (sum(p in st.objects for p in pots)) >= 2)
        if score > best:
            best, keep = score, st
    return env, (keep, orders)


def draw_map(ax, mdp, state, orders, compact):
    """Tile map of the state. compact=True: things a policy drops are drawn faint and dashed."""
    grid = mdp.terrain_mtx; H, W = len(grid), len(grid[0])
    col = {" ": "#f4f1ec", "X": "#dcc3a1", "P": "#dcc3a1", "O": "#dcc3a1", "T": "#dcc3a1", "D": "#dcc3a1", "S": "#b7dfc4"}
    for y in range(H):
        for x in range(W):
            c = grid[y][x]
            ax.add_patch(pa.Rectangle((x, H - 1 - y), 1, 1, fc=col.get(c, "#f4f1ec"), ec="white", lw=0.6))
            if c in "OT":
                ax.add_patch(pa.Rectangle((x + 0.2, H - 0.8 - y), 0.6, 0.6, fc=YEL if c == "O" else RED, ec="none",
                                          alpha=0.35))
    item_c = {"onion": YEL, "tomato": RED, "dish": "#f8f8f8", "soup": "#8e5bd8"}
    faint = dict(alpha=0.28, ls=(0, (1.5, 1)), lw=0.8) if compact else dict(alpha=1.0, ls="-", lw=0.6)
    pots = mdp.get_pot_locations()
    for (x, y), o in state.objects.items():
        cy = H - 1 - y + 0.5
        if (x, y) in pots:  # pot: ring = status, kept by the policy
            st = ORANGE if (o.is_cooking or o.is_ready) else "#999999"
            ax.add_patch(pa.Circle((x + 0.5, cy), 0.36, fc="#4a4a4a", ec=st, lw=2.2, zorder=3))
        else:  # item on a counter: spare ingredients and dishes are dropped by the policy, soups are kept
            kw = dict(alpha=1.0, ls="-", lw=0.6) if o.name == "soup" else faint
            ax.add_patch(pa.Circle((x + 0.5, cy), 0.22, fc=item_c.get(o.name, "#888"), ec="#555", zorder=3, **kw))
    for (x, y) in pots:
        if (x, y) not in state.objects:
            ax.add_patch(pa.Circle((x + 0.5, H - 1 - y + 0.5), 0.36, fc="#4a4a4a", ec="#999999", lw=2.2, zorder=3))
    for i, p in enumerate(state.players):  # chefs: kept
        x, y = p.position; cy = H - 1 - y + 0.5
        ax.add_patch(pa.Circle((x + 0.5, cy), 0.38, fc=[RED, BLUE][i], ec="white", lw=0.8, zorder=4))
        if p.held_object is not None:  # held item: kept (its probe result differs between runs, so we do not fade it)
            ax.add_patch(pa.Circle((x + 0.78, cy + 0.28), 0.17, fc=item_c.get(p.held_object.name, "#888"), ec="#555",
                                   zorder=5, lw=0.6))
    for k, o in enumerate(orders[:4]):  # tickets above the kitchen: only the next order is kept
        x0 = 0.1 + 1.2 * k; kept = True  # the policy keeps the next two orders (Sec. 6)
        ax.add_patch(pa.FancyBboxPatch((x0, H + 0.25), 1.0, 0.7, boxstyle="round,pad=0.02,rounding_size=0.12",
                                       fc=YEL if o["recipe"][0] == "onion" else RED, ec="#555",
                                       alpha=1.0 if kept else 0.25, lw=0.6 if kept else 0.8,
                                       ls="-" if kept else (0, (1.5, 1))))
    ax.set_xlim(-0.1, W + 0.1); ax.set_ylim(-0.1, H + 1.1); ax.set_aspect("equal"); ax.axis("off")


def arrow(fig, a, b, rad=0.0):
    fig.add_artist(FancyArrowPatch(a, b, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=9, lw=1.1,
                                   color=INK2, connectionstyle=f"arc3,rad={rad}"))


def main():
    env, (state, orders) = pick_state(); mdp = env.mdp
    # 2D original and our 3D frame
    surf = StateVisualizer().render_state(state, [list(r) for r in mdp.terrain_mtx])
    im2d = Image.fromarray(pygame.surfarray.array3d(surf).transpose(1, 0, 2))
    r = Renderer3D(mdp, width=640, height=480, ss=2, camera="follow", follow_smooth=0.0)
    im3d = r.render(state, hud={"orders": orders})

    fig = plt.figure(figsize=(7.0, 1.95))
    y_lab = 0.02
    a1 = fig.add_axes([0.0, 0.2, 0.165, 0.62]); a1.imshow(im2d, interpolation="nearest"); a1.axis("off")
    fig.text(0.0825, y_lab, "Overcooked-AI (2D)", ha="center", fontsize=8, color=INK2)
    a2 = fig.add_axes([0.195, 0.1, 0.285, 0.88]); a2.imshow(im3d); a2.axis("off")
    fig.text(0.3375, y_lab, "ours: 3D, moving camera, tickets", ha="center", fontsize=8, color=INK2)
    arrow(fig, (0.168, 0.52), (0.192, 0.52))
    # encoder
    fig.add_artist(Polygon([(0.505, 0.36), (0.505, 0.70), (0.56, 0.62), (0.56, 0.44)], closed=True,
                           transform=fig.transFigure, fc="#e8eef8", ec=BLUE, lw=1.0))
    fig.text(0.5325, 0.53, "CNN", ha="center", va="center", fontsize=8, color=BLUE, fontweight="bold")
    arrow(fig, (0.483, 0.53), (0.503, 0.53))
    # two questions
    a3 = fig.add_axes([0.665, 0.50, 0.19, 0.48]); draw_map(a3, mdp, state, orders, compact=False)
    a4 = fig.add_axes([0.665, 0.01, 0.19, 0.48]); draw_map(a4, mdp, state, orders, compact=True)
    arrow(fig, (0.562, 0.60), (0.66, 0.70), rad=-0.2); arrow(fig, (0.562, 0.46), (0.66, 0.30), rad=0.2)
    fig.text(0.598, 0.80, "Q1: read\nthe state?", ha="center", va="center", fontsize=8, color=INK, fontweight="bold")
    fig.text(0.598, 0.22, "Q2: learn\nto play", ha="center", va="center", fontsize=8, color=INK, fontweight="bold")
    fig.text(0.87, 0.73, "full state", ha="left", va="center", fontsize=8, color=INK2)
    fig.text(0.87, 0.24, "compact\nstate", ha="left", va="center", fontsize=8, color=INK2)
    fig.savefig(f"{FIG}/teaser.pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(f"{FIG}/teaser.png", dpi=250, bbox_inches="tight", pad_inches=0.01)
    print("wrote teaser")


if __name__ == "__main__":
    main()
