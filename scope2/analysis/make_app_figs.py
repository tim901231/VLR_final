"""Appendix figures drawn from game frames (report Appendix A and D).

  app_kitchens.pdf       every kitchen we use, rendered by our 3D renderer from the start state (soup_rush labelled)
  app_random_starts.pdf  four random mid-game starts (OmniReset, the "improved" settings used in training)

Two stages, so the plotting Python does not need the game code:
    PYTHONPATH=src python scope2/analysis/make_app_figs.py render   (project venv: renders frames into a cache)
    python scope2/analysis/make_app_figs.py draw                    (any Python with matplotlib) -> report/fig/
"""
import os, pickle, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
OUT = os.path.join(REPO, "report", "fig")
CACHE = os.path.join(REPO, "runs", "rush_omni", "recovery", "app_figs_cache.pkl")
INK, INK2 = "#191919", "#555555"
KITCHENS = [("cramped_room", "Cramped room"), ("asymmetric_advantages", "Asymmetric advantages"),
            ("coordination_ring", "Coordination ring"), ("forced_coordination", "Forced coordination"),
            ("counter_circuit_o_1order", "Counter circuit"), ("soup_rush", "Soup rush (ours)"),
            ("soup_rush_swap", "Soup rush, boxes swapped")]
W, H = 640, 400
LABELS = [((0, 1), "onion box"), ((8, 1), "tomato box"), ((0, 3), "plates"), ((2, 0), "pot"), ((6, 0), "pot"),
          ((8, 3), "serve"), ((4, 4), "serve")]



def shrink(img, f):
    """Downscale a frame by factor f (print needs ~300 dpi, the renders are larger)."""
    from PIL import Image
    im = Image.fromarray(img)
    return np.asarray(im.resize((max(1, int(im.width * f)), max(1, int(im.height * f))), Image.LANCZOS))

def render_stage():
    sys.path.insert(0, os.path.join(REPO, "runs", "rush_omni"))
    from make_videos import gl_ctx
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
    from overcooked_ai_py.visualization.renderer_3d import Renderer3D
    from overcooked_rl.omni import OmniResetSampler
    ctx = gl_ctx()
    kitchens, anchors = [], []
    for name, title in KITCHENS:
        mdp = OvercookedGridworld.from_layout_name(name, old_dynamics=True)
        r = Renderer3D(mdp, width=W, height=H, ss=2, camera="fixed", ctx=ctx)
        kitchens.append((title, mdp.width, mdp.height, r.render(mdp.get_standard_start_state())))
        if name == "soup_rush":
            for (x, y), lab in LABELS:
                c = r.vp @ np.array([x, 1.0, y, 1.0]); n = c[:3] / c[3]
                anchors.append(((n[0] + 1) / 2 * W, (1 - n[1]) / 2 * H, lab))
            rush_mdp, rush_r = mdp, r
    # random starts: the training settings (full pots, a few counter items); pick varied examples
    starts, seen = [], set()

    def item(o):
        if o is None:
            return "nothing"
        if o.name == "soup":
            return ("an " if o.ingredients[0] == "onion" else "a ") + f"{o.ingredients[0]} soup"
        return {"dish": "a plate", "onion": "an onion", "tomato": "a tomato"}[o.name]
    for seed in range(200):
        smp = OmniResetSampler(rush_mdp, rng=np.random.default_rng(seed), pots="full", counter_prob=0.05)
        s = smp.sample()
        held = [item(p.held_object) for p in s.players]
        pots = []
        for P, side in zip(sorted(rush_mdp.get_pot_locations()), ("left", "right")):
            soup = s.objects.get(P)
            if soup is None:
                pots.append(f"{side} empty")
            elif soup.is_ready:
                pots.append(f"{side} {soup.ingredients[0]} soup ready")
            elif soup.is_cooking:
                pots.append(f"{side} cooking {soup.ingredients[0]}")
            else:
                n = len(soup.ingredients)
                pots.append(f"{side} {n} {soup.ingredients[0]}" + (("es" if soup.ingredients[0] == "tomato" else "s") if n > 1 else ""))
        counters = [item(o) for P, o in s.objects.items() if P not in rush_mdp.get_pot_locations()]
        key = (tuple(sorted(held)), tuple(p.split()[1] for p in pots), bool(counters))
        if key in seen or held == ["nothing", "nothing"]:
            continue
        seen.add(key)
        desc = "chefs hold " + " and ".join(held) + "\npots: " + ", ".join(pots)
        if counters:
            desc += "\non a counter: " + ", ".join(counters)
        starts.append((desc, rush_r.render(s)))
        if len(starts) == 4:
            break
    pickle.dump(dict(kitchens=kitchens, anchors=anchors, starts=starts), open(CACHE, "wb"))
    print("cached", CACHE)


def draw_stage():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42})
    d = pickle.load(open(CACHE, "rb"))
    crop = lambda img: img[18:H - 12, 20:W - 20]  # noqa: E731
    # kitchens: 2 rows; soup_rush (labelled) spans two cells in the second row
    fig = plt.figure(figsize=(6.9, 2.75), dpi=300)
    gs = fig.add_gridspec(2, 4, hspace=0.18, wspace=0.03)
    cells = [gs[0, 0], gs[0, 1], gs[0, 2], gs[0, 3], gs[1, 0], gs[1, 1:3], gs[1, 3]]
    for (title, w, h, img), cell in zip(d["kitchens"], cells):
        ax = fig.add_subplot(cell)
        ci = crop(img)
        ax.imshow(shrink(ci, 0.6), extent=(0, ci.shape[1], ci.shape[0], 0)); ax.axis("off")
        ax.set_title(f"{title} ({w}$\\times${h})", fontsize=6.8, color=INK, loc="left", pad=1.5)
        if title.startswith("Soup rush (ours)"):
            for u, v, lab in d["anchors"]:
                u, v = u - 20, v - 18
                ax.annotate(lab, (u, v), xytext=(u, v - 38 if v > 140 else v - 30), fontsize=5.8, color=INK, ha="center",
                            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=INK2, lw=0.5, alpha=0.9),
                            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    fig.subplots_adjust(left=0.003, right=0.997, top=0.95, bottom=0.0)
    fig.savefig(os.path.join(OUT, "app_kitchens.pdf"), dpi=200); fig.savefig(os.path.join(OUT, "app_kitchens.png"), dpi=300)
    plt.close(fig)
    # random starts
    fig, axes = plt.subplots(1, 4, figsize=(6.9, 1.55), dpi=300)
    for ax, (desc, img) in zip(axes, d["starts"]):
        ax.imshow(shrink(crop(img), 0.6)); ax.axis("off")
        ax.text(0.0, -0.04, desc, transform=ax.transAxes, ha="left", va="top", fontsize=5.8, color=INK2, linespacing=1.15)
    fig.subplots_adjust(left=0.003, right=0.997, top=1.0, bottom=0.27, wspace=0.03)
    fig.savefig(os.path.join(OUT, "app_random_starts.pdf"), dpi=200); fig.savefig(os.path.join(OUT, "app_random_starts.png"), dpi=300)
    plt.close(fig)
    print("wrote app_kitchens, app_random_starts")


if __name__ == "__main__":
    render_stage() if sys.argv[1:] == ["render"] else draw_stage()
