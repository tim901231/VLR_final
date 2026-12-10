"""Paper figure: the "stuck with plates" recovery test as annotated game frames (report Fig. qual (d) and Appendix).

Three real test cases from runs/rush_omni/recovery_test.py (same starts and seeds as the test; needs the checkpoints
in runs/rush_omni, so it only runs on the machine that trained them):
  1. trained without random starts (13M), right pot holds 2 tomatoes: both chefs still hold plates after 100 steps
  2. trained with random starts (13M), the same start: a plate is put down and the pot gets its third tomato
  3. the same policy, left pot holds 2 tomatoes: it adds onion and spoils the soup

    PYTHONPATH=src python scope2/analysis/make_stuck_strip.py render   (project venv: plays and renders, writes a cache)
    python scope2/analysis/make_stuck_strip.py draw            (any Python with matplotlib) -> report/fig/stuck_strip.pdf
    python scope2/analysis/make_stuck_strip.py draw --long     -> report/fig/stuck_strip_long.pdf (appendix, 4 frames each)
"""
import argparse, os, sys

import numpy as np
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42})
except ImportError:  # render stage runs in the project venv without matplotlib
    plt = None

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
RUNS = os.path.join(REPO, "runs", "rush_omni")
sys.path.insert(0, RUNS)
OUT = os.path.join(REPO, "report", "fig")
INK, INK2, GOOD, BAD = "#191919", "#555555", "#1e8c46", "#c8322d"

CASES = [  # run, case, title, subtitle colour
    ("H_cont_A_noomni", 5, "no random starts"),
    ("G_cont_C_omni_full", 5, "random starts"),
    ("G_cont_C_omni_full", 12, "same policy, tomato pot"),
]
W, H = 960, 540
CROP = (40, 22, 920, 470)  # x0, y0, x1, y1 of the kitchen in the 960 x 540 overview frame



def shrink(img, f):
    """Downscale a frame by factor f (print needs ~300 dpi, the renders are larger)."""
    from PIL import Image
    im = Image.fromarray(img)
    return np.asarray(im.resize((max(1, int(im.width * f)), max(1, int(im.height * f))), Image.LANCZOS))

def play():
    from recovery_test import EVAL_RULES, load, run_case
    from overcooked_rl.envs import EnvConfig, OvercookedSelfPlayEnv
    games = []
    for run, k, title in CASES:
        factory, cfg = load(run, "cuda")
        env = OvercookedSelfPlayEnv(EnvConfig(**{**cfg, **EVAL_RULES}))
        ro = {}
        res = run_case(env, factory(k), "plates_short", k, ro=ro)
        games.append(dict(run=run, k=k, title=title, ro=ro, res=res, mdp=env.mdp))
    return games


def renderer(mdp):
    from overcooked_ai_py.visualization.renderer_3d import Renderer3D
    from make_videos import gl_ctx
    return Renderer3D(mdp, width=W, height=H, ss=2, camera="fixed", ctx=gl_ctx())


def project(r, x, y, h=1.0):
    """Pixel (u, v) in the cropped frame of grid cell (x, y) at height h."""
    c = r.vp @ np.array([x, h, y, 1.0])
    n = c[:3] / c[3]
    u, v = (n[0] + 1) / 2 * W, (1 - n[1]) / 2 * H
    return u - CROP[0], v - CROP[1]


def frame(r, s):
    img = r.render(s)
    return img[CROP[1]:CROP[3], CROP[0]:CROP[2]]


CACHE = os.path.join(RUNS, "recovery", "stuck_strip_cache.pkl")


def render_stage():
    """Play the three cases, render the key frames and the annotation anchors (needs the project venv)."""
    import pickle
    games = play()
    r = renderer(games[0]["mdp"])
    short, long_ = [], []
    for i, g in enumerate(games):
        ro, res, pots = g["ro"], g["res"], set(g["mdp"].get_pot_locations())
        P, T = tuple(ro["P"]), len(ro["states"]) - 1
        notes = []
        if i == 0:
            t = T; s = ro["states"][t]
            notes.append((project(r, *P), "still 2 of 3 tomatoes\nafter 100 steps", "bad", -175, -5))
            for p in s.players:
                notes.append((project(r, *p.position, h=1.3), "holds a plate", "ink2",
                              -95 if p.position[0] < 4 else 150, 200 if p.position[0] < 4 else 140))
            head = "still stuck after 100 steps"
        elif i == 1:
            t = res["filled"]; s = ro["states"][t]
            notes.append((project(r, *P), f"3rd tomato in (step {t})", "good", -170, 165))
            c = [q for q in s.objects if q not in pots][0]
            notes.append((project(r, *c, h=0.9), f"plate put down (step {res['put_down']})", "ink2", -290, -10))
            head = "plate down, pot filled"
        else:
            t = res["filled"]; s = ro["states"][t]
            notes.append((project(r, *P), f"onion added (step {t}):\nthe soup is spoiled", "bad", 190, 170))
            head = "adds onion"
        short.append(dict(img=frame(r, s), notes=notes, title=f"({'def'[i]}) {g['title']}: {head}"))
        ev = ro["events"]
        if res["filled"] is None:
            steps = [(0, "start: both hold a plate"), (30, ""), (60, ""), (T, "still stuck")]
        else:
            last = [(t, e) for t, e in ev if e["type"] in ("served", "wasted")]
            t_last, e_last = last[0] if i == 1 else [x for x in last if x[1]["type"] == "wasted"][0]
            end = ("soup served" if e_last["type"] == "served" else "spoiled soup served: $-$10")
            fill = "3rd tomato in" if res["filled_ok"] else "onion added: spoiled"
            steps = [(0, "start: both hold a plate"), (res["put_down"], "a plate put down"), (res["filled"], fill),
                     (t_last, end)]
        long_.append([(t, lab, frame(r, ro["states"][t])) for t, lab in steps])
    pickle.dump(dict(short=short, long=long_), open(CACHE, "wb"))
    print("cached", CACHE)


def draw_stage(long=False):
    """Compose the figure from the cache (needs matplotlib only)."""
    import pickle
    d = pickle.load(open(CACHE, "rb"))
    col = {"bad": BAD, "good": GOOD, "ink2": INK2}
    if not long:
        fig, axes = plt.subplots(1, 3, figsize=(6.9, 1.08), dpi=300)
        for ax, p in zip(axes, d["short"]):
            ax.imshow(shrink(p["img"], 0.75), extent=(0, p["img"].shape[1], p["img"].shape[0], 0))
            for (u, v), text, c, dx, dy in p["notes"]:
                ax.annotate(text, (u, v), xytext=(u + dx, v + dy), fontsize=6.3, color=col[c], ha="center",
                            va="center", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col[c], lw=0.6, alpha=0.92),
                            arrowprops=dict(arrowstyle="-|>", color=col[c], lw=0.8, shrinkA=0, shrinkB=2,
                                            mutation_scale=6))
            ax.set_title(p["title"], fontsize=6.8, color=INK, loc="left", pad=2, linespacing=1.1)
            ax.axis("off")
        fig.subplots_adjust(left=0.003, right=0.997, top=0.875, bottom=0.0, wspace=0.03)
        name = "stuck_strip"
    else:
        fig, axes = plt.subplots(3, 4, figsize=(6.9, 3.25), dpi=300)
        for i, row in enumerate(d["long"]):
            for j, (t, lab, img) in enumerate(row):
                ax = axes[i, j]
                ax.imshow(shrink(img, 0.5)); ax.axis("off")
                ax.set_title(f"step {t}" + (f": {lab}" if lab else ""), fontsize=6.5, color=INK2, loc="left", pad=1.5)
            axes[i, 0].text(-0.03, 0.5, f"({'abc'[i]})", transform=axes[i, 0].transAxes, ha="right", va="center",
                            fontsize=7, color=INK)
        fig.subplots_adjust(left=0.03, right=0.997, top=0.96, bottom=0.0, wspace=0.03, hspace=0.18)
        name = "stuck_strip_long"
    fig.savefig(os.path.join(OUT, name + ".pdf"), dpi=200); fig.savefig(os.path.join(OUT, name + ".png"), dpi=300)
    plt.close(fig)
    print("wrote", name)


def recovery_rows():
    """Jam-test shares per kind of training, from scope2/experiments/rush_omni (means over seeds)."""
    import json
    D = os.path.join(REPO, "scope2", "experiments", "rush_omni")
    rec = {r["run"]: r for r in json.load(open(os.path.join(D, "recovery.json")))["rows"]}
    sw = {(r["run"], r["kitchen"]): r for r in json.load(open(os.path.join(D, "swap.json")))["rows"]}
    s3 = lambda b: [rec[b], rec[b + "_s2"], rec[b + "_s3"]]  # noqa: E731
    groups = [("no random starts, 3M", s3("A_bc_noomni")), ("no random starts, 13M", [rec["H_cont_A_noomni"]]),
              ("random starts, 3M", s3("C_bc_omni_full")), ("random starts, 13M", [rec["G_cont_C_omni_full"]]),
              ("224 px, random starts", s3("X224_bc_omni_amp")),
              ("boxes swapped, 13M", [sw[("SWAP_G_s%d" % k, "normal")] for k in (1, 2, 3)])]
    m = lambda rs, k, n: 100 * float(np.mean([r[k] for r in rs])) / n  # noqa: E731
    return [(lab, m(rs, "plates_usual_ok", 20), m(rs, "plates_other_spoiled", 20), m(rs, "ready_taken", 40))
            for lab, rs in groups]


def combined_stage():
    """Sec. 8 figure (fig/recovery_combined): (a) the jam-test chart, (b-d) the three annotated frames."""
    import pickle
    d = pickle.load(open(CACHE, "rb"))
    col = {"bad": BAD, "good": GOOD, "ink2": INK2}
    BLUE, RED, GREY, GRID = "#257de0", "#d9534f", "#b4b4b4", "#e6e6e6"
    fig = plt.figure(figsize=(6.9, 1.06), dpi=300)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.3, 1, 1, 1], wspace=0.04)
    ax = fig.add_subplot(gs[0, 0])
    rows = recovery_rows()
    y = np.arange(len(rows))[::-1]
    h = 0.27
    for j, (key, c, lab) in enumerate([(1, BLUE, "usual ingredient: filled"), (2, RED, "other ingredient: spoiled"),
                                       (3, GREY, "finished soup: taken out")]):
        ax.barh(y + (1 - j) * h, [r[key] for r in rows], h * 0.9, color=c, label=lab, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=5.4)
    ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100]); ax.set_xticklabels(["0", "50", "100%"], fontsize=5.2)
    ax.set_ylim(-0.5, len(rows) - 0.5)
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0); ax.tick_params(length=0, pad=1.5)
    ax.spines[["top", "right"]].set_visible(False); ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.set_title("(a) jam test, share of cases", fontsize=6.0, color=INK, loc="left", pad=2)
    # the top rows (no random starts) have short bars: the legend sits there
    ax.legend(frameon=False, fontsize=5.0, loc="upper right", bbox_to_anchor=(1.0, 1.02), handlelength=0.9,
              handletextpad=0.3, labelspacing=0.15, borderaxespad=0.1)
    heads = ["(b) no random starts", "(c) random starts", "(d) random starts, tomato pot"]
    for i, (p, head) in enumerate(zip(d["short"], heads)):
        a = fig.add_subplot(gs[0, i + 1])
        a.imshow(shrink(p["img"], 0.55), extent=(0, p["img"].shape[1], p["img"].shape[0], 0))
        notes = [n for n in p["notes"] if n[1] != "holds a plate"]
        for (u, v), text, c, dx, dy in notes:
            a.annotate(text, (u, v), xytext=(u + dx, v + dy), fontsize=5.0, color=col[c], ha="center", va="center",
                       bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col[c], lw=0.5, alpha=0.92),
                       arrowprops=dict(arrowstyle="-|>", color=col[c], lw=0.7, shrinkA=0, shrinkB=2, mutation_scale=5))
        a.set_title(head, fontsize=6.0, color=INK, loc="left", pad=2)
        a.axis("off")
    fig.subplots_adjust(left=0.142, right=0.997, top=0.885, bottom=0.1)
    fig.savefig(os.path.join(OUT, "recovery_combined.pdf"), dpi=200)
    fig.savefig(os.path.join(OUT, "recovery_combined.png"), dpi=300)
    plt.close(fig)
    for r in rows:
        print(f"{r[0]:24s} usual right {r[1]:5.1f}%  other spoiled {r[2]:5.1f}%  soup taken {r[3]:5.1f}%")
    print("wrote recovery_combined")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["render", "draw", "combined"],
                    help="render: project venv (game + renderer); draw / combined: matplotlib")
    ap.add_argument("--long", action="store_true")
    A = ap.parse_args()
    {"render": render_stage, "draw": lambda: draw_stage(long=A.long), "combined": combined_stage}[A.stage]()
