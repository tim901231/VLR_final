"""Figure: linear state probe on the policy's CNN latent over training (BC from a random init, then PPO).
Reads rl_soup_rush/probe_follow.json (rl_ckpt_probe.py) and writes report/slides/rl_probe_curve.png.

X-axis is training progress in two stages on one axis: BC optimiser steps (symlog, so step 0 = random init shows),
then PPO updates. Top panel: probe score + 3 components, with the state-trained CNN as the ceiling.
Bottom panel: game return of the same checkpoints (5 games each, sampled actions), expert as a reference line.
"""
import json, os, re
import numpy as np
import matplotlib.pyplot as plt

from make_slide_assets import OUT, BLUE, ORANGE, AQUA, INK, INK2, GRID

RES = "/workspace/overcook/rl_soup_rush/probe_follow.json"
PLAY = "/workspace/overcook/rl_soup_rush/play10.json"  # rl_ckpt_play.py: return over 10 games (preferred)
PURPLE = "#8e5bd8"
DEMO = 314.6  # mean return of the 100 demos (scripted expert with random actions, eps 0-0.2)
EXPERT = json.load(open("/workspace/overcook/rl_soup_rush/expert10.json"))["clean_expert"]["return"]  # eps = 0, 10 games
BC_FINAL_STEP = 4230  # bc.pt: 15 epochs x 282 steps (the final checkpoint stores no step)


def load(res=RES, play_path=PLAY):
    r = json.load(open(res)); ref = r["reference/procgen_cnn"]["probe"]["score"]
    play = json.load(open(play_path)) if os.path.exists(play_path) else {}
    bc, ppo = [], []
    for k, v in r.items():
        if k.startswith("reference"):
            continue
        p = v["probe"]
        row = dict(score=p["score"], loc=p["player_loc/acc"], held=p["held/f1"], pot=p["pot_n/f1"],
                   ret=play[k]["return"] if k in play else v.get("play", {}).get("return", np.nan),
                   sd=play[k]["return_std"] if k in play else np.nan, n=play[k]["n"] if k in play else 5)
        if "/bc_" in k:
            m = re.search(r"bc_step(\d+)\.pt", k)
            row["x"] = int(m.group(1)) if m else BC_FINAL_STEP; bc.append(row)
        else:
            row["x"] = int(v["update"]); ppo.append(row)
    bc.sort(key=lambda d: d["x"]); ppo.sort(key=lambda d: d["x"])
    return bc, ppo, ref


def draw(t=None, dpi=200):
    """The probe-curve figure. t = number of checkpoints drawn so far (float: last segment part-way); None = all."""
    bc, ppo, ref = load()
    bc_end = bc[-1]["x"]
    # one axis, two stages: BC on a symlog scale squeezed into [0, 1], PPO updates linear in [1, 2]
    def xb(s):
        return np.log10(1 + np.asarray(s, float)) / np.log10(1 + bc_end)
    nu = max([d["x"] for d in ppo], default=1)
    def xp(u):
        return 1 + np.asarray(u, float) / nu
    X = np.concatenate([xb([d["x"] for d in bc]), xp([0] + [d["x"] for d in ppo])])
    rows = bc + [bc[-1]] + ppo  # PPO update 0 = the final BC policy

    n = len(rows); t = n if t is None else min(float(t), n)

    def cut(y):  # the curve up to t (linear interpolation inside the current segment)
        y = np.asarray(y, float); k = int(np.floor(t))
        if k >= n:
            return X, y
        if k < 1:
            return X[:1], y[:1]
        f = t - k
        return np.append(X[:k], X[k - 1] + f * (X[k] - X[k - 1])), np.append(y[:k], y[k - 1] + f * (y[k] - y[k - 1]))

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.6, 6.6), dpi=dpi, sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1]))
    series = [("score", "state score (all labels)", BLUE, 2.6), ("loc", "chef location", ORANGE, 1.6),
              ("pot", "pot contents", AQUA, 1.6), ("held", "held item", PURPLE, 1.6)]
    for key, lab, col, lw in series:
        xx, yy = cut([d[key] for d in rows])
        a1.plot(xx, yy, color=col, lw=lw, label=lab, zorder=3)
        k = min(int(np.floor(t)), n)
        a1.plot(X[:k], [d[key] for d in rows][:k], ls="none", color=col, marker="o", ms=4.5 if key == "score" else 3.5, zorder=3)
    a1.axhline(ref, color=INK2, lw=1.2, ls="--", zorder=2)
    a1.text(0.02, ref + 0.012, f"CNN trained to read the state: {ref:.2f}", color=INK2, fontsize=10, va="bottom")
    a1.set_ylim(0, 1.05); a1.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); a1.set_ylabel("probe score", fontsize=13)
    a1.set_title("What the policy's CNN latent encodes about the game state, during training", fontsize=13.5,
                 weight="bold", loc="left", pad=26)
    a1.legend(frameon=False, loc="lower right", fontsize=10, ncol=2)

    ret = np.array([d["ret"] for d in rows]); sd = np.array([d["sd"] for d in rows])
    xx, lo = cut(ret - sd); _, hi = cut(ret + sd); _, rr = cut(ret)
    a2.fill_between(xx, lo, hi, color="#d9d9d9", lw=0, zorder=2)
    a2.plot(xx, rr, color=INK, lw=2, zorder=3)
    a2.plot(X[:min(int(np.floor(t)), n)], ret[:min(int(np.floor(t)), n)], ls="none", color=INK, marker="o", ms=4, zorder=3)
    a2.axhline(EXPERT, color=INK2, lw=1.2, ls="--")
    a2.text(0.02, EXPERT + 8, f"scripted expert: {EXPERT:.0f}", color=INK2, fontsize=10, va="bottom")
    a2.set_ylim(0, max(np.nanmax(ret + np.nan_to_num(sd)), EXPERT) * 1.12); a2.set_ylabel("game score", fontsize=13)

    for ax in (a1, a2):
        ax.axvline(1, color="#bbbbbb", lw=1.2, zorder=1)
        ax.grid(axis="y", color=GRID, zorder=0); ax.spines[["top", "right"]].set_visible(False)
    a1.text(0.5, 1.0, "behaviour cloning", transform=a1.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=10.5, color=INK2, weight="bold")
    a1.text(1.5, 1.0, "PPO fine-tuning", transform=a1.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=10.5, color=INK2, weight="bold")
    bt = [0, 10, 100, 1000, bc_end]; pt = [u for u in (nu // 3, 2 * nu // 3, nu) if u]
    a2.set_xticks(list(xb(bt)) + list(xp(pt)))
    a2.set_xticklabels(["0\n(random)"] + [str(s) for s in bt[1:-1]] + [f"{bc_end}"] + [f"upd {u}" for u in pt], fontsize=9.5)
    a2.set_xlabel("BC optimiser steps (log scale)                                    PPO updates (6,400 env steps each)",
                  fontsize=10)
    fig.tight_layout()
    return fig, n


def main():
    fig, _ = draw(); p = os.path.join(OUT, "rl_probe_curve.png"); fig.savefig(p, facecolor="white")
    plt.close(fig); print("wrote", p)


def animate(sub=3, hold=24, dpi=110, ms=90):
    """Looping GIF: the curves draw themselves checkpoint by checkpoint, hold on the full figure, restart."""
    from PIL import Image
    import io
    _, n = draw(1, dpi=40); plt.close("all")
    ts = [1 + k / sub for k in range((n - 1) * sub + 1)] + [n] * hold
    frames = []
    for t in ts:
        fig, _ = draw(t, dpi=dpi); buf = io.BytesIO(); fig.savefig(buf, format="png", facecolor="white"); plt.close(fig)
        frames.append(Image.open(buf).convert("RGB"))
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=128) for f in frames]
    p = os.path.join(OUT, "rl_probe_curve.gif")
    pal[0].save(p, save_all=True, append_images=pal[1:], duration=ms, loop=0, optimize=True)
    print("wrote", p, f"({os.path.getsize(p) / 1e6:.1f} MB, {len(frames)} frames)")


def compare():
    """Random-init vs pretrained-init (scope-2 state CNN) policy CNN: probe score and return over training."""
    runs = [("random init", BLUE, *load()),
            ("init from the state CNN", ORANGE,
             *load("/workspace/overcook/rl_soup_rush/probe_follow_pre.json", "/workspace/overcook/rl_soup_rush/play10_pre.json"))]
    bc_end = BC_FINAL_STEP
    nu = max(max([d["x"] for d in r[3]], default=1) for r in runs)
    xb = lambda s: np.log10(1 + np.asarray(s, float)) / np.log10(1 + bc_end)
    xp = lambda u: 1 + np.asarray(u, float) / nu
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.6, 6.4), dpi=200, sharex=True, gridspec_kw=dict(height_ratios=[1.4, 1]))
    for name, col, bc, ppo, ref in runs:
        rows = bc + [bc[-1]] + ppo
        X = np.concatenate([xb([d["x"] for d in bc]), xp([0] + [d["x"] for d in ppo])])
        a1.plot(X, [d["score"] for d in rows], color=col, lw=2.4, marker="o", ms=4, label=name, zorder=3)
        ret = np.array([d["ret"] for d in rows]); sd = np.array([d["sd"] for d in rows])
        a2.fill_between(X, ret - np.nan_to_num(sd), ret + np.nan_to_num(sd), color=col, alpha=0.15, lw=0)
        a2.plot(X, ret, color=col, lw=2.2, marker="o", ms=3.5, zorder=3)
        a1.annotate(f"{rows[-1]['score']:.2f}", (X[-1], rows[-1]["score"]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=10.5, color=INK)
    ref = runs[0][4]
    a1.axhline(ref, color=INK2, lw=1.2, ls="--"); a1.text(0.02, ref + 0.012, f"CNN trained to read the state: {ref:.2f}",
                                                          color=INK2, fontsize=10, va="bottom")
    a1.set_ylim(0, 1.05); a1.set_ylabel("probe score", fontsize=13)
    a1.set_title("Policy CNN latent: random vs state-pretrained start", fontsize=13.5,
                 weight="bold", loc="left", pad=26)
    a1.legend(frameon=False, loc="lower right", fontsize=11)
    a2.axhline(EXPERT, color=INK2, lw=1.2, ls="--")
    a2.text(0.02, EXPERT + 8, f"scripted expert, no noise: {EXPERT:.0f}", color=INK2, fontsize=10, va="bottom")
    a2.set_ylim(0, 420); a2.set_ylabel("game score", fontsize=13)
    for ax in (a1, a2):
        ax.axvline(1, color="#bbbbbb", lw=1.2, zorder=1)
        ax.grid(axis="y", color=GRID, zorder=0); ax.spines[["top", "right"]].set_visible(False)
    for xx, t in ((0.5, "behaviour cloning"), (1.5, "PPO fine-tuning")):
        a1.text(xx, 1.0, t, transform=a1.get_xaxis_transform(), ha="center", va="bottom", fontsize=10.5, color=INK2,
                weight="bold")
    bt = [0, 10, 100, 1000, bc_end]; pt = [u for u in (nu // 3, 2 * nu // 3, nu) if u]
    a2.set_xticks(list(xb(bt)) + list(xp(pt)))
    a2.set_xticklabels(["0"] + [str(v) for v in bt[1:]] + [f"upd {u}" for u in pt], fontsize=9.5)
    a2.set_xlabel("BC optimiser steps (log scale)                                    PPO updates (6,400 env steps each)",
                  fontsize=10)
    fig.tight_layout(); p = os.path.join(OUT, "rl_probe_curve_compare.png"); fig.savefig(p, facecolor="white")
    plt.close(fig); print("wrote", p)


def encoder_change():
    """Feature similarity (linear CKA) of each checkpoint's CNN to its end-of-BC CNN and to the state CNN
    (rl_encoder_drift.py -> drift.json), both runs, same two-stage x-axis."""
    D = json.load(open("/workspace/overcook/rl_soup_rush/drift.json"))
    cols = {"random": (BLUE, "random init"), "pretrained": (ORANGE, "init from the state CNN")}
    bc_end = BC_FINAL_STEP; nu = max(r["x"] for rows in D.values() for r in rows if r["stage"] == "ppo")
    xb = lambda s: np.log10(1 + np.asarray(s, float)) / np.log10(1 + bc_end)
    xp = lambda u: 1 + np.asarray(u, float) / nu
    fig, axs = plt.subplots(2, 1, figsize=(9.6, 6.0), dpi=200, sharex=True)
    panels = [("cka_to_bc_end", "similarity to\nend of BC"),
              ("cka_to_state_cnn", "similarity to\nstate CNN")]
    for ax, (key, lab) in zip(axs, panels):
        for run, rows in D.items():
            col, name = cols[run]
            X = [xb(r["x"]) if r["stage"] == "bc" else xp(r["x"]) for r in rows]
            ax.plot(X, [r[key] for r in rows], color=col, lw=2.3, marker="o", ms=3.8, label=name, zorder=3)
            ax.annotate(f"{rows[-1][key]:.2f}", (X[-1], rows[-1][key]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=10.5, color=INK)
        ax.set_ylim(0, 1.05); ax.set_ylabel(lab, fontsize=13); ax.axvline(1, color="#bbbbbb", lw=1.2, zorder=1)
        ax.grid(axis="y", color=GRID, zorder=0); ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_title("Policy CNN features: BC rewrites them, PPO barely moves them",
                     fontsize=13, weight="bold", loc="left", pad=26)
    axs[0].legend(frameon=False, loc="lower right", fontsize=10.5)
    for xx, t in ((0.5, "behaviour cloning"), (1.5, "PPO fine-tuning")):
        axs[0].text(xx, 1.0, t, transform=axs[0].get_xaxis_transform(), ha="center", va="bottom", fontsize=10.5,
                    color=INK2, weight="bold")
    bt = [0, 10, 100, 1000, bc_end]; pt = [u for u in (nu // 3, 2 * nu // 3, nu) if u]
    axs[1].set_xticks(list(xb(bt)) + list(xp(pt)))
    axs[1].set_xticklabels([str(v) for v in bt] + [f"upd {u}" for u in pt], fontsize=9.5)
    axs[1].set_xlabel("BC optimiser steps (log scale)                                    PPO updates (6,400 env steps each)",
                      fontsize=10)
    fig.tight_layout(); p = os.path.join(OUT, "rl_encoder_change.png"); fig.savefig(p, facecolor="white")
    plt.close(fig); print("wrote", p)


if __name__ == "__main__":
    import sys
    if "--gif" in sys.argv:
        animate(); sys.exit()
    main()
    if os.path.exists("/workspace/overcook/rl_soup_rush/drift.json"):
        encoder_change()
    if os.path.exists("/workspace/overcook/rl_soup_rush/probe_follow_pre.json"):
        compare()
