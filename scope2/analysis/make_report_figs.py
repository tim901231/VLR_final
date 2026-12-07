"""Paper figures (column width, no titles) for report/cvpr_final/fig.

  attr_probe.pdf   which parts of the kitchen state the policy CNN keeps: per-attribute linear probe for the state CNN
                   and for the policy at the end of PPO (random init / state-CNN init).
"""
import json, os
import numpy as np
import matplotlib.pyplot as plt

R = "/workspace/overcook/rl_soup_rush"; OUT = "/workspace/overcook/report/cvpr_final/fig"
BLUE, ORANGE, GREY, INK, INK2, GRID = "#257de0", "#f47230", "#9a9a9a", "#191919", "#555555", "#e6e6e6"
RC = dict({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "pdf.fonttype": 42})
plt.rcParams.update(RC)
ATTR = [("player_loc/acc", "chef\nlocation"), ("pot_status/f1", "pot\nstatus"), ("cook_prog/f1", "cooking\nprogress"),
        ("orient/f1", "chef\nfacing"), ("pot_n/f1", "pot\ncount"), ("pot_tomato/f1", "pot\ntomatoes"),
        ("held/f1", "held\nitem"), ("counter_obj/f1", "counter\nitem")]


def last_ppo(r):
    return r[sorted(k for k in r if "ppo_u" in k)[-1]]["probe"]


def attr_probe():
    """Dot plot: per-attribute linear probe after PPO, state CNN (hollow reference) vs the two policy CNNs."""
    a, b = json.load(open(f"{R}/probe_follow.json")), json.load(open(f"{R}/probe_follow_pre.json"))
    ref, pre, rnd = a["reference/procgen_cnn"]["probe"], last_ppo(b), last_ppo(a)
    names = ["chef location", "pot status", "cooking progress", "chef facing", "pot count", "pot tomatoes",
             "held item", "counter item"]
    fig, ax = plt.subplots(figsize=(3.35, 2.15), dpi=300)
    y = np.arange(len(ATTR))[::-1]
    for yi, (k, _) in zip(y, ATTR):
        v = [ref[k], pre[k], rnd[k]]
        ax.plot([min(v), max(v)], [yi, yi], color="#d0d0d0", lw=1.2, zorder=1)
    ax.scatter([ref[k] for k, _ in ATTR], y, s=26, facecolors="white", edgecolors="#555555", linewidths=1.1, zorder=3,
               label="state CNN")
    ax.scatter([pre[k] for k, _ in ATTR], y, s=24, color=ORANGE, edgecolors="white", linewidths=0.6, zorder=4,
               label="policy, state-CNN init")
    ax.scatter([rnd[k] for k, _ in ATTR], y, s=24, color=BLUE, edgecolors="white", linewidths=0.6, zorder=4,
               label="policy, random init")
    ax.set_yticks(y); ax.set_yticklabels(names)
    ax.set_xlim(0, 1.03); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xticklabels(["0", ".25", ".5", ".75", "1"])
    ax.set_xlabel("linear probe score"); ax.set_ylim(-0.6, len(ATTR) - 0.4)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0); ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout(pad=0.2, rect=(0, 0, 1, 0.92))
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=6.8, ncol=3, loc="upper center",
               bbox_to_anchor=(0.5, 1.0), handletextpad=0.1, columnspacing=0.8, borderaxespad=0.1)
    fig.savefig(f"{OUT}/attr_probe.pdf"); fig.savefig(f"{OUT}/attr_probe.png"); plt.close(fig)
    print("wrote attr_probe")


def probe_curve():
    """Random-init policy CNN through BC (log steps) then PPO: linear state probe (top) and game score (bottom)."""
    from make_probe_curve import load, EXPERT
    plt.rcdefaults(); plt.rcParams.update(RC)
    bc, ppo, ref = load(); bc_end = bc[-1]["x"]; nu = max(d["x"] for d in ppo)
    xb = lambda s: np.log10(1 + np.asarray(s, float)) / np.log10(1 + bc_end)
    xp = lambda u: 1 + np.asarray(u, float) / nu
    rows = bc + [bc[-1]] + ppo
    X = np.concatenate([xb([d["x"] for d in bc]), xp([0] + [d["x"] for d in ppo])])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.35, 2.75), dpi=300, sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1]))
    for key, lab, c, lw in (("score", "all state", BLUE, 1.7), ("loc", "chef location", ORANGE, 1.1), ("held", "held item", GREY, 1.1)):
        a1.plot(X, [d[key] for d in rows], color=c, lw=lw, marker="o", ms=1.8, label=lab, zorder=3)
    a1.axhline(ref, color=INK2, lw=0.9, ls="--"); a1.text(0.03, ref - 0.04, "state CNN", fontsize=7, color=INK2, va="top")
    a1.set_ylim(0, 1.05); a1.set_ylabel("linear probe")
    a1.legend(frameon=False, fontsize=6.8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.03), handlelength=1.2)
    a2.plot(X, [d["ret"] for d in rows], color=INK, lw=1.5, marker="o", ms=1.8, zorder=3)
    a2.axhline(EXPERT, color=INK2, lw=0.9, ls="--"); a2.text(0.03, EXPERT - 15, "expert", fontsize=7, color=INK2, va="top")
    a2.set_ylim(0, 420); a2.set_ylabel("game score")
    for ax in (a1, a2):
        ax.axvline(1, color="#bbbbbb", lw=0.9, zorder=1)
        ax.grid(axis="y", color=GRID, zorder=0); ax.spines[["top", "right"]].set_visible(False)
    for xx, t in ((0.5, "BC"), (1.5, "PPO")):
        a1.text(xx, 1.0, t, transform=a1.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color=INK2, weight="bold")
    a2.set_xticks(list(xb([0, 100, bc_end])) + list(xp([nu // 2, nu])))
    a2.set_xticklabels(["0", "100", f"{bc_end}", f"{nu * 6400 / 2e6:.1f}M", f"{nu * 6400 / 1e6:.1f}M"])
    a2.set_xlabel("BC steps (log)          PPO env steps")
    fig.tight_layout(pad=0.2); fig.savefig(f"{OUT}/probe_curve.pdf"); fig.savefig(f"{OUT}/probe_curve.png"); plt.close(fig)
    print("wrote probe_curve")


def rush():
    """Rush hour: PPO score over updates vs. the scripted experts (top); which state parts the encoder keeps (bottom)."""
    import re
    pl = json.load(open(f"{R}/play20_value.json")); ex = json.load(open(f"{R}/experts_value.json"))
    pr = json.load(open(f"{R}/probe_rush.json"))
    def upd(k):
        u = int(re.search(r"ppo_u(\d+)", k).group(1))
        return u + (235 if "ppo_cnn8_value2" in k else 0)
    ks = sorted([k for k in pl if "ppo_u" in k], key=upd)
    X = [0] + [upd(k) * 6400 / 1e6 for k in ks]
    Y = [pl[f"{R}/bc_cnn8_value/bc.pt"]["return"]] + [pl[k]["return"] for k in ks]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.35, 2.55), dpi=300, sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1]))
    a1.plot(X, Y, color=BLUE, lw=1.6, marker="o", ms=2.2, zorder=3, label="PPO (pixels)")
    for key, lab, ls in (("expert_hold", "best scripted", "--"), ("expert_fifo", "teacher", ":")):
        v = ex[key]["return"]; a1.axhline(v, color=INK2, lw=0.9, ls=ls)
        a1.text(X[-1], v + 12, f"{lab} ({v:.0f})", ha="right", va="bottom", fontsize=6.5, color=INK2)
    a1.set_ylim(-150, 820); a1.set_ylabel("game score")
    pk = sorted([k for k in pr if "ppo_u" in k], key=upd)
    PX = [0] + [upd(k) * 6400 / 1e6 for k in pk]
    for attr, lab, c in (("held/f1", "held item", ORANGE), ("counter_obj/f1", "counter item", GREY), ("score", "all state", BLUE)):
        PY = [pr[f"{R}/bc_cnn8_value/bc.pt"]["probe"][attr]] + [pr[k]["probe"][attr] for k in pk]
        a2.plot(PX, PY, color=c, lw=1.4, label=lab, zorder=3)
    a2.set_ylim(0.4, 1.0); a2.set_ylabel("linear probe"); a2.set_xlabel("PPO steps (millions)")
    a2.legend(frameon=False, fontsize=6.5, ncol=3, loc="center", bbox_to_anchor=(0.5, 0.58), handlelength=1.2)
    for ax in (a1, a2):
        ax.grid(axis="y", color=GRID, zorder=0); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.2); fig.savefig(f"{OUT}/rush.pdf"); fig.savefig(f"{OUT}/rush.png"); plt.close(fig)
    print("wrote rush")


if __name__ == "__main__":
    import sys
    for f in (sys.argv[1:] or ["attr_probe", "rush"]):
        globals()[f]()
