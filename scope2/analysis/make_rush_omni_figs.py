"""Paper figures for the rush-hour seeds / random starts / recovery results (report Sec. 7 and Appendix A).

Reads the result files copied from runs/rush_omni/report/ into scope2/experiments/rush_omni/ and writes to report/fig/:

  rush_combined.pdf   Sec. 7 (Fig. 5): (a) linear probes over PPO training (one pixel run), (b) score per seed by input and
                      training setting, coloured by whether the seed cooks both soups, (c) recovery test, plates case.
  app_probe_score.pdf Appendix: linear-probe accuracy of each pixel policy vs its score (64 px and 224 px).
  app_swap.pdf        Appendix: score in the normal and the swapped-box kitchen, normal vs swap training.

    python scope2/analysis/make_rush_omni_figs.py            # all
    python scope2/analysis/make_rush_omni_figs.py swap       # one
"""
import json, os, sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "experiments", "rush_omni")
OUT = os.path.join(HERE, "..", "..", "report", "fig")
BLUE, ORANGE, GREY, INK, INK2, GRID, RED = "#257de0", "#f47230", "#b4b4b4", "#191919", "#555555", "#e6e6e6", "#d9534f"
LIGHT = "#9cc5f2"
RC = {"font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK2,
      "xtick.color": INK2, "ytick.color": INK2, "pdf.fonttype": 42}
plt.rcParams.update(RC)


def load(name):
    return json.load(open(os.path.join(D, name)))["rows"]


def by_run(rows):
    return {r["run"]: r for r in rows}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300)
    plt.close(fig)
    print("wrote", name)


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2)


def probe_score():
    rows = [r for r in load("probes.json") if r["kind"] == "policy"]
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.7), dpi=300, sharey=True)
    for ax, px in zip(axes, (64, 224)):
        for r in rows:
            if r["px"] != px or r.get("fc_all") is None:
                continue
            demo = r["run"].startswith(("X", "general"))
            both = (r["onion_served"] or 0) >= 1
            if demo:
                ax.scatter(r["fc_all"], r["score"], s=12, color=BLUE if both else GREY, edgecolors="white",
                           linewidths=0.4, zorder=3)
            else:
                ax.scatter(r["fc_all"], r["score"], s=12, facecolors="white", edgecolors=INK2, linewidths=0.7, zorder=3)
            if r["run"] == "X64_bc_aux":
                ax.annotate("auxiliary state loss", (r["fc_all"], r["score"]), xytext=(2, -7), textcoords="offset points",
                            fontsize=5.8, ha="right", va="top", color=INK2)
        ax.set_xlim(0.4, 0.95); ax.set_ylim(-260, 800); ax.grid(color=GRID, lw=0.5, zorder=0); clean(ax)
        ax.set_title(f"{px} px pixel policies", fontsize=7, color=INK, loc="left", pad=2)
        ax.set_xlabel("linear-probe accuracy")
    axes[0].set_ylabel("score")
    axes[0].scatter([], [], s=12, color=BLUE, label="cooks both soups"); axes[0].scatter([], [], s=12, color=GREY, label="tomato soup only")
    axes[0].scatter([], [], s=12, facecolors="white", edgecolors=INK2, label="BC only / no demos")
    fig.tight_layout(pad=0.15, w_pad=0.5, rect=(0, 0, 1, 0.9))
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=5.8, ncol=3, loc="upper center",
               bbox_to_anchor=(0.5, 1.0), handletextpad=0.1, columnspacing=0.9, borderaxespad=0.1)
    save(fig, "app_probe_score")


def swap_scores():
    sw = load("swap.json")
    rows = {}  # run -> (group, label, normal, swapped), in file order
    for r in sw:
        if r.get("score") is None:
            continue
        g, lab = r["label"].split(", ", 1)
        rows.setdefault(r["run"], [{"Normal": "Trained in the normal kitchen", "Swap": "Trained with the boxes swapped in half the games"}[g.split()[0]],
                                    lab.replace("M, ", "M steps, ").replace("M", "M steps") if "M, " not in lab else lab.replace("M, ", "M steps, "), None, None])
        rows[r["run"]][2 if r["kitchen"] == "normal" else 3] = r["score"]
    rows = [v for v in rows.values() if v[2] is not None and v[3] is not None]
    groups = list(dict.fromkeys(v[0] for v in rows))
    items = []  # (kind, text, normal, swapped): a group header, then its rows
    for g in groups:
        items.append(("head", g, None, None))
        items += [("row", lab, n, s) for gg, lab, n, s in rows if gg == g]
    fig, ax = plt.subplots(figsize=(6.9, 0.35 + 0.125 * len(items)), dpi=300)
    y = np.arange(len(items))[::-1]
    for yi, (kind, _, n, s) in zip(y, items):
        if kind == "row":
            ax.plot([n, s], [yi, yi], color="#d0d0d0", lw=1.0, zorder=1)
            ax.scatter(n, yi, s=11, color=GREY, zorder=3)
            ax.scatter(s, yi, s=11, color=BLUE, zorder=4)
    ax.set_yticks(y); ax.set_yticklabels([t for _, t, _, _ in items], fontsize=5.8)
    ax.set_ylim(-0.6, len(items) - 0.4)
    for lab, (kind, _, _, _) in zip(ax.get_yticklabels(), items):
        if kind == "head":
            lab.set_fontweight("bold"); lab.set_color(INK)
    ax.axvline(0, color="#999999", lw=0.5)
    ax.set_xlim(-250, 800); ax.set_xlabel("score (20 test games)", labelpad=1); ax.grid(axis="x", color=GRID, lw=0.5, zorder=0); clean(ax)
    ax.tick_params(axis="y", length=0)
    ax.scatter([], [], s=11, color=GREY, label="tested in the normal kitchen"); ax.scatter([], [], s=11, color=BLUE, label="tested with the boxes swapped")
    ax.legend(frameon=False, fontsize=6.2, loc="lower left", handletextpad=0.1, borderaxespad=0.1)
    fig.tight_layout(pad=0.15)
    save(fig, "app_swap")


def rush_combined():
    """Sec. 7 figure: (a) linear probes over PPO training for the single teacher-BC pixel run (bottom panel of the old
    fig/rush.pdf, from scope2/experiments/rl_soup_rush), (b) score per seed and (c) the plates recovery test."""
    import re
    RS = os.path.join(HERE, "..", "experiments", "rl_soup_rush")
    KEY = "/workspace/overcook/rl_soup_rush"  # result files are keyed by the GPU-box paths
    pl = json.load(open(os.path.join(RS, "play20_value.json"))); ex = json.load(open(os.path.join(RS, "experts_value.json")))
    pr = json.load(open(os.path.join(RS, "probe_rush.json")))

    def upd(k):
        return int(re.search(r"ppo_u(\d+)", k).group(1)) + (235 if "ppo_cnn8_value2" in k else 0)
    res = by_run(load("results.json")); rec = by_run(load("recovery.json"))
    sw = {(r["run"], r["kitchen"]): r for r in load("swap.json")}
    s3 = lambda base: [base, base + "_s2", base + "_s3"]  # noqa: E731
    fig = plt.figure(figsize=(3.35, 1.95), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.8, 1.15], width_ratios=[1.25, 1.0], hspace=0.75, wspace=0.42)
    a2 = fig.add_subplot(gs[0, :])
    c = fig.add_subplot(gs[1, 0]); d = fig.add_subplot(gs[1, 1])
    best = ex["expert_hold"]["return"]
    # (a) probes over PPO steps, the teacher-BC pixel run
    pk = sorted([k for k in pr if "ppo_u" in k], key=upd)
    PX = [0] + [upd(k) * 6400 / 1e6 for k in pk]
    for attr, lab, col in (("held/f1", "held item", ORANGE), ("counter_obj/f1", "counter item", GREY),
                           ("score", "all state", BLUE)):
        PY = [pr[f"{KEY}/bc_cnn8_value/bc.pt"]["probe"][attr]] + [pr[k]["probe"][attr] for k in pk]
        a2.plot(PX, PY, color=col, lw=1.2, label=lab, zorder=3)
    a2.set_ylim(0.4, 1.06); a2.set_yticks([0.5, 0.75, 1.0]); a2.set_ylabel("probe", labelpad=1)
    a2.set_xlabel("PPO steps (millions)", labelpad=1)
    a2.legend(frameon=False, fontsize=5.6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02), handlelength=1.1,
              columnspacing=0.8, borderaxespad=0.0)
    a2.set_title("(a) linear probe on the policy CNN during PPO (one pixel run)", fontsize=6.5, color=INK, loc="left",
                 pad=1.5)
    a2.grid(axis="y", color=GRID, lw=0.5, zorder=0); clean(a2)
    # (c) score per seed
    groups = [("true state", s3("C_bc_omni_full")), ("224 px", s3("X224_bc_omni_amp")),
              ("64 px", s3("X64_bc_omni_amp")), ("224 px,\nharsher", s3("X224_bc_wrong60") + s3("X224_bc_rand"))]
    y = np.arange(len(groups))[::-1]
    c.axvline(best, color=INK2, lw=0.7, ls="--", zorder=1)
    for yi, (_, runs) in zip(y, groups):
        for j, run in enumerate(runs):
            r = res[run]
            both = (r["onion_served"] or 0) >= 1
            c.scatter(r["score"], yi + (j - (len(runs) - 1) / 2) * (0.34 / max(len(runs) - 1, 1)), s=8,
                      color=BLUE if both else GREY, edgecolors="white", linewidths=0.3, zorder=3)
    c.set_yticks(y); c.set_yticklabels([g for g, _ in groups], fontsize=5.6)
    c.set_ylim(-0.6, len(groups) - 0.4); c.set_xlim(370, 780); c.set_xticks([400, 550, 700])
    c.set_xlabel("score", labelpad=1); c.grid(axis="x", color=GRID, lw=0.5, zorder=0); clean(c)
    c.tick_params(axis="y", length=0)
    c.scatter([], [], s=8, color=BLUE, label="cooks both soups"); c.scatter([], [], s=8, color=GREY, label="tomato soup only")
    c.legend(frameon=False, fontsize=5.4, loc="upper left", handletextpad=0.05, borderaxespad=0.0, labelspacing=0.1)
    c.set_title("(b) final score of each seed", fontsize=6.5, color=INK, loc="left", pad=1.5)
    # (d) plates recovery test, true state 13M

    def mean(rs, k):
        return float(np.mean([r[k] for r in rs]))
    bars = [("no\nrandom\nstarts", [rec["H_cont_A_noomni"]]), ("random\nstarts", [rec["G_cont_C_omni_full"]]),
            ("random\nstarts +\nbox swap", [sw[("SWAP_G_s%d" % k, "normal")] for k in (1, 2, 3)])]
    w = 0.36
    for i, (_, rs) in enumerate(bars):
        for j, (k, colr, lab) in enumerate([("plates_usual_ok", BLUE, "usual ingredient:\nfilled right"),
                                            ("plates_other_spoiled", RED, "other ingredient:\nspoiled")]):
            d.bar(i + (j - 0.5) * w, mean(rs, k), w * 0.9, color=colr, label=lab if i == 0 else None, zorder=3)
    d.set_xticks(range(len(bars))); d.set_xticklabels([g for g, _ in bars], fontsize=5.4)
    d.set_xlim(-0.55, len(bars) - 0.45); d.set_ylim(0, 40); d.set_yticks([0, 10, 20])
    d.set_ylabel("cases (of 20)", labelpad=1); d.grid(axis="y", color=GRID, lw=0.5, zorder=0); clean(d)
    d.tick_params(axis="x", length=0)
    d.legend(frameon=False, fontsize=5.4, loc="upper left", handlelength=0.8, handletextpad=0.3, borderaxespad=0.0,
             labelspacing=0.1)
    d.set_title("(c) stuck holding plates", fontsize=6.5, color=INK, loc="left", pad=1.5)
    fig.subplots_adjust(left=0.155, right=0.99, top=0.94, bottom=0.215)
    pos = c.get_position(); c.set_position([pos.x0, pos.y0 - 0.03, pos.width, pos.height])
    pos = d.get_position(); d.set_position([pos.x0, pos.y0 - 0.03, pos.width, pos.height])
    save(fig, "rush_combined")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["rush_combined", "probe_score", "swap"]
    for t in todo:
        {"probe_score": probe_score, "swap": swap_scores, "rush_combined": rush_combined}[t]()
