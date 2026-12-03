"""Figure + table for the grid-unaware (box-free) section of the report."""
import json, csv
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
R = "/workspace/overcook/results3d"; OUT = "/workspace/overcook/report"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
ENC = [("raw8", "Raw pixels", "raw_8_frozen_mlp_timer"), ("cnn8", "CNN (scratch)", "cnn8_last_finetune_linear_timer"),
       ("dino3", "DINOv3-B blk3", "dinov3_vitb16_3_frozen_mlp_timer")]
F, W = "probe3d_224", "probe3d_224_follow"
bf = {f"{e}_{c}": json.load(open(f"{R}/boxfree/{e}_{c}/results.json")) for e, _, _ in ENC for c in ("fixed", "follow")}
box = {(r["run"], r["eval_data"], r["split"]): float(r["score"]) for r in csv.DictReader(open(f"{R}/s224/eval3d.csv"))}
s = lambda n, d, sp="test": bf[n][f"{d}/{sp}"]["score"]
pl = lambda n, d, sp="test": bf[n][f"{d}/{sp}"]["player_loc/acc"]

plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2})
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
panels = [("Trained on fixed camera", [("fixed (as trained)", "#257de0", lambda e, b: s(f"{e}_fixed", F)),
                                       ("follow, no boxes", "#f47230", lambda e, b: s(f"{e}_fixed", W)),
                                       ("follow, with tile boxes", "#9aa5b1", lambda e, b: box[(b, W, "test")])]),
          ("Trained on follow camera", [("follow (as trained)", "#00b894", lambda e, b: s(f"{e}_follow", W)),
                                        ("fixed, no boxes", "#6a4ce2", lambda e, b: s(f"{e}_follow", F))])]
for ax, (title, bars) in zip(axs, panels):
    x = np.arange(len(ENC)); w = 0.8 / len(bars)
    for k, (lab, col, fn) in enumerate(bars):
        v = [fn(e, b) for e, _, b in ENC]; xs = x + (k - (len(bars) - 1) / 2) * w
        ax.bar(xs, v, w - 0.03, color=col, label=lab)
        for xi, vi in zip(xs, v):
            ax.text(xi, vi + 0.015, f"{vi:.2f}", ha="center", fontsize=6.3, color=TEXT2)
    ax.set_xticks(x, [n for _, n, _ in ENC]); ax.set_title(title, fontsize=8.5, color=TEXT)
    ax.set_ylim(0, 1.08); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=len(bars))
axs[0].set_ylabel("state score (seen layouts)")
fig.tight_layout(); fig.savefig(f"{OUT}/figs_v2/boxfree.pdf"); fig.savefig(f"{OUT}/figs_v2/boxfree.png", dpi=200)

rows = []
for e, name, b in ENC:
    c = lambda n, d, sp="test": f"{s(n, d, sp):.3f} ({pl(n, d, sp):.2f})"
    rows.append(f"{name} & {c(e+'_fixed', F)} & {c(e+'_fixed', W)} & {box[(b, W, 'test')]:.3f} & "
                f"{c(e+'_follow', W)} & {c(e+'_follow', F)} & {s(e+'_fixed', F, 'test_layout'):.3f} & {s(e+'_follow', W, 'test_layout'):.3f} \\\\")
tab = r"""\begin{tabular}{lccc|cc|cc}
\toprule
 & \multicolumn{3}{c|}{trained on fixed camera} & \multicolumn{2}{c|}{trained on follow camera} & \multicolumn{2}{c}{unseen layouts} \\
Encoder & fixed & follow & follow, boxes & follow & fixed & fix$\to$fix & fol$\to$fol \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
open(f"{OUT}/tables_v2/boxfree.tex", "w").write(tab); print(tab)
