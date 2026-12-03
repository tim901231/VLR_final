"""Figures for the next-frame / reconstruction experiment."""
import json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
R = "/workspace/overcook/results3d/nextframe"; OUT = "/workspace/overcook/report/figs_v2"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
ACT = ["N", "S", "E", "W", "stay", "interact"]
ex = {e: np.load(f"{R}/{e}/examples.npz") for e in ("cnn_procgen", "raw8", "dino3", "cnn_rand")}
E = ex["cnn_procgen"]; rows = [1, 4, 7]  # one chef move, one held change, one pot change (examples are 3 of each, in that order after sort?)
# examples are sorted by frame index, so recover each frame's type from labels
import sys; sys.path.insert(0, "."); from render_dataset import CH
Lt = np.load("/workspace/overcook/data/probe3d_224/labels.npy", mmap_mode="r"); Ln = np.load("/workspace/overcook/data/probe3d_224/labels_next.npy", mmap_mode="r")
def kind(i):
    c = lambda k: bool(((Ln[i, CH[k]] != Lt[i, CH[k]]) & (Ln[i, CH[k]] >= 0) & (Lt[i, CH[k]] >= 0)).any())
    return "pot" if (c("pot_n") or c("pot_status")) else "held" if c("held") else "move"
kinds = [kind(i) for i in E["idx"]]
rows = [kinds.index("move"), kinds.index("held"), kinds.index("pot")]
cols = [("frame t (real)", E["x_t"]), ("frame t+1 (real)", E["x_next"]), ("CNN: reconstructed t+1", E["recon_next"]),
        ("CNN: predicted t+1", E["pred_act"]), ("CNN: predicted, no action", E["pred_noact"]),
        ("raw pixels: predicted", ex["raw8"]["pred_act"]), ("DINOv3 blk3: predicted", ex["dino3"]["pred_act"]),
        ("random CNN: predicted", ex["cnn_rand"]["pred_act"])]
fig, axs = plt.subplots(len(rows), len(cols), figsize=(2.0 * len(cols), 2.15 * len(rows)))
for r, i in enumerate(rows):
    a = E["act"][i]
    for c, (title, arr) in enumerate(cols):
        ax = axs[r, c]; ax.imshow(arr[i]); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
        if r == 0: ax.set_title(title, fontsize=8, color=TEXT)
    axs[r, 0].set_ylabel(f"{kinds[i]}\nchef0 {ACT[a[0]]}, chef1 {ACT[a[1]]}", fontsize=8, color=TEXT)
fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/nextframe_examples.png", dpi=130); fig.savefig(f"{OUT}/nextframe_examples.pdf")

# zoomed crops around the change (where t and t+1 differ most)
fig, axs = plt.subplots(len(rows), len(cols), figsize=(1.6 * len(cols), 1.7 * len(rows)))
for r, i in enumerate(rows):
    d = np.abs(E["x_next"][i].astype(int) - E["x_t"][i].astype(int)).max(-1) > 20
    ys, xs = np.where(d); cy, cx = (int(np.median(ys)), int(np.median(xs))) if len(ys) else (112, 112)
    y0, x0 = np.clip(cy - 40, 0, 144), np.clip(cx - 40, 0, 144)
    for c, (title, arr) in enumerate(cols):
        ax = axs[r, c]; ax.imshow(arr[i][y0:y0 + 80, x0:x0 + 80]); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
        if r == 0: ax.set_title(title.replace(": ", ":\n"), fontsize=7, color=TEXT)
    a = E["act"][i]; axs[r, 0].set_ylabel(f"{kinds[i]}\n{ACT[a[0]]} / {ACT[a[1]]}", fontsize=7, color=TEXT)
fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/nextframe_zoom.png", dpi=150); fig.savefig(f"{OUT}/nextframe_zoom.pdf")

# summary bars: changed-tile accuracy of the next-state readout
res = {e: json.load(open(f"{R}/{e}/results.json")) for e in ("state", "cnn_procgen", "dino3", "raw8", "cnn_rand")}
names = [("state", "true state\n(reference)"), ("cnn_procgen", "CNN\n(procgen)"), ("dino3", "DINOv3\nblk3"), ("raw8", "raw\npixels"), ("cnn_rand", "random\nCNN")]
bars = [("copy frame t", "#9aa5b1", "copy"), ("predicted, no action", "#f2a600", "pred_noact"),
        ("predicted, shuffled actions", "#ee7fac", "pred_act_shuffled"), ("predicted, with actions", "#257de0", "pred_act"),
        ("real latent of t+1 (ceiling)", "#00b894", "real_next")]
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.7), sharey=True)
for ax, sp, title in zip(axs, ("test", "test_layout"), ("Seen kitchens", "Unseen kitchens")):
    x = np.arange(len(names)); w = 0.16
    for k, (lab, col, key) in enumerate(bars):
        v = [res[e][sp].get(key, {}).get("chg/micro", np.nan) for e, _ in names]
        ax.bar(x + (k - 2) * w, v, w - 0.02, color=col, label=lab)
    ax.set_xticks(x, [n for _, n in names], fontsize=7); ax.set_title(title, fontsize=8.5, color=TEXT)
    ax.set_ylim(0, 1.02); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("accuracy on tiles that change")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=6.5, frameon=False, ncol=5, loc="lower center")
fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.25, wspace=0.08); fig.savefig(f"{OUT}/nextframe_bars.png", dpi=200); fig.savefig(f"{OUT}/nextframe_bars.pdf")
print("kinds", kinds, "rows", rows)

# ------------------------------------------------------------------ tables
T = "/workspace/overcook/report/tables_v2"
f3 = lambda v: "--" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"
g = lambda e, sp, key, m="chg/micro": res[e][sp].get(key, {}).get(m) if key in res[e][sp] else None
rows = []
for sp, title in (("test", "Seen kitchens"), ("test_layout", "Unseen kitchens")):
    rows.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{title}}}}} \\\\")
    for e, n in names:
        n = n.replace("\n", " ")
        best = g(e, sp, "pred_act")
        mv = g(e, sp, "pred_act", "move_frames/both_chefs_correct")
        rows.append(f"{n} & {f3(g(e, sp, 'copy'))} & {f3(g(e, sp, 'pred_noact'))} & {f3(g(e, sp, 'pred_act_shuffled'))} & "
                    f"\\textbf{{{f3(best)}}} & {f3(g(e, sp, 'real_next'))} & {mv * 100:.1f}\\% \\\\")
    rows.append("\\midrule")
rows = rows[:-1]
open(f"{T}/nf_main.tex", "w").write("""\\begin{tabular}{lcccccc}
\\toprule
Latent & copy $t$ & pred.\\ no action & pred.\\ shuffled & \\textbf{pred.\\ with action} & real $t{+}1$ (ceiling) & chef moves \\\\
\\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

labs = ["player", "orient", "held", "counter_obj", "pot_n", "pot_tomato", "pot_status", "cook_prog"]
hdr = ["chef tile", "facing", "held", "counter", "pot \\#", "pot tom.", "pot status", "cook prog."]
cfg = [("state", "pred_act", "True state $\\to$ predicted"), ("cnn_procgen", "real_next", "CNN, real $t{+}1$ latent"),
       ("cnn_procgen", "pred_act", "CNN, predicted"), ("dino3", "real_next", "DINOv3 blk3, real $t{+}1$"),
       ("dino3", "pred_act", "DINOv3 blk3, predicted"), ("raw8", "pred_act", "Raw pixels, predicted")]
r2 = []
for sp, title in (("test", "Seen kitchens"), ("test_layout", "Unseen kitchens")):
    r2.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{title}}}}} \\\\")
    ns = [res["state"][sp]["pred_act"][f"chg_n/{l}"] for l in labs]
    r2.append("\\# changed tiles & " + " & ".join(str(n) for n in ns) + " \\\\")
    for e, k, n in cfg:
        r2.append(n + " & " + " & ".join(f"{res[e][sp][k]['chg/' + l]:.2f}" for l in labs) + " \\\\")
    r2.append("\\midrule")
open(f"{T}/nf_labels.tex", "w").write("\\begin{tabular}{l" + "c" * 8 + "}\n\\toprule\n & " + " & ".join(hdr) +
                                      " \\\\\n\\midrule\n" + "\n".join(r2[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")

r3 = []
for e, n in names[1:]:
    p = lambda sp, k: res[e][sp]["psnr"][k]
    j = lambda sp, k: res[e][sp][k]["chg/micro"]
    r3.append(f"{n.replace(chr(10), ' ')} & {p('test', 'recon_t/all'):.1f} & {p('test_layout', 'recon_t/all'):.1f} & "
              f"{res[e]['test']['real_next']['score']:.3f} & {p('test', 'pred_act/changed'):.1f} & {p('test', 'pred_noact/changed'):.1f} & "
              f"{p('test_layout', 'pred_act/changed'):.1f} & {j('test', 'judge/recon_next'):.2f} & {j('test', 'judge/pred_act'):.2f} & "
              f"{j('test_layout', 'judge/pred_act'):.2f} \\\\")
c = res["cnn_procgen"]
r3.append(f"\\midrule\nCopy frame $t$ (pixels) & -- & -- & -- & {c['test']['psnr']['copy_pixels/changed']:.1f} & -- & "
          f"{c['test_layout']['psnr']['copy_pixels/changed']:.1f} & -- & {c['test']['judge/copy_pixels']['chg/micro']:.2f} & "
          f"{c['test_layout']['judge/copy_pixels']['chg/micro']:.2f} \\\\")
open(f"{T}/nf_pixels.tex", "w").write("""\\begin{tabular}{lccc|ccc|ccc}
\\toprule
 & \\multicolumn{3}{c|}{reconstruction} & \\multicolumn{3}{c|}{predicted frame, PSNR on changed px} & \\multicolumn{3}{c}{judge, changed tiles} \\\\
Latent & PSNR seen & PSNR unseen & readout score & action & no action & unseen & recon.\\ $t{+}1$ & pred.\\ seen & pred.\\ unseen \\\\
\\midrule
""" + "\n".join(r3) + "\n\\bottomrule\n\\end{tabular}\n")
print(open(f"{T}/nf_main.tex").read())
