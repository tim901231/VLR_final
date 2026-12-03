"""Build figures (PDF) + LaTeX tables for the state-probing report from results/*/results.json.

Usage: python make_report_assets.py [--results DIR] [--data DIR] [--out DIR]
Writes  OUT/figs/*.pdf, OUT/tables/*.tex, OUT/numbers.json
Missing runs are skipped (cells shown as --).
"""
import argparse, glob, json, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="/workspace/overcook/results")
ap.add_argument("--data", default="/workspace/overcook/data/probe_v1")
ap.add_argument("--out", default="/workspace/overcook/report")
A = ap.parse_args()
FIG, TAB = os.path.join(A.out, "figs"), os.path.join(A.out, "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)

# ---------------------------------------------------------------- style (reference palette, light mode)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({
    "font.family": "serif", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "lines.linewidth": 2, "lines.markersize": 5,
})
# fixed colour per model family (colour follows entity in every figure)
MODEL_COLOR = {"DINOv3-B (block 3)": SERIES[5], "DINOv3-S": SERIES[0], "DINOv3-B": SERIES[6], "ResNet18-L4": SERIES[1], "ResNet18-L3": SERIES[3],
               "ResNet18-rand": SERIES[4], "CNN": SERIES[2]}
SPLIT_COLOR = {"test": SERIES[0], "test_layout": SERIES[1]}
TARGETS = ["player_loc/acc", "orient/f1", "held/f1", "counter_obj/f1", "pot_n/f1", "pot_tomato/f1",
           "pot_status/f1", "cook_prog/f1"]
TNAME = {"player_loc/acc": "Player pos.", "orient/f1": "Orient.", "held/f1": "Held obj.",
         "counter_obj/f1": "Counter obj.", "pot_n/f1": "Pot #ingr.", "pot_tomato/f1": "Pot #tomato",
         "pot_status/f1": "Pot status", "cook_prog/f1": "Cook prog."}


# ---------------------------------------------------------------- load
rows = []
for f in glob.glob(os.path.join(A.results, "*", "results.json")):
    r = json.load(open(f)); a = r["args"]; run = os.path.basename(os.path.dirname(f))
    cfg = re.sub(r"_s\d+$", "", run)
    for sp in ["test", "test_layout"]:
        d = dict(run=run, cfg=cfg, seed=a.get("seed", 0), encoder=a["encoder"], layer=a["layer"] or "last",
                 mode=a["mode"], head=a["head"], timer=a["timer"], frac=a.get("train_frac", 1.0),
                 up=a.get("upsample", 1), enc_lr=a.get("enc_lr"), split=sp)
        d.update({k: v for k, v in r[sp].items()})
        rows.append(d)
R = pd.DataFrame(rows)
METRICS = ["score", "state_exact", "state_exact_dec"] + TARGETS
G = R.groupby(["cfg", "split"])
MEAN = G[[m for m in METRICS if m in R]].mean()
STD = G[[m for m in METRICS if m in R]].std()
NSEED = G.size()
print(f"{R.run.nunique()} runs, {R.cfg.nunique()} configs")


def get(cfg, split, m, std=False):
    try:
        v = (STD if std else MEAN).loc[(cfg, split), m]
        return None if pd.isna(v) else float(v)
    except KeyError:
        return None


def cell(cfg, split, m, bold=False, pct=False):
    v = get(cfg, split, m)
    if v is None:
        return "--"
    s = get(cfg, split, m, std=True)
    k = 100 if pct else 1
    txt = f"{v*k:.1f}" if pct else f"{v:.3f}"
    if bold:
        txt = r"\textbf{" + txt + "}"
    if s is not None and NSEED.get((cfg, split), 1) > 1:
        txt += r"{\scriptsize$\pm$" + (f"{s*k:.1f}" if pct else f"{s:.3f}") + "}"
    return txt


# config names (seed-0 run directory names)
def C(enc, layer="last", mode="frozen", head="linear", timer=True, frac=1.0, up=1):
    e = enc + (f"_up{up}" if up > 1 else "")
    return "_".join([e, layer, mode, head, "timer" if timer else "notimer"] + ([f"frac{frac}"] if frac < 1 else []))


# best LR variant for pretrained ResNet18 fine-tuning (selected on val score)
rn_ft = [c for c in R.cfg.unique() if c.startswith("resnet18_last_finetune_linear_timer")]
def val_score(cfg):
    f = os.path.join(A.results, cfg, "results.json")
    return json.load(open(f))["best_val_score"] if os.path.exists(f) else -1
# use backbone LR 1e-3 = identical hyper-parameters to the from-scratch ResNet18 (ties with 3e-4 on val score)
RN_FT = "resnet18_last_finetune_linear_timer_enclr1e-3"

FROZEN = [("DINOv3-S", "dinov3_vits16", "last"), ("DINOv3-B", "dinov3_vitb16", "last"),
          ("DINOv3-B (block 3)", "dinov3_vitb16", "3"),
          ("ResNet18-L4", "resnet18", "last"), ("ResNet18-L3", "resnet18", "layer3"),
          ("ResNet18-rand", "resnet18_rand", "last")]
E2E = [("CNN (scratch)", C("cnn", mode="finetune"), "CNN"),
       ("ResNet18 (scratch)", C("resnet18_rand", mode="finetune"), "ResNet18-rand"),
       ("ResNet18 (ImageNet, FT)", RN_FT, "ResNet18-L4"),
       ("DINOv3-S (FT)", C("dinov3_vits16", mode="finetune"), "DINOv3-S"),
       ("DINOv3-B (FT)", C("dinov3_vitb16", mode="finetune"), "DINOv3-B")]
numbers = {"rn_ft_cfg": RN_FT}

# ---------------------------------------------------------------- Table: main results
lines = [r"\begin{tabular}{llcccc}", r"\toprule",
         r" & & \multicolumn{2}{c}{Seen layouts (\texttt{test})} & \multicolumn{2}{c}{Held-out layouts (\texttt{test\_layout})}\\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
         r"Encoder & Probe & Score & Exact (\%) & Score & Exact (\%)\\", r"\midrule"]
all_cfgs = []
for head in ["linear", "mlp", "conv3"]:
    for name, enc, layer in FROZEN:
        cfg = C(enc, layer, "frozen", head)
        if get(cfg, "test", "score") is None:
            continue
        all_cfgs.append(cfg)
        lines.append(f"{name} (frozen) & {head} & {cell(cfg,'test','score')} & {cell(cfg,'test','state_exact_dec',pct=True)}"
                     f" & {cell(cfg,'test_layout','score')} & {cell(cfg,'test_layout','state_exact_dec',pct=True)}\\\\")
    lines.append(r"\midrule")
for name, cfg, _ in E2E:
    if get(cfg, "test", "score") is None:
        continue
    all_cfgs.append(cfg)
    lines.append(f"{name} & end-to-end & {cell(cfg,'test','score')} & {cell(cfg,'test','state_exact_dec',pct=True)}"
                 f" & {cell(cfg,'test_layout','score')} & {cell(cfg,'test_layout','state_exact_dec',pct=True)}\\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "main.tex"), "w").write("\n".join(lines))

# ---------------------------------------------------------------- Table: per-target on held-out layouts
sel = [(f"{n} lin.", C(e, l, "frozen", "linear")) for n, e, l in FROZEN] + \
      [(f"{n} MLP", C(e, l, "frozen", "mlp")) for n, e, l in FROZEN] + [(n, c) for n, c, _ in E2E]
sel = [(n, c) for n, c in sel if get(c, "test_layout", "score") is not None]
lines = [r"\begin{tabular}{l" + "c" * len(TARGETS) + "}", r"\toprule",
         "Model & " + " & ".join(TNAME[t] for t in TARGETS) + r"\\", r"\midrule"]
best = {t: max(get(c, "test_layout", t) or 0 for _, c in sel) for t in TARGETS}
for i, (n, c) in enumerate(sel):
    if i in (len(FROZEN), 2 * len(FROZEN)):
        lines.append(r"\midrule")
    lines.append(n + " & " + " & ".join(cell(c, "test_layout", t, bold=abs((get(c, "test_layout", t) or -1) - best[t]) < 5e-4)
                                        for t in TARGETS) + r"\\")
lines += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "per_target.tex"), "w").write("\n".join(lines))

# ---------------------------------------------------------------- Table: per held-out layout
pl_models = [("DINOv3-S lin.", C("dinov3_vits16")), ("DINOv3-B MLP", C("dinov3_vitb16", head="mlp")),
             ("DINOv3-B blk3 MLP", C("dinov3_vitb16", "3", head="mlp")),
             ("ResNet18-L3 MLP", C("resnet18", "layer3", head="mlp")), ("CNN (scratch)", C("cnn", mode="finetune")),
             ("ResNet18 (ImageNet, FT)", RN_FT), ("DINOv3-S (FT)", C("dinov3_vits16", mode="finetune"))]
layouts = ["coordination_ring", "counter_circuit", "you_shall_not_pass"]
lines = [r"\begin{tabular}{l" + "cc" * len(layouts) + "}", r"\toprule",
         " & " + " & ".join(r"\multicolumn{2}{c}{\texttt{" + L.replace("_", r"\_") + "}}" for L in layouts) + r"\\",
         "".join(rf"\cmidrule(lr){{{2+2*i}-{3+2*i}}}" for i in range(len(layouts))),
         "Model & " + " & ".join(["Score & Exact (\\%)"] * len(layouts)) + r"\\", r"\midrule"]
for n, c in pl_models:
    f = os.path.join(A.results, c, "results.json")
    if not os.path.exists(f):
        continue
    pl = json.load(open(f))["test_layout_per_layout"]
    cells = []
    for L in layouts:
        d = pl.get(L, {})
        cells += [f"{d['score']:.3f}" if "score" in d else "--",
                  f"{100*d['state_exact_dec']:.1f}" if "state_exact_dec" in d else "--"]
    lines.append(n + " & " + " & ".join(cells) + r"\\")
lines += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "per_layout.tex"), "w").write("\n".join(lines))

# ---------------------------------------------------------------- Table: ablations (layer / upsample / timer)
def abl_row(name, cfg):
    return (f"{name} & {cell(cfg,'test','score')} & {cell(cfg,'test_layout','score')} & "
            f"{cell(cfg,'test_layout','state_exact_dec',pct=True)} & {cell(cfg,'test_layout','pot_status/f1')} & "
            f"{cell(cfg,'test_layout','cook_prog/f1')}\\\\")
lines = [r"\begin{tabular}{lccccc}", r"\toprule",
         r"Setting & Score (seen) & Score (held-out) & Exact \% (held-out) & Pot status & Cook prog.\\", r"\midrule",
         r"\multicolumn{6}{l}{\emph{DINOv3-B probing depth (frozen, MLP probe)}}\\"] + \
        [abl_row(f"block {l}", C("dinov3_vitb16", str(l), head="mlp")) for l in [3, 6, 9, 12]] + \
        [abl_row("block 12 + final LayerNorm (default output)", C("dinov3_vitb16", head="mlp")), r"\midrule",
         r"\multicolumn{6}{l}{\emph{ResNet18 (ImageNet) probing depth (frozen, MLP probe)}}\\",
         abl_row("layer3 (stride 16)", C("resnet18", "layer3", head="mlp")),
         abl_row("layer4 (stride 32)", C("resnet18", head="mlp")), r"\midrule",
         r"\multicolumn{6}{l}{\emph{Input resolution (frozen, MLP probe): 2$\times$2 vs.\ 4$\times$4 patches per tile}}\\"]
for n, e in [("DINOv3-S", "dinov3_vits16"), ("DINOv3-B", "dinov3_vitb16")]:
    lines.append(abl_row(f"{n}, 1$\\times$ input", C(e, head="mlp")))
    lines.append(abl_row(f"{n}, 2$\\times$ upsampled input", C(e, head="mlp", up=2)))
lines += [r"\midrule", r"\multicolumn{6}{l}{\emph{Cooking-timer text removed from frames}}\\"]
for n, c_on, c_off in [("DINOv3-B MLP (frozen)", C("dinov3_vitb16", head="mlp"), C("dinov3_vitb16", head="mlp", timer=False)),
                       ("ResNet18-L3 MLP (frozen)", C("resnet18", "layer3", head="mlp"), C("resnet18", "layer3", head="mlp", timer=False)),
                       ("CNN (scratch)", C("cnn", mode="finetune"), C("cnn", mode="finetune", timer=False)),
                       ("ResNet18 (ImageNet, FT)", RN_FT, "resnet18_last_finetune_linear_notimer_enclr1e-3"),
                       ("DINOv3-B block 3 MLP (frozen)", C("dinov3_vitb16", "3", head="mlp"), C("dinov3_vitb16", "3", head="mlp", timer=False))]:
    lines.append(abl_row(n + ", timer", c_on))
    lines.append(abl_row(n + ", no timer", c_off))
lines += [r"\midrule", r"\multicolumn{6}{l}{\emph{ResNet18 (ImageNet) fine-tuning: backbone learning rate}}\\"]
for lr, c in [("2e-5", "resnet18_last_finetune_linear_timer"), ("3e-4", "resnet18_last_finetune_linear_timer_enclr3e-4"),
              ("1e-3 (used in main table)", "resnet18_last_finetune_linear_timer_enclr1e-3")]:
    lines.append(abl_row("backbone LR " + lr, c))
lines += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "ablations.tex"), "w").write("\n".join(lines))


# ---------------------------------------------------------------- Fig: main bar chart (seen vs held-out)
def bars(groups, fname, title):
    """groups: list of (group_title, [(label, cfg), ...]); horizontal grouped bars, seen vs held-out."""
    groups = [(g, [(n, c) for n, c in ms if get(c, "test", "score") is not None]) for g, ms in groups]
    groups = [(g, ms) for g, ms in groups if ms]
    if not groups:
        return
    ylab, ypos, y, seps, gtitles = [], [], 0, [], []
    for g, ms in groups:
        gtitles.append((y, g)); y += 0.9
        for n, c in ms:
            ylab.append((n, c)); ypos.append(y); y += 1
        seps.append(y - 0.3); y += 0.4
    fig, ax = plt.subplots(figsize=(6.4, 0.26 * y + 0.6))
    h = 0.4
    for j, (sp, lab) in enumerate([("test", "Seen layouts (test)"), ("test_layout", "Held-out layouts (test_layout)")]):
        v = np.array([get(c, sp, "score") for _, c in ylab]); e = [get(c, sp, "score", std=True) or 0 for _, c in ylab]
        yy = np.array(ypos) + (j - 0.5) * h
        ax.barh(yy, v - 0.5, h - 0.04, left=0.5, color=SPLIT_COLOR[sp], label=lab, xerr=e,
                error_kw=dict(lw=0.7, capsize=1.2, ecolor=TEXT2))
        for yi, vi in zip(yy, v):
            ax.text(vi + 0.004, yi, f"{vi:.3f}", va="center", fontsize=6, color=TEXT)
    for yt, g in gtitles:
        ax.text(0.5, yt + 0.25, g, fontsize=7.5, fontweight="bold", va="center", color=TEXT)
    ax.set_yticks(ypos); ax.set_yticklabels([n for n, _ in ylab], fontsize=7.2); ax.invert_yaxis()
    ax.set_xlim(0.5, 1.045); ax.set_xlabel("State score (mean of 8 target metrics)"); ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=7.2)
    fig.savefig(os.path.join(FIG, fname)); plt.close(fig)

bars([("Frozen encoder + linear probe", [(n, C(e, l)) for n, e, l in FROZEN]),
      ("Frozen encoder + MLP probe", [(n, C(e, l, head="mlp")) for n, e, l in FROZEN]),
      ("End-to-end training", [(n, c) for n, c, _ in E2E])], "main_bars.pdf", "")

# ---------------------------------------------------------------- Fig: per-target heatmap (held-out)
if sel:
    M = np.array([[get(c, "test_layout", t) if get(c, "test_layout", t) is not None else np.nan for t in TARGETS] for _, c in sel])
    fig, ax = plt.subplots(figsize=(6.4, 0.26 * len(sel) + 0.9))
    im = ax.imshow(M, cmap="Blues", vmin=0.3, vmax=1.0, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=6.3,
                        color="white" if M[i, j] > 0.8 else TEXT)
    ax.set_xticks(range(len(TARGETS))); ax.set_xticklabels([TNAME[t] for t in TARGETS], rotation=30, ha="right")
    ax.set_yticks(range(len(sel))); ax.set_yticklabels([n for n, _ in sel], fontsize=7)
    ax.grid(False)
    for s in [len(FROZEN) - 0.5, 2 * len(FROZEN) - 0.5]:
        ax.axhline(s, color="white", lw=2)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.ax.tick_params(labelsize=6.5); cb.outline.set_visible(False)
    ax.set_title("Per-target F1 / accuracy on held-out layouts", loc="left")
    fig.savefig(os.path.join(FIG, "per_target_heatmap.pdf")); plt.close(fig)

# ---------------------------------------------------------------- Fig: DINOv3-B layer-wise
layers = [3, 6, 9, 12]
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.2), sharey=True)
have_layer = False
for ax, sp, ttl in zip(axs, ["test", "test_layout"], ["Seen layouts", "Held-out layouts"]):
    for k, (head, mk) in enumerate([("linear", "o"), ("mlp", "s")]):
        xs, ys = [], []
        for l in layers:
            v = get(C("dinov3_vitb16", str(l), head=head), sp, "score")
            if v is not None:
                xs.append(l); ys.append(v)
        v = get(C("dinov3_vitb16", head=head), sp, "score")
        if v is not None:
            xs.append(14.5); ys.append(v)
        if xs:
            have_layer = True
            col = SERIES[6] if head == "mlp" else SERIES[0]
            ax.plot(xs, ys, marker=mk, color=col, label=f"{head} probe")
    ax.set_xticks(layers + [14.5]); ax.set_xticklabels([str(l) for l in layers] + ["12+LN\n(output)"])
    ax.set_xlabel("DINOv3-B block"); ax.set_title(ttl, loc="left"); ax.set_xlim(2, 15.5)
axs[0].set_ylabel("State score")
h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2, fontsize=7.5)
if have_layer:
    fig.savefig(os.path.join(FIG, "dinov3_layers.pdf"))
plt.close(fig)

# ---------------------------------------------------------------- Fig: timer ablation
tm = [("DINOv3-B\nfinal\n(frozen)", C("dinov3_vitb16", head="mlp"), C("dinov3_vitb16", head="mlp", timer=False)),
      ("RN18-L3\n\n(frozen)", C("resnet18", "layer3", head="mlp"), C("resnet18", "layer3", head="mlp", timer=False)),
      ("CNN\n(scratch)\n", C("cnn", mode="finetune"), C("cnn", mode="finetune", timer=False)),
      ("RN18\nImageNet\n(FT)", RN_FT, "resnet18_last_finetune_linear_notimer_enclr1e-3"),
      ("DINOv3-B\nblock 3\n(frozen)", C("dinov3_vitb16", "3", head="mlp"), C("dinov3_vitb16", "3", head="mlp", timer=False))]
tm = [t for t in tm if get(t[2], "test_layout", "score") is not None]
if tm:
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    for ax, t in zip(axs, ["pot_status/f1", "cook_prog/f1"]):
        x = np.arange(len(tm)); w = 0.38
        for j, (lab, col, idx) in enumerate([("timer shown", SERIES[0], 1), ("timer removed", SERIES[1], 2)]):
            v = [get(r[idx], "test_layout", t) for r in tm]
            ax.bar(x + (j - .5) * w, v, w - 0.03, color=col, label=lab)
            for xi, vi in zip(x + (j - .5) * w, v):
                ax.text(xi, vi + 0.01, f"{vi:.2f}", ha="center", va="bottom", fontsize=6)
        ax.set_xticks(x); ax.set_xticklabels([r[0] for r in tm], fontsize=6.2)
        ax.set_title(TNAME[t] + " F1 (held-out)", loc="left"); ax.grid(axis="x", visible=False); ax.set_ylim(0, 1.08)
    h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2, fontsize=7.5)
    fig.savefig(os.path.join(FIG, "timer_ablation.pdf")); plt.close(fig)

# ---------------------------------------------------------------- Fig: data efficiency
fr = [0.05, 0.1, 0.25, 0.5, 1.0]
de = [("DINOv3-B block 3 MLP (frozen)", "DINOv3-B (block 3)", lambda f: C("dinov3_vitb16", "3", head="mlp", frac=f)),
      ("DINOv3-B MLP (frozen)", "DINOv3-B", lambda f: C("dinov3_vitb16", head="mlp", frac=f)),
      ("ResNet18-L3 MLP (frozen)", "ResNet18-L3", lambda f: C("resnet18", "layer3", head="mlp", frac=f)),
      ("CNN (scratch)", "CNN", lambda f: C("cnn", mode="finetune", frac=f))]
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.3), sharey=True)
have_de = False
for ax, sp, ttl in zip(axs, ["test", "test_layout"], ["Seen layouts", "Held-out layouts"]):
    for n, key, fn in de:
        pts = [(f, get(fn(f), sp, "score")) for f in fr]
        pts = [(f, v) for f, v in pts if v is not None]
        if len(pts) < 2:
            continue
        have_de = True
        ax.plot(*zip(*pts), marker="o", color=MODEL_COLOR[key], label=n)
    ax.set_xscale("log"); ax.set_xticks(fr); ax.set_xticklabels(["5%", "10%", "25%", "50%", "100%"])
    ax.set_xlabel("Fraction of training trials"); ax.set_title(ttl, loc="left")
axs[0].set_ylabel("State score")
h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2, fontsize=7.2)
if have_de:
    fig.savefig(os.path.join(FIG, "data_efficiency.pdf"))
plt.close(fig)

# ---------------------------------------------------------------- Fig: dataset examples
spec = json.load(open(os.path.join(A.data, "spec.json"))); T = spec["tile"]; L = spec["labels"]; ch = list(L)
meta = pd.read_parquet(os.path.join(A.data, "meta.parquet"), columns=["layout", "split", "timestep"])
Y = np.load(os.path.join(A.data, "labels.npy"), mmap_mode="r")
It = np.load(os.path.join(A.data, "imgs_timer.npy"), mmap_mode="r")
In = np.load(os.path.join(A.data, "imgs_notimer.npy"), mmap_mode="r")
show = ["cramped_room", "asymmetric_advantages_tomato", "marshmallow_experiment", "counter_circuit"]
fig, axs = plt.subplots(len(show), 2, figsize=(7.0, 1.35 * len(show)),
                        gridspec_kw=dict(wspace=0.04, hspace=0.12))
for r, lay in enumerate(show):
    cand = np.where((meta.layout.values == lay))[0]
    cooking = cand[(np.asarray(Y[cand, ch.index("pot_status")]) == 2).any((1, 2))]
    i = cooking[len(cooking) // 2] if len(cooking) else cand[len(cand) // 2]
    h = (np.asarray(Y[i, 0]) >= 0).any(1).sum() * T; w = (np.asarray(Y[i, 0]) >= 0).any(0).sum() * T
    for c, (img, lab) in enumerate([(It, "with timer"), (In, "timer removed")]):
        ax = axs[r, c]; ax.imshow(img[i][:h, :w], extent=(0, w, h, 0)); ax.set_xlim(0, 13 * T); ax.set_ylim(5 * T, 0); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        split = meta.split.values[i]
        if r == 0:
            ax.set_title(lab, fontsize=8)
        if c == 0:
            ax.set_ylabel(lay.replace("_", " ").replace("asymmetric advantages", "asym. adv.") + "\n" +
                          ("(held-out)" if split == "test_layout" else "(train layouts)"), fontsize=6.8, rotation=0,
                          ha="right", va="center", labelpad=4)
fig.savefig(os.path.join(FIG, "dataset_examples.pdf"), dpi=200); plt.close(fig)

# ---------------------------------------------------------------- Fig: confusion (pot status + cook prog), frozen vs FT
def confusion(cfg, t):
    f = os.path.join(A.results, cfg, "pred_test_layout.npz")
    if not os.path.exists(f):
        return None
    P = np.load(f); k = ch.index(t); g = np.asarray(Y[P["idx"], k]).ravel(); p = P["pred"][:, k].ravel(); v = g >= 0
    n = len(L[t]); cm = np.zeros((n, n)); np.add.at(cm, (g[v], p[v]), 1)
    return cm / np.maximum(cm.sum(1, keepdims=True), 1)
conf_models = [("DINOv3-B MLP (frozen)", C("dinov3_vitb16", head="mlp")), ("CNN (scratch)", C("cnn", mode="finetune")),
               ("CNN, timer removed", C("cnn", mode="finetune", timer=False))]
conf_models = [m for m in conf_models if os.path.exists(os.path.join(A.results, m[1], "pred_test_layout.npz"))]
if conf_models:
    fig, axs = plt.subplots(2, len(conf_models), figsize=(2.3 * len(conf_models), 4.3), squeeze=False)
    for j, (n, c) in enumerate(conf_models):
        for i, t in enumerate(["pot_status", "cook_prog"]):
            cm = confusion(c, t); ax = axs[i, j]
            ax.imshow(cm, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
            for a in range(cm.shape[0]):
                for b in range(cm.shape[1]):
                    ax.text(b, a, f"{cm[a,b]:.2f}", ha="center", va="center", fontsize=6,
                            color="white" if cm[a, b] > 0.6 else TEXT)
            ax.set_xticks(range(len(L[t]))); ax.set_xticklabels(L[t], rotation=40, ha="right", fontsize=6)
            ax.set_yticks(range(len(L[t]))); ax.set_yticklabels(L[t], fontsize=6)
            if i == 0:
                ax.set_title(n, fontsize=7.5, loc="left")
            if j == 0:
                ax.set_ylabel(("Pot status" if t == "pot_status" else "Cook progress") + "\nground truth", fontsize=7)
            if i == 1:
                ax.set_xlabel("predicted", fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "confusion.pdf")); plt.close(fig)


# ---------------------------------------------------------------- numbers for the text
def num(cfg, sp, m):
    return get(cfg, sp, m)
for cfg in sorted(set(all_cfgs) | set(R.cfg)):
    numbers[cfg] = {sp: {m: num(cfg, sp, m) for m in METRICS} for sp in ["test", "test_layout"]}
json.dump(numbers, open(os.path.join(A.out, "numbers.json"), "w"), indent=1)
print("assets ->", A.out, "| figs:", sorted(os.listdir(FIG)))
