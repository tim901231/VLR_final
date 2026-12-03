"""Figures + LaTeX tables for report_v2 (misalignment, raw pixels, relational / inverse dynamics, procedural layouts,
3D renderer). Every number in the tables is read from the result files.

python make_report_v2_assets.py  ->  /workspace/overcook/report/{figs_v2,tables_v2}/
"""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

W = "/workspace/overcook"
FIG, TAB = f"{W}/report/figs_v2", f"{W}/report/tables_v2"
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({
    "font.family": "serif", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "lines.linewidth": 2, "lines.markersize": 5,
})
# fixed colour per model (same entities as report v1 keep their colours)
MC = {"DINOv3-B blk3": SERIES[5], "DINOv3-S FT": SERIES[0], "DINOv3-B final": SERIES[6], "ResNet18-L4": SERIES[1],
      "ResNet18-L3": SERIES[3], "ResNet18 FT": SERIES[4], "CNN": SERIES[2], "Raw pixels": SERIES[7]}
COND = {"2D": "#9aa5b1", "3D seen": SERIES[0], "3D unseen": SERIES[1]}  # condition colours (bars coloured by condition)


def J(path):
    return json.load(open(path)) if os.path.exists(path) else None


def score(path, split="test_layout", key="score"):
    j = J(os.path.join(path, "results.json"))
    return np.nan if j is None else j[split][key]


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.pdf"); fig.savefig(f"{FIG}/{name}.png", dpi=200); plt.close(fig)


def f3(v, bold=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    s = f"{v:.3f}"
    return f"\\textbf{{{s}}}" if bold else s


def table(name, header, rows, colspec, bold_cols=()):
    """rows: list of (label, [values]); bolds the max of each column in bold_cols (indices into values)."""
    mx = {c: np.nanmax([r[1][c] for r in rows if r[0] != "MID" and isinstance(r[1][c], float)]) for c in bold_cols}
    out = [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for lab, vals in rows:
        if lab == "MID":
            out.append("\\midrule"); continue
        cells = [f3(v, c in mx and isinstance(v, float) and abs(v - mx[c]) < 5e-4) if isinstance(v, float) else str(v)
                 for c, v in enumerate(vals)]
        out.append(lab + " & " + " & ".join(cells) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    open(f"{TAB}/{name}.tex", "w").write("\n".join(out) + "\n")


R2, R3 = f"{W}/results", f"{W}/results3d"

# ================================================================== 1. renders: 2D vs 3D
import sys; sys.path.insert(0, os.path.dirname(__file__))
from probe import NpyRows
meta = pd.read_parquet(f"{W}/data/probe_v1/meta.parquet")
cand = meta.index[(meta.layout == "asymmetric_advantages_tomato")]
L2 = np.load(f"{W}/data/probe_v1/labels.npy", mmap_mode="r")
# a frame with a cooking pot and a held object
pick = next(i for i in cand[len(cand) // 3:] if (L2[i, 7] == 2).any() and (L2[i, 3] > 0).any())
im2 = NpyRows(f"{W}/data/probe_v1/imgs_timer.npy")[int(pick)]
im3 = NpyRows(f"{W}/data/probe3d_224/imgs_timer.npy")[int(pick)]
imf = NpyRows(f"{W}/data/probe3d_224_follow/imgs_timer.npy")[int(pick)]
i128 = NpyRows(f"{W}/data/probe3d_128/imgs_timer.npy")[int(pick)]
bx = np.load(f"{W}/data/probe3d_224/boxes.npy", mmap_mode="r")[int(pick)]
gh, gw = int(meta.grid_h[pick]), int(meta.grid_w[pick])
fig, axs = plt.subplots(1, 4, figsize=(7.2, 1.75), gridspec_kw=dict(width_ratios=[1.55 * gw / 5 * 5 / 9, 1, 1, 1]))
axs[0].imshow(im2[: gh * 32, : gw * 32]); axs[0].set_title("(a) 2D renderer (report v1)", fontsize=7.5)
axs[1].imshow(im3); axs[1].set_title("(b) 3D fixed, 224 px\n+ tile boxes", fontsize=7.5)
for k, (x0, y0, x1, y1) in enumerate(bx):
    y, x = divmod(k, 13)
    if y < gh and x < gw and L2[pick, 1, y, x] > 0:
        axs[1].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=SERIES[7], lw=0.9))
    elif y < gh and x < gw and L2[pick, 0, y, x] == 2:
        axs[1].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=SERIES[0], lw=0.9))
axs[2].imshow(imf); axs[2].set_title("(c) 3D follow camera", fontsize=7.5)
axs[3].imshow(i128, interpolation="nearest"); axs[3].set_title("(d) 3D fixed, 128 px", fontsize=7.5)
for a in axs:
    a.set_xticks([]); a.set_yticks([]); a.grid(False)
    for s in a.spines.values():
        s.set_visible(False)
save(fig, "renders")

# ================================================================== 2. 2D misalignment heatmap
se = pd.read_csv(f"{R2}/shift_eval.csv"); se = se[se.split == "test_layout"]
SH = [("CNN", "cnn_last_finetune_linear_timer"), ("CNN + aug", "cnn_last_finetune_linear_timer_aug"),
      ("DINOv3-B blk3 (frozen)", "dinov3_vitb16_3_frozen_mlp_timer"), ("DINOv3-B blk3 (frozen) + aug", "dinov3_vitb16_3_frozen_mlp_timer_aug"),
      ("DINOv3-S FT", "dinov3_vits16_last_finetune_linear_timer"), ("DINOv3-S FT + aug", "dinov3_vits16_last_finetune_linear_timer_aug"),
      ("ResNet18-L3 (frozen)", "resnet18_layer3_frozen_mlp_timer"), ("ResNet18-L3 (frozen) + aug", "resnet18_layer3_frozen_mlp_timer_aug"),
      ("Raw pixels 8x8", "raw_8_frozen_mlp_timer"), ("Raw pixels 8x8 + aug", "raw_8_frozen_mlp_timer_aug")]
TF = ["aligned", "shift4", "shift8", "shift12", "shift16", "scale0.75", "scale1.25", "scale1.25+shift8"]
TFN = ["aligned", "+4 px", "+8 px", "+12 px", "+16 px", "0.75x", "1.25x", "1.25x +8 px"]
M = np.array([[se[(se["run"] == r) & (se["transform"] == t)]["score"].mean() for t in TF] for _, r in SH])
fig, ax = plt.subplots(figsize=(6.4, 3.0))
ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto"); ax.grid(False)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="white" if M[i, j] > 0.6 else TEXT)
ax.set_xticks(range(len(TF)), TFN); ax.set_yticks(range(len(SH)), [n for n, _ in SH])
ax.xaxis.tick_top(); [s.set_visible(False) for s in ax.spines.values()]
for i in range(1, len(SH), 2):
    ax.axhline(i + 0.5, color="white", lw=2)
ax.axvline(0.5, color="white", lw=2); ax.axvline(4.5, color="white", lw=2)
save(fig, "shift2d")

# ================================================================== 3. raw pixel resolution sweep
RES = [1, 2, 4, 8, 16, 32]
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.3), sharey=True)
for k, (h, ls) in enumerate([("linear", ":"), ("mlp", "-"), ("conv3", "--")]):
    axs[0].plot(range(6), [score(f"{R2}/raw_{r}_frozen_{h}_timer") for r in RES], ls, marker="o", color=MC["Raw pixels"],
                alpha=[0.55, 1, 0.75][k], label={"linear": "linear head", "mlp": "per-tile MLP", "conv3": "3x3-conv head"}[h])
for name, path, col in [("DINOv3-S FT", f"{R2}/dinov3_vits16_last_finetune_linear_timer", MC["DINOv3-S FT"]),
                        ("DINOv3-B blk3", f"{R2}/dinov3_vitb16_3_frozen_mlp_timer", MC["DINOv3-B blk3"]),
                        ("CNN", f"{R2}/cnn_last_finetune_linear_timer", MC["CNN"])]:
    axs[0].axhline(score(path), color=col, lw=1.2, ls="--", label=name)
axs[0].set_title("2D renderer"); axs[0].legend(loc="lower right", fontsize=6.5, ncol=2)
r3 = [4, 8, 16]
axs[1].plot([RES.index(r) for r in r3], [score(f"{R3}/s224/raw_{r}_frozen_mlp_timer") for r in r3], "-", marker="o",
            color=MC["Raw pixels"], label="per-tile MLP")
for name, path, col in [("DINOv3-S FT", f"{R3}/s224/dinov3_vits16_last_finetune_linear_timer", MC["DINOv3-S FT"]),
                        ("DINOv3-B blk3", f"{R3}/s224/dinov3_vitb16_3_frozen_mlp_timer", MC["DINOv3-B blk3"]),
                        ("CNN", f"{R3}/s224/cnn8_last_finetune_linear_timer", MC["CNN"])]:
    axs[1].axhline(score(path), color=col, lw=1.2, ls="--", label=name + (" (stride 8)" if name == "CNN" else ""))
axs[1].set_title("3D renderer (224 px, fixed)"); axs[1].legend(loc="lower right", fontsize=6.5, ncol=2)
for a in axs:
    a.set_xticks(range(6), [f"{r}x{r}" for r in RES]); a.set_xlabel("raw pixels per tile"); a.set_xlim(-0.3, 5.3)
axs[0].set_ylabel("state score, unseen layouts"); axs[0].set_ylim(0.3, 1.02)
save(fig, "raw_res")

# ================================================================== 4. state readout 2D vs 3D
ST = [("Raw pixels 16x16", "raw_16_frozen_mlp_timer", "raw_16_frozen_mlp_timer"),
      ("Raw pixels 8x8", "raw_8_frozen_mlp_timer", "raw_8_frozen_mlp_timer"),
      ("DINOv3-S FT", "dinov3_vits16_last_finetune_linear_timer", "dinov3_vits16_last_finetune_linear_timer"),
      ("ResNet18 FT", "resnet18_last_finetune_linear_timer_enclr1e-3", "resnet18_last_finetune_linear_timer"),
      ("DINOv3-B blk3", "dinov3_vitb16_3_frozen_mlp_timer", "dinov3_vitb16_3_frozen_mlp_timer"),
      ("DINOv3-B blk6", "dinov3_vitb16_6_frozen_mlp_timer", "dinov3_vitb16_6_frozen_mlp_timer"),
      ("CNN (scratch)", "cnn_last_finetune_linear_timer", "cnn8_last_finetune_linear_timer"),
      ("DINOv3-B final", "dinov3_vitb16_last_frozen_mlp_timer", "dinov3_vitb16_last_frozen_mlp_timer"),
      ("ResNet18-L3", "resnet18_layer3_frozen_mlp_timer", "resnet18_layer3_frozen_mlp_timer"),
      ("ResNet18-L4", "resnet18_last_frozen_mlp_timer", "resnet18_last_frozen_mlp_timer")]
vals = {n: (score(f"{R2}/{a}"), score(f"{R3}/s224/{b}", "test"), score(f"{R3}/s224/{b}")) for n, a, b in ST}
fig, ax = plt.subplots(figsize=(5.6, 3.6))
y = np.arange(len(ST))[::-1]; h = 0.26
for k, c in enumerate(["2D", "3D seen", "3D unseen"]):
    ax.barh(y + (1 - k) * h, [vals[n][k] for n, _, _ in ST], h - 0.03, color=COND[c],
            label={"2D": "2D, unseen layouts", "3D seen": "3D, seen layouts", "3D unseen": "3D, unseen layouts"}[c])
ax.set_yticks(y, [n for n, _, _ in ST]); ax.set_xlim(0.3, 1.0); ax.set_xlabel("state score")
ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, fontsize=7.5); ax.grid(axis="y", visible=False)
save(fig, "state_2d_vs_3d")
st_rows = []
for n, a, b in ST:
    j2 = J(f"{R2}/{a}/results.json"); j3 = J(f"{R3}/s224/{b}/results.json")
    st_rows.append((n, [j2["test_layout"]["score"], j3["test"]["score"], j3["test"]["state_exact_dec"],
                        j3["test_layout"]["score"], j3["test_layout"]["state_exact_dec"]]))
table("state3d", ["Model", "2D unseen", "3D seen", "exact", "3D unseen", "exact"], st_rows, "lccccc", bold_cols=(0, 1, 2, 3, 4))

# per-layout heatmap (3D, held-out layouts)
PL = [n for n, _, _ in ST]; LAY = ["coordination_ring", "counter_circuit", "you_shall_not_pass"]
H = np.array([[J(f"{R3}/s224/{b}/results.json")["test_layout_per_layout"][l]["score"] for l in LAY] for _, _, b in ST])
fig, ax = plt.subplots(figsize=(4.2, 3.0))
ax.imshow(H, cmap="Blues", vmin=0.2, vmax=1, aspect="auto"); ax.grid(False)
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        ax.text(j, i, f"{H[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="white" if H[i, j] > 0.65 else TEXT)
ax.set_xticks(range(3), ["coordination_ring\n(5x5, 39 px)", "counter_circuit\n(9x5, 26 px)", "you_shall_not_pass\n(13x4, 19 px)"], fontsize=7)
ax.set_yticks(range(len(PL)), PL); ax.xaxis.tick_top(); [s.set_visible(False) for s in ax.spines.values()]
save(fig, "per_layout3d")

# ================================================================== 5. tasks: 2D vs 3D small multiples
TASKS = {
    "State readout\n(procedural, unseen layouts)": {
        "CNN": (f"{W}/results_procgen/cnn_last_finetune_linear_timer", f"{R3}/procgen/cnn8_last_finetune_linear_timer"),
        "Raw pixels": (f"{W}/results_procgen/raw_8_frozen_mlp_timer", f"{R3}/procgen/raw_8_frozen_mlp_timer"),
        "DINOv3-B blk3": (f"{W}/results_procgen/dinov3_vitb16_3_frozen_mlp_timer", f"{R3}/procgen/dinov3_vitb16_3_frozen_mlp_timer"),
        "DINOv3-B final": (f"{W}/results_procgen/dinov3_vitb16_last_frozen_mlp_timer", f"{R3}/procgen/dinov3_vitb16_last_frozen_mlp_timer"),
        "ResNet18-L3": (f"{W}/results_procgen/resnet18_layer3_frozen_mlp_timer", f"{R3}/procgen/resnet18_layer3_frozen_mlp_timer"),
        "ResNet18-L4": (f"{W}/results_procgen/resnet18_last_frozen_mlp_timer", f"{R3}/procgen/resnet18_last_frozen_mlp_timer")},
    "Relational reasoning\n(procedural, unseen layouts)": {
        "CNN": (f"{W}/results_rel_procgen/rel_e2e-cnn_grid", f"{R3}/rel_procgen/rel_e2e-cnn_grid"),
        "Raw pixels": (f"{W}/results_rel_procgen/rel_feats-raw_8_grid", f"{R3}/rel_procgen/rel_feats-raw_8_grid"),
        "DINOv3-B blk3": (f"{W}/results_rel_procgen/rel_feats-dinov3_vitb16_3_grid", f"{R3}/rel_procgen/rel_feats-dinov3_vitb16_3_grid"),
        "DINOv3-B final": (f"{W}/results_rel_procgen/rel_feats-dinov3_vitb16_last_grid", f"{R3}/rel_procgen/rel_feats-dinov3_vitb16_last_grid"),
        "ResNet18-L3": (f"{W}/results_rel_procgen/rel_feats-resnet18_layer3_grid", f"{R3}/rel_procgen/rel_feats-resnet18_layer3_grid"),
        "ResNet18-L4": (f"{W}/results_rel_procgen/rel_feats-resnet18_last_grid", f"{R3}/rel_procgen/rel_feats-resnet18_last_grid")},
    "Inverse dynamics\n(human data, unseen layouts)": {
        "CNN": (f"{W}/results_rel/invdyn_e2e-cnn_grid", f"{R3}/rel/invdyn_e2e-cnn_grid"),
        "Raw pixels": (f"{W}/results_rel/invdyn_feats-raw_8_grid", f"{R3}/rel/invdyn_feats-raw_8_grid"),
        "DINOv3-B blk3": (f"{W}/results_rel/invdyn_feats-dinov3_vitb16_3_grid", f"{R3}/rel/invdyn_feats-dinov3_vitb16_3_grid"),
        "DINOv3-B final": (f"{W}/results_rel/invdyn_feats-dinov3_vitb16_last_grid", f"{R3}/rel/invdyn_feats-dinov3_vitb16_last_grid"),
        "ResNet18-L3": (f"{W}/results_rel/invdyn_feats-resnet18_layer3_grid", f"{R3}/rel/invdyn_feats-resnet18_layer3_grid"),
        "ResNet18-L4": (f"{W}/results_rel/invdyn_feats-resnet18_last_grid", None)},
}
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
models = list(next(iter(TASKS.values())))
y = np.arange(len(models))[::-1]; h = 0.36
for ax, (title, d) in zip(axs, TASKS.items()):
    key = "f1_unambiguous" if "Inverse" in title else "score"
    v2 = [score(d[m][0], key=key) for m in models]; v3 = [score(d[m][1], key=key) if d[m][1] else np.nan for m in models]
    ax.barh(y + h / 2, v2, h - 0.03, color=COND["2D"], label="2D renderer")
    ax.barh(y - h / 2, v3, h - 0.03, color=COND["3D unseen"], label="3D renderer")
    for yy, a, b in zip(y, v2, v3):
        ax.text(max(b, 0.3) + 0.01 if not np.isnan(b) else 0.31, yy - h / 2, f"{b:.2f}" if not np.isnan(b) else "not run",
                va="center", fontsize=6.5, color=TEXT2)
    if "Relational" in title:
        ax.axvline(0.914, color=TEXT, lw=1, ls="--"); ax.text(0.905, -0.55, "true-state ref.", fontsize=6, ha="right", color=TEXT)
    ax.set_title(title, fontsize=8); ax.set_xlim(0.3, 1.0); ax.grid(axis="y", visible=False)
axs[0].set_yticks(y, [{"CNN": "CNN (end-to-end)"}.get(m, m) for m in models])
axs[1].set_xlabel("score (inverse dynamics: F1 on unambiguous steps)")
axs[0].legend(loc="lower center", bbox_to_anchor=(1.65, 1.13), ncol=2, fontsize=7.5)
save(fig, "tasks_2d_vs_3d")

# ================================================================== 6. follow camera
e3 = pd.read_csv(f"{R3}/s224/eval3d.csv"); e3 = e3[e3.split == "test_layout"].set_index("run").score
FO = [("CNN (scratch)", "cnn8_last_finetune_linear_timer"), ("Raw pixels 8x8", "raw_8_frozen_mlp_timer"),
      ("DINOv3-B blk3", "dinov3_vitb16_3_frozen_mlp_timer"), ("DINOv3-B final", "dinov3_vitb16_last_frozen_mlp_timer"),
      ("ResNet18-L3", "resnet18_layer3_frozen_mlp_timer")]
fv = [(n, score(f"{R3}/s224/{r}"), float(e3.get(r, np.nan)), score(f"{R3}/s224_follow/{r}")) for n, r in FO]
fig, ax = plt.subplots(figsize=(5.4, 2.4))
y = np.arange(len(FO))[::-1]; h = 0.26
lab = ["fixed camera (train + test)", "train fixed, test follow", "follow camera (train + test)"]
cols = [COND["3D seen"], "#9aa5b1", COND["3D unseen"]]
for k in range(3):
    ax.barh(y + (1 - k) * h, [r[k + 1] for r in fv], h - 0.03, color=cols[k], label=lab[k])
ax.set_yticks(y, [r[0] for r in fv]); ax.set_xlim(0.3, 0.9); ax.set_xlabel("state score, unseen layouts")
ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3, fontsize=7); ax.grid(axis="y", visible=False)
save(fig, "follow")
table("follow", ["Model", "fixed$\\to$fixed", "fixed$\\to$follow", "follow$\\to$follow"], [(r[0], list(r[1:])) for r in fv],
      "lccc", bold_cols=(0, 1, 2))

# zero-shot follow, all fixed-camera runs (table)
ZS = [(n, b) for n, _, b in ST]
table("follow_zeroshot", ["Model", "fixed$\\to$fixed", "fixed$\\to$follow"],
      [(n, [score(f"{R3}/s224/{b}"), float(e3.get(b, np.nan))]) for n, b in ZS], "lcc", bold_cols=(0, 1))

# ================================================================== tables: 128, invdyn, relational, raw per label
S128 = [("Raw pixels 8x8", "raw_8_frozen_mlp_timer"), ("Raw pixels 4x4", "raw_4_frozen_mlp_timer"),
        ("DINOv3-B blk3", "dinov3_vitb16_3_frozen_mlp_timer"), ("DINOv3-B final", "dinov3_vitb16_last_frozen_mlp_timer"),
        ("ResNet18-L3", "resnet18_layer3_frozen_mlp_timer"), ("CNN (scratch)", "cnn8_last_finetune_linear_timer")]
table("res128", ["Model", "224 seen", "224 unseen", "128 seen", "128 unseen"],
      [(n, [score(f"{R3}/s224/{r}", "test"), score(f"{R3}/s224/{r}"), score(f"{R3}/s128/{r}", "test"), score(f"{R3}/s128/{r}")])
       for n, r in S128], "lcccc", bold_cols=(0, 1, 2, 3))

ID = [("CNN (end-to-end)", "invdyn_e2e-cnn_grid"), ("Raw pixels 8x8", "invdyn_feats-raw_8_grid"),
      ("DINOv3-B blk3", "invdyn_feats-dinov3_vitb16_3_grid"), ("DINOv3-B final", "invdyn_feats-dinov3_vitb16_last_grid"),
      ("ResNet18-L3", "invdyn_feats-resnet18_layer3_grid"), ("ResNet18-L4", "invdyn_feats-resnet18_last_grid")]
rows = []
for n, r in ID:
    j2, j3 = J(f"{W}/results_rel/{r}/results.json"), J(f"{R3}/rel/{r}/results.json")
    g = lambda j, sp, k: j[sp][k] if j else np.nan  # noqa: E731
    rows.append((n, [g(j2, "test_layout", "f1_unambiguous"), g(j2, "test_layout", "set_acc"),
                     g(j3, "test", "f1_unambiguous"), g(j3, "test_layout", "f1_unambiguous"), g(j3, "test_layout", "set_acc")]))
table("invdyn", ["Features", "2D F1$_u$", "2D set", "3D seen F1$_u$", "3D unseen F1$_u$", "3D set"], rows, "lccccc",
      bold_cols=(0, 1, 2, 3, 4))

GR = ["group/distance", "group/relation", "group/affordance", "group/counting", "score"]
RL = [("True state (oracle)", "rel_oracle_grid"), ("MID", None), ("CNN (end-to-end)", "rel_e2e-cnn_grid"), ("Raw pixels 8x8", "rel_feats-raw_8_grid"),
      ("DINOv3-B blk3", "rel_feats-dinov3_vitb16_3_grid"), ("DINOv3-B final", "rel_feats-dinov3_vitb16_last_grid"),
      ("ResNet18-L3", "rel_feats-resnet18_layer3_grid"), ("ResNet18-L4", "rel_feats-resnet18_last_grid"),
      ("MID", None), ("DINOv3-B blk3, pooled", "rel_feats-dinov3_vitb16_3_pool"), ("True state, pooled", "rel_oracle_pool")]
rows = []
for n, r in RL:
    if n == "MID":
        rows.append(("MID", [])); continue
    j2 = J(f"{W}/results_rel_procgen/{r}/results.json"); j3 = J(f"{R3}/rel_procgen/{r}/results.json")
    rows.append((n, [j2["test_layout"][g] for g in GR] + [j3["test_layout"]["score"] if j3 else np.nan]))
table("rel", ["Input", "Distance", "Relation", "Affordance", "Counting", "2D score", "3D score"], rows, "lcccccc",
      bold_cols=(0, 1, 2, 3, 4, 5))

TG = ["terrain", "player", "orient", "held", "counter_obj", "pot_n", "pot_tomato", "pot_status", "cook_prog"]
rows = []
for n, r in [("Mean colour (1x1), linear", "raw_1_frozen_linear_timer"), ("4x4, linear", "raw_4_frozen_linear_timer"),
             ("8x8, linear", "raw_8_frozen_linear_timer"), ("32x32, linear", "raw_32_frozen_linear_timer"), ("32x32, MLP", "raw_32_frozen_mlp_timer")]:
    m = J(f"{R2}/{r}/results.json")["test_layout"]
    rows.append((n, [m[f"{t}/f1"] for t in TG] + [m["state_exact_dec"]]))
table("raw_labels", ["Raw pixels", "Terr.", "Player", "Orient", "Held", "Counter", "Pot n", "Pot tom.", "Pot stat.", "Cook", "Exact"],
      rows, "lcccccccccc")

RW = [(f"{r}x{r}", r) for r in RES]
table("raw2d", ["Pixels/tile", "linear", "MLP", "3x3 conv", "MLP exact"],
      [(n, [score(f"{R2}/raw_{r}_frozen_linear_timer"), score(f"{R2}/raw_{r}_frozen_mlp_timer"), score(f"{R2}/raw_{r}_frozen_conv3_timer"),
            score(f"{R2}/raw_{r}_frozen_mlp_timer", key="state_exact_dec")]) for n, r in RW], "lcccc", bold_cols=(0, 1, 2, 3))

# procgen state (2D vs 3D) table
PG = [("CNN (scratch)", "cnn_last_finetune_linear_timer", "cnn8_last_finetune_linear_timer"),
      ("Raw pixels 8x8", "raw_8_frozen_mlp_timer", "raw_8_frozen_mlp_timer"),
      ("DINOv3-B blk3", "dinov3_vitb16_3_frozen_mlp_timer", "dinov3_vitb16_3_frozen_mlp_timer"),
      ("DINOv3-B final", "dinov3_vitb16_last_frozen_mlp_timer", "dinov3_vitb16_last_frozen_mlp_timer"),
      ("ResNet18-L3", "resnet18_layer3_frozen_mlp_timer", "resnet18_layer3_frozen_mlp_timer"),
      ("ResNet18-L4", "resnet18_last_frozen_mlp_timer", "resnet18_last_frozen_mlp_timer")]
table("procgen_state", ["Model", "2D unseen", "exact", "3D unseen", "exact"],
      [(n, [score(f"{W}/results_procgen/{a}"), score(f"{W}/results_procgen/{a}", key="state_exact_dec"),
            score(f"{R3}/procgen/{b}"), score(f"{R3}/procgen/{b}", key="state_exact_dec")]) for n, a, b in PG], "lcccc",
      bold_cols=(0, 1, 2, 3))
print("wrote", FIG, TAB)
