"""Failure analysis for one run: per-layout table, confusion matrices, gallery of wrong tiles.
Usage: analyze.py RUN_DIR [--split test_layout] [--data DIR]"""
import argparse, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--split", default="test_layout")
ap.add_argument("--data", default="/workspace/overcook/data/probe_v1"); ap.add_argument("--n", type=int, default=8); ap.add_argument("--cols", type=int, default=1)
a = ap.parse_args()
spec = json.load(open(f"{a.data}/spec.json")); L = spec["labels"]; T = spec["tile"]; tg = list(L)
res = json.load(open(f"{a.run}/results.json")); timer = res["args"]["timer"]
P = np.load(f"{a.run}/pred_{a.split}.npz"); pred, idx = P["pred"], P["idx"]
Y = np.load(f"{a.data}/labels.npy", mmap_mode="r")[idx]
imgs = np.load(f"{a.data}/imgs_{'timer' if timer else 'notimer'}.npy", mmap_mode="r")
meta = pd.read_parquet(f"{a.data}/meta.parquet").iloc[idx].reset_index(drop=True)
out = os.path.join(a.run, f"analysis_{a.split}"); os.makedirs(out, exist_ok=True)

# per-layout table
pl = pd.DataFrame({k: {m: v for m, v in d.items() if m in ["score", "state_exact", "player_loc/acc", "held/f1",
        "counter_obj/f1", "pot_status/f1", "cook_prog/f1", "terrain/f1"]} for k, d in res[a.split + "_per_layout"].items()}).T
pl.round(3).to_csv(f"{out}/per_layout.csv"); print(pl.round(3).to_string())

# confusion matrices
fig, axs = plt.subplots(2, 4, figsize=(20, 9))
for ax, name in zip(axs.flat, ["player", "orient", "held", "counter_obj", "pot_n", "pot_tomato", "pot_status", "cook_prog"]):
    k = tg.index(name); g = Y[:, k].ravel(); p = pred[:, k].ravel(); v = g >= 0; n = len(L[name])
    cm = np.zeros((n, n)); np.add.at(cm, (g[v], p[v]), 1); cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(cmn, vmin=0, vmax=1, cmap="Blues"); ax.set_title(name)
    ax.set_xticks(range(n)); ax.set_xticklabels(L[name], rotation=45, fontsize=7); ax.set_yticks(range(n)); ax.set_yticklabels(L[name], fontsize=7)
    for i in range(n):
        for j in range(n):
            if cm[i, j]: ax.text(j, i, f"{cmn[i,j]:.2f}\n{int(cm[i,j])}", ha="center", va="center", fontsize=6, color="red" if i != j else "k")
    ax.set_xlabel("pred"); ax.set_ylabel("gt")
plt.tight_layout(); plt.savefig(f"{out}/confusion.png", dpi=100); plt.close()

# gallery: frames with wrong dynamic tiles, wrong tiles boxed in red with gt->pred text
dyn = [k for k, t in enumerate(tg) if t != "terrain"]
wrong = np.zeros(Y.shape[0:1] + Y.shape[2:], bool)
for k in dyn: wrong |= (Y[:, k] >= 0) & (Y[:, k] != pred[:, k])
bad = np.where(wrong.any((1, 2)))[0]
rng = np.random.RandomState(0); pick = rng.choice(bad, min(a.n, len(bad)), replace=False) if len(bad) else []
nr = int(np.ceil(len(pick) / a.cols))
fig, axs = plt.subplots(nr, a.cols, figsize=(6.2 * a.cols, 2.7 * nr), squeeze=False)
for ax in axs.flat[len(pick):]: ax.axis("off")
for ax, i in zip(axs.flat, pick):
    ax.imshow(imgs[idx[i]]); ax.axis("off"); ax.set_title(f"{meta.layout[i]} t={meta.timestep[i]}", fontsize=9)
    for y, x in zip(*np.where(wrong[i])):
        ax.add_patch(plt.Rectangle((x * T, y * T), T, T, fill=False, ec="red", lw=2))
        s = [f"{tg[k]}:{L[tg[k]][Y[i,k,y,x]]}>{L[tg[k]][pred[i,k,y,x]]}" for k in dyn if Y[i, k, y, x] >= 0 and Y[i, k, y, x] != pred[i, k, y, x]]
        ax.text(x * T, y * T - 2, "\n".join(s), fontsize=7 if a.cols > 1 else 6, color="white", bbox=dict(facecolor="red", alpha=.8, pad=0.5), va="bottom")
plt.tight_layout(); plt.savefig(f"{out}/failures{'_grid' if a.cols > 1 else ''}.png", dpi=130 if a.cols > 1 else 100); plt.close()
print("wrote", out)
