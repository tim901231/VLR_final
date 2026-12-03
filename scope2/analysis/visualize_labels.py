"""Overlay decoded per-tile labels on rendered frames (sanity check). Usage: visualize_labels.py DATA_DIR OUT.png"""
import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

d, out = sys.argv[1], sys.argv[2]
spec = json.load(open(f"{d}/spec.json")); L = spec["labels"]; ch = {k: i for i, k in enumerate(L)}; T = spec["tile"]
I = np.load(f"{d}/imgs_timer.npy", mmap_mode="r"); J = np.load(f"{d}/imgs_notimer.npy", mmap_mode="r")
Y = np.load(f"{d}/labels.npy", mmap_mode="r"); m = pd.read_parquet(f"{d}/meta.parquet")
st = Y[:, ch["pot_status"]]
pick = [ix[len(ix) // 2] for ix in (np.where((st == s).any((1, 2)))[0] for s in [1, 2, 3]) if len(ix)]
pick += [np.where((Y[:, ch["counter_obj"]] > 0).any((1, 2)))[0][3], np.where((Y[:, ch["held"]] > 0).any((1, 2)))[0][5]]
fig, axs = plt.subplots(len(pick), 2, figsize=(16, 3.2 * len(pick)))
for r, i in enumerate(pick):
    for c, img in enumerate([I[i], J[i]]):
        ax = axs[r, c]; ax.imshow(img); ax.axis("off")
        ax.set_title(f"{m.layout[i]} t={m.timestep[i]} {'timer' if c == 0 else 'no timer'}", fontsize=8)
        if c: continue
        for y in range(spec["max_h"]):
            for x in range(spec["max_w"]):
                s = []; p = Y[i, ch["player"], y, x]
                if p > 0: s.append(f"p{p-1}{L['orient'][Y[i, ch['orient'], y, x]]} {L['held'][Y[i, ch['held'], y, x]]}")
                if Y[i, ch["counter_obj"], y, x] > 0: s.append(L["counter_obj"][Y[i, ch["counter_obj"], y, x]])
                ps = Y[i, ch["pot_status"], y, x]
                if ps >= 0:
                    cp = Y[i, ch["cook_prog"], y, x]
                    s.append(f"n{Y[i, ch['pot_n'], y, x]}t{Y[i, ch['pot_tomato'], y, x]} {L['pot_status'][ps]}" + (f" {L['cook_prog'][cp]}" if cp >= 0 else ""))
                if s: ax.text(x * T + 1, y * T + 8, "\n".join(s), fontsize=5, color="yellow", bbox=dict(facecolor="black", alpha=.5, pad=0))
plt.tight_layout(); plt.savefig(out, dpi=110); print("saved", out)
