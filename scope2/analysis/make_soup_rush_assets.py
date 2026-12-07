"""Figure: understanding analysis of the frozen scope-2 models on the new soup_rush kitchen (vs a seen-kitchen control)."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from probe import NpyRows
from render_dataset import CH
OUT = "/workspace/overcook/report/explainers/soup_rush_analysis.png"
SR, CT = "/workspace/overcook/data/soup_rush_224", "/workspace/overcook/data/scripted_aat_224"
r = {k: json.load(open(f"{p}/eval.json")) for k, p in (("sr", SR), ("ct", CT))}
DIRS = [(0, -1), (0, 1), (1, 0), (-1, 0)]; pk = CH["player"]

def move_breakdown(D):
    Lt = np.load(D + "/labels.npy"); Ln = np.load(D + "/labels_next.npy"); A = np.load(D + "/act.npy"); P = np.load(D + "/eval_preds.npz")["nf_state"]
    from collections import Counter
    c = Counter()
    for i in range(len(Lt)):
        p = {k: tuple(np.argwhere(Lt[i, pk] == k)[0]) for k in (1, 2)}; q = {k: tuple(np.argwhere(Ln[i, pk] == k)[0]) for k in (1, 2)}
        dist = abs(p[1][0] - p[2][0]) + abs(p[1][1] - p[2][1])
        for k in (1, 2):
            a = A[i, k - 1]
            if a > 3: continue
            dx, dy = DIRS[a]; t = (p[k][0] + dy, p[k][1] + dx)
            if q[k] != p[k]: cat = "moved, other chef\nnear (≤2 tiles)" if dist <= 2 else "moved, other\nchef far"
            elif Lt[i, CH["terrain"], t[0], t[1]] != 0: cat = "bumped into\ncounter"
            else: cat = "blocked by\nother chef"
            c[cat, "n"] += 1; c[cat, "ok"] += int(P[i, pk, q[k][0], q[k][1]] == k)
    return c

fig = plt.figure(figsize=(14, 12.5))
gs = fig.add_gridspec(3, 6, height_ratios=[1.35, 1.05, 1.1], hspace=0.5, wspace=0.35, top=0.9)
fig.suptitle("Understanding analysis on the new soup_rush kitchen (frozen models, no retraining)", fontsize=13, weight="bold", x=0.06, ha="left", y=0.975)
fig.text(0.06, 0.935, "6,000 frames of scripted two-chef play (24 games). Control: the same scripted chefs on asymmetric_advantages_tomato, a 9×5 onion+tomato\n"
         "kitchen the models were trained on, so the play style is the same for grey and orange bars and the gap comes from the new kitchen.",
         fontsize=9.2, color="#333", va="center")

# --- A: what the kitchen looks like
fx, ff, fn = NpyRows(SR + "/imgs_timer.npy"), NpyRows(SR + "/imgs_follow.npy"), NpyRows(SR + "/imgs_next.npy")
pred = np.load(SR + "/eval_preds.npz")["pred_img"]
i0 = 1830
for j, (im, t) in enumerate([(fx[i0], "fixed camera (frame t)"), (ff[i0], "follow camera (frame t)"), (fn[i0], "real frame t+1"),
                             (pred[i0], "CNN predictor: decoded\npredicted frame t+1")]):
    ax = fig.add_subplot(gs[0, j if j < 2 else j]); ax.imshow(im[40:190, 0:224] if j != 1 else im[20:200, 0:224]); ax.set_axis_off(); ax.set_title(t, fontsize=9)
ax = fig.add_subplot(gs[0, 4:]); ax.set_axis_off()
ax.text(0, 0.98, "soup_rush layout (9×5)", fontsize=10, weight="bold", va="top", family="monospace")
ax.text(0, 0.80, "X X P X X X P X X\nO               T\nX 1   X X X   2 X\nD               S\nX X X X S X X X X", fontsize=10, va="top", family="monospace")
ax.text(0, 0.18, "P pot · O onion · T tomato · D dishes · S serve\nnew: open ring around a centre island,\nchefs share one room (no dividing wall)", fontsize=8.6, va="top", color="#444")

# --- B: headline metrics
mets = [("Decode state\n(fixed cam,\nprocgen CNN)", r["ct"]["decode_fixed_procgen"]["score"], r["sr"]["decode_fixed_procgen"]["score"]),
        ("Decode state\n(follow cam,\nbox-free)", r["ct"]["decode_follow_boxfree"]["score"], r["sr"]["decode_follow_boxfree"]["score"]),
        ("Next frame:\nread real z(t+1)\n(ceiling)", r["ct"]["nextframe_cnn"]["real_next"]["chg/micro"], r["sr"]["nextframe_cnn"]["real_next"]["chg/micro"]),
        ("Next frame:\nCNN-latent\npredictor", r["ct"]["nextframe_cnn"]["pred_act"]["chg/micro"], r["sr"]["nextframe_cnn"]["pred_act"]["chg/micro"]),
        ("Next frame:\ntrue-state\npredictor", r["ct"]["nextframe_state"]["pred_act"]["chg/micro"], r["sr"]["nextframe_state"]["pred_act"]["chg/micro"])]
ax = fig.add_subplot(gs[1, :4]); x = np.arange(len(mets)); w = 0.38
b1 = ax.bar(x - w / 2, [m[1] for m in mets], w, color="#8c959f", label="seen kitchen (control)")
b2 = ax.bar(x + w / 2, [m[2] for m in mets], w, color="#e8743b", label="soup_rush (new)")
for b in list(b1) + list(b2): ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.2f}", ha="center", fontsize=8.5)
ax.set_xticks(x, [m[0] for m in mets], fontsize=8.5); ax.set_ylim(0, 1.12); ax.spines[["top", "right"]].set_visible(False)
ax.set_ylabel("accuracy (decoding: all tiles;\nnext frame: changed tiles)", fontsize=8.5); ax.legend(fontsize=8.5, frameon=False, loc="upper right", ncol=2, bbox_to_anchor=(1, 1.12))
ax.set_title("What survives the new kitchen", fontsize=10, loc="left", pad=16)
ax = fig.add_subplot(gs[1, 4:])
ps = [("reconstruct\nframe t", "recon_t/all"), ("predicted t+1\n(changed px)", "pred_act/changed")]
x = np.arange(2)
b1 = ax.bar(x - w / 2, [r["ct"]["nextframe_cnn"]["psnr"][k] for _, k in ps], w, color="#8c959f")
b2 = ax.bar(x + w / 2, [r["sr"]["nextframe_cnn"]["psnr"][k] for _, k in ps], w, color="#e8743b")
for b in list(b1) + list(b2): ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.1f}", ha="center", fontsize=8.5)
ax.set_xticks(x, [p[0] for p in ps], fontsize=8.5); ax.set_ylabel("PSNR (dB)", fontsize=8.5); ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Decoder (latent → image)", fontsize=10, loc="left", pad=16); ax.set_ylim(0, 38)

# --- C: why the predictor drops: movement breakdown
cats = ["moved, other\nchef far", "moved, other chef\nnear (≤2 tiles)", "bumped into\ncounter", "blocked by\nother chef"]
mc, ms = move_breakdown(CT), move_breakdown(SR)
ax = fig.add_subplot(gs[2, :4]); x = np.arange(len(cats))
acc = lambda c, k: c[k, "ok"] / c[k, "n"] if c[k, "n"] else np.nan
b1 = ax.bar(x - w / 2, [acc(mc, k) for k in cats], w, color="#8c959f"); b2 = ax.bar(x + w / 2, [acc(ms, k) for k in cats], w, color="#e8743b")
for b, c, k in list(zip(b1, [mc] * 4, cats)) + list(zip(b2, [ms] * 4, cats)):
    h = b.get_height(); ax.text(b.get_x() + b.get_width() / 2, (0 if np.isnan(h) else h) + 0.015, "n=0" if np.isnan(h) else f"{h:.2f}\nn={c[k, 'n']}", ha="center", fontsize=7.8)
ax.set_xticks(x, cats, fontsize=8.5); ax.set_ylim(0, 1.2); ax.spines[["top", "right"]].set_visible(False)
ax.set_ylabel("chef's next tile correct\n(true-state predictor)", fontsize=8.5)
ax.set_title("Why next-frame prediction drops: the chefs get in each other's way", fontsize=10, loc="left")
ax = fig.add_subplot(gs[2, 4:]); ax.set_axis_off()
ax.text(0, 1.0, "Reading the bottom-left panel", fontsize=9.5, weight="bold", va="top")
ax.text(0, 0.88, "• Away from the other chef, moves are predicted\n  as well as in a seen kitchen (0.96).\n"
        "• When one chef blocks the other, the predictor\n  is a coin flip (0.52). In the human training data\n  only 1% of moves (133) are blocked by a chef, so\n  the collision rule was never learned.\n"
        "• soup_rush is one open room, so the scripted chefs\n  collide often (23% of moves). The control kitchen\n  has a wall between the chefs: 0 collisions.\n"
        "• The CNN latent itself still holds the answer:\n  reading the real z(t+1) gives 0.97 on collisions.",
        fontsize=8.6, va="top", linespacing=1.35)
fig.savefig(OUT, dpi=140, bbox_inches="tight"); print(OUT)
