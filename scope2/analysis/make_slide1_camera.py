"""Slide 1, v2: fixed camera is easy to memorise, the follow camera needs visual understanding.
  slide1_camera.gif  : same human game, fixed + follow frames; box-free model trained on FIXED vs on FOLLOW, both run on follow frames
  slide1_table.png, slide1_chart.png, slide1_layout.png (overwrites v1; v1 copies are in report/slides/v1_fixed_camera/)
Needs results3d/boxfree/cnn8_fixed_ckpt/model.pt (box_free.py --save) and the released follow model.
"""
import os, sys
import numpy as np, torch
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

from make_slide_assets import OUT, BLUE, ORANGE, INK, INK2, GRID, table, layout
from make_slide_gifs import draw_state, caption, save_gif, OK, BAD
from probe import Data, NpyRows

sys.path.insert(0, "/workspace/overcook/VLR_final")
from scope2_encoder.encoder import load_boxfree, to_input  # noqa: E402

FIXED_CK = "/workspace/overcook/results3d/boxfree/cnn8_fixed_ckpt/model.pt"
FOLLOW_CK = "/workspace/overcook/VLR_final/scope2_encoder/cnn8_follow_boxfree_224.pt"


def s1_table():
    cols = ["Encoder", "fixed → fixed", "fixed → follow", "follow → follow", "follow → fixed"]
    rows = [["CNN from scratch", "0.974", "0.375", "0.968", "0.817"],
            ["DINOv3-B (frozen)", "0.971", "0.453", "0.966", "0.626"],
            ["Raw pixels", "0.934", "0.339", "0.908", "0.497"],
            ["CNN from scratch", "0.411", "0.403", "0.620", "0.546"],
            ["DINOv3-B (frozen)", "0.473", "0.469", "0.576", "0.480"],
            ["Raw pixels", "0.368", "0.383", "0.399", "0.295"]]
    table(os.path.join(OUT, "slide1_table.png"), "State score", cols, rows,
          [3.3, 1.9, 1.9, 1.9, 1.9], bold_col=4, best={(0, 1), (0, 3), (0, 4), (3, 3), (3, 4)},
          groups={0: "Seen kitchens (new games on the 10 training kitchens)", 3: "Unseen kitchens (3 held-out human kitchens)"}, w_in=11.2)


def s1_chart():
    enc = ["CNN", "DINOv3", "Raw"]
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 4.0), dpi=200, sharey=True)
    data = [("Trained on fixed", [0.974, 0.971, 0.934], [0.375, 0.453, 0.339]),
            ("Trained on follow", [0.968, 0.966, 0.908], [0.817, 0.626, 0.497])]
    x = np.arange(3); w = 0.36
    for ax, (ttl, same, other) in zip(axs, data):
        for k, (vals, col, lab) in enumerate([(same, BLUE, "same camera"), (other, ORANGE, "other camera")]):
            xs = x + (k - 0.5) * (w + 0.03)
            ax.bar(xs, vals, w, color=col, label=lab, zorder=3)
            for xx, v in zip(xs, vals):
                ax.text(xx, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=11, color=INK)
        ax.set_title(ttl, fontsize=14, weight="bold", pad=8); ax.set_xticks(x); ax.set_xticklabels(enc, fontsize=12)
        ax.set_ylim(0, 1.08); ax.set_yticks([0, 0.5, 1.0]); ax.grid(axis="y", color=GRID, zorder=0)
        ax.spines[["top", "right"]].set_visible(False); ax.tick_params(axis="x", length=0)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=2, fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); p = os.path.join(OUT, "slide1_chart.png"); fig.savefig(p, facecolor="white"); plt.close(fig); print("wrote", p)


def s1_gif(dev="cuda"):
    DF, DW = "/workspace/overcook/data/probe3d_224", "/workspace/overcook/data/probe3d_224_follow"
    d = Data(DF); m = d.meta; Lw = np.load(os.path.join(DW, "labels.npy")); Xw_all = NpyRows(os.path.join(DW, "imgs_timer.npy"))
    t = m[(m.split == "test") & (m.layout == "asymmetric_advantages_tomato")]
    best = None
    for tid, g in t.groupby("trial_id"):
        ix = g.index.values; ch = (Lw[ix[1:]] != Lw[ix[:-1]]).sum()
        if best is None or ch > best[0]:
            best = (ch, ix)
    ix = best[1][:72]
    XF = np.stack([d.imgs[i] for i in ix]); XW = np.stack([Xw_all[i] for i in ix])
    preds = {}
    for name, ck in (("fixed", FIXED_CK), ("follow", FOLLOW_CK)):
        enc, head = load_boxfree(ck); enc, head = enc.to(dev).eval(), head.to(dev).eval()
        with torch.no_grad():
            lg = head(enc(to_input(XW, dev)))
            preds[name] = torch.stack([v.argmax(1) for v in lg.values()], 1).cpu().numpy().astype(np.int8)
    hh, ww = int(m.grid_h[ix[0]]), int(m.grid_w[ix[0]])
    IM, S, gap = 280, 34, 26; GW = ww * S
    W = 2 * IM + 2 * GW + 5 * gap; H = 120 + IM + 40
    frames = []; tot = {"fixed": [0, 0, 0], "follow": [0, 0, 0]}
    for k, i in enumerate(ix):
        fr = Image.new("RGB", (W, H), "white"); dr = ImageDraw.Draw(fr)
        caption(dr, (gap, 14), "fixed camera", 20, True, INK2)
        caption(dr, (2 * gap + IM, 14), "follow camera (input)", 20, True)
        caption(dr, (gap, 44), "(for reference)", 16, fill=INK2)
        caption(dr, (2 * gap + IM, 44), "moves every step", 16, fill=INK2)
        fr.paste(Image.fromarray(XF[k]).resize((IM, IM), Image.LANCZOS), (gap, 80))
        fr.paste(Image.fromarray(XW[k]).resize((IM, IM), Image.LANCZOS), (2 * gap + IM, 80))
        dr.line([(2 * gap + 2 * IM + gap // 2, 20), (2 * gap + 2 * IM + gap // 2, H - 20)], fill=(220, 220, 220), width=2)
        for c, (name, ttl, col) in enumerate([("fixed", "trained on fixed camera", ORANGE), ("follow", "trained on follow camera", BLUE)]):
            gx = 3 * gap + 2 * IM + c * (GW + gap)
            caption(dr, (gx, 14), ttl, 19, True, col)
            caption(dr, (gx, 44), "no tile boxes, same follow frame", 16, fill=INK2)
            g, nb, nt = draw_state(preds[name][k][:, :hh, :ww], hh, ww, S, ref=Lw[i][:, :hh, :ww])
            fr.paste(g, (gx, 80 + (IM - hh * S) // 2))
            P, R = preds[name][k][1, :hh, :ww], Lw[i][1, :hh, :ww]
            chefs = sum(int(((P == p) & (R == p)).any() and (R == p).any()) for p in (1, 2))
            tot[name][0] += nt - nb; tot[name][1] += nt; tot[name][2] += chefs
            y = 80 + (IM - hh * S) // 2 + hh * S + 14
            caption(dr, (gx, y), f"tiles correct: {nt - nb}/{nt}", 19, True, OK if nb <= 1 else BAD)
            caption(dr, (gx, y + 28), f"chefs on the right tile: {chefs}/2", 17, fill=OK if chefs == 2 else BAD)
        caption(dr, (W - gap, H - 16), "grey = off-screen tile · red outline = wrong · human game, seen kitchen", 15, fill=INK2, anchor="rs")
        frames.append(fr)
    for n, (c, t_, ch) in tot.items():
        print(f"{n}-trained on follow frames: tiles {c / t_:.3f}, chefs {ch / (2 * len(ix)):.3f}")
    save_gif(frames, os.path.join(OUT, "slide1_camera.gif"), 350)
    frames[20].save(os.path.join(OUT, "slide1_camera_still.png"))
    for f_ in ("slide1_state_readout.gif", "slide1_state_readout_still.png"):  # v1 copies kept in v1_fixed_camera/
        if os.path.exists(os.path.join(OUT, f_)):
            os.remove(os.path.join(OUT, f_))


def s1_layout():
    layout(os.path.join(OUT, "slide1_layout.png"), "Fixed camera can be memorised; a moving camera cannot",
           "Per-tile prediction of game state (chefs, facing, held items, counter items, pots, cooking progress) from one RGB frame",
           [("slide1_camera_still.png", (40, 145, 1220, 590), "GIF: slide1_camera.gif"),
            ("slide1_table.png", (40, 600, 1220, 1040), "slide1_table.png"),
            ("slide1_chart.png", (1250, 145, 1885, 590), "slide1_chart.png")],
           "Takeaways",
           ["Fixed camera: every model scores 0.93–0.97 on seen kitchens but memorises where tiles sit in the image; when the camera moves it falls to 0.34–0.45.",
            "Follow camera forces the model to find tiles from what it sees: the CNN reaches 0.97 and keeps 0.82 on the never-seen fixed view.",
            "Follow training also helps on unseen kitchens (CNN 0.41 → 0.62), but new kitchens stay hard (soup_rush 0.535)."], (1260, 610), 46)


if __name__ == "__main__":
    s1_table(); s1_chart()
    if os.path.exists(FIXED_CK):
        s1_gif()
    s1_layout()
