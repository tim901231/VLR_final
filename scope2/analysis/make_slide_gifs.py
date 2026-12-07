"""Animated GIFs for the 2-slide summary (report/slides/).
  slide1_state_readout.gif : human game (test split), 3D frame -> state read by the procgen CNN (never saw this kitchen)
  slide2_next_latent.gif   : scripted game on a seen kitchen, real t+1 vs. frame decoded from the predicted latent,
                             plus the state read out of the predicted latent
"""
import os
import numpy as np, pandas as pd, torch
from PIL import Image, ImageDraw, ImageFont

from probe import Data, NpyRows, Head
from encoders import build_encoder, normalize
from shift_eval import rois_from, tile_feats
from nextframe import JUDGE, Predictor, Readout, Decoder, act_oh, to_pred
from render_dataset import CH

OUT = "/workspace/overcook/report/slides"; os.makedirs(OUT, exist_ok=True)
NF = "/workspace/overcook/results3d/nextframe"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"; FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
f = lambda s, b=False: ImageFont.truetype(FONTB if b else FONT, s)
INK, INK2, BAD, OK = (25, 25, 25), (102, 102, 102), (236, 70, 71), (0, 138, 23)
TERR = [(242, 237, 228), (217, 160, 102), (154, 163, 173), (242, 208, 107), (223, 229, 238), (240, 155, 143), (127, 209, 139)]
ITEM = {1: (232, 185, 35), 2: (224, 69, 58), 3: (250, 250, 250), 4: (244, 114, 48)}  # onion tomato dish soup
CHEF = {1: (37, 125, 224), 2: (236, 70, 71)}
ORI = {0: (0, -1), 1: (0, 1), 2: (1, 0), 3: (-1, 0)}
ARROW = ["↑", "↓", "→", "←", "stay", "interact"]


def item(dr, cx, cy, r, k):
    if k <= 0:
        return
    dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=ITEM[3] if k in (3, 4) else ITEM[k], outline=(90, 90, 90), width=1)
    if k == 4:
        dr.ellipse([cx - r * .6, cy - r * .6, cx + r * .6, cy + r * .6], fill=ITEM[4])


def draw_state(L, gh, gw, S, ref=None):
    """Schematic of one per-tile state (K,H,W). ref: true labels -> wrong tiles get a red outline."""
    im = Image.new("RGB", (gw * S + 1, gh * S + 1), "white"); dr = ImageDraw.Draw(im); nbad = ntot = 0
    for y in range(gh):
        for x in range(gw):
            x0, y0 = x * S, y * S; cx, cy = x0 + S / 2, y0 + S / 2; v = lambda c: int(L[CH[c], y, x])
            if ref is not None and ref[CH["terrain"], y, x] < 0:  # off-screen / masked tile
                dr.rectangle([x0 + 1, y0 + 1, x0 + S - 1, y0 + S - 1], fill=(225, 225, 225))
                continue
            t = max(v("terrain"), 0)
            dr.rectangle([x0 + 1, y0 + 1, x0 + S - 1, y0 + S - 1], fill=TERR[t])
            if t == 2:  # pot
                st, n, nt = v("pot_status"), v("pot_n"), v("pot_tomato")
                dr.ellipse([cx - S * .32, cy - S * .32, cx + S * .32, cy + S * .32], fill=(70, 70, 75))
                if st in (2, 3):
                    dr.ellipse([cx - S * .24, cy - S * .24, cx + S * .24, cy + S * .24], fill=(244, 114, 48))
                    if st == 2:
                        p = (max(v("cook_prog"), 0) + 1) / 4
                        dr.rectangle([x0 + 3, y0 + 2, x0 + S - 3, y0 + 2 + S * .1], fill=(60, 60, 60))
                        dr.rectangle([x0 + 3, y0 + 2, x0 + 3 + (S - 6) * p, y0 + 2 + S * .1], fill=(242, 166, 0))
                    else:
                        dr.rectangle([x0 + 2, y0 + 2, x0 + S - 2, y0 + S - 2], outline=OK, width=3)
                elif n > 0:
                    for i in range(n):
                        a = 2 * np.pi * i / 3; item(dr, cx + S * .14 * np.cos(a), cy + S * .14 * np.sin(a), S * .09, 2 if i < nt else 1)
            if t == 1:
                item(dr, cx, cy, S * .17, v("counter_obj"))
            elif t in (3, 4, 5, 6):
                dr.text((cx, cy), {3: "onion", 4: "dish", 5: "tom.", 6: "serve"}[t], font=f(max(9, int(S * .22))), fill=(80, 70, 60), anchor="mm")
            p = v("player")
            if p > 0:
                r = S * .3; dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=CHEF[p], outline="white", width=2)
                dx, dy = ORI.get(v("orient"), (0, 1)); tx, ty = cx + dx * r * 1.45, cy + dy * r * 1.45
                q = np.array([dy, -dx]) * r * .4
                dr.polygon([(tx + dx * r * .25, ty + dy * r * .25), (tx - dx * r * .3 + q[0], ty - dy * r * .3 + q[1]),
                            (tx - dx * r * .3 - q[0], ty - dy * r * .3 - q[1])], fill=CHEF[p])
                item(dr, cx, cy, S * .12, v("held"))
            if ref is not None and ref[CH["terrain"], y, x] >= 0:
                m = ref[:, y, x] >= 0; bad = bool((L[:, y, x][m] != ref[:, y, x][m]).any()); ntot += 1; nbad += bad
                if bad:
                    dr.rectangle([x0 + 1, y0 + 1, x0 + S - 1, y0 + S - 1], outline=BAD, width=4)
    return im, nbad, ntot


def caption(dr, xy, s, size=20, bold=False, fill=INK, anchor="la"):
    dr.text(xy, s, font=f(size, bold), fill=fill, anchor=anchor)


def judge_models(d, dev):
    ck = torch.load(JUDGE, map_location="cpu")
    enc = build_encoder("cnn8", d.grid_hw); enc.load_state_dict(ck["enc"]); enc.to_grid = lambda x: x
    head = Head(256, d.ncls, "linear"); head.load_state_dict(ck["head"])
    return enc.to(dev).eval(), head.to(dev).eval()


def save_gif(frames, path, ms):
    pal = [fr.convert("P", palette=Image.ADAPTIVE, colors=255) for fr in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=ms, loop=0, optimize=True)
    print("wrote", path, f"{os.path.getsize(path) / 1e6:.1f} MB")


# ---------------------------------------------------------------- slide 1
def slide1(dev):
    D = "/workspace/overcook/data/probe3d_224"; d = Data(D); gh, gw = d.grid_hw
    m = d.meta; L = np.load(os.path.join(D, "labels.npy"))
    t = m[(m.split == "test") & (m.layout == "asymmetric_advantages_tomato")]
    enc, head = judge_models(d, dev)
    best = None
    for tid, g in t.groupby("trial_id"):  # most eventful game
        ix = g.index.values; ch = (L[ix[1:]] != L[ix[:-1]]).sum()
        if best is None or ch > best[0]:
            best = (ch, ix)
    ix = best[1][:72]
    X = np.stack([d.imgs[i] for i in ix]); BX = torch.from_numpy(d.boxes[ix]).float().to(dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        P = to_pred(head(tile_feats(enc, torch.from_numpy(X).to(dev).float(), rois_from(BX), gh, gw)))[0].numpy()
    hh, ww = int(m.grid_h[ix[0]]), int(m.grid_w[ix[0]])
    S, IM = 62, 500; W, H = IM + 60 + ww * S + 40, 640
    frames = []; tb = tt = 0
    for k, i in enumerate(ix):
        fr = Image.new("RGB", (W, H), "white"); dr = ImageDraw.Draw(fr)
        caption(dr, (20, 18), "Input: one RGB frame (3D renderer)", 24, True)
        fr.paste(Image.fromarray(X[k]).resize((IM, IM), Image.LANCZOS), (20, 60))
        g, nb, nt = draw_state(P[k], hh, ww, S, ref=L[i]); tb += nb; tt += nt
        gx = IM + 60
        caption(dr, (gx, 18), "Output: per-tile game state, predicted", 24, True)
        fr.paste(g, (gx, 60 + (IM - hh * S) // 2 - 40))
        y = 60 + (IM - hh * S) // 2 - 40 + hh * S + 18
        caption(dr, (gx, y), f"tiles correct this frame: {nt - nb}/{nt}", 22, True, OK if nb == 0 else BAD)
        caption(dr, (gx, y + 32), "red outline = a wrong label on that tile", 18, fill=INK2)
        caption(dr, (gx, y + 58), "procgen-trained CNN · this kitchen was never in training", 18, fill=INK2)
        caption(dr, (gx, y + 84), f"human game, t = {int(m.timestep[i])}  (every 5th tick)", 18, fill=INK2)
        frames.append(fr)
    print(f"slide1 gif: {tt - tb}/{tt} tiles correct ({1 - tb / tt:.3f})")
    save_gif(frames, os.path.join(OUT, "slide1_state_readout.gif"), 350)
    frames[min(20, len(frames) - 1)].save(os.path.join(OUT, "slide1_state_readout_still.png"))


# ---------------------------------------------------------------- slide 2
def slide2(dev):
    D = "/workspace/overcook/data/scripted_aat_224"; d = Data(D); gh, gw = d.grid_hw
    m = d.meta; Lt = np.load(os.path.join(D, "labels.npy")); Ln = np.load(os.path.join(D, "labels_next.npy"))
    ACT = np.load(os.path.join(D, "act.npy")).astype(np.int64); Xn_all = NpyRows(os.path.join(D, "imgs_next.npy"))
    BXn = np.load(os.path.join(D, "boxes_next.npy"))
    # most eventful 70-step window (held / pot / counter changes)
    ev = ((Ln != Lt) & (Ln >= 0) & (Lt >= 0))[:, [CH["held"], CH["pot_n"], CH["counter_obj"], CH["pot_status"]]].reshape(len(Lt), -1).any(1)
    best = None
    for tid, g in m.groupby("trial_id"):
        ix = g.index.values
        for s in range(0, len(ix) - 70, 10):
            c = ev[ix[s:s + 70]].sum()
            if best is None or c > best[0]:
                best = (c, ix[s:s + 70])
    ix = best[1]
    enc, _ = judge_models(d, dev)
    cck = torch.load(os.path.join(NF, "cnn_procgen/model.pt"), map_location="cpu"); mu, sd = cck["mu"].to(dev), cck["sd"].to(dev)
    R = Readout(256, d.ncls, gh, gw); Dec = Decoder(256, 8); pa = Predictor(256, 256)
    for k, mod in (("R", R), ("D", Dec), ("act", pa)):
        mod.load_state_dict({q[len(k) + 1:]: v for q, v in cck["mods"].items() if q.startswith(k + ".")}); mod.to(dev).eval()
    X = np.stack([d.imgs[i] for i in ix]); XN = np.stack([Xn_all[i] for i in ix])
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            zt = (enc(normalize(torch.from_numpy(X).to(dev))).float() - mu) / sd
        zp = pa(zt, act_oh(torch.from_numpy(ACT[ix]).to(dev))).float()
        dec = (Dec(zp).clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        P = to_pred(R(zp, torch.from_numpy(BXn[ix]).float().to(dev)))[0].numpy()
    hh, ww = int(m.grid_h[ix[0]]), int(m.grid_w[ix[0]])
    IM, S = 300, 40; gap = 22; W = 3 * IM + 4 * gap + ww * S + gap; H = 420
    frames = []; tb = tt = 0
    for k, i in enumerate(ix):
        fr = Image.new("RGB", (W, H), "white"); dr = ImageDraw.Draw(fr)
        a0, a1 = ACT[i]
        heads = [("frame t", INK), ("real t+1", INK), ("predicted t+1", (37, 125, 224))]
        for c, (im, (ttl, col)) in enumerate(zip([X[k], XN[k], dec[k]], heads)):
            x0 = gap + c * (IM + gap)
            caption(dr, (x0, 16), ttl, 22, True, col)
            fr.paste(Image.fromarray(im).resize((IM, IM), Image.LANCZOS), (x0, 56))
        caption(dr, (gap, 56 + IM + 16), f"actions:  blue {ARROW[a0]}   ·   red {ARROW[a1]}", 21, True)
        gx = gap + 3 * (IM + gap)
        caption(dr, (gx, 16), "predicted state", 22, True, (37, 125, 224))
        g, nb, nt = draw_state(P[k], hh, ww, S, ref=Ln[i]); tb += nb; tt += nt
        fr.paste(g, (gx, 56))
        caption(dr, (gx, 56 + hh * S + 16), f"tiles correct: {nt - nb}/{nt}", 20, True, OK if nb == 0 else BAD)
        frames.append(fr)
    print(f"slide2 gif: {tt - tb}/{tt} tiles correct ({1 - tb / tt:.3f})")
    save_gif(frames, os.path.join(OUT, "slide2_next_latent.gif"), 300)
    frames[min(25, len(frames) - 1)].save(os.path.join(OUT, "slide2_next_latent_still.png"))


if __name__ == "__main__":
    dev = "cuda"; slide1(dev); slide2(dev)
