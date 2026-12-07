"""Next-frame understanding of frozen visual latents (3D renderer, fixed camera, human-gameplay transitions).

For a frozen encoder E, with z = per-channel-normalised feature map:
  * readout head R : z -> per-tile state (ROI-pooled at the tile boxes), trained on REAL latents of t and t+1
  * decoder D      : z -> image (reconstruction), trained on real latents
  * predictor P    : (z_t, joint action a_t) -> z_{t+1}  (residual conv net, latent MSE)
  * P_noact        : same, actions zeroed (does the model use the actions?)
All four are trained together (independent graphs, encoder frozen). At test time the predicted latent is decoded with
the frozen R (next-state readout) and the frozen D (predicted next frame); the predicted frame is also judged by an
independent state reader (the released procgen CNN + its head).

  --enc cnn_procgen | cnn_rand | raw8 | dino3 | state   ("state" = true-state predictor on one-hot labels, no pixels)
"""
import argparse, json, math, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torchvision.ops import roi_align

from encoders import build_encoder, normalize
from probe import Data, NpyRows, loss_fn, compute_metrics, Head
from shift_eval import rois_from, tile_feats

D224 = "/workspace/overcook/data/probe3d_224"
JUDGE = "/workspace/overcook/results3d/procgen/cnn8_last_finetune_linear_timer/best.pt"
SPLITS = ["test", "test_layout"]


# ------------------------------------------------------------------ encoders
class Raw8(nn.Module):
    out_dim = 192

    def forward(self, x):
        return F.pixel_unshuffle(x, 8)


def make_encoder(name, grid_hw):
    if name == "raw8":
        return Raw8()
    if name in ("cnn_procgen", "cnn_rand"):
        e = build_encoder("cnn8", grid_hw)
        if name == "cnn_procgen":
            e.load_state_dict(torch.load(JUDGE, map_location="cpu")["enc"])
    elif name == "dino3":
        e = build_encoder("dinov3_vitb16", grid_hw, "3")
    else:
        raise ValueError(name)
    e.to_grid = lambda f: f
    return e


# ------------------------------------------------------------------ modules
class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(nn.GroupNorm(8, c), nn.GELU(), nn.Conv2d(c, c, 3, 1, 1),
                               nn.GroupNorm(8, c), nn.GELU(), nn.Conv2d(c, c, 3, 1, 1))

    def forward(self, x):
        return x + self.f(x)


class Predictor(nn.Module):
    """(z, action planes) -> z + delta. Actions: one-hot of both chefs (12 planes) broadcast over space."""

    def __init__(self, c_in, c_out, w=256, nb=6, residual=True):
        super().__init__()
        self.inp = nn.Conv2d(c_in + 12, w, 1); self.body = nn.Sequential(*[Res(w) for _ in range(nb)])
        self.out = nn.Sequential(nn.GroupNorm(8, w), nn.GELU(), nn.Conv2d(w, c_out, 1)); self.residual = residual
        if residual:
            nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)

    def forward(self, z, a_oh):
        B, _, h, w = z.shape
        d = self.out(self.body(self.inp(torch.cat([z, a_oh[:, :, None, None].expand(B, 12, h, w)], 1))))
        return z + d if self.residual else d


class Readout(nn.Module):
    """ROI-average each tile box on the latent map -> MLP -> per-tile logits (list per label)."""

    def __init__(self, c, ncls, gh, gw, hidden=512):
        super().__init__()
        self.ncls, self.gh, self.gw = ncls, gh, gw
        self.f = nn.Sequential(nn.Linear(c, hidden), nn.GELU(), nn.Linear(hidden, sum(ncls)))

    def forward(self, z, boxes, img_hw=224):
        B = len(z)
        t = roi_align(z.float(), rois_from(boxes), 1, spatial_scale=z.shape[-2] / img_hw, sampling_ratio=-1, aligned=True)
        o = self.f(t.flatten(1)).view(B, self.gh * self.gw, -1).transpose(1, 2).reshape(B, -1, self.gh, self.gw)
        return list(torch.split(o, self.ncls, 1))


class Decoder(nn.Module):
    def __init__(self, c, stride):
        super().__init__()
        L = [nn.Conv2d(c, 256, 1), Res(256), Res(256)]; ch = 256
        for _ in range(int(math.log2(stride))):
            o = max(ch // 2, 32)
            L += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(ch, o, 3, 1, 1), nn.GroupNorm(8, o), nn.GELU()]; ch = o
        L += [nn.Conv2d(ch, 3, 3, 1, 1)]
        self.net = nn.Sequential(*L)

    def forward(self, z):
        return torch.sigmoid(self.net(z.float()))  # (B,3,224,224) in [0,1]


# ------------------------------------------------------------------ helpers
def act_oh(a):
    """(B,2) int -> (B,12) one-hot (chef 0 then chef 1)."""
    return torch.cat([F.one_hot(a[:, 0].long(), 6), F.one_hot(a[:, 1].long(), 6)], 1).float()


def onehot_state(y, ncls):
    """(B,K,H,W) labels with -1 -> (B,sum ncls,H,W) one-hot planes (all zero where ignored)."""
    return torch.cat([F.one_hot(y[:, k].clamp(min=0).long(), c).permute(0, 3, 1, 2).float() * (y[:, k:k + 1] >= 0)
                      for k, c in enumerate(ncls)], 1)


def to_pred(logits):
    return (torch.stack([l.argmax(1) for l in logits], 1).to(torch.int8).cpu(), logits[1].float().softmax(1).half().cpu())


def changed_metrics(P, PP, Yt, Yn, targets):
    """Accuracy on tile-labels whose value at t+1 differs from t (incl. newly valid, e.g. a chef stepping in)."""
    out, accs = {}, []
    for k, name in enumerate(targets):
        m = (Yn[:, k] >= 0) & (Yn[:, k] != Yt[:, k])
        if m.sum() == 0 or name == "terrain":
            continue
        acc = float((P[:, k][m] == Yn[:, k][m]).mean()); out[f"chg/{name}"] = acc; out[f"chg_n/{name}"] = int(m.sum()); accs.append(acc)
    out["chg/macro"] = float(np.mean(accs))
    allm = (Yn >= 0) & (Yn != Yt); allm[:, targets.index("terrain")] = False
    out["chg/micro"] = float((P[allm] == Yn[allm]).mean())
    # frames where a chef moved: each chef's most likely tile (argmax of the player head) is its true tile
    pk = targets.index("player"); N = len(P)
    moved = ((Yn[:, pk] != Yt[:, pk]) & (Yn[:, pk] >= 0)).reshape(N, -1).any(1)
    valid = (Yn[:, pk] >= 0).reshape(N, -1); ok = np.ones(N, bool)
    for c in (1, 2):
        pr = np.where(valid, PP[:, c].reshape(N, -1), -1).argmax(1); gt = (Yn[:, pk] == c).reshape(N, -1).argmax(1)
        ok &= pr == gt
    out["move_frames/both_chefs_correct"] = float(ok[moved].mean()); out["move_frames/n"] = int(moved.sum())
    return out


def psnr(a, b, mask=None):
    se = (a - b).pow(2).mean(1)  # (B,H,W)
    if mask is not None:
        return se[mask].sum().item(), int(mask.sum())
    return se.sum().item(), se.numel()


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", required=True); ap.add_argument("--data", default=D224)
    ap.add_argument("--out", default="/workspace/overcook/results3d/nextframe")
    ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    A = ap.parse_args(); torch.manual_seed(0); np.random.seed(0); dev = "cuda"
    run = os.path.join(A.out, A.enc); os.makedirs(run, exist_ok=True)
    d = Data(A.data); gh, gw = d.grid_hw; ncls, targets = d.ncls, d.targets
    imgs_n = NpyRows(os.path.join(A.data, "imgs_next.npy"))
    Lt = np.load(os.path.join(A.data, "labels.npy")); Ln = np.load(os.path.join(A.data, "labels_next.npy"))
    ACT = np.load(os.path.join(A.data, "act.npy")).astype(np.int64)
    BX = torch.from_numpy(d.boxes).float(); BXn = torch.from_numpy(np.load(os.path.join(A.data, "boxes_next.npy"))).float()
    itr = d.idx("train")
    state_mode = A.enc == "state"

    # ---------------- build
    if state_mode:
        C = sum(ncls)
        preds = {"act": Predictor(C, C, residual=False).to(dev), "noact": Predictor(C, C, residual=False).to(dev)}
        mods = nn.ModuleDict(preds)
    else:
        enc = make_encoder(A.enc, d.grid_hw).to(dev).eval()
        for p in enc.parameters():
            p.requires_grad_(False)
        X = d.imgs.to_gpu(itr, dev); Xn = imgs_n.to_gpu(itr, dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            f = torch.cat([enc(normalize(X[i:i + 64])).float() for i in range(0, 2048, 64)])
        mu, sd = f.mean((0, 2, 3), keepdim=True), f.std((0, 2, 3), keepdim=True) + 1e-4
        C, stride = f.shape[1], 224 // f.shape[-1]; del f
        print(f"encoder {A.enc}: latent {C}x{224 // stride}x{224 // stride}", flush=True)

        @torch.no_grad()
        def encode(x):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return (enc(normalize(x)).float() - mu) / sd

        preds = {"act": Predictor(C, C).to(dev), "noact": Predictor(C, C).to(dev)}
        R = Readout(C, ncls, gh, gw).to(dev); Dec = Decoder(C, stride).to(dev)
        mods = nn.ModuleDict({**preds, "R": R, "D": Dec})

    opt = torch.optim.AdamW(mods.parameters(), lr=A.lr, weight_decay=0.01)
    steps = A.epochs * math.ceil(len(itr) / A.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=A.lr, total_steps=steps, pct_start=0.05)
    Yt_tr = torch.from_numpy(Lt[itr].astype(np.int64)).to(dev); Yn_tr = torch.from_numpy(Ln[itr].astype(np.int64)).to(dev)
    A_tr = torch.from_numpy(ACT[itr]).to(dev); BX_tr, BXn_tr = BX[itr].to(dev), BXn[itr].to(dev)

    # ---------------- train
    for ep in range(A.epochs):
        mods.train(); t0 = time.time(); agg = {}
        perm = torch.randperm(len(itr), device=dev)
        for s in range(0, len(perm), A.bs):
            b = perm[s:s + A.bs]; aoh = act_oh(A_tr[b]); L = {}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if state_mode:
                    st = onehot_state(Yt_tr[b], ncls)
                    for k, P in preds.items():
                        lg = list(torch.split(P(st, aoh if k == "act" else torch.zeros_like(aoh)).float(), ncls, 1))
                        L[k] = loss_fn(lg, Yn_tr[b])
                else:
                    zt, zn = encode(X[b]), encode(Xn[b])
                    for k, P in preds.items():
                        L[k] = F.mse_loss(P(zt, aoh if k == "act" else torch.zeros_like(aoh)).float(), zn)
                    zz = torch.cat([zt, zn]); L["R"] = loss_fn(R(zz, torch.cat([BX_tr[b], BXn_tr[b]])), torch.cat([Yt_tr[b], Yn_tr[b]]))
                    tgt = torch.cat([X[b], Xn[b]]).permute(0, 3, 1, 2).float() / 255.0
                    L["D"] = F.l1_loss(Dec(zz).float(), tgt)
            loss = sum(L.values()); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            for k, v in L.items():
                agg[k] = agg.get(k, 0) + v.item()
        nb = math.ceil(len(itr) / A.bs)
        print(f"ep {ep:2d} " + " ".join(f"{k} {v / nb:.4f}" for k, v in agg.items()) + f" ({time.time() - t0:.0f}s)", flush=True)
    if not state_mode:
        del X, Xn
    torch.cuda.empty_cache(); mods.eval()
    torch.save({"mods": mods.state_dict(), "mu": None if state_mode else mu.cpu(), "sd": None if state_mode else sd.cpu()},
               os.path.join(run, "model.pt"))

    # ---------------- judge (independent state reader for decoded images)
    if not state_mode:
        ck = torch.load(JUDGE, map_location="cpu")
        jenc = build_encoder("cnn8", d.grid_hw); jenc.load_state_dict(ck["enc"]); jenc.to_grid = lambda f: f
        jhead = Head(256, ncls, "linear"); jhead.load_state_dict(ck["head"]); jenc, jhead = jenc.to(dev).eval(), jhead.to(dev).eval()

        def judge(img01, bx):  # img01: (B,3,H,W) in [0,1]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return jhead(tile_feats(jenc, img01.permute(0, 2, 3, 1) * 255.0, rois_from(bx), gh, gw))

    # ---------------- evaluate
    res = {"args": vars(A)}; rng = np.random.default_rng(0)
    for sp in SPLITS:
        ix = d.idx(sp); Yt, Yn = Lt[ix].astype(np.int64), Ln[ix].astype(np.int64)
        Aev = torch.from_numpy(ACT[ix]); Ash = Aev[torch.from_numpy(rng.permutation(len(ix)))]
        out = {}; lat = {}; pix = {}
        add = lambda name, lg: out.setdefault(name, []).append(to_pred(lg))
        with torch.no_grad():
            if state_mode:
                for s in range(0, len(ix), 256):
                    st = onehot_state(torch.from_numpy(Yt[s:s + 256]).to(dev), ncls)
                    a, ash = act_oh(Aev[s:s + 256].to(dev)), act_oh(Ash[s:s + 256].to(dev))
                    for name, P, aa in (("pred_act", preds["act"], a), ("pred_act_shuffled", preds["act"], ash),
                                        ("pred_noact", preds["noact"], torch.zeros_like(a))):
                        add(name, list(torch.split(P(st, aa).float(), ncls, 1)))
            else:
                xt_all = d.imgs.to_gpu(ix, dev); xn_all = imgs_n.to_gpu(ix, dev)
                for s in range(0, len(ix), 128):
                    xt, xn = xt_all[s:s + 128], xn_all[s:s + 128]; bt, bn = BX[ix[s:s + 128]].to(dev), BXn[ix[s:s + 128]].to(dev)
                    a, ash = act_oh(Aev[s:s + 128].to(dev)), act_oh(Ash[s:s + 128].to(dev))
                    zt, zn = encode(xt), encode(xn)
                    Z = {"real_next": zn, "copy": zt, "pred_act": preds["act"](zt, a).float(),
                         "pred_act_shuffled": preds["act"](zt, ash).float(), "pred_noact": preds["noact"](zt, torch.zeros_like(a)).float()}
                    for name, z in Z.items():
                        add(name, R(z, bn))
                        if name != "real_next":
                            e = (z - zn).pow(2).mean().item(); lat[name] = lat.get(name, 0) + e * len(z)
                    It, In = xt.permute(0, 3, 1, 2).float() / 255.0, xn.permute(0, 3, 1, 2).float() / 255.0
                    chg = (In - It).abs().amax(1) > 0.08  # pixels that change between t and t+1
                    imgs = {"recon_t": (Dec(zt), It, None), "recon_next": (Dec(zn), In, None),
                            "pred_act": (Dec(Z["pred_act"]), In, chg), "pred_noact": (Dec(Z["pred_noact"]), In, chg),
                            "copy_pixels": (It, In, chg), "copy_decoded": (Dec(zt), In, chg)}
                    for name, (im, ref, m) in imgs.items():
                        for tag, mm in (("all", None), ("changed", m)):
                            if tag == "changed" and m is None:
                                continue
                            se, n = psnr(im.float(), ref, mm); k = f"{name}/{tag}"
                            pix[k] = (pix.get(k, (0, 0))[0] + se, pix.get(k, (0, 0))[1] + n)
                        if name in ("recon_next", "pred_act", "pred_noact", "copy_pixels"):
                            add("judge/" + name, judge(im.float(), bn))
                del xt_all, xn_all; torch.cuda.empty_cache()
        m = {}
        for name, lst in out.items():
            P = torch.cat([p for p, _ in lst]).numpy(); PP = torch.cat([q for _, q in lst]).float().numpy()
            cm = compute_metrics(P, PP, Yn, targets, ncls)
            m[name] = {"score": cm["score"], "player_loc": cm["player_loc/acc"], "exact": cm["state_exact_dec"],
                       **changed_metrics(P, PP, Yt, Yn, targets)}
        for name, v in lat.items():
            m.setdefault("latent_mse", {})[name] = v / len(ix)
        for k, (se, n) in pix.items():
            m.setdefault("psnr", {})[k] = float(10 * np.log10(1.0 / max(se / max(n, 1), 1e-10)))
        res[sp] = m
        print(f"== {sp}")
        for name, v in m.items():
            if isinstance(v, dict) and "score" in v:
                print(f"  {name:26s} score {v['score']:.3f}  changed macro {v['chg/macro']:.3f} micro {v['chg/micro']:.3f}  "
                      f"move-frames {v['move_frames/both_chefs_correct']:.3f}")
        if "psnr" in m:
            print("  psnr " + " ".join(f"{k} {v:.2f}" for k, v in m["psnr"].items()))
            print("  latent mse " + " ".join(f"{k} {v:.3f}" for k, v in m["latent_mse"].items()))
    json.dump(res, open(os.path.join(run, "results.json"), "w"), indent=1)
    if not state_mode:  # example frames for figures (same frames for every encoder)
        ix = example_idx(d, Lt, Ln)
        with torch.no_grad():
            xt, xn = d.imgs.to_gpu(ix, dev), imgs_n.to_gpu(ix, dev); a = act_oh(torch.from_numpy(ACT[ix]).to(dev))
            zt, zn = encode(xt), encode(xn)
            u8 = lambda im: (im.float().clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            np.savez_compressed(os.path.join(run, "examples.npz"), idx=ix, act=ACT[ix], x_t=xt.cpu().numpy(), x_next=xn.cpu().numpy(),
                                recon_t=u8(Dec(zt)), recon_next=u8(Dec(zn)), pred_act=u8(Dec(preds["act"](zt, a))),
                                pred_noact=u8(Dec(preds["noact"](zt, torch.zeros_like(a)))))


def example_idx(d, Lt, Ln, per=3):
    """Sorted test-frame indices: chef moves, held object changes (interact), pot changes."""
    from render_dataset import CH
    ix = d.idx("test"); rng = np.random.default_rng(1); pick = []
    ch = lambda c: ((Ln[ix, CH[c]] != Lt[ix, CH[c]]) & (Ln[ix, CH[c]] >= 0) & (Lt[ix, CH[c]] >= 0)).reshape(len(ix), -1).any(1)
    for m in (ch("player") & ~ch("held"), ch("held"), ch("pot_n") | ch("pot_status")):
        cand = ix[m & ~np.isin(ix, pick)]; pick += list(rng.choice(cand, per, replace=False))
    return np.sort(np.array(pick))


if __name__ == "__main__":
    main()
