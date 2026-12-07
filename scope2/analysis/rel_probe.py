"""Scene-understanding probes beyond per-tile recognition.

Tasks
  rel     : relational / decision-relevant labels from rel_labels.npy (distances, reachability, blocking, facing,
            interaction outcome, who-is-closer, counts). Single frame.
  invdyn  : inverse dynamics. Frames t and t+1 -> each player's action. Loss/metric use the SET of actions
            consistent with the observed transition (act_mask.npy), so visually indistinguishable actions are not errors.

Inputs
  feats:<tag>   frozen cached tile features data/feats/<tag>_timer.npy (+ <tag>_next.npy for invdyn, built on demand)
  oracle        ground-truth per-tile symbolic state (one-hot of labels.npy) -> upper bound for the head
  e2e:cnn       SmallCNN trained end-to-end from pixels

Heads
  grid  : recurrent 3x3-conv message passing (16 steps, no absolute positions) + attention read-out  [default]
  attn  : 4-layer transformer over the 65 tile tokens + 3 query tokens [global, p0, p1]
  pool  : masked mean+max pooling over tiles -> MLP (no spatial reasoning; control)
"""
import argparse, json, os, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

from encoders import build_encoder, normalize, SmallCNN
from probe import Data, NpyRows, macro_f1
from shift_eval import tile_feats, rois_from

GROUPS = {
    "distance": lambda c: "_dist_" in c,
    "relation": lambda c: c.startswith("closer_") or c in ("players_adjacent", "players_connected") or c.endswith("partner_blocks"),
    "affordance": lambda c: c.endswith("_facing") or "_interact_" in c,
    "counting": lambda c: c.startswith("n_"),
}


# ---------------------------------------------------------------- inputs
def onehot_state(Y, ncls):
    """Y: (N,K,H,W) int8 per-tile labels -> (N,sum(ncls),H,W) float16 one-hot (ignored -> zeros)."""
    outs = []
    for k, n in enumerate(ncls):
        y = torch.from_numpy(np.asarray(Y[:, k]).astype(np.int64))
        oh = F.one_hot(y.clamp(min=0), n).permute(0, 3, 1, 2).float() * (y >= 0).unsqueeze(1).float()
        outs.append(oh.half())
    return torch.cat(outs, 1)


@torch.no_grad()
def cache_next(tag, enc_name, layer, data, path, dev, src="imgs_next.npy", box_src="boxes_next.npy"):
    """Tile features of every frame in data.root/src. 3D renders: ROI-pooled in the per-frame boxes of box_src."""
    imgs = NpyRows(os.path.join(data.root, src))
    enc = build_encoder(enc_name, data.grid_hw, layer).to(dev).eval()
    N = len(imgs); H, W = data.grid_hw
    bxs = np.load(os.path.join(data.root, box_src)) if data.boxes is not None else None
    if bxs is not None:
        enc.to_grid = lambda f: f
    out = np.lib.format.open_memmap(path + ".tmp.npy", "w+", np.float16, (N, enc.out_dim, H, W))
    for s in range(0, N, 128):
        x = torch.from_numpy(np.ascontiguousarray(imgs[s:s + 128])).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if bxs is not None:
                f = tile_feats(enc, x, rois_from(torch.from_numpy(bxs[s:s + 128]).to(dev)), H, W)
            else:
                f = enc(normalize(x))
            out[s:s + 128] = f.float().cpu().numpy().astype(np.float16)
    out.flush(); del out; os.rename(path + ".tmp.npy", path)
    del enc; torch.cuda.empty_cache()


TAG2ENC = {"dinov3_vitb16_3": ("dinov3_vitb16", "3"), "dinov3_vitb16_6": ("dinov3_vitb16", "6"),
           "dinov3_vitb16_9": ("dinov3_vitb16", "9"), "dinov3_vitb16_last": ("dinov3_vitb16", None),
           "resnet18_layer3": ("resnet18", "layer3"), "resnet18_last": ("resnet18", None),
           "raw_8": ("raw", "8"), "raw_32": ("raw", "32")}


# ---------------------------------------------------------------- model
class AttnHead(nn.Module):
    def __init__(self, in_dim, n_tokens, outs_g, outs_p, d=256, layers=4):
        super().__init__()
        self.bn = nn.BatchNorm2d(in_dim, affine=False)
        self.proj = nn.Conv2d(in_dim, d, 1)
        self.pos = nn.Parameter(torch.randn(1, n_tokens, d) * 0.02)
        self.q = nn.Parameter(torch.randn(1, 3, d) * 0.02)
        L = nn.TransformerEncoderLayer(d, 8, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(L, layers)
        self.norm = nn.LayerNorm(d)
        self.g = nn.Linear(d, sum(outs_g)) if outs_g else None
        self.p = nn.Linear(d, sum(outs_p)) if outs_p else None
        self.outs_g, self.outs_p = outs_g, outs_p

    def forward(self, f, valid):
        B = f.shape[0]
        t = self.proj(self.bn(f.float())).flatten(2).transpose(1, 2) + self.pos
        x = torch.cat([self.q.expand(B, -1, -1), t], 1)
        pad = torch.cat([torch.zeros(B, 3, dtype=torch.bool, device=f.device), ~valid.flatten(1)], 1)
        x = self.norm(self.tf(x, src_key_padding_mask=pad))
        g = torch.split(self.g(x[:, 0]), self.outs_g, 1) if self.g is not None else []
        p0 = torch.split(self.p(x[:, 1]), self.outs_p, 1) if self.p is not None else []
        p1 = torch.split(self.p(x[:, 2]), self.outs_p, 1) if self.p is not None else []
        return g, p0, p1


class GridHead(nn.Module):
    """Recurrent conv message passing on the tile grid (shared 3x3 conv applied R times; no absolute positions),
    then attention read-out by 3 learned queries [global, p0, p1]. Generalizes BFS-like computations to new layouts."""

    def __init__(self, in_dim, n_tokens, outs_g, outs_p, d=128, iters=16, **_):
        super().__init__()
        self.bn = nn.BatchNorm2d(in_dim, affine=False)
        self.proj = nn.Sequential(nn.Conv2d(in_dim, d, 1), nn.GELU(), nn.Conv2d(d, d, 1))
        self.step = nn.Sequential(nn.Conv2d(2 * d, d, 3, padding=1), nn.GroupNorm(8, d), nn.GELU(), nn.Conv2d(d, d, 1))
        self.iters = iters
        self.q = nn.Parameter(torch.randn(1, 3, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, 8, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.g = nn.Linear(d, sum(outs_g)) if outs_g else None
        self.p = nn.Linear(d, sum(outs_p)) if outs_p else None
        self.outs_g, self.outs_p = outs_g, outs_p

    def forward(self, f, valid):
        v = valid.unsqueeze(1).float()
        x0 = self.proj(self.bn(f.float())) * v
        h = x0
        for _ in range(self.iters):  # input injection + residual recurrence
            h = (h + self.step(torch.cat([h, x0], 1))) * v
        t = h.flatten(2).transpose(1, 2)
        B = f.shape[0]
        o, _ = self.attn(self.q.expand(B, -1, -1), t, t, key_padding_mask=~valid.flatten(1))
        o = self.mlp(self.norm(o)) + o
        g = torch.split(self.g(o[:, 0]), self.outs_g, 1) if self.g is not None else []
        p0 = torch.split(self.p(o[:, 1]), self.outs_p, 1) if self.p is not None else []
        p1 = torch.split(self.p(o[:, 2]), self.outs_p, 1) if self.p is not None else []
        return g, p0, p1


class PoolHead(nn.Module):
    def __init__(self, in_dim, n_tokens, outs_g, outs_p, d=256, **_):
        super().__init__()
        self.bn = nn.BatchNorm2d(in_dim, affine=False)
        self.proj = nn.Sequential(nn.Conv2d(in_dim, d, 1), nn.GELU())
        self.mlp = nn.Sequential(nn.Linear(2 * d, d), nn.GELU())
        self.g = nn.Linear(d, sum(outs_g)) if outs_g else None
        self.p0 = nn.Linear(d, sum(outs_p)) if outs_p else None
        self.p1 = nn.Linear(d, sum(outs_p)) if outs_p else None
        self.outs_g, self.outs_p = outs_g, outs_p

    def forward(self, f, valid):
        t = self.proj(self.bn(f.float())).flatten(2)  # B,d,T
        v = valid.flatten(1).unsqueeze(1).float()
        mean = (t * v).sum(2) / v.sum(2).clamp(min=1); mx = (t + (v - 1) * 1e4).max(2).values
        h = self.mlp(torch.cat([mean, mx], 1))
        sp = lambda lin, o: torch.split(lin(h), o, 1) if lin is not None else []
        return sp(self.g, self.outs_g), sp(self.p0, self.outs_p), sp(self.p1, self.outs_p)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/workspace/overcook/data/probe_v1")
    ap.add_argument("--feats", default="/workspace/overcook/data/feats")
    ap.add_argument("--out", default="/workspace/overcook/results_rel")
    ap.add_argument("--task", choices=["rel", "invdyn"], required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--head", choices=["grid", "attn", "pool"], default="grid")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    A = ap.parse_args()
    torch.manual_seed(A.seed); np.random.seed(A.seed); dev = "cuda"
    data = Data(A.data, timer=True)
    e2e = A.input.startswith("e2e:")
    A.epochs = A.epochs or (25 if e2e else 40)
    name = f"{A.task}_{A.input.replace(':', '-')}_{A.head}" + (f"_s{A.seed}" if A.seed else "")
    run_dir = os.path.join(A.out, name); os.makedirs(run_dir, exist_ok=True); print("run:", name)

    # ---- targets
    if A.task == "rel":
        rs = json.load(open(os.path.join(A.data, "rel_spec.json")))["cols"]; cols = list(rs)
        R = np.load(os.path.join(A.data, "rel_labels.npy")).astype(np.int64)
        pbase = sorted({c[3:] for c in cols if c.startswith("p0_")}, key=lambda b: cols.index("p0_" + b))
        gcols = [c for c in cols if not c.startswith(("p0_", "p1_"))]
        outs_g = [len(rs[c]) for c in gcols]; outs_p = [len(rs["p0_" + b]) for b in pbase]
        tgt_cols = gcols + [f"p0_{b}" for b in pbase] + [f"p1_{b}" for b in pbase]
        Yall = np.stack([R[:, cols.index(c)] for c in tgt_cols], 1)
        ncls = outs_g + outs_p + outs_p
    else:
        tgt_cols = ["p0_action", "p1_action"]; outs_g = []; outs_p = [6]; ncls = [6, 6]
        Yall = np.load(os.path.join(A.data, "act.npy")).astype(np.int64)
        Mall = np.load(os.path.join(A.data, "act_mask.npy")).astype(np.int64)
    valid_all = np.asarray(data.labels[:, data.targets.index("terrain")]) >= 0  # (N,H,W) in-grid tiles
    idx = {s: data.idx(s) for s in ["train", "val", "test", "test_layout"]}

    # ---- inputs
    if A.input == "oracle":
        X = onehot_state(data.labels, data.ncls)  # CPU fp16
        Xn = None
        if A.task == "invdyn":
            raise SystemExit("oracle invdyn not supported (needs next-state labels)")
        in_dim = X.shape[1]
    elif A.input.startswith("feats:"):
        tag = A.input.split(":", 1)[1]
        pt = os.path.join(A.feats, f"{tag}_timer.npy")
        if not os.path.exists(pt) and tag in TAG2ENC:  # build on demand
            os.makedirs(A.feats, exist_ok=True)
            cache_next(tag, *TAG2ENC[tag], data, pt, dev, src=os.path.basename(data.img_file), box_src="boxes.npy")
        X = torch.from_numpy(np.asarray(NpyRows(pt)[0:len(NpyRows(pt))]))
        Xn = None
        if A.task == "invdyn":
            pn = os.path.join(A.feats, f"{tag}_next.npy")
            if not os.path.exists(pn):
                cache_next(tag, *TAG2ENC[tag], data, pn, dev)
            Xn = torch.from_numpy(np.asarray(NpyRows(pn)[0:len(NpyRows(pn))]))
        in_dim = X.shape[1] * (2 if Xn is not None else 1)
    else:
        roi = data.boxes is not None
        enc = (build_encoder("cnn8", data.grid_hw) if roi else SmallCNN(data.grid_hw)).to(dev)
        if roi:  # 3D renders: stride-8 CNN, ROI-pooled in per-frame tile boxes
            enc.to_grid = lambda f: f
            bx_all = torch.from_numpy(data.boxes)
            bxn_all = torch.from_numpy(np.load(os.path.join(A.data, "boxes_next.npy"))) if A.task == "invdyn" else None
        imgs = NpyRows(data.img_file)
        imgs_n = NpyRows(os.path.join(A.data, "imgs_next.npy")) if A.task == "invdyn" else None
        in_dim = enc.out_dim * (2 if A.task == "invdyn" else 1)
    Head = {"attn": AttnHead, "pool": PoolHead, "grid": GridHead}[A.head]
    head = Head(in_dim, data.grid_hw[0] * data.grid_hw[1], outs_g, outs_p).to(dev)

    if not e2e:  # keep the split tensors on GPU
        G = {s: X[i].to(dev) for s, i in idx.items()}
        Gn = {s: Xn[i].to(dev) for s, i in idx.items()} if Xn is not None else None
        del X, Xn
    else:
        RAM = {s: imgs.to_gpu(i, dev) for s, i in idx.items()}  # uint8 on GPU
        RAMn = {s: imgs_n.to_gpu(i, dev) for s, i in idx.items()} if imgs_n is not None else None
        if roi:
            BXg = {s: bx_all[i].to(dev) for s, i in idx.items()}
            BXn = {s: bxn_all[i].to(dev) for s, i in idx.items()} if bxn_all is not None else None
    Yg = {s: torch.from_numpy(Yall[i]).to(dev) for s, i in idx.items()}
    Mg = {s: torch.from_numpy(Mall[i]).to(dev) for s, i in idx.items()} if A.task == "invdyn" else None
    Vg = {s: torch.from_numpy(valid_all[i]).to(dev) for s, i in idx.items()}

    def features(split, b, train):
        if not e2e:
            f = G[split][b]
            return torch.cat([f, Gn[split][b]], 1) if Gn is not None else f
        x = RAM[split][b]
        gh, gw = data.grid_hw
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if roi:
                f = tile_feats(enc, x, rois_from(BXg[split][b]), gh, gw)
                if RAMn is not None:
                    f = torch.cat([f, tile_feats(enc, RAMn[split][b], rois_from(BXn[split][b]), gh, gw)], 1)
            else:
                f = enc(normalize(x))
                if RAMn is not None:
                    f = torch.cat([f, enc(normalize(RAMn[split][b]))], 1)
        return f.float()

    def forward(split, b, train):
        g, p0, p1 = head(features(split, b, train), Vg[split][b])
        return list(g) + list(p0) + list(p1)

    def loss_fn(logits, split, b):
        L = []
        if A.task == "invdyn":
            for i, lg in enumerate(logits):
                m = Mg[split][b, i]
                bits = ((m.unsqueeze(1) >> torch.arange(6, device=dev)) & 1).bool()
                lp = lg.float().log_softmax(1)
                L.append(-(torch.logsumexp(lp.masked_fill(~bits, -1e9), 1)).mean())
        else:
            y = Yg[split][b]
            for k, lg in enumerate(logits):
                if (y[:, k] >= 0).any():
                    L.append(F.cross_entropy(lg.float(), y[:, k], ignore_index=-1))
        return torch.stack(L).mean()

    params = list(head.parameters()) + (list(enc.parameters()) if e2e else [])
    opt = torch.optim.AdamW(params, lr=A.lr, weight_decay=0.05)
    bs = 64 if e2e else 256
    steps = A.epochs * int(np.ceil(len(idx["train"]) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=A.lr, total_steps=steps, pct_start=0.05)

    @torch.no_grad()
    def predict(split):
        head.eval(); enc.eval() if e2e else None
        P = []
        for s in range(0, len(idx[split]), 512):
            b = torch.arange(s, min(s + 512, len(idx[split])), device=dev)
            P.append(torch.stack([lg.argmax(1) for lg in forward(split, b, False)], 1).cpu())
        return torch.cat(P).numpy()

    def metrics(split, P):
        m = {}
        if A.task == "invdyn":
            M = Mall[idx[split]]; Y = Yall[idx[split]]
            for i in range(2):
                ok = (M[:, i] >> P[:, i]) & 1
                unamb = np.array([bin(x).count("1") == 1 for x in M[:, i]])
                m[f"p{i}/set_acc"] = float(ok.mean())
                m[f"p{i}/f1_unambiguous"] = macro_f1(P[unamb, i], Y[unamb, i], 6)
                m[f"p{i}/set_acc_moving"] = float(ok[Y[:, i] != 4].mean())  # frames where the player did not 'stay'
            m["set_acc"] = (m["p0/set_acc"] + m["p1/set_acc"]) / 2
            m["f1_unambiguous"] = (m["p0/f1_unambiguous"] + m["p1/f1_unambiguous"]) / 2
            m["set_acc_moving"] = (m["p0/set_acc_moving"] + m["p1/set_acc_moving"]) / 2
            m["score"] = m["f1_unambiguous"]
            return m
        Y = Yall[idx[split]]
        for k, c in enumerate(tgt_cols):
            v = Y[:, k] >= 0
            if v.sum():
                m[f"{c}/acc"] = float((P[v, k] == Y[v, k]).mean()); m[f"{c}/f1"] = macro_f1(P[v, k], Y[v, k], ncls[k])
        for gname, fn in GROUPS.items():
            vals = [m[f"{c}/f1"] for c in tgt_cols if fn(c) and f"{c}/f1" in m]
            m[f"group/{gname}"] = float(np.nanmean(vals))
        m["score"] = float(np.nanmean([m[f"group/{g}"] for g in GROUPS]))
        return m

    best, best_state, hist = -1, None, []
    for ep in range(A.epochs):
        head.train(); enc.train() if e2e else None
        t0, tot, nb = time.time(), 0.0, 0
        perm = torch.randperm(len(idx["train"]), device=dev)
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]
            loss = loss_fn(forward("train", b, True), "train", b)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += loss.item(); nb += 1
        mv = metrics("val", predict("val"))
        hist.append(dict(epoch=ep, loss=tot / nb, val_score=mv["score"]))
        print(f"ep {ep:2d} loss {tot/nb:.4f} val {mv['score']:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if mv["score"] > best:
            best = mv["score"]
            best_state = {"head": {k: v.clone() for k, v in head.state_dict().items()},
                          "enc": {k: v.clone() for k, v in enc.state_dict().items()} if e2e else None}
    head.load_state_dict(best_state["head"])
    if e2e:
        enc.load_state_dict(best_state["enc"])
    res = {"args": vars(A), "best_val": best, "targets": tgt_cols}
    for sp in ["val", "test", "test_layout"]:
        P = predict(sp); res[sp] = metrics(sp, P)
        np.savez_compressed(os.path.join(run_dir, f"pred_{sp}.npz"), pred=P.astype(np.int8), idx=idx[sp])
    json.dump(res, open(os.path.join(run_dir, "results.json"), "w"), indent=1)
    pd.DataFrame(hist).to_csv(os.path.join(run_dir, "history.csv"), index=False)
    keys = ["score"] + ([f"group/{g}" for g in GROUPS] if A.task == "rel" else ["set_acc", "set_acc_moving", "f1_unambiguous"])
    print(json.dumps({sp: {k: round(res[sp][k], 4) for k in keys} for sp in ["test", "test_layout"]}, indent=1))


if __name__ == "__main__":
    main()
