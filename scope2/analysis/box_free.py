"""Grid-unaware ("box-free") state readout on 3D renders.

Unlike probe.py, the network is NOT told where the tiles are: it sees the whole frame and must output the per-tile
labels of the kitchen grid itself. A query decoder with one learned query per grid cell (5x13) cross-attends to the
encoder's feature map (plus a 2D sinusoidal encoding of IMAGE position). Nothing tells it where the camera is, so a
model trained with the fixed camera can only use the tile positions it saw during training.

Encoders: raw8 (raw 8x8 pixel patches, no network), cnn8 (SmallCNN stride 8, trained end-to-end),
          dino3 (DINOv3-B block 3, frozen),
          impala64 (the team policy's IMPALA ResNet, VLR_final src/overcooked_rl/models.py, on frames resized to 64x64).
Usage: python box_free.py --enc raw8 --train /workspace/overcook/data/probe3d_224 \
           --eval /workspace/overcook/data/probe3d_224 /workspace/overcook/data/probe3d_224_follow --name raw8_fixed
"""
import argparse, json, math, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

from encoders import build_encoder, normalize
from probe import Data, loss_fn, compute_metrics

EVAL_SPLITS = ["test", "test_layout"]


def pe2d(h, w, d, dev):
    """(h*w, d) sinusoidal encoding of normalised image coordinates."""
    ys, xs = torch.meshgrid(torch.linspace(0, 1, h, device=dev), torch.linspace(0, 1, w, device=dev), indexing="ij")
    f = torch.exp(torch.arange(0, d // 4, device=dev) * (-math.log(1000.0) / (d // 4)))
    out = [torch.sin(xs.flatten()[:, None] * f * 100), torch.cos(xs.flatten()[:, None] * f * 100),
           torch.sin(ys.flatten()[:, None] * f * 100), torch.cos(ys.flatten()[:, None] * f * 100)]
    return torch.cat(out, 1)


class QueryHead(nn.Module):
    def __init__(self, in_dim, ncls, gh, gw, d=256, layers=3):
        super().__init__()
        self.ncls, self.gh, self.gw, self.d = ncls, gh, gw, d
        self.bn = nn.BatchNorm2d(in_dim, affine=False)
        self.proj = nn.Linear(in_dim, d)
        self.q = nn.Parameter(torch.randn(gh * gw, d) * 0.02)
        L = nn.TransformerDecoderLayer(d, 8, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(L, layers)
        self.out = nn.Linear(d, sum(ncls))

    def forward(self, fmap):
        B, C, h, w = fmap.shape
        t = self.proj(self.bn(fmap.float()).flatten(2).transpose(1, 2)) + pe2d(h, w, self.d, fmap.device)
        o = self.out(self.dec(self.q.expand(B, -1, -1), t))  # (B, gh*gw, sum ncls)
        o = o.transpose(1, 2).reshape(B, -1, self.gh, self.gw)
        return list(torch.split(o, self.ncls, 1))


class Raw8(nn.Module):
    out_dim = 192

    def forward(self, x):
        return F.pixel_unshuffle(x, 8)


class _Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv0 = nn.Conv2d(c, c, 3, padding=1); self.conv1 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.conv1(torch.relu(self.conv0(torch.relu(x))))


class _Stage(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.conv = nn.Conv2d(i, o, 3, padding=1); self.pool = nn.MaxPool2d(3, stride=2, padding=1)
        self.res0, self.res1 = _Res(o), _Res(o)

    def forward(self, x):
        return self.res1(self.res0(self.pool(self.conv(x))))


class Impala64(nn.Module):
    """Policy encoder copied from VLR_final ImpalaResNetEncoder (stages 16/32/32, no BN), without its flatten + fc:
    the 8x8x32 map before flattening feeds the query head. Input is resized to 64x64 and scaled to [0, 1] as in the
    policy (its renderer draws 64x64 directly; here 224 frames are area-downsampled)."""
    out_dim = 32

    def __init__(self, size=64, channels=(16, 32, 32)):
        super().__init__()
        self.size = size; c = 3; st = []
        for ch in channels:
            st.append(_Stage(c, ch)); c = ch
        self.stack = nn.Sequential(*st, nn.ReLU())

    def forward(self, x):  # x: ImageNet-normalised (B, 3, H, W) from encoders.normalize
        m = torch.tensor((0.485, 0.456, 0.406), device=x.device).view(1, 3, 1, 1)
        s = torch.tensor((0.229, 0.224, 0.225), device=x.device).view(1, 3, 1, 1)
        x = F.interpolate((x.float() * s + m).clamp(0, 1), size=(self.size, self.size), mode="area")
        return self.stack(x)


def make_encoder(name, grid_hw):
    if name == "impala64":
        return Impala64(), True
    if name == "raw8":
        return Raw8(), False
    if name == "cnn8":
        e = build_encoder("cnn8", grid_hw); e.to_grid = lambda f: f; return e, True
    if name == "dino3":
        e = build_encoder("dinov3_vitb16", grid_hw, "3"); e.to_grid = lambda f: f
        for p in e.parameters():
            p.requires_grad_(False)
        return e, False
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", required=True); ap.add_argument("--train", required=True)
    ap.add_argument("--eval", nargs="+", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="/workspace/overcook/results3d/boxfree")
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--enc_lr", type=float, default=1e-3)
    ap.add_argument("--save", action="store_true", help="also write model.pt (encoder + query head)")
    A = ap.parse_args(); torch.manual_seed(0); np.random.seed(0); dev = "cuda"
    run = os.path.join(A.out, A.name); os.makedirs(run, exist_ok=True)
    tr = Data(A.train)
    enc, trainable = make_encoder(A.enc, tr.grid_hw); enc = enc.to(dev)
    head = QueryHead(enc.out_dim, tr.ncls, *tr.grid_hw).to(dev)
    itr = tr.idx("train"); iva = tr.idx("val")
    X = tr.imgs.to_gpu(itr, dev); Y = torch.from_numpy(np.asarray(tr.labels[itr]).astype(np.int64)).to(dev)
    Xv = tr.imgs.to_gpu(iva, dev); Yv = np.asarray(tr.labels[iva]).astype(np.int64)
    params = [{"params": head.parameters(), "lr": A.lr}] + ([{"params": enc.parameters(), "lr": A.enc_lr}] if trainable else [])
    opt = torch.optim.AdamW(params, weight_decay=0.05)
    steps = A.epochs * math.ceil(len(itr) / A.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in params], total_steps=steps, pct_start=0.05)

    def fwd(x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.set_grad_enabled(torch.is_grad_enabled() and trainable):
                f = enc(normalize(x))
            return head(f.float())

    @torch.no_grad()
    def predict(Ximgs, bs=256):
        head.eval(); enc.eval(); P, PP = [], []
        for s in range(0, len(Ximgs), bs):
            lg = fwd(Ximgs[s:s + bs])
            P.append(torch.stack([l.argmax(1) for l in lg], 1).to(torch.int8).cpu()); PP.append(lg[1].float().softmax(1).cpu())
        return torch.cat(P).numpy(), torch.cat(PP).numpy()

    best, best_state = -1, None
    for ep in range(A.epochs):
        head.train(); enc.train(trainable); t0 = time.time(); tot = 0
        perm = torch.randperm(len(itr), device=dev)
        for s in range(0, len(perm), A.bs):
            b = perm[s:s + A.bs]
            loss = loss_fn(fwd(X[b]), Y[b]); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
        p, pp = predict(Xv); m = compute_metrics(p, pp, Yv, tr.targets, tr.ncls)
        print(f"ep {ep:2d} loss {tot / math.ceil(len(itr) / A.bs):.4f} val score {m['score']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if m["score"] > best:
            best = m["score"]
            best_state = {k: {n: v.detach().clone() for n, v in mod.state_dict().items()} for k, mod in (("head", head), ("enc", enc))}
    head.load_state_dict(best_state["head"]); enc.load_state_dict(best_state["enc"])
    del X, Xv; torch.cuda.empty_cache()
    res = {"args": vars(A), "best_val": best}
    for ev in A.eval:
        d = Data(ev); tag = os.path.basename(ev.rstrip("/"))
        for sp in EVAL_SPLITS:
            ix = d.idx(sp); Xe = d.imgs.to_gpu(ix, dev)
            p, pp = predict(Xe); del Xe; torch.cuda.empty_cache()
            m = compute_metrics(p, pp, np.asarray(d.labels[ix]).astype(np.int64), d.targets, d.ncls)
            res[f"{tag}/{sp}"] = m
            print(f"eval {tag:22s} {sp:12s} score {m['score']:.3f} exact {m['state_exact_dec']:.3f} player_loc {m['player_loc/acc']:.3f}", flush=True)
    json.dump(res, open(os.path.join(run, "results.json"), "w"), indent=1)
    if A.save:
        torch.save({"encoder": best_state["enc"], "head": best_state["head"],
                    "config": {"enc": A.enc, "grid_hw": list(tr.grid_hw), "ncls": list(tr.ncls), "train": A.train,
                               "head": {"d": head.d, "layers": len(head.dec.layers)}}, "results": res},
                   os.path.join(run, "model.pt"))


if __name__ == "__main__":
    main()
