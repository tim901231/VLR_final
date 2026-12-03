"""Train / evaluate tile-level state probes on top of vision encoders.

Modes
  frozen   : encoder frozen; features cached once to disk, probe head trained on cached features.
  finetune : encoder + head trained end-to-end (always used for `cnn`, which is trained from scratch).

Heads (applied per tile, i.e. 1x1 convs on the tile-grid feature map)
  linear   : BN(no affine) -> 1x1 conv                    (classic linear probe)
  mlp      : BN(no affine) -> 1x1 conv(256) -> GELU -> 1x1 conv
  conv3    : BN(no affine) -> 3x3 conv(256) -> GELU -> 1x1 conv   (adds neighbouring-tile context)

Example
  python probe.py --encoder dinov3_vits16 --mode frozen --head linear
  python probe.py --encoder cnn --mode finetune --head linear
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from encoders import build_encoder, normalize

EVAL_SPLITS = ["val", "test", "test_layout"]


# ---------------------------------------------------------------- data
class NpyRows:
    """Row reader for a big .npy file using plain read() instead of mmap: on this machine's overlay filesystem
    mmap page faults run at a few MB/s while read() does >1 GB/s. Supports x[i], x[a:b], x[index_array], len, shape."""

    def __init__(self, path):
        m = np.load(path, mmap_mode="r")
        self.path, self.shape, self.dtype, self.offset = path, m.shape, m.dtype, m.offset
        self.row = int(np.prod(m.shape[1:])) * m.dtype.itemsize
        del m

    def __len__(self):
        return self.shape[0]

    def _run(self, f, a, b):
        f.seek(self.offset + a * self.row)
        out = np.empty((b - a,) + self.shape[1:], self.dtype)
        mv, n = memoryview(out.reshape(-1).view(np.uint8)), 0
        while n < len(mv):  # a single read() returns at most ~2 GB on Linux
            k = f.readinto(mv[n:])
            if not k:
                raise IOError(f"short read in {self.path}")
            n += k
        return out

    def to_gpu(self, idx, dev="cuda", chunk=256):
        """Rows idx -> one uint8 CUDA tensor, streamed through a single reused host buffer (no big host allocs)."""
        idx = np.asarray(idx); out = torch.empty((len(idx),) + self.shape[1:], dtype=torch.uint8, device=dev)
        buf = np.empty(chunk * self.row, np.uint8)
        ks = np.sort(idx); assert (ks == idx).all(), "expects sorted indices"
        brk = np.where(np.diff(ks) != 1)[0] + 1; pos = 0
        with open(self.path, "rb", buffering=0) as f:
            for run in np.split(ks, brk):
                a, b = int(run[0]), int(run[-1]) + 1
                f.seek(self.offset + a * self.row)
                for s in range(a, b, chunk):
                    n = min(chunk, b - s); mv = memoryview(buf)[: n * self.row]; f.readinto(mv)
                    out[pos:pos + n] = torch.from_numpy(buf[: n * self.row].reshape((n,) + self.shape[1:])).to(dev)
                    pos += n
        return out

    def __getitem__(self, k):
        with open(self.path, "rb", buffering=0) as f:
            if isinstance(k, (int, np.integer)):
                return self._run(f, int(k), int(k) + 1)[0]
            if isinstance(k, slice):
                a, b, st = k.indices(self.shape[0]); assert st == 1
                return self._run(f, a, b).copy()
            k = np.asarray(k)
            if k.dtype == bool:
                k = np.where(k)[0]
            out = np.empty((len(k),) + self.shape[1:], self.dtype)
            if len(k) == 0:
                return out
            order = np.argsort(k, kind="stable"); ks = k[order]
            brk = np.where(np.diff(ks) != 1)[0] + 1  # contiguous runs of sorted indices
            pos = 0
            for run in np.split(ks, brk):
                out[order[pos:pos + len(run)]] = self._run(f, int(run[0]), int(run[-1]) + 1)
                pos += len(run)
            return out


class Data:
    def __init__(self, root, timer=True):
        self.root = root
        self.spec = json.load(open(os.path.join(root, "spec.json")))
        self.targets = list(self.spec["labels"])
        self.ncls = [len(v) for v in self.spec["labels"].values()]
        self.meta = pd.read_parquet(os.path.join(root, "meta.parquet"))
        self.labels = np.load(os.path.join(root, "labels.npy"), mmap_mode="r")
        self.img_file = os.path.join(root, "imgs_timer.npy" if timer else "imgs_notimer.npy")
        self.imgs = NpyRows(self.img_file)
        self.grid_hw = (self.spec["max_h"], self.spec["max_w"])
        bp = os.path.join(root, "boxes.npy")  # 3D renders: per-frame projected tile boxes (N, H*W, 4) in pixels
        self.boxes = np.load(bp) if os.path.exists(bp) else None

    def idx(self, split):
        return np.where(self.meta["split"].values == split)[0]


# ---------------------------------------------------------------- model
class Head(nn.Module):
    def __init__(self, in_dim, ncls, kind="linear", hidden=256):
        super().__init__()
        self.ncls = ncls
        out = sum(ncls)
        self.bn = nn.BatchNorm2d(in_dim, affine=False)
        if kind == "linear":
            self.f = nn.Conv2d(in_dim, out, 1)
        elif kind == "mlp":
            self.f = nn.Sequential(nn.Conv2d(in_dim, hidden, 1), nn.GELU(), nn.Conv2d(hidden, out, 1))
        elif kind == "conv3":
            self.f = nn.Sequential(nn.Conv2d(in_dim, hidden, 3, padding=1), nn.GELU(), nn.Conv2d(hidden, out, 1))
        else:
            raise ValueError(kind)

    def forward(self, feat):
        return torch.split(self.f(self.bn(feat.float())), self.ncls, dim=1)  # list of (B,C_k,H,W)


def loss_fn(logits, y):
    """y: (B,K,H,W) int64 with -1 ignore. Mean over targets of masked CE."""
    losses = []
    for k, lg in enumerate(logits):
        yk = y[:, k]
        if (yk >= 0).any():
            losses.append(F.cross_entropy(lg, yk, ignore_index=-1))
    return torch.stack(losses).mean()


# ---------------------------------------------------------------- metrics
def macro_f1(pred, gt, n):
    f1s = []
    for c in range(n):
        tp = ((pred == c) & (gt == c)).sum()
        fp = ((pred == c) & (gt != c)).sum()
        fn = ((pred != c) & (gt == c)).sum()
        if tp + fn == 0:  # class absent from GT
            continue
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f1s)) if f1s else float("nan")


def compute_metrics(preds, probs_player, Y, targets, ncls):
    """preds: (N,K,H,W) int; probs_player: (N,3,H,W) float; Y: (N,K,H,W) int with -1 ignore."""
    m = {}
    for k, name in enumerate(targets):
        g, p = Y[:, k], preds[:, k]
        v = g >= 0
        if v.sum() == 0:
            continue
        m[f"{name}/acc"] = float((g[v] == p[v]).mean())
        m[f"{name}/f1"] = macro_f1(p[v], g[v], ncls[k])

    # player localisation: argmax over in-grid tiles of P(player=k)
    valid = Y[:, targets.index("player")] >= 0
    N = len(Y)
    loc_ok = []
    for k in (1, 2):
        pr = np.where(valid, probs_player[:, k], -1).reshape(N, -1).argmax(1)
        gt = (Y[:, targets.index("player")] == k).reshape(N, -1).argmax(1)
        loc_ok.append(pr == gt)
    m["player_loc/acc"] = float(np.mean(loc_ok))
    m["player_loc/both"] = float(np.mean(loc_ok[0] & loc_ok[1]))

    # full dynamic-state exact match: every labelled tile of every non-terrain target correct
    dyn = [k for k, t in enumerate(targets) if t != "terrain"]
    ok = np.ones(N, dtype=bool)
    for k in dyn:
        g, p = Y[:, k], preds[:, k]
        ok &= ((g < 0) | (g == p)).reshape(N, -1).all(1)
    m["state_exact"] = float(ok.mean())

    # structured decoding: exactly one p0 and one p1, each placed at its argmax tile (ties -> p0 wins)
    pk = targets.index("player")
    p_dec = np.zeros_like(preds[:, pk]).reshape(N, -1)
    for k in (2, 1):
        pos = np.where(valid, probs_player[:, k], -1).reshape(N, -1).argmax(1)
        p_dec[np.arange(N), pos] = k
    p_dec = p_dec.reshape(preds[:, pk].shape)
    ok = np.ones(N, dtype=bool)
    for k in dyn:
        g = Y[:, k]
        p = p_dec if k == pk else preds[:, k]
        ok &= ((g < 0) | (g == p)).reshape(N, -1).all(1)
    m["state_exact_dec"] = float(ok.mean())

    # summary score used for model selection
    keys = ["player_loc/acc", "orient/f1", "held/f1", "counter_obj/f1", "pot_n/f1", "pot_tomato/f1",
            "pot_status/f1", "cook_prog/f1"]
    m["score"] = float(np.nanmean([m[k] for k in keys if k in m]))
    return m


@torch.no_grad()
def predict(forward, batches, ncls):
    preds, pplayer = [], []
    for xb in batches:
        logits = forward(xb)
        preds.append(torch.stack([lg.argmax(1) for lg in logits], 1).to(torch.int8).cpu())
        pplayer.append(logits[1].softmax(1).half().cpu())
    return torch.cat(preds).numpy(), torch.cat(pplayer).float().numpy()


# ---------------------------------------------------------------- feature caching (frozen mode)
@torch.no_grad()
def cache_features(enc, data, args, dev):
    tag = f"{args.encoder}{'_up%d' % args.upsample if args.upsample > 1 else ''}_{args.layer or 'last'}_{'timer' if args.timer else 'notimer'}"
    path = os.path.join(args.cache_dir, tag + ".npy")
    N = len(data.meta)
    if os.path.exists(path):
        return NpyRows(path)
    os.makedirs(args.cache_dir, exist_ok=True)
    H, W = data.grid_hw
    out = np.lib.format.open_memmap(path + ".tmp.npy", "w+", np.float16, (N, enc.out_dim, H, W))
    enc.eval()
    bs = max(1, 128 // (args.upsample**2))
    t0 = time.time()
    if data.boxes is not None:
        from shift_eval import tile_feats, rois_from
        enc.to_grid = lambda f: f
    for s in range(0, N, bs):
        x = torch.from_numpy(np.ascontiguousarray(data.imgs[s : s + bs])).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if data.boxes is not None:
                f = tile_feats(enc, x, rois_from(torch.from_numpy(data.boxes[s : s + bs]).to(dev)), H, W)
            else:
                f = enc(normalize(x))
        out[s : s + bs] = f.float().cpu().numpy().astype(np.float16)
    out.flush()
    del out
    os.rename(path + ".tmp.npy", path)
    print(f"cached {tag} in {time.time()-t0:.0f}s -> {path}")
    return NpyRows(path)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/workspace/overcook/data/probe_v1")
    ap.add_argument("--cache_dir", default="/workspace/overcook/data/feats")
    ap.add_argument("--out", default="/workspace/overcook/results")
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--layer", default=None)
    ap.add_argument("--mode", choices=["frozen", "finetune"], default="frozen")
    ap.add_argument("--head", choices=["linear", "mlp", "conv3"], default="linear")
    ap.add_argument("--upsample", type=int, default=1, help="DINOv3 only: input upsample factor")
    ap.add_argument("--no_timer", dest="timer", action="store_false")
    ap.add_argument("--aug", action="store_true", help="random sub-tile shift (0-31px) + scale (0.75-1.25) during training")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--bs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--enc_lr", type=float, default=None)
    ap.add_argument("--train_frac", type=float, default=1.0, help="data-efficiency ablation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda"
    data = Data(args.data, timer=args.timer)
    if args.encoder in ("cnn", "cnn8"):
        args.mode = "finetune"
    if args.encoder == "raw":  # no parameters to train
        args.mode = "frozen"
    frozen = args.mode == "frozen"
    args.epochs = args.epochs or (40 if frozen else 20)
    args.bs = args.bs or (256 if frozen else 64)
    args.lr = args.lr or 1e-3
    args.enc_lr = args.enc_lr or (1e-3 if args.encoder in ("cnn", "cnn8", "resnet18_rand") else 2e-5)
    name = args.name or "_".join(
        [args.encoder + (f"_up{args.upsample}" if args.upsample > 1 else ""), args.layer or "last", args.mode, args.head, "timer" if args.timer else "notimer"]
        + ([f"frac{args.train_frac}"] if args.train_frac < 1 else []) + (["aug"] if args.aug else [])
        + ([f"s{args.seed}"] if args.seed else [])
    )
    run_dir = os.path.join(args.out, name)
    os.makedirs(run_dir, exist_ok=True)
    print("run:", name)

    enc = build_encoder(args.encoder, data.grid_hw, args.layer, args.upsample).to(dev)
    head = Head(enc.out_dim, data.ncls, args.head).to(dev)

    idx = {s: data.idx(s) for s in ["train"] + EVAL_SPLITS}
    if args.train_frac < 1:  # subsample whole trials for the data-efficiency ablation
        tr = data.meta.iloc[idx["train"]]
        trials = tr["trial_id"].unique()
        keep = np.random.RandomState(args.seed).choice(trials, max(1, int(len(trials) * args.train_frac)), replace=False)
        idx["train"] = idx["train"][tr["trial_id"].isin(keep).values]
    Y = {s: np.asarray(data.labels[i]).astype(np.int64) for s, i in idx.items()}
    print({s: len(i) for s, i in idx.items()})

    roi = data.boxes is not None
    assert not (roi and args.aug), "--aug is for the 2D grid renders"
    if args.aug or args.encoder == "raw" or (roi and not frozen):  # on-the-fly features, ROI-aligned tile pooling
        from shift_eval import transform, tile_boxes, tile_feats, rois_from
        BX = {s: torch.from_numpy(data.boxes[i]).to(dev) for s, i in idx.items()} if roi else None
        if frozen:
            for q in enc.parameters():
                q.requires_grad_(False)
        enc.to_grid = lambda f: f
        imgs = {s: data.imgs.to_gpu(i, dev) for s, i in idx.items()}  # uint8 on GPU
        params = ([] if frozen else [{"params": enc.parameters(), "lr": args.enc_lr}]) + \
                 [{"params": head.parameters(), "lr": args.lr}]
        gh, gw = data.grid_hw; T = data.spec["tile"]  # (T unused for 3D renders)

        def forward(xb, aug=False):
            if roi:  # 3D renders: per-frame projected tile boxes
                x_u8, bx = xb
                with torch.set_grad_enabled(torch.is_grad_enabled() and not frozen), torch.autocast("cuda", dtype=torch.bfloat16):
                    f = tile_feats(enc, x_u8, rois_from(bx), gh, gw)
                return head(f.float())
            x_u8 = xb
            if aug:
                dx, dy = np.random.randint(0, T, 2); s = float(np.random.uniform(0.75, 1.25))
            else:
                dx = dy = 0; s = 1.0
            x = transform(x_u8, int(dx), int(dy), s, T)
            boxes = tile_boxes(len(x), gh, gw, int(dx), int(dy), T * s, dev)
            with torch.set_grad_enabled(torch.is_grad_enabled() and not frozen), torch.autocast("cuda", dtype=torch.bfloat16):
                f = tile_feats(enc, x, boxes, gh, gw)
            return head(f.float())

        Yg = {s: torch.from_numpy(Y[s]).to(dev) for s in idx}

        def train_batches():
            perm = torch.randperm(len(idx["train"]), device=dev)
            for s in range(0, len(perm), args.bs):
                b = perm[s : s + args.bs]
                yield ((imgs["train"][b], BX["train"][b]) if roi else imgs["train"][b]), Yg["train"][b]

        def eval_batches(split):
            for s in range(0, len(idx[split]), 256):
                yield (imgs[split][s : s + 256], BX[split][s : s + 256]) if roi else imgs[split][s : s + 256]
    elif frozen:
        for p in enc.parameters():
            p.requires_grad_(False)
        feats = cache_features(enc, data, args, dev)
        del enc
        torch.cuda.empty_cache()
        Xg = {s: torch.from_numpy(np.asarray(feats[i])).to(dev) for s, i in idx.items()}  # fp16 on GPU
        Yg = {s: torch.from_numpy(Y[s]).to(dev) for s in idx}
        params = [{"params": head.parameters(), "lr": args.lr}]
        forward = head

        def train_batches():
            perm = torch.randperm(len(idx["train"]), device=dev)
            for s in range(0, len(perm), args.bs):
                b = perm[s : s + args.bs]
                yield Xg["train"][b], Yg["train"][b]

        def eval_batches(split):
            for s in range(0, len(idx[split]), 1024):
                yield Xg[split][s : s + 1024]
    else:
        imgs = {s: np.ascontiguousarray(data.imgs[i]) for s, i in idx.items()}  # into RAM
        params = [{"params": enc.parameters(), "lr": args.enc_lr}, {"params": head.parameters(), "lr": args.lr}]

        def forward(x_u8):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = enc(normalize(x_u8))
            return head(f)

        def train_batches():
            perm = np.random.permutation(len(idx["train"]))
            for s in range(0, len(perm), args.bs):
                b = np.sort(perm[s : s + args.bs])
                yield (torch.from_numpy(imgs["train"][b]).to(dev, non_blocking=True),
                       torch.from_numpy(Y["train"][b]).to(dev, non_blocking=True))

        def eval_batches(split):
            for s in range(0, len(idx[split]), 256):
                yield torch.from_numpy(imgs[split][s : s + 256]).to(dev)

    opt = torch.optim.AdamW(params, weight_decay=1e-4 if frozen else 0.05)
    steps = args.epochs * int(np.ceil(len(idx["train"]) / args.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in params], total_steps=steps,
                                                pct_start=0.05)

    def set_train(flag):
        head.train(flag)
        if not frozen:
            enc.train(flag)

    best, best_state, hist = -1, None, []
    for ep in range(args.epochs):
        set_train(True)
        t0, tot, nb = time.time(), 0.0, 0
        for xb, yb in train_batches():
            loss = loss_fn(forward(xb, aug=True) if args.aug else forward(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
            nb += 1
        set_train(False)
        pv, pp = predict(forward, eval_batches("val"), data.ncls)
        mv = compute_metrics(pv, pp, Y["val"], data.targets, data.ncls)
        hist.append(dict(epoch=ep, loss=tot / nb, **{f"val/{k}": v for k, v in mv.items()}))
        print(f"ep {ep:2d} loss {tot/nb:.4f} val score {mv['score']:.4f} exact {mv['state_exact']:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        if mv["score"] > best:
            best = mv["score"]
            best_state = {
                "head": {k: v.detach().clone() for k, v in head.state_dict().items()},
                "enc": None if frozen else {k: v.detach().clone() for k, v in enc.state_dict().items()},
            }

    head.load_state_dict(best_state["head"])
    if not frozen:
        enc.load_state_dict(best_state["enc"])
    set_train(False)
    results = {"args": vars(args), "best_val_score": best}
    for split in EVAL_SPLITS:
        p, pp = predict(forward, eval_batches(split), data.ncls)
        results[split] = compute_metrics(p, pp, Y[split], data.targets, data.ncls)
        # per-layout breakdown
        lay = data.meta["layout"].values[idx[split]]
        results[split + "_per_layout"] = {
            L: compute_metrics(p[lay == L], pp[lay == L], Y[split][lay == L], data.targets, data.ncls)
            for L in np.unique(lay)
        }
        np.savez_compressed(os.path.join(run_dir, f"pred_{split}.npz"), pred=p, idx=idx[split])
    pd.DataFrame(hist).to_csv(os.path.join(run_dir, "history.csv"), index=False)
    json.dump(results, open(os.path.join(run_dir, "results.json"), "w"), indent=1)
    torch.save(best_state, os.path.join(run_dir, "best.pt")) if not frozen else torch.save(best_state["head"], os.path.join(run_dir, "head.pt"))
    s = {sp: {k: round(results[sp][k], 4) for k in ["score", "state_exact_dec", "state_exact", "player_loc/acc", "held/f1",
                                                    "counter_obj/f1", "pot_status/f1", "cook_prog/f1"]}
         for sp in EVAL_SPLITS}
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
