"""Grid-misalignment robustness: evaluate trained probes on frames that are shifted by sub-tile pixel offsets
and/or rescaled, so tiles no longer align with ViT patches / CNN strides.

Tile features are pooled at the tiles' true (transformed) locations with ROI-align, so the probe still knows
WHERE each tile is; we only test whether the encoder's features depend on tile/patch alignment.
No retraining, nothing cached to disk.

Usage: python shift_eval.py --runs RUN [RUN ...] [--out /workspace/overcook/results/shift_eval.csv]
"""
import argparse, json, os
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from torchvision.ops import roi_align

from encoders import build_encoder, normalize
from probe import Data, Head, compute_metrics

BG = (155, 101, 0)
TRANSFORMS = [  # (name, dx, dy, scale)
    ("aligned", 0, 0, 1.0), ("shift4", 4, 4, 1.0), ("shift8", 8, 8, 1.0), ("shift12", 12, 12, 1.0),
    ("shift16", 16, 16, 1.0), ("scale0.75", 0, 0, 0.75), ("scale1.25", 0, 0, 1.25), ("scale1.25+shift8", 8, 8, 1.25),
]


def transform(x_u8, dx, dy, scale, T, mult=32):
    """x_u8: (B,H,W,3) uint8 cuda. Nearest-neighbour rescale (keeps pixel art crisp), then pad at (dx,dy)."""
    B, H, W, _ = x_u8.shape
    x = x_u8.permute(0, 3, 1, 2).float()
    if scale != 1.0:
        x = F.interpolate(x, size=(round(H * scale), round(W * scale)), mode="nearest")
    h, w = x.shape[-2:]
    Ho, Wo = int(np.ceil((h + dy) / mult) * mult), int(np.ceil((w + dx) / mult) * mult)
    out = torch.empty(B, 3, Ho, Wo, device=x.device)
    out[:] = torch.tensor(BG, device=x.device, dtype=torch.float).view(1, 3, 1, 1)
    out[:, :, dy:dy + h, dx:dx + w] = x
    return out.permute(0, 2, 3, 1).round().clamp(0, 255).to(torch.uint8)


def tile_boxes(B, gh, gw, dx, dy, ts, dev):
    ys, xs = torch.meshgrid(torch.arange(gh, device=dev), torch.arange(gw, device=dev), indexing="ij")
    x0 = dx + xs.flatten().float() * ts; y0 = dy + ys.flatten().float() * ts
    b = torch.stack([x0, y0, x0 + ts, y0 + ts], 1)  # (gh*gw, 4)
    idx = torch.arange(B, device=dev).repeat_interleave(gh * gw).float()[:, None]
    return torch.cat([idx, b.repeat(B, 1)], 1)


def rois_from(bx):
    """(B, K, 4) per-frame tile boxes -> (B*K, 5) roi_align format."""
    B, K, _ = bx.shape
    idx = torch.arange(B, device=bx.device, dtype=bx.dtype).repeat_interleave(K)[:, None]
    return torch.cat([idx, bx.reshape(-1, 4)], 1)


def tile_feats(enc, x_u8, boxes, gh, gw):
    """Encode a (possibly shifted/rescaled) canvas and ROI-pool one feature vector per tile box -> (B,D,gh,gw).
    Raw-pixel 'encoder': sample a roi_res x roi_res grid of pixels per box instead of running a network."""
    xn = normalize(x_u8); B = len(x_u8)
    r = getattr(enc, "roi_res", None)
    if r:
        fmap, osz, sc = xn, r, 1.0
    else:
        fmap = enc(xn).float(); osz, sc = 1, fmap.shape[-2] / x_u8.shape[1]
    f = roi_align(fmap.float(), boxes, output_size=osz, spatial_scale=sc, sampling_ratio=-1, aligned=True)
    return f.reshape(B, gh * gw, -1).transpose(1, 2).reshape(B, -1, gh, gw)


def load_run(run_dir, data, dev):
    a = json.load(open(os.path.join(run_dir, "results.json")))["args"]
    enc = build_encoder(a["encoder"], data.grid_hw, a["layer"], a.get("upsample", 1)).to(dev).eval()
    head = Head(enc.out_dim, data.ncls, a["head"]).to(dev).eval()
    if a["mode"] == "frozen":
        head.load_state_dict(torch.load(os.path.join(run_dir, "head.pt"), map_location=dev))
    else:
        st = torch.load(os.path.join(run_dir, "best.pt"), map_location=dev)
        head.load_state_dict(st["head"]); enc.load_state_dict(st["enc"])
    enc.to_grid = lambda f: f  # return the un-pooled feature map
    return a, enc, head


@torch.no_grad()
def evaluate(enc, head, data, idx, tf, dev, bs=128):
    name, dx, dy, s = tf
    T = data.spec["tile"]; gh, gw = data.grid_hw; ts = T * s
    preds, pp = [], []
    for st in range(0, len(idx), bs):
        x = torch.from_numpy(np.ascontiguousarray(data.imgs[idx[st:st + bs]])).to(dev)
        x = transform(x, dx, dy, s, T)
        boxes = tile_boxes(len(x), gh, gw, dx, dy, ts, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = tile_feats(enc, x, boxes, gh, gw)
        logits = head(f.float())
        preds.append(torch.stack([lg.argmax(1) for lg in logits], 1).to(torch.int8).cpu())
        pp.append(logits[1].softmax(1).half().cpu())
    return torch.cat(preds).numpy(), torch.cat(pp).float().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/workspace/overcook/data/probe_v1")
    ap.add_argument("--results", default="/workspace/overcook/results")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--splits", nargs="+", default=["test", "test_layout"])
    ap.add_argument("--out", default="/workspace/overcook/results/shift_eval.csv")
    A = ap.parse_args()
    dev = "cuda"
    data = Data(A.data, timer=True)
    rows = pd.read_csv(A.out).to_dict("records") if os.path.exists(A.out) else []
    done = {(r["run"], r["transform"], r["split"]) for r in rows}
    for run in A.runs:
        a, enc, head = load_run(os.path.join(A.results, run), data, dev)
        for split in A.splits:
            idx = data.idx(split); Y = np.asarray(data.labels[idx]).astype(np.int64)
            for tf in TRANSFORMS:
                if (run, tf[0], split) in done:
                    continue
                p, pp = evaluate(enc, head, data, idx, tf, dev)
                m = compute_metrics(p, pp, Y, data.targets, data.ncls)
                rows.append(dict(run=run, transform=tf[0], split=split, **m))
                print(f"{run:50s} {split:12s} {tf[0]:18s} score {m['score']:.3f} exact {m['state_exact_dec']:.3f}", flush=True)
                pd.DataFrame(rows).to_csv(A.out, index=False)
        del enc, head; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
