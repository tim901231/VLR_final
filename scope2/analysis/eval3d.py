"""Cross-dataset evaluation for 3D renders: evaluate probes trained on one render set (e.g. fixed camera) on another
render of the same frames (e.g. follow camera), pooling tile features in that set's own per-frame tile boxes.

Usage: python eval3d.py --results DIR --runs RUN [RUN ...] --data /workspace/overcook/data/probe3d_224_follow
"""
import argparse, os
import numpy as np, pandas as pd, torch

from probe import Data, compute_metrics
from shift_eval import load_run, tile_feats, rois_from


@torch.no_grad()
def evaluate(enc, head, data, idx, dev, bs=128):
    gh, gw = data.grid_hw; preds, pp = [], []
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        x = torch.from_numpy(np.ascontiguousarray(data.imgs[b])).to(dev)
        bx = torch.from_numpy(data.boxes[b]).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = tile_feats(enc, x, rois_from(bx), gh, gw)
        logits = head(f.float())
        preds.append(torch.stack([lg.argmax(1) for lg in logits], 1).to(torch.int8).cpu())
        pp.append(logits[1].softmax(1).half().cpu())
    return torch.cat(preds).numpy(), torch.cat(pp).float().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--splits", nargs="+", default=["test", "test_layout"])
    ap.add_argument("--out", default=None)
    A = ap.parse_args(); dev = "cuda"
    A.out = A.out or os.path.join(A.results, "eval3d.csv")
    data = Data(A.data, timer=True); assert data.boxes is not None
    tag = os.path.basename(A.data.rstrip("/"))
    rows = pd.read_csv(A.out).to_dict("records") if os.path.exists(A.out) else []
    done = {(r["run"], r["eval_data"], r["split"]) for r in rows}
    for run in A.runs:
        a, enc, head = load_run(os.path.join(A.results, run), data, dev)
        for split in A.splits:
            if (run, tag, split) in done:
                continue
            idx = data.idx(split); Y = np.asarray(data.labels[idx]).astype(np.int64)
            p, pp = evaluate(enc, head, data, idx, dev)
            m = compute_metrics(p, pp, Y, data.targets, data.ncls)
            rows.append(dict(run=run, eval_data=tag, split=split, **m))
            print(f"{run:45s} on {tag:22s} {split:12s} score {m['score']:.3f} exact {m['state_exact_dec']:.3f}", flush=True)
            pd.DataFrame(rows).to_csv(A.out, index=False)
        del enc, head; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
