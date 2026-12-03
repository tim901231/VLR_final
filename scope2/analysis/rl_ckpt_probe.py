"""Linear state probes on the visual encoder of a policy, at many points of its training.

For every checkpoint (BC snapshots from a random init, then PPO), the policy's CNN (VLR_final
overcooked_rl.models.Cnn8Encoder, 256 x 28 x 28 at 224 px) encodes the soup_rush probe frames
(data/soup_rush_224: follow camera by default, or fixed; the policy's own renderer and view; 16 scripted games that also mix
ingredients and drop items, so the states differ from the expert data the policy learned from).
Each tile's feature is ROI-pooled from its known box, and a LINEAR per-tile classifier (BN + 1x1 conv,
probe.Head) is trained on games 0-11 and tested on games 12-15. Reference: the scope-2 CNN trained to read
the state (scope2_encoder/cnn8_procgen3d_224.pt), probed the same way.

Also plays `--episodes` games with each checkpoint (sampled actions) for its return.

    python rl_ckpt_probe.py --ckpts /workspace/overcook/rl_soup_rush/bc_cnn8/bc_step*.pt ... --out results.json
"""
import argparse, glob, json, os, re, sys, time
import numpy as np, pandas as pd, torch
from torchvision.ops import roi_align

from probe import Head, loss_fn, compute_metrics

sys.path.insert(0, "/workspace/overcook/VLR_final/src"); sys.path.insert(0, "/workspace/overcook/VLR_final")
DATA = "/workspace/overcook/data/soup_rush_224"


def load_probe_data(camera="follow"):
    spec = json.load(open(os.path.join(DATA, "spec.json")))
    meta = pd.read_parquet(os.path.join(DATA, "meta.parquet"))
    ep = meta.trial_id.str.extract(r"_ep(\d+)_")[0].astype(int).values
    X = np.load(os.path.join(DATA, "imgs_follow.npy" if camera == "follow" else "imgs_timer.npy"), mmap_mode="r")
    B = np.load(os.path.join(DATA, "boxes_follow.npy" if camera == "follow" else "boxes.npy")); L = np.load(os.path.join(DATA, "labels.npy")).astype(np.int64)
    if camera == "follow":  # tiles (mostly) outside the moving frame are not scored: < 30% of a full tile's box
        mh, mw = spec["max_h"], spec["max_w"]; b = B.reshape(len(B), mh, mw, 4)
        area = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1]); lab = L[:, 0] >= 0
        off = lab & (area < 0.3 * np.median(area[lab]))
        L[off[:, None].repeat(L.shape[1], 1)] = -1
    return spec, X, B, L, ep < 12


@torch.no_grad()
def tile_features(fmap_fn, X, B, mh, mw, dev, bs=128):
    out = []
    for s in range(0, len(X), bs):
        x = torch.from_numpy(np.ascontiguousarray(X[s:s + bs])).to(dev)
        f = fmap_fn(x).float()                                   # (b, C, 28, 28)
        b = torch.from_numpy(B[s:s + bs]).to(dev).reshape(-1, 4)  # (b*mh*mw, 4)
        ids = torch.arange(len(x), device=dev).repeat_interleave(mh * mw)[:, None].float()
        r = roi_align(f, torch.cat([ids, b], 1), output_size=1, spatial_scale=f.shape[-1] / x.shape[2],
                      sampling_ratio=-1, aligned=True)            # (b*mh*mw, C, 1, 1)
        out.append(r.view(len(x), mh * mw, -1).transpose(1, 2).reshape(len(x), -1, mh, mw).cpu())
    return torch.cat(out)


def linear_probe(F, L, tr, ncls, targets, dev, epochs=60, bs=256, lr=3e-3, seed=0):
    torch.manual_seed(seed)
    Ftr, Ltr = F[tr].to(dev), torch.from_numpy(L[tr]).to(dev)
    head = Head(F.shape[1], ncls, "linear").to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * ((len(Ftr) + bs - 1) // bs))
    for _ in range(epochs):
        head.train(); perm = torch.randperm(len(Ftr), device=dev)
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]; loss = loss_fn(head(Ftr[b]), Ltr[b])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    head.eval()
    with torch.no_grad():
        lg = head(F[~tr].to(dev))
        P = torch.stack([l.argmax(1) for l in lg], 1).cpu().numpy(); PP = lg[1].float().softmax(1).cpu().numpy()
    return compute_metrics(P, PP, L[~tr], targets, ncls)


def play(ckpt, episodes, dev):
    from overcooked_rl.evaluate import NNJointPolicy, run_episode
    from overcooked_rl.envs import EnvConfig, OvercookedSelfPlayEnv
    policy, ck = NNJointPolicy.from_checkpoint(ckpt, device=dev)
    env = OvercookedSelfPlayEnv(EnvConfig(**ck["env_config"]))
    st = []
    for k in range(episodes):
        np.random.seed(k); torch.manual_seed(k)
        s, _ = run_episode(env, policy); st.append(s)
    return {"return": float(np.mean([s["sparse_return"] for s in st])),
            "soups": float(np.mean([s["soups_delivered"] for s in st])),
            "wrong": float(np.mean([s.get("wrong_deliveries", 0) for s in st]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="*", default=[]); ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=5); ap.add_argument("--reference", action="store_true")
    ap.add_argument("--camera", default="follow", choices=["follow", "fixed"])
    A = ap.parse_args(); dev = "cuda"
    spec, X, B, L, tr = load_probe_data(A.camera); mh, mw = spec["max_h"], spec["max_w"]
    targets = list(spec["labels"]); ncls = [len(v) for v in spec["labels"].values()]
    res = json.load(open(A.out)) if os.path.exists(A.out) else {}
    if A.reference and "reference/procgen_cnn" not in res:
        from scope2_encoder.encoder import load_encoder, to_input
        enc = load_encoder("/workspace/overcook/VLR_final/scope2_encoder/cnn8_procgen3d_224.pt").to(dev).eval()
        F = tile_features(lambda x: enc(to_input(x.cpu(), dev)), X, B, mh, mw, dev)
        res["reference/procgen_cnn"] = {"probe": linear_probe(F, L, tr, ncls, targets, dev)}
        print("reference procgen CNN: probe score", round(res["reference/procgen_cnn"]["probe"]["score"], 3), flush=True)
        json.dump(res, open(A.out, "w"), indent=1)
    from overcooked_rl.models import ActorCritic
    for ck in A.ckpts:
        if ck in res:
            continue
        t0 = time.time()
        model, meta = ActorCritic.from_checkpoint(ck, map_location=dev)
        enc = model.to(dev).actor_enc.eval()
        F = tile_features(enc.features, X, B, mh, mw, dev)
        r = {"probe": linear_probe(F, L, tr, ncls, targets, dev),
             "step": meta.get("step", meta.get("global_step")), "update": meta.get("update"),
             "val_acc": meta.get("val_acc")}
        if A.episodes:
            r["play"] = play(ck, A.episodes, dev)
        res[ck] = r
        json.dump(res, open(A.out, "w"), indent=1)
        p = r["probe"]
        print(f"{os.path.basename(os.path.dirname(ck))}/{os.path.basename(ck):22s} probe {p['score']:.3f} "
              f"player_loc {p['player_loc/acc']:.3f} held {p['held/f1']:.3f} pot_n {p['pot_n/f1']:.3f} "
              f"| return {r.get('play', {}).get('return', float('nan')):.0f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
