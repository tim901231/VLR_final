"""How much does the policy's CNN change during BC and PPO? (complements rl_ckpt_probe.py)

For every checkpoint of a run:
  weight drift  ||theta_t - theta_ref|| / ||theta_ref|| over the CNN conv weights, ref = the run's step-0 CNN and the
                end-of-BC CNN
  feature CKA   linear CKA (Kornblith et al. 2019) between the checkpoint's per-tile features (ROI-pooled 256-d, the
                same features the linear probe reads) and (a) the end-of-BC features, (b) the scope-2 state CNN's
                features, on 1,500 soup_rush follow-camera probe frames (on-screen tiles only). 1 = same features up
                to rotation/scale.
Writes rl_soup_rush/drift.json; make_probe_curve.py draws it.
"""
import glob, json, os, sys
import numpy as np, torch

import rl_ckpt_probe as P

sys.path.insert(0, "/workspace/overcook/VLR_final/src"); sys.path.insert(0, "/workspace/overcook/VLR_final")
from overcooked_rl.models import ActorCritic  # noqa: E402
from scope2_encoder.encoder import load_encoder, to_input  # noqa: E402

R = "/workspace/overcook/rl_soup_rush"
RUNS = {"random": (f"{R}/bc_cnn8_follow", f"{R}/ppo_cnn8_follow"),
        "pretrained": (f"{R}/bc_cnn8_follow_pre", f"{R}/ppo_cnn8_follow_pre"),
        "orders": (f"{R}/bc_cnn8_orders", f"{R}/ppo_cnn8_orders"),
        "rush": (f"{R}/bc_cnn8_value", f"{R}/ppo_cnn8_value")}
STEPS = [0, 10, 25, 50, 100, 200, 400, 700, 1000, 1500, 2000, 3000]


def ckpts(bc, ppo):
    out = [(f"{bc}/bc_step{s}.pt", "bc", s) for s in STEPS] + [(f"{bc}/bc.pt", "bc", 4230)]
    out += [(c, "ppo", int(os.path.basename(c)[5:9])) for c in sorted(glob.glob(f"{ppo}/ppo_u*.pt"))]
    return [o for o in out if os.path.exists(o[0])]


def conv_vec(model):
    return torch.cat([p.detach().flatten().float().cpu() for n, p in model.actor_enc.net.named_parameters()
                      if p.dim() == 4])


def cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    return float((X.T @ Y).norm() ** 2 / ((X.T @ X).norm() * (Y.T @ Y).norm()))


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", nargs="+", default=["random", "pretrained"])
    ap.add_argument("--out", default=f"{R}/drift.json"); A = ap.parse_args()
    dev = "cuda"
    spec, X, B, L, tr = P.load_probe_data("follow"); mh, mw = spec["max_h"], spec["max_w"]
    idx = np.random.default_rng(0).choice(len(X), 1500, replace=False); idx.sort()
    Xs, Bs, vis = X[idx], B[idx], torch.from_numpy(L[idx, 0] >= 0).flatten()  # on-screen tiles

    def feats(fn):  # (n_tiles, 256) on GPU, float64 for a stable CKA
        F = P.tile_features(fn, Xs, Bs, mh, mw, dev)          # (n, 256, mh, mw)
        return F.permute(0, 2, 3, 1).reshape(-1, F.shape[1])[vis].to(dev).double()

    ref_enc = load_encoder("/workspace/overcook/VLR_final/scope2_encoder/cnn8_procgen3d_224.pt").to(dev).eval()
    F_state = feats(lambda x: ref_enc(to_input(x.cpu(), dev)))
    res = {}
    for run, (bc, ppo) in ((k, RUNS[k]) for k in A.runs):
        cks = ckpts(bc, ppo)
        if not cks:
            continue
        load = lambda c: ActorCritic.from_checkpoint(c, map_location=dev)[0].to(dev).eval()
        m0, mb = load(cks[0][0]), load(f"{bc}/bc.pt")
        w0, wb = conv_vec(m0), conv_vec(mb); F_bc = feats(mb.actor_enc.features)
        rows = []
        for c, stage, x in cks:
            m = load(c); w = conv_vec(m); F = feats(m.actor_enc.features)
            rows.append({"ckpt": c, "stage": stage, "x": x,
                         "drift_from_init": float((w - w0).norm() / w0.norm()),
                         "drift_from_bc_end": float((w - wb).norm() / wb.norm()),
                         "cka_to_bc_end": cka(F, F_bc), "cka_to_state_cnn": cka(F, F_state)})
            r = rows[-1]
            print(f"{run:10s} {stage} {x:5d}  drift init {r['drift_from_init']:.3f}  drift BC-end {r['drift_from_bc_end']:.3f}"
                  f"  CKA BC-end {r['cka_to_bc_end']:.3f}  CKA state-CNN {r['cka_to_state_cnn']:.3f}", flush=True)
        res[run] = rows
    json.dump(res, open(A.out, "w"), indent=1)


if __name__ == "__main__":
    main()
