"""Evaluate the frozen scope-2 models on a scripted-play set (soup_rush_data.py), no retraining:
  1. state decoding: procgen CNN + linear box head (fixed camera) and the follow-camera box-free model
  2. next-frame: CNN-latent predictor + readout + decoder and the true-state predictor from nextframe.py
Writes DATA/eval.json and DATA/eval_preds.npz (predictions for figures).
"""
import argparse, json, os, sys
import numpy as np, torch

from probe import Data, NpyRows, compute_metrics, Head
from encoders import build_encoder, normalize
from shift_eval import rois_from, tile_feats
from nextframe import (JUDGE, Predictor, Readout, Decoder, act_oh, onehot_state, to_pred, changed_metrics, psnr)

sys.path.insert(0, "/workspace/overcook/VLR_final")
from scope2_encoder.encoder import load_boxfree, to_input  # noqa: E402

NF = "/workspace/overcook/results3d/nextframe"
BOXFREE = "/workspace/overcook/VLR_final/scope2_encoder/cnn8_follow_boxfree_224.pt"


def per_label(cm, targets):
    return {t: cm[f"{t}/acc"] for t in targets if f"{t}/acc" in cm}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="/workspace/overcook/data/soup_rush_224")
    A = ap.parse_args(); dev = "cuda"
    d = Data(A.data); gh, gw = d.grid_hw; ncls, targets = d.ncls, d.targets
    Lt = np.load(os.path.join(A.data, "labels.npy")).astype(np.int64); Ln = np.load(os.path.join(A.data, "labels_next.npy")).astype(np.int64)
    ACT = torch.from_numpy(np.load(os.path.join(A.data, "act.npy")).astype(np.int64))
    BX = torch.from_numpy(d.boxes).float(); BXn = torch.from_numpy(np.load(os.path.join(A.data, "boxes_next.npy"))).float()
    Xn_all = NpyRows(os.path.join(A.data, "imgs_next.npy")); Xf_all = NpyRows(os.path.join(A.data, "imgs_follow.npy"))
    N = len(Lt); res = {"n_frames": N}; save = {}

    # ---------------- 1a. procgen CNN + linear head, fixed camera
    ck = torch.load(JUDGE, map_location="cpu")
    enc = build_encoder("cnn8", d.grid_hw); enc.load_state_dict(ck["enc"]); enc.to_grid = lambda f: f
    head = Head(256, ncls, "linear"); head.load_state_dict(ck["head"]); enc, head = enc.to(dev).eval(), head.to(dev).eval()
    P, PP = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, N, 128):
            x = torch.from_numpy(np.stack([d.imgs[i] for i in range(s, min(s + 128, N))])).to(dev).float()
            p, q = to_pred(head(tile_feats(enc, x, rois_from(BX[s:s + 128].to(dev)), gh, gw))); P.append(p); PP.append(q)
    P, PP = torch.cat(P).numpy(), torch.cat(PP).float().numpy()
    cm = compute_metrics(P, PP, Lt, targets, ncls)
    res["decode_fixed_procgen"] = {"score": cm["score"], "exact": cm["state_exact_dec"], "player_loc": cm["player_loc/acc"], **per_label(cm, targets)}
    save["dec_fixed"] = P

    # ---------------- 1b. follow-camera box-free model
    benc, bhead = load_boxfree(BOXFREE); benc, bhead = benc.to(dev).eval(), bhead.to(dev).eval()
    P, PP = [], []
    with torch.no_grad():
        for s in range(0, N, 128):
            x = to_input(np.stack([Xf_all[i] for i in range(s, min(s + 128, N))]), dev)
            lg = list(bhead(benc(x)).values()); p, q = to_pred(lg); P.append(p); PP.append(q)
    P, PP = torch.cat(P).numpy(), torch.cat(PP).float().numpy()
    cm = compute_metrics(P, PP, Lt, targets, ncls)
    res["decode_follow_boxfree"] = {"score": cm["score"], "exact": cm["state_exact_dec"], "player_loc": cm["player_loc/acc"], **per_label(cm, targets)}
    save["dec_follow"] = P

    # ---------------- 2a. true-state next-frame predictor
    C = sum(ncls); sck = torch.load(os.path.join(NF, "state/model.pt"), map_location="cpu")
    preds = {k: Predictor(C, C, residual=False) for k in ("act", "noact")}
    for k, m in preds.items():
        m.load_state_dict({q[len(k) + 1:]: v for q, v in sck["mods"].items() if q.startswith(k + ".")}); m.to(dev).eval()
    out = {}
    rng = np.random.default_rng(0); Ash = ACT[torch.from_numpy(rng.permutation(N))]
    with torch.no_grad():
        for s in range(0, N, 256):
            st = onehot_state(torch.from_numpy(Lt[s:s + 256]).to(dev), ncls)
            a, ash = act_oh(ACT[s:s + 256].to(dev)), act_oh(Ash[s:s + 256].to(dev))
            for name, Pm, aa in (("pred_act", preds["act"], a), ("pred_act_shuffled", preds["act"], ash), ("pred_noact", preds["noact"], torch.zeros_like(a))):
                out.setdefault(name, []).append(to_pred(list(torch.split(Pm(st, aa).float(), ncls, 1))))
    res["nextframe_state"] = {}
    for name, lst in out.items():
        P = torch.cat([p for p, _ in lst]).numpy(); PP = torch.cat([q for _, q in lst]).float().numpy()
        res["nextframe_state"][name] = changed_metrics(P, PP, Lt, Ln, targets)
        if name == "pred_act":
            save["nf_state"] = P
    # copy baseline (labels at t as prediction of t+1)
    PPc = np.stack([(Lt[:, targets.index("player")] == c).astype(np.float32) for c in range(3)], 1)
    res["nextframe_state"]["copy"] = changed_metrics(Lt.astype(np.int8), PPc, Lt, Ln, targets)

    # ---------------- 2b. CNN-latent next-frame predictor
    cck = torch.load(os.path.join(NF, "cnn_procgen/model.pt"), map_location="cpu")
    mu, sd = cck["mu"].to(dev), cck["sd"].to(dev)
    Cz = 256; R = Readout(Cz, ncls, gh, gw); Dec = Decoder(Cz, 8); pa, pn = Predictor(Cz, Cz), Predictor(Cz, Cz)
    for k, m in (("R", R), ("D", Dec), ("act", pa), ("noact", pn)):
        m.load_state_dict({q[len(k) + 1:]: v for q, v in cck["mods"].items() if q.startswith(k + ".")}); m.to(dev).eval()

    def encode(x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return (enc(normalize(x)).float() - mu) / sd
    out, pix, ex = {}, {}, {}
    with torch.no_grad():
        for s in range(0, N, 128):
            e = min(s + 128, N)
            xt = torch.from_numpy(np.stack([d.imgs[i] for i in range(s, e)])).to(dev)
            xn = torch.from_numpy(np.stack([Xn_all[i] for i in range(s, e)])).to(dev)
            bn = BXn[s:e].to(dev); a, ash = act_oh(ACT[s:e].to(dev)), act_oh(Ash[s:e].to(dev))
            zt, zn = encode(xt), encode(xn)
            Z = {"real_next": zn, "copy": zt, "pred_act": pa(zt, a).float(), "pred_act_shuffled": pa(zt, ash).float(),
                 "pred_noact": pn(zt, torch.zeros_like(a)).float()}
            for name, z in Z.items():
                out.setdefault(name, []).append(to_pred(R(z, bn)))
            It, In = xt.permute(0, 3, 1, 2).float() / 255.0, xn.permute(0, 3, 1, 2).float() / 255.0
            chg = (In - It).abs().amax(1) > 0.08
            dec_pred = Dec(Z["pred_act"])
            for name, (im, ref, m) in {"recon_t": (Dec(zt), It, None), "recon_next": (Dec(zn), In, None),
                                      "pred_act": (dec_pred, In, chg), "copy_pixels": (It, In, chg)}.items():
                for tag, mm in (("all", None), ("changed", m)):
                    if tag == "changed" and m is None:
                        continue
                    se, n = psnr(im.float(), ref, mm); k = f"{name}/{tag}"
                    pix[k] = (pix.get(k, (0, 0))[0] + se, pix.get(k, (0, 0))[1] + n)
            ex.setdefault("pred_img", []).append((dec_pred.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy())
    res["nextframe_cnn"] = {}
    for name, lst in out.items():
        P = torch.cat([p for p, _ in lst]).numpy(); PP = torch.cat([q for _, q in lst]).float().numpy()
        res["nextframe_cnn"][name] = changed_metrics(P, PP, Lt, Ln, targets)
        if name in ("pred_act", "real_next"):
            save["nf_cnn_" + name] = P
    res["nextframe_cnn"]["psnr"] = {k: float(10 * np.log10(1.0 / max(se / max(n, 1), 1e-10))) for k, (se, n) in pix.items()}
    save["pred_img"] = np.concatenate(ex["pred_img"])

    json.dump(res, open(os.path.join(A.data, "eval.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(A.data, "eval_preds.npz"), **save)
    f = lambda v: f"{v:.3f}"
    print("decode fixed (procgen CNN):", {k: f(v) for k, v in res["decode_fixed_procgen"].items()})
    print("decode follow (box-free):  ", {k: f(v) for k, v in res["decode_follow_boxfree"].items()})
    for grp in ("nextframe_state", "nextframe_cnn"):
        for name, v in res[grp].items():
            if "chg/micro" in v:
                print(f"{grp:16s} {name:18s} changed micro {v['chg/micro']:.3f} macro {v['chg/macro']:.3f} move {v['move_frames/both_chefs_correct']:.3f}")
    print("psnr", {k: round(v, 2) for k, v in res["nextframe_cnn"]["psnr"].items()})
    print("per-label changed (cnn pred / ceiling / state):")
    for t in targets:
        k = f"chg/{t}"
        if k in res["nextframe_cnn"]["pred_act"]:
            print(f"  {t:12s} n={res['nextframe_cnn']['pred_act'][f'chg_n/{t}']:5d}  {res['nextframe_cnn']['pred_act'][k]:.3f} / "
                  f"{res['nextframe_cnn']['real_next'][k]:.3f} / {res['nextframe_state']['pred_act'][k]:.3f}")


if __name__ == "__main__":
    main()
