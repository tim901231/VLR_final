"""Does the policy's CNN latent encode the ORDERS (timed order queue, tickets drawn on the frame)?

make  : plays held-out soup_rush games with timed random orders (half order-aware expert, half naive expert, so the
        tickets are not always what is cooking), renders chef 0's 224 px follow-camera frames WITH tickets, and
        labels each ticket slot k = 0..3 (left = oldest):  recipe {none, onion, tomato},
        urgency {none, >50% time left, 25-50%, <25%}. -> data/orders_probe_224/{imgs.npy, labels.npy, ep.npy}
probe : for each checkpoint, two places:
          map    ROI-pools the CNN map inside each ticket's fixed screen box (2x2 -> 1024-d). Too easy: raw pixels and
                 the state CNN (never trained with tickets) already read 1.000, so it only checks the signal exists.
          hidden the policy's 256-d hidden vector (CNN -> 1x1 conv -> pool -> fc), the vector the action is chosen
                 from; the orders only get there if the policy's own layers carry them.
        Linear classifier per (slot, label) on games 0-11, tested on 12-15 (balanced accuracy).

    python order_probe.py make
    python order_probe.py probe --ckpts .../bc_step0.pt ... --out /workspace/overcook/rl_soup_rush/order_probe.json
"""
import argparse, glob, json, os, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torchvision.ops import roi_align

sys.path.insert(0, "/workspace/overcook/VLR_final/src"); sys.path.insert(0, "/workspace/overcook/VLR_final")
DATA = "/workspace/overcook/data/orders_probe_224"
S = 224
NSLOT = 4
RECIPE = {"onion": 1, "tomato": 2}


def slot_boxes(size=S):
    """Pixel boxes of the 4 ticket slots, as draw_hud in renderer_3d.py lays them out (3-ingredient recipes)."""
    s = size / 720.0; S_ = lambda v: int(round(v * s))
    cw = S_(36 + 34 * 3); x = S_(18); out = []
    for _ in range(NSLOT):
        out.append([x, S_(18), x + cw, S_(108)]); x += cw + S_(14)
    return np.array(out, np.float32)


def labels_for(view):
    lab = np.zeros((NSLOT, 2), np.int64)
    for k, o in enumerate(view[:NSLOT]):
        lab[k, 0] = RECIPE[o["recipe"][0]]
        lab[k, 1] = 1 if o["left"] > 0.5 else 2 if o["left"] > 0.25 else 3
    return lab


def make(episodes=16):
    from overcooked_rl.envs import EnvConfig, OvercookedSelfPlayEnv
    from overcooked_rl.scripted import ScriptedJointPolicy
    from overcooked_rl.evaluate import run_episode
    os.makedirs(DATA, exist_ok=True)
    env = OvercookedSelfPlayEnv(EnvConfig("soup_rush", orders=True, obs_type="pixels", pixel_size=S, camera="follow"))
    imgs, labs, eps = [], [], []
    for e in range(episodes):
        np.random.seed(90_000 + e)
        pol = ScriptedJointPolicy(epsilon=0.1, seed=90_000 + e, follow_orders=e % 2 == 0)
        env.reset(); pol.reset()
        for t in range(env.cfg.horizon):
            imgs.append(env.observe()[0]); labs.append(labels_for(env.order_view())); eps.append(e)
            _, _, _, done, _ = env.step(pol(env))
            if done:
                break
        print("episode", e, "order-aware" if e % 2 == 0 else "naive", flush=True)
    np.save(f"{DATA}/imgs.npy", np.stack(imgs)); np.save(f"{DATA}/labels.npy", np.stack(labs)); np.save(f"{DATA}/ep.npy", np.array(eps))
    L = np.stack(labs)
    print("frames", len(L), "| slot-0 recipe freq", np.bincount(L[:, 0, 0], minlength=3) / len(L),
          "| open orders mean", (L[:, :, 0] > 0).sum(1).mean())


@torch.no_grad()
def slot_feats(fn, X, dev, bs=128, out=2):
    b = torch.from_numpy(slot_boxes()).to(dev); res = []
    for s in range(0, len(X), bs):
        x = torch.from_numpy(np.ascontiguousarray(X[s:s + bs])).to(dev)
        f = fn(x).float()
        ids = torch.arange(len(x), device=dev).repeat_interleave(NSLOT)[:, None].float()
        r = roi_align(f, torch.cat([ids, b.repeat(len(x), 1)], 1), output_size=out,
                      spatial_scale=f.shape[-1] / x.shape[2], sampling_ratio=-1, aligned=True)
        res.append(r.view(len(x), NSLOT, -1).cpu())
    return torch.cat(res)  # (N, 4, C*out*out)


def linear(Ftr, ytr, Fte, yte, ncls, dev, epochs=100, lr=3e-3):
    torch.manual_seed(0)
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-5
    Ftr, Fte = ((Ftr - mu) / sd).to(dev), ((Fte - mu) / sd).to(dev)
    ytr, yte = torch.from_numpy(ytr).to(dev), torch.from_numpy(yte).to(dev)
    m = nn.Linear(Ftr.shape[1], ncls).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2)
    for _ in range(epochs):
        perm = torch.randperm(len(Ftr), device=dev)
        for s in range(0, len(perm), 512):
            b = perm[s:s + 512]; loss = F.cross_entropy(m(Ftr[b]), ytr[b]); opt.zero_grad(); loss.backward(); opt.step()
    p = m(Fte).argmax(1)
    acc = (p == yte).float().mean().item()
    bal = np.mean([(p[yte == c] == c).float().mean().item() for c in range(ncls) if (yte == c).any()])
    return acc, float(bal)


@torch.no_grad()
def hidden_feats(enc, X, dev, bs=128):
    out = []
    for s in range(0, len(X), bs):
        out.append(enc(torch.from_numpy(np.ascontiguousarray(X[s:s + bs])).to(dev)).float().cpu())
    return torch.cat(out)  # (N, 256)


def probe_all(fn, X, L, tr, dev, hidden=None):
    Fs = slot_feats(fn, X, dev) if hidden is None else hidden[:, None].expand(-1, NSLOT, -1); r = {}
    for k in range(NSLOT):
        for j, (name, n) in enumerate((("recipe", 3), ("urgency", 4))):
            acc, bal = linear(Fs[tr, k], L[tr, k, j], Fs[~tr, k], L[~tr, k, j], n, dev)
            r[f"slot{k}/{name}/acc"], r[f"slot{k}/{name}/bal_acc"] = acc, bal
    r["recipe_bal_acc"] = float(np.mean([r[f"slot{k}/recipe/bal_acc"] for k in range(NSLOT)]))
    r["urgency_bal_acc"] = float(np.mean([r[f"slot{k}/urgency/bal_acc"] for k in range(NSLOT)]))
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["make", "probe"])
    ap.add_argument("--ckpts", nargs="*", default=[]); ap.add_argument("--out", default="")
    A = ap.parse_args(); dev = "cuda"
    if A.cmd == "make":
        return make()
    X = np.load(f"{DATA}/imgs.npy", mmap_mode="r"); L = np.load(f"{DATA}/labels.npy"); tr = np.load(f"{DATA}/ep.npy") < 12
    res = json.load(open(A.out)) if os.path.exists(A.out) else {}
    if "reference/raw_pixels" not in res:
        res["reference/raw_pixels"] = probe_all(lambda x: x.permute(0, 3, 1, 2).float() / 255, X, L, tr, dev)
        from scope2_encoder.encoder import load_encoder, to_input
        enc = load_encoder("/workspace/overcook/VLR_final/scope2_encoder/cnn8_procgen3d_224.pt").to(dev).eval()
        res["reference/state_cnn"] = probe_all(lambda x: enc(to_input(x.cpu(), dev)), X, L, tr, dev)
        json.dump(res, open(A.out, "w"), indent=1)
        for k in ("reference/raw_pixels", "reference/state_cnn"):
            print(f"{k:28s} recipe {res[k]['recipe_bal_acc']:.3f}  urgency {res[k]['urgency_bal_acc']:.3f}", flush=True)
    from overcooked_rl.models import ActorCritic
    for ck in A.ckpts:
        if ck in res:
            continue
        m = ActorCritic.from_checkpoint(ck, map_location=dev)[0].to(dev).eval()
        res[ck] = {"map": probe_all(m.actor_enc.features, X, L, tr, dev),
                   "hidden": probe_all(None, X, L, tr, dev, hidden=hidden_feats(m.actor_enc, X, dev))}
        json.dump(res, open(A.out, "w"), indent=1)
        h, mp = res[ck]["hidden"], res[ck]["map"]
        print(f"{os.path.basename(os.path.dirname(ck))}/{os.path.basename(ck):16s} hidden: recipe {h['recipe_bal_acc']:.3f} "
              f"(slot0 {h['slot0/recipe/bal_acc']:.3f}) urgency {h['urgency_bal_acc']:.3f} | map: recipe {mp['recipe_bal_acc']:.3f}",
              flush=True)


if __name__ == "__main__":
    main()
