"""Linear probes: does a pixel policy's encoder learn the game state?

For pixel-observation policies (Nature CNN `pixel` or IMPALA ResNet `impala`), fit a linear map
(ridge regression) from the encoder's activations to the 96-number `featurized` state of the
same chef (what the MLP policies get as input) and measure how well it predicts unseen states.
Run over a run's snapshots (`--ckpt-every-steps`) to see *when* in training each part of the
state becomes linearly readable.

Data: states collected once per run (cached in <run>/probe_data.npz) by playing the run's final
policy with 25% random actions, half the episodes from OmniReset starts so held items and pot
contents vary. Every state gives two samples (one per chef, egocentric image as in training).
Train / validation / test splits are by episode, so near-identical consecutive frames never
straddle the split. Ridge strength is picked per target on validation; scores are on test.

Probed layers: `conv` (flattened conv output) and `fc` (the 256-d encoder output the policy
head reads). Controls: the step-0 snapshot (random untrained encoder, same architecture) and
`pixels` (ridge on the raw image downsampled to 16x16x3).

Score: R^2 per state entry (1 = perfectly decoded, 0 = no better than the mean), averaged per
group; entries constant in the data (e.g. tomatoes in an onion-only kitchen) are skipped. Also
`held_acc`: accuracy of reading the chef's held item (none/onion/soup/dish/tomato) by argmax.

    python -m overcooked_rl.linear_probe runs/stages_pixel_cramped_room
    python -m overcooked_rl.linear_probe checkpoints/nature_sparse_cramped_room.pt   # single file
Writes <run>/linear_probe.csv (single files: runs/probes/<name>_linear_probe.csv, compared with a
freshly initialised encoder of the same architecture).
"""

from __future__ import annotations

import argparse
import csv
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------- state-vector names / groups
def _player_names(p):
    n = [f"{p}_facing_{d}" for d in "NSEW"] + [f"{p}_held_{o}" for o in ("onion", "soup", "dish", "tomato")]
    for o in ("onion", "tomato", "dish", "soup"):
        n += [f"{p}_closest_{o}_dx", f"{p}_closest_{o}_dy"]
    n += [f"{p}_closest_soup_n_onions", f"{p}_closest_soup_n_tomatoes"]
    for o in ("serving", "empty_counter"):
        n += [f"{p}_closest_{o}_dx", f"{p}_closest_{o}_dy"]
    for j in range(2):
        n += [f"{p}_pot{j}_{k}" for k in ("exists", "empty", "full", "cooking", "ready", "n_onions",
                                          "n_tomatoes", "cook_time", "dx", "dy")]
    return n + [f"{p}_wall_{k}" for k in range(4)]


NAMES = _player_names("own") + _player_names("partner") + ["partner_rel_dx", "partner_rel_dy", "own_x", "own_y"]
assert len(NAMES) == 96


def _group(name):
    if name in ("own_x", "own_y"):
        return "own_position"
    if name.startswith("partner_rel"):
        return "partner_offset"
    who, rest = name.split("_", 1)
    if rest.startswith("facing"):
        return f"{who}_facing"
    if rest.startswith("held"):
        return f"{who}_held"
    if rest.startswith("wall"):
        return f"{who}_walls"
    if rest.startswith("pot") and rest.endswith(("_dx", "_dy")):
        return f"{who}_pot_offsets"
    if rest.startswith("pot") or "soup_n_" in rest:
        return f"{who}_pot_contents"
    return f"{who}_object_offsets"  # closest onion/dish/soup/serving/counter (dx, dy)


GROUPS = [_group(n) for n in NAMES]
GROUP_ORDER = list(dict.fromkeys(GROUPS))
HELD_IDX = [NAMES.index(f"own_held_{o}") for o in ("onion", "soup", "dish", "tomato")]


# ---------------------------------------------------------------- data
def collect(ckpt_path, n_states, seed=0, epsilon=0.25, omni_prob=0.5, every=2, device="cpu"):
    """Returns images (N, H, W, 3) uint8, targets (N, 96) float32, episode id (N,)."""
    from overcooked_rl.envs import EnvConfig, OvercookedSelfPlayEnv, featurize
    from overcooked_rl.evaluate import policy_from_checkpoint

    np.random.seed(seed)
    policy, cfg = policy_from_checkpoint(ckpt_path, device=device, env_overrides={"omni_prob": omni_prob})
    assert cfg.obs_type == "pixels", "linear probes are for pixel-observation policies"
    env = OvercookedSelfPlayEnv(cfg)
    rng = np.random.default_rng(seed)
    imgs, tgts, eps = [], [], []
    ep = 0
    while len(imgs) < 2 * n_states:
        env.reset()
        policy.reset()
        done, t = False, 0
        while not done:
            if t % every == 0:
                imgs.append(env.observe())  # (2, H, W, 3) egocentric renders
                tgts.append(featurize(env.base_env, env.state, "featurized"))
                eps.append(ep)
            a = np.asarray(policy(env))
            rand = rng.random(2) < epsilon
            a[rand] = rng.integers(0, 6, rand.sum())
            _, _, _, done, _ = env.step(a, observe=False)
            t += 1
        ep += 1
    imgs, tgts = np.concatenate(imgs), np.concatenate(tgts).astype(np.float32)
    eps = np.repeat(np.array(eps), 2)
    return imgs, tgts, eps, cfg.layout


def load_or_collect(cache, ckpt_path, n_states, seed, device="cpu"):
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=False)
        return d["imgs"], d["tgts"], d["eps"], str(d["layout"])
    imgs, tgts, eps, layout = collect(ckpt_path, n_states, seed, device=device)
    np.savez_compressed(cache, imgs=imgs, tgts=tgts, eps=eps, layout=layout)
    return imgs, tgts, eps, layout


# ---------------------------------------------------------------- features
MAX_CONV_DIM = 2048  # = IMPALA's conv output at 64 px; larger maps are average-pooled down to this


@torch.no_grad()
def encoder_features(model, imgs, device, batch=256):
    """{'conv': (N, <=2048), 'fc': (N, 256)} activations of the actor encoder. The conv map is
    average-pooled to the largest s x s grid with C*s*s <= 2048 (64 px maps are used as they are:
    Nature 64x4x4, IMPALA 32x8x8; at 224 px Nature 64x24x24 -> 64x5x5, IMPALA 32x28x28 -> 32x8x8)."""
    enc = model.actor_enc.to(device).eval()
    conv_mod = enc.stack if hasattr(enc, "stack") else enc.conv
    spatial, flatten = conv_mod[:-1], conv_mod[-1]
    out = {"conv": [], "fc": []}
    for s in range(0, len(imgs), batch):
        x = torch.as_tensor(imgs[s:s + batch], device=device).permute(0, 3, 1, 2).float() / 255.0
        m = spatial(x)  # (B, C, H, W)
        out["fc"].append(enc.fc(flatten(m)).float().cpu())
        c, h = m.shape[1], m.shape[2]
        side = min(h, int((MAX_CONV_DIM // c) ** 0.5))
        out["conv"].append((m if side == h else F.adaptive_avg_pool2d(m, side)).flatten(1).float().cpu())
    return {k: torch.cat(v) for k, v in out.items()}


def pixel_features(imgs, size=16):
    x = torch.as_tensor(imgs).permute(0, 3, 1, 2).float() / 255.0
    return F.adaptive_avg_pool2d(x, size).reshape(len(imgs), -1)


# ---------------------------------------------------------------- ridge probe
LAMBDAS = np.logspace(-3, 4, 15)


def ridge_probe(X, Y, split, device):
    """Fit ridge on train for every lambda (one eigendecomposition), pick the best lambda per
    target on validation, return test R^2 per target (nan for constant targets) and test preds."""
    tr, va, te = (torch.as_tensor(split == k) for k in range(3))
    X = X.to(device, torch.float64)
    Y = torch.as_tensor(Y, device=device, dtype=torch.float64)
    mu, sd = X[tr].mean(0), X[tr].std(0)
    # units (almost) silent on train carry no usable signal; standardising them by a ~0 std would
    # blow up the rare test samples where they fire, so they are dropped
    live = sd > 1e-3 * sd.max()
    X = ((X - mu) / sd.clamp(min=1e-6))[:, live]
    ym = Y[tr].mean(0)
    Yc = Y - ym
    Xt, Yt = X[tr], Yc[tr]
    evals, V = torch.linalg.eigh(Xt.T @ Xt / len(Xt))
    XtY = V.T @ (Xt.T @ Yt / len(Xt))  # (D, T) in eigenbasis
    best_r2 = torch.full((Y.shape[1],), -np.inf, device=device, dtype=torch.float64)
    best_W = torch.zeros(X.shape[1], Y.shape[1], device=device, dtype=torch.float64)
    var_va = Yc[va].var(0)
    for lam in LAMBDAS:
        W = V @ (XtY / (evals[:, None] + lam))
        r2 = 1 - ((X[va] @ W - Yc[va]) ** 2).mean(0) / var_va.clamp(min=1e-12)
        better = r2 > best_r2
        best_r2 = torch.where(better, r2, best_r2)
        best_W[:, better] = W[:, better]
    pred = X[te] @ best_W + ym
    var_te = Y[te].var(0)
    r2 = 1 - ((pred - Y[te]) ** 2).mean(0) / var_te.clamp(min=1e-12)
    const = (Y[tr].var(0) < 1e-8) | (var_te < 1e-8)
    r2[const] = float("nan")
    return r2.cpu().numpy(), pred.cpu().numpy()


def held_accuracy(pred, Y):
    """Own held item read by argmax over (none, onion, soup, dish, tomato); none = all ~0."""
    p = np.concatenate([1 - pred[:, HELD_IDX].sum(1, keepdims=True), pred[:, HELD_IDX]], 1)
    y = np.concatenate([1 - Y[:, HELD_IDX].sum(1, keepdims=True), Y[:, HELD_IDX]], 1)
    return float((p.argmax(1) == y.argmax(1)).mean())


def summarize(r2, pred, Y_te):
    row = {"mean_r2": float(np.nanmean(r2))}
    for g in GROUP_ORDER:
        v = [r2[i] for i in range(96) if GROUPS[i] == g and not np.isnan(r2[i])]
        row[f"r2_{g}"] = float(np.mean(v)) if v else float("nan")
    row["held_acc"] = held_accuracy(pred, Y_te)
    y = np.concatenate([1 - Y_te[:, HELD_IDX].sum(1, keepdims=True), Y_te[:, HELD_IDX]], 1).argmax(1)
    row["held_acc_majority"] = float(np.bincount(y).max() / len(y))  # always guessing the commonest item
    return row


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("target", help="run dir with ckpts/step_*.pt, or a single pixel checkpoint")
    p.add_argument("--states", type=int, default=15000, help="states to collect (2 samples each)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    device = torch.device(a.device if torch.cuda.is_available() else "cpu")

    from overcooked_rl.models import ActorCritic

    if os.path.isdir(a.target):
        paths = sorted(glob.glob(os.path.join(a.target, "ckpts", "step_*.pt")))
        assert paths, f"no snapshots in {a.target}/ckpts"
        data_policy = paths[-1]
        out_dir, cache = a.target, os.path.join(a.target, "probe_data.npz")
    else:
        paths = [a.target]
        data_policy = a.target
        base = os.path.basename(os.path.splitext(a.target)[0])
        out_dir = os.path.join("runs", "probes")  # never write next to tracked checkpoints
        os.makedirs(out_dir, exist_ok=True)
        cache = os.path.join(out_dir, base + "_probe_data.npz")
    imgs, Y, eps, layout = load_or_collect(cache, data_policy, a.states, a.seed, str(device))
    # episode-level split 60 / 20 / 20
    rng = np.random.default_rng(a.seed)
    uniq = rng.permutation(np.unique(eps))
    cut1, cut2 = int(0.6 * len(uniq)), int(0.8 * len(uniq))
    which = np.zeros(eps.max() + 1, int)
    which[uniq[cut1:cut2]], which[uniq[cut2:]] = 1, 2
    split = which[eps]
    Y_te = Y[split == 2]
    print(f"{layout}: {len(Y)} samples ({(split == 0).sum()} train / {(split == 1).sum()} val / "
          f"{(split == 2).sum()} test), {int((Y.var(0) > 1e-8).sum())}/96 state entries vary")

    rows = []
    eval_ret = {}  # step -> normal-start return measured by `overcooked_rl.probe` (if it was run)
    probe_csv = os.path.join(a.target, "probe.csv") if os.path.isdir(a.target) else ""
    if probe_csv and os.path.exists(probe_csv):
        with open(probe_csv) as f:
            eval_ret = {int(r["step"]): float(r["mean_return"]) for r in csv.DictReader(f)}
    elif os.path.isdir(a.target):
        print(f"(no {probe_csv}: run `python -m overcooked_rl.probe {a.target}` to add eval returns)")

    def report(row):
        row = {**row, "eval_return": eval_ret.get(row["step"])}
        rows.append(row)
        print(f"  {row['model']:<34} {row['layer']:<6} mean R2 {row['mean_r2']:.3f} | held acc {row['held_acc']:.3f} | "
              + " ".join(f"{g.replace('own_', '').replace('partner', 'pt')[:14]} {row[f'r2_{g}']:.2f}"
                         for g in ("own_held", "own_position", "own_pot_contents", "own_object_offsets",
                                   "partner_offset", "partner_held")), flush=True)

    r2, pred = ridge_probe(pixel_features(imgs), Y, split, device)
    report({"model": "pixels_16x16", "step": -1, "layer": "pixels", "return": None, **summarize(r2, pred, Y_te)})

    single = not os.path.isdir(a.target)
    for path in paths:
        model, ck = ActorCritic.from_checkpoint(path, map_location="cpu")
        assert model.config["arch"] in ("pixel", "impala"), f"{path}: not a pixel policy"
        variants = [(os.path.basename(path), model, int(ck.get("global_step", 0)), ck.get("train_sparse_return"))]
        if single:  # no step-0 snapshot: compare against a freshly initialised encoder
            torch.manual_seed(a.seed)
            variants.insert(0, ("random_init", ActorCritic(**ck["model_config"]), 0, None))
        for name, m, step, ret in variants:
            feats = encoder_features(m, imgs, device)
            for layer in ("conv", "fc"):
                r2, pred = ridge_probe(feats[layer], Y, split, device)
                report({"model": name, "step": step, "layer": layer, "return": ret, **summarize(r2, pred, Y_te)})

    out = os.path.join(out_dir, "linear_probe.csv" if os.path.isdir(a.target)
                       else os.path.basename(os.path.splitext(a.target)[0]) + "_linear_probe.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
