"""Qualitative figures for the final report (report/cvpr_final/fig/).

  readout  what a linear probe reads from one test frame: state CNN vs the policy CNN that started from it (after PPO).
           Each counter item / held item / pot is marked green (read right) or red (read wrong).
  saliency where the rush-hour PPO policy looks: occlusion map (how much hiding a 32 px patch changes the action
           distribution, KL), on frames from its own game.
  timeline rush hour, one game (seed 0): what each chef carries over time, teacher (oldest order first) vs PPO.
           Also prints the mean time a finished soup is carried before it is served, over 20 games.

    python make_qual_figs.py readout saliency timeline
Results are cached in report/cvpr_final/fig/qual_cache/ so a redraw is quick.
"""
import os, sys, json, pickle
import numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.patches as pa

sys.path.insert(0, "/workspace/overcook/VLR_final/src"); sys.path.insert(0, "/workspace/overcook/VLR_final")
from rl_ckpt_probe import load_probe_data, tile_features  # noqa: E402
from probe import Head, loss_fn  # noqa: E402

R = "/workspace/overcook/rl_soup_rush"; FIG = "/workspace/overcook/report/cvpr_final/fig"
CACHE = f"{FIG}/qual_cache"; os.makedirs(CACHE, exist_ok=True); DEV = "cuda"
RULES = dict(order_interval=15, order_patience=60, order_values="tomato=60", order_expire_penalty=10, order_tip_step=4)
POLICY_PRE = f"{R}/ppo_cnn8_follow_pre/ppo_u0157.pt"      # policy that started from the state CNN, end of PPO
RUSH_PPO = f"{R}/ppo_cnn8_value2/ppo_u0235.pt"           # rush hour, 3M steps
GREEN, RED, BLUE, ORANGE = "#1a9850", "#d73027", "#2166ac", "#f46d43"
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})


# ----------------------------------------------------------------------------------------------------- readout
def train_head(F, L, tr, ncls, epochs=60, bs=256, lr=3e-3):
    torch.manual_seed(0)
    Ftr, Ltr = F[tr].to(DEV), torch.from_numpy(L[tr]).to(DEV)
    head = Head(F.shape[1], ncls, "linear").to(DEV)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * ((len(Ftr) + bs - 1) // bs))
    for _ in range(epochs):
        head.train(); perm = torch.randperm(len(Ftr), device=DEV)
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]; loss = loss_fn(head(Ftr[b]), Ltr[b])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    head.eval()
    with torch.no_grad():
        lg = head(F.to(DEV))
    return torch.stack([l.argmax(1) for l in lg], 1).cpu().numpy()   # (N, K, mh, mw)


def readout_preds():
    f = f"{CACHE}/readout.npz"
    if os.path.exists(f):
        return dict(np.load(f))
    spec, X, B, L, tr = load_probe_data("follow"); mh, mw = spec["max_h"], spec["max_w"]
    ncls = [len(v) for v in spec["labels"].values()]
    from scope2_encoder.encoder import load_encoder, to_input
    enc = load_encoder("/workspace/overcook/VLR_final/scope2_encoder/cnn8_procgen3d_224.pt").to(DEV).eval()
    P_state = train_head(tile_features(lambda x: enc(to_input(x.cpu(), DEV)), X, B, mh, mw, DEV), L, tr, ncls)
    from overcooked_rl.models import ActorCritic
    model, _ = ActorCritic.from_checkpoint(POLICY_PRE, map_location=DEV)
    P_pol = train_head(tile_features(model.to(DEV).actor_enc.eval().features, X, B, mh, mw, DEV), L, tr, ncls)
    out = dict(P_state=P_state, P_pol=P_pol, L=L, tr=tr)
    np.savez_compressed(f, **out); return out


def readout():
    spec, X, B, _, _ = load_probe_data("follow"); mh, mw = spec["max_h"], spec["max_w"]
    keys = list(spec["labels"]); K = {k: i for i, k in enumerate(keys)}
    d = readout_preds(); L, tr, Ps, Pp = d["L"], d["tr"], d["P_state"], d["P_pol"]

    def marks(P, i):
        """(box, ok, kind) for every tile that has a counter item, a chef or a pot in the truth."""
        out = []
        for y in range(mh):
            for x in range(mw):
                b = B[i, y * mw + x]
                g = L[i, :, y, x]
                if g[K["counter_obj"]] > 0:
                    out.append((b, P[i, K["counter_obj"], y, x] == g[K["counter_obj"]], "counter"))
                if g[K["player"]] > 0:
                    out.append((b, P[i, K["held"], y, x] == g[K["held"]], "held"))
                if g[K["pot_status"]] >= 0:
                    ok = all(P[i, K[k], y, x] == g[K[k]] for k in ("pot_n", "pot_status"))
                    out.append((b, ok, "pot"))
        return out

    # test frames where the state CNN reads every counter item and held item, and the policy misses some
    test = np.where(~tr)[0]; score = []
    for i in test:
        ms, mp = marks(Ps, i), marks(Pp, i)
        n_c = sum(k == "counter" for _, _, k in ms)
        if n_c < 3 or not all(ok for _, ok, k in ms if k != "pot"):
            continue
        miss = sum(not ok for _, ok, k in mp if k == "counter")
        score.append((miss, n_c, i))
    score.sort(reverse=True); pick = [score[0][2]]
    for s in score[1:]:
        if abs(s[2] - pick[0]) > 200:
            pick.append(s[2]); break
    print("readout frames", pick, [s for s in score[:5]])

    fig, axs = plt.subplots(1, 2 * len(pick), figsize=(7.0, 1.95), gridspec_kw=dict(wspace=0.04))
    titles = ["state CNN", "policy CNN"]
    for c, i in enumerate(pick):
        for e, P in enumerate([Ps, Pp]):
            ax = axs[2 * c + e]; ax.imshow(X[i]); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(titles[e], fontsize=10, pad=3)
            for b, ok, kind in marks(P, i):
                if kind == "pot":
                    continue
                x0, y0, x1, y1 = b
                ax.add_patch(pa.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=2.0,
                                          ec=GREEN if ok else RED, ls="-" if ok else (0, (2, 1))))
    h = [pa.Patch(fc="none", ec=GREEN, lw=2, label="read correctly"),
         pa.Patch(fc="none", ec=RED, lw=2, ls="--", label="read wrong")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.07), fontsize=9)
    fig.savefig(f"{FIG}/qual_readout.pdf", bbox_inches="tight"); fig.savefig(f"{FIG}/qual_readout.png", dpi=200, bbox_inches="tight")
    # how often is each kind read right, over all test frames (for the text)
    for name, P in (("state", Ps), ("policy", Pp)):
        acc = {}
        for kind in ("counter", "held", "pot"):
            v = [ok for i in test for _, ok, k in marks(P, i) if k == kind]
            acc[kind] = round(float(np.mean(v)), 3)
        print(name, "fraction of items read right on test frames:", acc)


# ---------------------------------------------------------------------------------------------------- rush game
def held_name(p):
    h = p.held_object
    return "none" if h is None else h.name


def play_rush(which, seed):
    from overcooked_rl.envs import EnvConfig, OvercookedSelfPlayEnv
    from overcooked_rl.evaluate import NNJointPolicy, run_episode
    from overcooked_rl.scripted import ScriptedJointPolicy
    if which == "teacher":
        env = OvercookedSelfPlayEnv(EnvConfig("soup_rush", orders=True, obs_type="featurized", **RULES))
        pol = ScriptedJointPolicy(seed=0, follow_orders=True); obs = None
    else:
        pol, meta = NNJointPolicy.from_checkpoint(RUSH_PPO, device=DEV)
        env = OvercookedSelfPlayEnv(EnvConfig(**meta["env_config"]))
    ev = []; q = env.queue; step0 = q.step
    def rec(t, delivered=(), _s=step0):
        r, e = _s(t, delivered); ev.extend([dict(x, t=int(t)) for x in e]); return r, e
    q.step = rec
    np.random.seed(seed); torch.manual_seed(seed)
    frames = []
    if which != "teacher" and seed == 0:  # keep chef 0's observation (what the network sees) at every step
        call = pol.__call__
        def wrapped(e, _c=call):
            frames.append(e.observe()[0].copy()); return _c(e)
        pol_call = wrapped
        class P:
            reset = pol.reset
            __call__ = staticmethod(pol_call)
        st, ro = run_episode(env, P())
    else:
        st, ro = run_episode(env, pol)
    q.step = step0
    held = np.array([[held_name(p) for p in s.players] for s in ro["states"]])
    pots = np.array([[pot_code(s, p) for p in env.mdp.get_pot_locations()] for s in ro["states"]])
    return dict(held=held, pots=pots, events=ev, ret=st["sparse_return"], frames=np.array(frames, dtype=np.uint8) if frames else None,
                actions=np.array(ro["actions"]))


def pot_code(state, pos):
    """0 empty, 1 filling, 2 cooking onion, 3 cooking tomato, 4 ready."""
    o = state.objects.get(pos)
    if o is None or o.name != "soup" or not o.ingredients:
        return 0
    if o.is_ready:
        return 4
    if o.is_cooking:
        return 3 if o.ingredients[0] == "tomato" else 2
    return 1


def soup_carry_time(held):
    """Lengths (steps) of every stretch in which a chef carries a finished soup."""
    out = []
    for c in range(held.shape[1]):
        run = 0
        for h in held[:, c]:
            if h == "soup":
                run += 1
            elif run:
                out.append(run); run = 0
    return out


def rush_games():
    f = f"{CACHE}/rush_games.pkl"
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    g = {w: [play_rush(w, k) for k in range(20)] for w in ("teacher", "ppo")}
    for w in g:  # keep frames only for game 0
        for x in g[w][1:]:
            x["frames"] = None
    pickle.dump(g, open(f, "wb")); return g


def timeline():
    g = rush_games()
    for w in g:
        c = [soup_carry_time(x["held"]) for x in g[w]]
        flat = [v for cc in c for v in cc]
        frac = np.mean([(x["held"] == "soup").mean() for x in g[w]])
        print(f"{w:8s} return {np.mean([x['ret'] for x in g[w]]):.0f} | soup carried {np.mean(flat):.1f} steps on average "
              f"(median {np.median(flat):.0f}), {100 * frac:.1f}% of chef-steps holding soup")
    for w in g:
        P = np.concatenate([x["pots"][:-1] for x in g[w]])
        print(f"{w:8s} pot time: empty {np.mean(P == 0):.2f} filling {np.mean(P == 1):.2f} "
              f"cooking {np.mean((P == 2) | (P == 3)):.2f} ready {np.mean(P == 4):.2f}; "
              f"stay actions {np.mean([np.mean(x['actions'] == 4) for x in g[w]]):.2f}")
    for w in g:  # left pot (next to the onion box) = onion, right pot = tomato: how often is a soup cooked in "its" pot?
        own, fill = [], []
        for x in g[w]:
            for c, mine in ((0, 2), (1, 3)):
                h = x["pots"][:-1, c]; t = 0
                while t < len(h):
                    s0 = t
                    while t < len(h) and h[t] == h[s0]:
                        t += 1
                    if h[s0] in (2, 3):
                        own.append(h[s0] == mine)
                    if h[s0] == 1:
                        fill.append(t - s0)
        print(f"{w:8s} soups cooked in their own pot {np.mean(own):.2f}, mean filling time {np.mean(fill):.1f} steps")
    fig, ax = plt.subplots(figsize=(7.0, 1.3)); draw_timeline(ax, g)
    fig.savefig(f"{FIG}/qual_timeline.pdf", bbox_inches="tight"); fig.savefig(f"{FIG}/qual_timeline.png", dpi=200, bbox_inches="tight")


def draw_timeline(ax, g, legend_y=1.36):
    col = {1: "#c7c7c7", 2: "#e6ab02", 3: RED, 4: BLUE}
    ys = {("teacher", 0): 3.6, ("teacher", 1): 2.8, ("ppo", 0): 1.0, ("ppo", 1): 0.2}
    for (w, c), y in ys.items():
        x = g[w][0]; h = x["pots"][:-1, c]; t = 0
        while t < len(h):
            s0 = t
            while t < len(h) and h[t] == h[s0]:
                t += 1
            if h[s0]:
                ax.add_patch(pa.Rectangle((s0, y - 0.32), t - s0, 0.64, color=col[h[s0]], lw=0))
        if c == 0:
            for e in x["events"]:
                if e["type"] == "served":
                    ax.plot([e["t"]], [y + 0.62], marker="v", color="k", ms=3.5, ls="")
    ax.set_yticks(list(ys.values())); ax.set_yticklabels(["left pot", "right pot"] * 2, fontsize=8)
    ax.text(-0.095, 3.2, "teacher", ha="right", va="center", fontsize=9, fontweight="bold", transform=ax.get_yaxis_transform())
    ax.text(-0.095, 0.6, "PPO", ha="right", va="center", fontsize=9, fontweight="bold", transform=ax.get_yaxis_transform())
    ax.set_xlim(0, 400); ax.set_ylim(-0.3, 4.5); ax.set_xlabel("game step", fontsize=9, labelpad=1)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    h = [pa.Patch(color=col[1], label="filling"), pa.Patch(color=col[2], label="cooking onion"),
         pa.Patch(color=col[3], label="cooking tomato"), pa.Patch(color=col[4], label="soup ready"),
         plt.Line2D([], [], marker="v", color="k", ls="", ms=5, label="order served")]
    ax.legend(handles=h, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, legend_y), fontsize=8.5)


# ---------------------------------------------------------------------------------------------------- saliency
@torch.no_grad()
def occlusion(model, img, patch=32, stride=8, target="action"):
    x = torch.as_tensor(img, device=DEV).float()[None]
    blur = torch.nn.functional.avg_pool2d(x.permute(0, 3, 1, 2), 31, 1, 15, count_include_pad=False).permute(0, 2, 3, 1)
    p0 = torch.softmax(model.logits(x), -1); v0 = model.value(x)
    pos = [(y, xx) for y in range(0, 224 - patch + 1, stride) for xx in range(0, 224 - patch + 1, stride)]
    heat = torch.zeros(224, 224, device=DEV); cnt = torch.zeros(224, 224, device=DEV)
    for s in range(0, len(pos), 128):
        chunk = pos[s:s + 128]; xb = x.repeat(len(chunk), 1, 1, 1)
        for j, (y, xx) in enumerate(chunk):
            xb[j, y:y + patch, xx:xx + patch] = blur[0, y:y + patch, xx:xx + patch]
        if target == "value":
            kl = (model.value(xb) - v0).abs()
        else:
            p = torch.softmax(model.logits(xb), -1)
            kl = (p0 * (p0.clamp_min(1e-8).log() - p.clamp_min(1e-8).log())).sum(-1)
        for j, (y, xx) in enumerate(chunk):
            heat[y:y + patch, xx:xx + patch] += kl[j]; cnt[y:y + patch, xx:xx + patch] += 1
    return (heat / cnt.clamp_min(1)).cpu().numpy()


def saliency():
    from overcooked_rl.models import ActorCritic
    g = rush_games(); x = g["ppo"][0]; F = x["frames"]; held = x["held"][:-1, 0]
    model, _ = ActorCritic.from_checkpoint(RUSH_PPO, map_location=DEV); model = model.to(DEV).eval()
    # one frame per situation: carrying an ingredient, a dish, a finished soup, and empty-handed
    want = [("onion", "carrying an onion"), ("dish", "carrying a dish"), ("soup", "carrying a soup"), ("none", "empty-handed")]
    picks = []
    for k, title in want:
        idx = np.where(held == k)[0]
        idx = idx[(idx > 40)]
        if len(idx) == 0 and k == "onion":
            idx = np.where(held == "tomato")[0]; title = "carrying a tomato"
        picks.append((int(idx[len(idx) // 2]), title))
    fig, axs = plt.subplots(2, 4, figsize=(7.0, 3.8), gridspec_kw=dict(wspace=0.04, hspace=0.12))
    for j, (t, title) in enumerate(picks):
        for r, tg in enumerate(("action", "value")):
            ax = axs[r, j]; hmap = occlusion(model, F[t], target=tg); hmap = hmap / (hmap.max() + 1e-9)
            ax.imshow(F[t]); ax.imshow(hmap, cmap="magma", alpha=0.55, vmin=0, vmax=1)
            if r == 0:
                ax.set_title(title, fontsize=10, pad=3)
            ax.set_xticks([]); ax.set_yticks([])
        axs[0, 0].set_ylabel("action"); axs[1, 0].set_ylabel("value")
    print("saliency frames", picks)
    fig.savefig(f"{FIG}/qual_saliency.pdf", bbox_inches="tight"); fig.savefig(f"{FIG}/qual_saliency.png", dpi=200, bbox_inches="tight")
    for t, title in picks:
        plt.imsave(f"{CACHE}/frame_{t}.png", F[t])


def combined(readout_frame=4665, sal_frame=219):
    """One half-page figure: (a) probe readout, state CNN vs policy CNN; (b) occlusion maps for action and value of the
    rush-hour PPO policy; (c) pot timeline, teacher vs PPO (rush hour, game 0)."""
    spec, X, B, _, _ = load_probe_data("follow"); mh, mw = spec["max_h"], spec["max_w"]
    K = {k: i for i, k in enumerate(spec["labels"])}
    d = readout_preds(); L = d["L"]
    from overcooked_rl.models import ActorCritic
    g = rush_games(); F = g["ppo"][0]["frames"]
    model, _ = ActorCritic.from_checkpoint(RUSH_PPO, map_location=DEV); model = model.to(DEV).eval()
    fig = plt.figure(figsize=(7.0, 3.55))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.62], hspace=0.22, wspace=0.05)
    i = readout_frame
    for e, (P, title) in enumerate(((d["P_state"], "(a) state CNN"), (d["P_pol"], "policy CNN"))):
        ax = fig.add_subplot(gs[0, e]); ax.imshow(X[i]); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=9.5, pad=3, loc="left" if e == 0 else "center")
        for y in range(mh):
            for x in range(mw):
                gt = L[i, :, y, x]; b = B[i, y * mw + x]
                for kind, key in (("counter_obj", "counter_obj"), ("player", "held")):
                    if gt[K[kind]] > 0:
                        ok = P[i, K[key], y, x] == gt[K[key]]
                        ax.add_patch(pa.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, lw=1.8,
                                                  ec=GREEN if ok else RED, ls="-" if ok else (0, (2, 1))))
    for e, (tg, title) in enumerate((("action", "(b) action map"), ("value", "value map"))):
        ax = fig.add_subplot(gs[0, 2 + e]); hmap = occlusion(model, F[sal_frame], target=tg); hmap /= hmap.max() + 1e-9
        ax.imshow(F[sal_frame]); ax.imshow(hmap, cmap="magma", alpha=0.55, vmin=0, vmax=1)
        ax.set_title(title, fontsize=9.5, pad=3, loc="left" if e == 0 else "center"); ax.set_xticks([]); ax.set_yticks([])
    ax = fig.add_subplot(gs[1, :]); draw_timeline(ax, g, legend_y=-0.40)
    ax.set_title("(c) the two pots during one rush-hour game", fontsize=9.5, loc="left", pad=4)
    fig.savefig(f"{FIG}/qual.pdf", bbox_inches="tight"); fig.savefig(f"{FIG}/qual.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    for job in sys.argv[1:]:
        globals()[job]()
