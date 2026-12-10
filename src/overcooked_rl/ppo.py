"""PPO self-play for two-player Overcooked (PyTorch, CleanRL-style single file).

One policy (parameter sharing) controls both chefs; each chef gets its own egocentric
observation. Default reward is the *sparse* team reward (20 per delivered soup, shared by
both chefs). `--reward shaped` adds the env's sub-goal shaping (onion in pot / dish pickup /
soup pickup), linearly annealed to 0 over `--shaping-anneal-steps`. `--idle-penalty c` subtracts
c per game step in which a chef's cell, facing and held item stay the same (a reward of 20 per soup).

`--critic central` gives the critic both chefs' observations (MAPPO); the actor still acts from
its own. `--level subtask` (or `tile`: "walk to tile k and interact") trains a macro-action policy whose choices a planner executes
(see subtasks.py): steps last until either chef's sub-task ends, only the chefs that choose are in
the policy loss, and returns are discounted by gamma**duration. Step counts and
`--total-timesteps` are always in primitive environment steps.

`--omni-prob p` starts a
fraction p of episodes from random mid-game states (OmniReset, see omni.py); logged returns and
best.pt use only episodes from the standard start. `--omni-pots full` adds cooking / ready pots,
`--omni-len L` makes a random start a short L-step piece of a running game (clock and order queue
mid-game; the cut is a time-limit truncation, so values bootstrap through it). `--layout a,b,c` trains one policy on several
kitchens at once (env i plays layout i mod 3); scores are also logged per kitchen.

Example:
    uv run python -m overcooked_rl.ppo --layout cramped_room --reward sparse --total-timesteps 20000000
    uv run python -m overcooked_rl.ppo --layout coordination_ring --level subtask --critic central \
        --num-steps 128 --total-timesteps 5000000
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import deque
from dataclasses import asdict, dataclass

# One BLAS/OpenMP thread per process, set before numpy/torch load (env workers inherit it). Every
# process otherwise starts ~33 idle-spinning threads, and many runs fighting over the cores slow
# each other down. The learner's own torch threads are set with --torch-threads.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from overcooked_rl.envs import AUX_GROUPS, EnvConfig, SubprocVecEnv  # noqa: E402
from overcooked_rl.models import PIXEL_ARCHS, ActorCritic, freeze_batchnorm  # noqa: E402


@dataclass
class PPOArgs:
    # env
    layout: str = "cramped_room"
    horizon: int = 400
    old_dynamics: bool = True
    obs_type: str = "featurized"  # featurized | lossless | pixels
    pixel_size: int = 64
    camera: str = "fixed"  # pixels: fixed | follow
    orders: bool = False  # timed random order queue as the reward, tickets drawn on pixel observations
    orders_layouts: str = ""  # several kitchens: only these (comma list) use the order queue; "" = all
    order_interval: int = 30  # order-queue rules, see envs.EnvConfig
    order_patience: int = 150
    order_values: str = ""
    order_expire_penalty: float = 10.0
    order_tip_step: int = 4
    order_start: int = 2  # orders open at the start of a game
    order_wrong_penalty: float = 10.0  # a served soup that no open order wants
    order_max: int = 4  # most orders open at once (1: one order at a time; the next arrives when it closes)
    level: str = "primitive"  # primitive | subtask | tile (planner-executed options, semi-MDP)
    subtask_wait: int = 3
    planner: str = "central"  # macro levels: central (joint prioritised planning) | decentral (own path only)
    subtask_mask: bool = True  # macro levels: mask impossible options
    omni_prob: float = 0.0  # OmniReset: fraction of episodes starting from a random mid-game state
    omni_pots: str = "idle"  # idle (original: pots never cooking) | full (also cooking / ready pots)
    omni_counter_prob: float = 0.0  # chance per reachable counter of a random item at a random start
    omni_len: int = 0  # >0: random starts begin at clock horizon - omni_len, order queue already running
    omni_serve_rate: float = 0.045  # queue warm-up for omni_len starts: chance per step an open order was served
    omni_one_recipe: float = 0.0  # chance a random start's queue orders only one (random) recipe all episode
    # reward
    reward: str = "sparse"  # sparse | shaped
    shaping_coef: float = 1.0
    shaping_anneal_steps: float = 5e6
    reward_scale: float = 0.1
    idle_penalty: float = 0.0  # per idle game step per chef (same cell, facing, held item); 0 = off
    # order-matching pot reward (orders on, see envs.EnvConfig.order_pot_reward): per ingredient put in a pot for a
    # soup the open orders still need (minus the same for mixing a pot); fades linearly to 0 over
    # order_pot_anneal_steps (0 = never). Training only: the score is unchanged.
    order_pot_reward: float = 0.0
    order_pot_anneal_steps: float = 0.0
    # >0: auxiliary state-supervision loss with this weight: a linear head on the actor's features predicts
    # envs.AUX_GROUPS (order tickets, pot contents and status, held items, open orders not yet covered); primitive level
    aux_coef: float = 0.0
    # model
    arch: str = "auto"  # auto | mlp | cnn | pixel (Nature CNN) | impala (ResNet) | cnn8 (scope-2 CNN)
    share_encoder: str = "auto"  # auto (= on for pixel archs) | true | false
    hidden: int = 256
    layers: int = 2
    obs_norm: bool = True
    init_from: str = ""  # checkpoint to initialise weights from (e.g. a BC policy)
    init_encoder: str = ""  # (cnn8) start only the CNN from a scope-2 encoder checkpoint; policy/value heads start fresh
    critic_warmup: int = 0  # first N updates train only the value function (use with init_from)
    freeze_obs_norm: bool = False  # forced on with init_from: keep the normaliser the policy was trained with
    critic: str = "local"  # local (critic sees own obs) | central (MAPPO: own + teammate obs)
    # ppo
    total_timesteps: int = 20_000_000  # environment steps (each = 2 agent decisions)
    max_steps: int = 0  # stop early after this many steps, keeping total_timesteps' LR schedule (0 = off)
    num_envs: int = 64
    num_workers: int = 8
    num_steps: int = 400
    lr: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 8
    grad_accum: int = 1  # split each minibatch's forward/backward into this many chunks (same update, less GPU memory)
    update_epochs: int = 4
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.0  # 0 = off
    # bookkeeping
    seed: int = 1
    run_name: str = ""
    out_dir: str = "runs"
    save_every: int = 20  # updates
    ckpt_every_steps: int = 0  # also keep ckpts/step_<N>.pt every N env steps (+ step 0) for learning-stage analysis; 0 = off
    keep_every: int = 0  # also keep ppo_u<update>.pt every N updates (0 = off), e.g. for probing training progress
    video: bool = True  # render a 3D eval video at the end
    device: str = "cuda"
    torch_threads: int = 2  # CPU threads for the learner process (the network runs on the GPU)
    amp: bool = False  # bf16 autocast for the network body (pixel CNNs: ~2x faster updates); logits / values stay fp32


def parse_args() -> PPOArgs:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, v in asdict(PPOArgs()).items():
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            p.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=v)
        else:
            p.add_argument(flag, type=type(v), default=v)
    return PPOArgs(**vars(p.parse_args()))


def train(args: PPOArgs):
    if args.arch == "auto":
        args.arch = {"featurized": "mlp", "lossless": "cnn", "pixels": "pixel"}[args.obs_type]
    share = args.arch in PIXEL_ARCHS if args.share_encoder == "auto" else args.share_encoder.lower() == "true"
    if not args.run_name:
        tag = (f"_{args.level}" if args.level != "primitive" else "") + ("_mappo" if args.critic == "central" else "")
        tag += ("_decentral" if args.planner == "decentral" else "") + ("" if args.subtask_mask else "_nomask")
        tag += f"_idle{args.idle_penalty:g}" if args.idle_penalty else ""
        tag += f"_omni{args.omni_prob:g}" if args.omni_prob else ""
        if args.omni_prob:
            tag += ("_full" if args.omni_pots == "full" else "") + (f"_L{args.omni_len}" if args.omni_len else "")
            tag += f"_ctr{args.omni_counter_prob:g}" if args.omni_counter_prob else ""
            tag += f"_one{args.omni_one_recipe:g}" if args.omni_one_recipe else ""
        lay = args.layout if "," not in args.layout else f"multi{len(args.layout.split(','))}"
        args.run_name = f"{lay}_{args.reward}_{args.obs_type}{tag}_s{args.seed}_{time.strftime('%m%d-%H%M%S')}"
    run_dir = os.path.join(args.out_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "args.json"), "w") as f:
        json.dump(asdict(args), f, indent=2)

    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(run_dir)
    metrics_f = open(os.path.join(run_dir, "metrics.jsonl"), "a")

    torch.set_num_threads(args.torch_threads)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    def amp():
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp and device.type == "cuda")

    env_cfg = EnvConfig(args.layout, args.horizon, args.old_dynamics, args.obs_type, args.pixel_size, args.camera,
                        level=args.level, gamma=args.gamma, subtask_wait=args.subtask_wait,
                        planner=args.planner, subtask_mask=args.subtask_mask, orders=args.orders,
                        orders_layouts=args.orders_layouts,
                        order_interval=args.order_interval, order_patience=args.order_patience,
                        order_values=args.order_values, order_expire_penalty=args.order_expire_penalty,
                        order_tip_step=args.order_tip_step, order_start=args.order_start, order_max=args.order_max,
                        order_wrong_penalty=args.order_wrong_penalty,
                        omni_prob=args.omni_prob, omni_pots=args.omni_pots,
                        omni_counter_prob=args.omni_counter_prob, omni_len=args.omni_len,
                        omni_serve_rate=args.omni_serve_rate, omni_one_recipe=args.omni_one_recipe,
                        order_pot_reward=args.order_pot_reward, aux_labels=args.aux_coef > 0)
    envs = SubprocVecEnv(env_cfg, args.num_envs, args.num_workers, seed=args.seed)
    obs_shape, N, T = envs.obs_shape, args.num_envs, args.num_steps
    obs_dtype = torch.uint8 if envs.obs_dtype == np.uint8 else torch.float32  # pixels stay uint8
    A = 2 * N  # agents per env step (both chefs, shared policy)
    subtask, central = args.level in ("subtask", "tile"), args.critic == "central"
    n_actions = envs.n_actions
    # MAPPO critic input: own obs ++ teammate obs on the last axis (features / channels)
    cobs_shape = (*obs_shape[:-1], 2 * obs_shape[-1]) if central else None
    if central:
        share = False

    def critic_in(o):  # o: (A, *obs_shape) ordered env-major [env0 chef0, env0 chef1, env1 chef0, ...]
        if not central:
            return o
        n = o.shape[0] // 2
        return torch.cat([o, o.reshape(n, 2, *obs_shape).flip(1).reshape(o.shape)], dim=-1)

    use_aux = args.aux_coef > 0
    assert not (use_aux and subtask), "--aux-coef needs --level primitive"
    AUX_N = [n for _, n in AUX_GROUPS]
    K = len(AUX_N)
    model = ActorCritic(obs_shape, n_actions, args.arch, args.hidden, args.layers, args.obs_norm,
                        share_encoder=share, critic_obs_shape=cobs_shape,
                        aux_classes=AUX_N if use_aux else None).to(device)
    if args.init_from:
        init_model, _ = ActorCritic.from_checkpoint(args.init_from, map_location=device)
        own = model.state_dict()
        src = {k: v for k, v in init_model.state_dict().items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(src, strict=False)
        if len(src) < len(own):
            print(f"init_from: kept {len(src)}/{len(own)} tensors (rest, e.g. a central critic, start fresh)")
        # updating the normaliser with on-policy states would shift the inputs of the loaded policy
        args.freeze_obs_norm = True
        print(f"initialised weights from {args.init_from} (obs normaliser frozen)")
    if args.init_encoder:
        assert args.arch == "cnn8" and not args.init_from, "--init-encoder needs --arch cnn8 and no --init-from"
        enc_sd = torch.load(args.init_encoder, map_location="cpu")["encoder"]
        model.actor_enc.net.load_state_dict({k[len("net."):]: v for k, v in enc_sd.items() if k.startswith("net.")})
        print(f"CNN initialised from {args.init_encoder}; policy and value heads random")
    freeze_batchnorm(model)  # (cnn8) BN keeps its running statistics: rollout and update batches differ
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    obs_buf = torch.zeros((T, A, *obs_shape), dtype=obs_dtype, device=device)
    act_buf = torch.zeros((T, A), dtype=torch.long, device=device)
    logp_buf = torch.zeros((T, A), device=device)
    rew_buf = torch.zeros((T, A), device=device)
    done_buf = torch.zeros((T, A), device=device)
    val_buf = torch.zeros((T, A), device=device)
    dec_buf = torch.ones((T, A), device=device)  # 1 = this chef chose its action at this step
    gam_buf = torch.full((T, A), args.gamma, device=device)  # discount to the next step: gamma**duration
    cobs_buf = torch.zeros((T, A, *cobs_shape), dtype=obs_dtype, device=device) if central else None
    mask_buf = torch.ones((T, A, n_actions), dtype=torch.bool, device=device) if subtask else None
    aux_buf = torch.zeros((T, A, K), dtype=torch.long, device=device) if use_aux else None

    def aux_loss(logits, labels):
        """Cross-entropy summed over samples, averaged over the label groups; correct predictions per group."""
        loss, correct, o = 0.0, [], 0
        for g, n in enumerate(AUX_N):
            lg = logits[:, o:o + n]
            o += n
            loss = loss + nn.functional.cross_entropy(lg, labels[:, g], reduction="sum")
            correct.append((lg.argmax(-1) == labels[:, g]).float().sum())
        return loss / K, torch.stack(correct)

    batch_size = T * A
    minibatch_size = batch_size // args.num_minibatches
    num_updates = max(1, args.total_timesteps // (T * N))  # exact at primitive level, a guess for sub-tasks
    ckpt_meta = dict(model_config=model.config, env_config=env_cfg.to_dict(), args=asdict(args))

    def save(name, update, global_step, extra=None):
        torch.save({"model": model.state_dict(), **ckpt_meta, "update": update,
                    "global_step": global_step, **(extra or {})}, os.path.join(run_dir, name))

    print(f"run dir: {run_dir}\nobs {obs_shape} arch {args.arch} level {args.level} critic {args.critic} | "
          f"{N} envs x {T} steps x 2 agents = {batch_size} samples/update | ~{num_updates} updates")

    ep_stats = deque(maxlen=4 * N)  # episodes from the standard start (what we evaluate on)
    omni_stats = deque(maxlen=4 * N)  # episodes from OmniReset starts
    best_return = -np.inf
    global_step, start = 0, time.time()
    next_obs = torch.as_tensor(envs.reset(), device=device).reshape(A, *obs_shape)
    next_dec = torch.ones(A, device=device)
    next_mask = None
    next_aux = torch.as_tensor(envs.aux_labels().reshape(A, K), device=device) if use_aux else None
    if subtask:
        d0, m0 = envs.decision_info()
        next_dec = torch.as_tensor(d0.reshape(A), dtype=torch.float32, device=device)
        next_mask = torch.as_tensor(m0.reshape(A, n_actions), device=device)
    durations = deque(maxlen=50)
    next_ckpt = 0
    if args.ckpt_every_steps:
        os.makedirs(os.path.join(run_dir, "ckpts"), exist_ok=True)
        save(os.path.join("ckpts", "step_000000000.pt"), 0, 0)  # untrained policy
        next_ckpt = args.ckpt_every_steps

    update = 0
    stop_at = min(args.total_timesteps, args.max_steps or args.total_timesteps)
    while global_step < stop_at:
        update += 1
        frac = max(0.0, 1.0 - global_step / args.total_timesteps)
        if args.anneal_lr:
            optimizer.param_groups[0]["lr"] = frac * args.lr
        shaping = 0.0
        if args.reward == "shaped":
            shaping = args.shaping_coef * max(0.0, 1.0 - global_step / max(1.0, args.shaping_anneal_steps))
        pot_coef = 1.0 if args.order_pot_anneal_steps <= 0 else max(0.0, 1.0 - global_step / args.order_pot_anneal_steps)

        # ---------------- rollout ----------------
        t_roll = time.time()
        for t in range(T):
            obs_buf[t], dec_buf[t] = next_obs, next_dec
            cobs = critic_in(next_obs)
            if central:
                cobs_buf[t] = cobs
            if subtask:
                mask_buf[t] = next_mask
            if use_aux:
                aux_buf[t] = next_aux
            with torch.no_grad(), amp():
                action, logp, _, value = model.act(next_obs, mask=next_mask, critic_obs=cobs)
            act_buf[t], logp_buf[t], val_buf[t] = action, logp, value

            o, sparse, shaped_r, dones, infos = envs.step(action.cpu().numpy().reshape(N, 2))
            dur = np.array([info["duration"] for info in infos]) if subtask else np.ones(N)
            global_step += int(dur.sum())
            durations.append(dur.mean())
            gam = args.gamma ** dur  # (N,)
            idle = np.stack([info["idle"] for info in infos])  # (N, 2), discounted count at sub-task level
            rew = sparse[:, None] + shaping * shaped_r - args.idle_penalty * idle  # (N, 2)
            if args.order_pot_reward:
                rew = rew + pot_coef * np.stack([info.get("order_pot", np.zeros(2, np.float32)) for info in infos])
            rew = rew * args.reward_scale

            # bootstrap through time-limit truncation: r += gamma**duration * V(s_terminal)
            trunc_idx = [i for i, info in enumerate(infos) if dones[i] and info.get("truncated", False)]
            if trunc_idx:
                term = torch.as_tensor(np.stack([infos[i]["terminal_obs"] for i in trunc_idx]), device=device)
                with torch.no_grad(), amp():
                    tv = model.value(critic_in(term.reshape(-1, *obs_shape))).reshape(len(trunc_idx), 2).cpu().numpy()
                rew[trunc_idx] += gam[trunc_idx, None] * tv
            for i, info in enumerate(infos):
                if "episode" in info:
                    (omni_stats if info["episode"].get("omni") else ep_stats).append(info["episode"])

            rew_buf[t] = torch.as_tensor(rew.reshape(A), device=device)
            done_buf[t] = torch.as_tensor(np.repeat(dones, 2).astype(np.float32), device=device)
            gam_buf[t] = torch.as_tensor(np.repeat(gam, 2), dtype=torch.float32, device=device)
            next_obs = torch.as_tensor(o, device=device).reshape(A, *obs_shape)
            if use_aux:
                next_aux = torch.as_tensor(np.stack([info["aux"] for info in infos]).reshape(A, K), device=device)
            if subtask:
                next_dec = torch.as_tensor(np.stack([info["decide"] for info in infos]).reshape(A),
                                           dtype=torch.float32, device=device)
                next_mask = torch.as_tensor(np.stack([info["action_mask"] for info in infos]).reshape(A, n_actions),
                                            device=device)
        t_roll = time.time() - t_roll

        # ---------------- GAE ----------------
        with torch.no_grad():
            with amp():
                next_value = model.value(critic_in(next_obs))
            adv = torch.zeros_like(rew_buf)
            lastgaelam = 0
            for t in reversed(range(T)):
                nv = next_value if t == T - 1 else val_buf[t + 1]
                nonterm = 1.0 - done_buf[t]
                delta = rew_buf[t] + gam_buf[t] * nv * nonterm - val_buf[t]
                adv[t] = lastgaelam = delta + gam_buf[t] * args.gae_lambda * nonterm * lastgaelam
            ret = adv + val_buf

        # ---------------- PPO update ----------------
        # during critic warm-up a shared encoder is frozen too (else value training moves the policy)
        warmup = update <= args.critic_warmup
        if share:
            for p_ in model.actor_enc.parameters():
                p_.requires_grad_(not warmup)
        b_obs = obs_buf.reshape(batch_size, *obs_shape)
        b_act, b_logp = act_buf.reshape(-1), logp_buf.reshape(-1)
        b_adv, b_ret, b_val = adv.reshape(-1), ret.reshape(-1), val_buf.reshape(-1)
        b_dec = dec_buf.reshape(-1)
        b_cobs = cobs_buf.reshape(batch_size, *cobs_shape) if central else b_obs
        b_mask = mask_buf.reshape(batch_size, n_actions) if subtask else None
        b_aux = aux_buf.reshape(batch_size, K) if use_aux else None
        aux_correct, aux_seen, aux_total = torch.zeros(K, device=device), 0, 0.0
        clipfracs, approx_kl = [], torch.tensor(0.0)
        for epoch in range(args.update_epochs):
            perm = torch.randperm(batch_size, device=device)
            for s in range(0, batch_size, minibatch_size):
                mb = perm[s:s + minibatch_size]
                # policy terms only where the chef actually chose (always, at primitive level)
                d_mb = b_dec[mb]
                nd = d_mb.sum().clamp(min=1.0)
                adv_mb = b_adv[mb]
                mu = (adv_mb * d_mb).sum() / nd
                sd = (((adv_mb - mu) ** 2 * d_mb).sum() / (nd - 1).clamp(min=1.0)).sqrt()
                adv_mb = (adv_mb - mu) / (sd + 1e-8)
                # --grad-accum k: same update, the minibatch's forward/backward done in k chunks
                # (losses are sums over the chunk / minibatch-level normalisers, so gradients add up exactly)
                optimizer.zero_grad()
                kl_sum = clip_sum = pg_sum = v_sum = ent_sum = 0.0
                for c in torch.arange(len(mb), device=device).chunk(args.grad_accum):
                    idx = mb[c]
                    with amp():
                        _, newlogp, entropy, newv = model.act(b_obs[idx], b_act[idx],
                                                              mask=None if b_mask is None else b_mask[idx],
                                                              critic_obs=b_cobs[idx])
                        if use_aux:
                            aux_sum, corr = aux_loss(model.aux_head(model.last_actor_feat).float(), b_aux[idx])
                    if use_aux:
                        aux_c = aux_sum / len(mb)
                        aux_correct += corr.detach()
                        aux_seen += len(idx)
                        aux_total += float(aux_sum.detach())
                    d, mb_adv = d_mb[c], adv_mb[c]
                    logratio = newlogp - b_logp[idx]
                    ratio = logratio.exp()
                    with torch.no_grad():
                        kl_sum += (((ratio - 1) - logratio) * d).sum()
                        clip_sum += (((ratio - 1.0).abs() > args.clip_coef).float() * d).sum()
                    pg_c = (torch.max(-mb_adv * ratio,
                                      -mb_adv * ratio.clamp(1 - args.clip_coef, 1 + args.clip_coef)) * d).sum() / nd
                    v_c = 0.5 * (newv - b_ret[idx]).pow(2).sum() / len(mb)
                    ent_c = (entropy * d).sum() / nd
                    if warmup:  # keep the (e.g. BC) policy fixed while the critic catches up
                        loss = args.vf_coef * v_c
                    else:
                        loss = pg_c - args.ent_coef * ent_c + args.vf_coef * v_c
                        if use_aux:
                            loss = loss + args.aux_coef * aux_c
                    loss.backward()
                    pg_sum, v_sum, ent_sum = pg_sum + pg_c.detach(), v_sum + v_c.detach(), ent_sum + ent_c.detach()
                pg_loss, v_loss, ent = pg_sum, v_sum, ent_sum
                approx_kl = kl_sum / nd
                clipfracs.append((clip_sum / nd).item())
                nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
            if args.target_kl and approx_kl > args.target_kl:
                break
        # update obs normaliser *after* the update so rollout/learning used identical inputs
        if not args.freeze_obs_norm:
            model.obs_norm.update(b_obs)
            if central:
                model.critic_obs_norm.update(b_cobs)

        # ---------------- logging ----------------
        var_y = b_ret.var()
        explained_var = (1 - (b_ret - b_val).var() / var_y).item() if var_y > 0 else float("nan")
        sps = int(global_step / (time.time() - start))
        m = {"update": update, "global_step": global_step, "sps": sps, "rollout_s": round(t_roll, 2),
             "lr": optimizer.param_groups[0]["lr"], "shaping": shaping,
             **({"order_pot_coef": pot_coef} if args.order_pot_reward else {}),
             **({"aux_loss": aux_total / max(1, aux_seen),
                 **{f"aux_acc/{name}": float(aux_correct[g]) / max(1, aux_seen) for g, (name, _) in enumerate(AUX_GROUPS)}}
                if use_aux else {}),
             "pg_loss": pg_loss.item(), "v_loss": v_loss.item(), "entropy": ent.item(),
             "approx_kl": approx_kl.item(), "clipfrac": float(np.mean(clipfracs)),
             "explained_var": explained_var, "mean_duration": float(np.mean(durations)),
             "decision_frac": b_dec.mean().item()}
        if ep_stats:
            m["ep_sparse_return"] = float(np.mean([e["sparse_return"] for e in ep_stats]))
            m["ep_soups"] = float(np.mean([e["soups_delivered"] for e in ep_stats]))
            m["ep_shaped_return"] = float(np.mean([e["shaped_return"] for e in ep_stats]))
            m["ep_idle_frac"] = float(np.mean([e["idle_frac"] for e in ep_stats]))
            if subtask:
                m["ep_decisions"] = float(np.mean([e["decisions"] for e in ep_stats]))
            for k in ("served", "expired", "wrong_deliveries", "served_tomato", "served_onion", "expired_tomato",
                      "expired_onion", "pot_match", "pot_mixed"):
                if k in ep_stats[0]:
                    m[f"ep_{k}"] = float(np.mean([e[k] for e in ep_stats if k in e]))
            if len(envs.layouts) > 1:
                for L in envs.layouts:
                    r = [e["sparse_return"] for e in ep_stats if e["layout"] == L]
                    if r:
                        m[f"ep_sparse_return/{L}"] = float(np.mean(r))
        if omni_stats:
            m["ep_omni_sparse_return"] = float(np.mean([e["sparse_return"] for e in omni_stats]))
            m["ep_omni_length"] = float(np.mean([e["length"] for e in omni_stats]))
        for k, v in m.items():
            if k != "update":
                writer.add_scalar(("charts/" if k.startswith("ep_") else "train/") + k, v, global_step)
        metrics_f.write(json.dumps(m) + "\n")
        metrics_f.flush()
        if update % 5 == 0 or update == 1:
            print(f"upd {update}/~{num_updates} step {global_step:,} sps {sps} | "
                  f"sparse_ret {m.get('ep_sparse_return', float('nan')):.1f} soups {m.get('ep_soups', 0):.2f} "
                  + (f"served {m['ep_served']:.1f} wrong {m['ep_wrong_deliveries']:.2f} expired {m['ep_expired']:.2f} "
                     if "ep_served" in m else "")
                  + (f"(tomato {m['ep_served_tomato']:.1f} onion {m['ep_served_onion']:.1f}) "
                     if "ep_served_onion" in m else "")
                  + (f"pot+ {m['ep_pot_match']:.1f} pot- {m['ep_pot_mixed']:.2f} " if "ep_pot_match" in m else "")
                  + (f"aux {m['aux_loss']:.3f} acc order0 {m['aux_acc/order0']:.2f} need {m['aux_acc/need_tomato']:.2f}/"
                     f"{m['aux_acc/need_onion']:.2f} " if use_aux else "")
                  + (" ".join(f"{L[:6]} {m[f'ep_sparse_return/{L}']:.0f}" for L in envs.layouts
                              if f"ep_sparse_return/{L}" in m) + " " if len(envs.layouts) > 1 else "")
                  + f"| idle {m.get('ep_idle_frac', float('nan')):.2f} "
                  f"| ent {m['entropy']:.3f} kl {m['approx_kl']:.4f} ev {explained_var:.2f} shaping {shaping:.2f}",
                  flush=True)

        if ep_stats and len(ep_stats) >= min(N, 16) and m["ep_sparse_return"] > best_return and update > 5:
            best_return = m["ep_sparse_return"]
            save("best.pt", update, global_step, {"train_sparse_return": best_return})
        if update % args.save_every == 0 or global_step >= stop_at:
            save("latest.pt", update, global_step)
        if args.ckpt_every_steps and (global_step >= next_ckpt or global_step >= stop_at):
            save(os.path.join("ckpts", f"step_{global_step:09d}.pt"), update, global_step,
                 {"train_sparse_return": m.get("ep_sparse_return")})
            while next_ckpt <= global_step:
                next_ckpt += args.ckpt_every_steps
        if args.keep_every and (update % args.keep_every == 0 or global_step >= stop_at):
            save(f"ppo_u{update:04d}.pt", update, global_step,
                 {"train_sparse_return": m.get("ep_sparse_return")})

    envs.close()
    writer.close()
    metrics_f.close()

    if args.video:
        try:
            from overcooked_rl.evaluate import evaluate_checkpoint

            for L in envs.layouts:  # standard start, one video per kitchen
                vid = "eval.mp4" if len(envs.layouts) == 1 else f"eval_{L}.mp4"
                evaluate_checkpoint(os.path.join(run_dir, "latest.pt"), episodes=10, video_path=os.path.join(run_dir, vid),
                                    env_overrides={"layout": L, "omni_prob": 0.0})
        except Exception as e:  # rendering is best-effort (needs EGL)
            print(f"[warn] eval/video failed: {e}")
    return run_dir


if __name__ == "__main__":
    train(parse_args())
