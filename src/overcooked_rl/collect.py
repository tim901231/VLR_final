"""Collect demonstration trajectories by rolling out a joint policy.

    # Claude's scripted strategy, mix of noise levels (episodes are split round-robin)
    uv run python -m overcooked_rl.collect --policy scripted --layout cramped_room \\
        --episodes 60 --epsilon 0 0.05 0.1 --out data/trajectories/cramped_room/scripted

    # a trained PPO checkpoint, or the repo's GreedyHumanModel
    uv run python -m overcooked_rl.collect --policy runs/<run>/best.pt --episodes 20 --out ...
    uv run python -m overcooked_rl.collect --policy greedy_human --episodes 20 --out ...

Inspect a dataset:  uv run python -m overcooked_rl.trajectory data/trajectories
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from overcooked_rl.envs import EnvConfig, OvercookedSelfPlayEnv
from overcooked_rl.evaluate import NNJointPolicy, RandomJointPolicy, run_episode
from overcooked_rl.trajectory import episode_from_states, save_episode


def make_policy(name, env_cfg, epsilon, seed, deterministic=False):
    if name == "scripted":
        from overcooked_rl.scripted import ScriptedJointPolicy

        return ScriptedJointPolicy(epsilon=epsilon, seed=seed), "claude_scripted"
    if name == "scripted_orders":  # follows the timed order queue (env --orders)
        from overcooked_rl.scripted import ScriptedJointPolicy

        return ScriptedJointPolicy(epsilon=epsilon, seed=seed, follow_orders=True), "claude_scripted_orders"
    if name == "scripted_orders_value":  # serves the highest-paying open order first
        from overcooked_rl.scripted import ScriptedJointPolicy

        return ScriptedJointPolicy(epsilon=epsilon, seed=seed, follow_orders=True, priority="value"), "claude_scripted_orders_value"
    if name == "scripted_orders_hold":  # cooks nonstop, serves only soups an open order wants
        from overcooked_rl.scripted import ScriptedJointPolicy

        return ScriptedJointPolicy(epsilon=epsilon, seed=seed, follow_orders=True, priority="hold"), "claude_scripted_orders_hold"
    if name == "greedy_human":
        from overcooked_rl.scripted import GreedyHumanJointPolicy

        return GreedyHumanJointPolicy(env_cfg), "greedy_human_model"
    if name == "random":
        return RandomJointPolicy(seed), "random"
    policy, _ = NNJointPolicy.from_checkpoint(name, deterministic=deterministic)
    tag = os.path.basename(os.path.dirname(os.path.abspath(name)))
    return policy, ("bc:" if os.path.basename(name).startswith("bc") else "ppo:") + tag + (":argmax" if deterministic else "")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", default="scripted", help="scripted | greedy_human | random | <checkpoint.pt>")
    p.add_argument("--layout", default="cramped_room")
    p.add_argument("--horizon", type=int, default=400)
    p.add_argument("--new-dynamics", action="store_true", help="old_dynamics=False (cook needs an INTERACT)")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--epsilon", type=float, nargs="+", default=[0.0],
                   help="random-action probabilities for the scripted policy (round-robin over episodes)")
    p.add_argument("--min-return", type=float, default=None, help="discard episodes scoring below this")
    p.add_argument("--deterministic", action="store_true", help="argmax actions for checkpoint policies")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--orders", action="store_true", help="timed random order queue as the reward (see envs.EnvConfig)")
    p.add_argument("--order-interval", type=int, default=30)
    p.add_argument("--order-patience", type=int, default=150)
    p.add_argument("--order-values", default="", help='per-recipe pay, e.g. "tomato=60"')
    p.add_argument("--order-expire-penalty", type=float, default=10.0)
    p.add_argument("--order-tip-step", type=int, default=4)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    env_cfg = EnvConfig(a.layout, a.horizon, not a.new_dynamics, "featurized", orders=a.orders,
                        order_interval=a.order_interval, order_patience=a.order_patience, order_values=a.order_values,
                        order_expire_penalty=a.order_expire_penalty, order_tip_step=a.order_tip_step)
    if a.policy.endswith(".pt"):  # the env must produce the observations the network was trained on
        import torch

        ck = torch.load(a.policy, map_location="cpu", weights_only=False)["env_config"]
        env_cfg = EnvConfig(a.layout, a.horizon, not a.new_dynamics, ck["obs_type"], ck.get("pixel_size", 64))
    env = OvercookedSelfPlayEnv(env_cfg)
    os.makedirs(a.out, exist_ok=True)
    start = len([f for f in os.listdir(a.out) if f.endswith(".npz")])
    kept, rets = 0, []
    for k in range(a.episodes):
        eps = a.epsilon[k % len(a.epsilon)]
        seed = a.seed * 100_000 + start + k
        np.random.seed(seed)
        policy, source = make_policy(a.policy, env_cfg, eps, seed, a.deterministic)
        stats, ro = run_episode(env, policy)
        rets.append(stats["sparse_return"])
        if a.min_return is not None and stats["sparse_return"] < a.min_return:
            print(f"  ep {k}: return {stats['sparse_return']:.0f} < {a.min_return}, discarded")
            continue
        meta = {"source": source, "policy": a.policy, "epsilon": eps if a.policy.startswith("scripted") else None,
                "seed": seed, **{k: stats[k] for k in ("served", "in_order", "expired") if k in stats}}
        ep = episode_from_states(env_cfg, ro["states"], ro["actions"], ro["rewards"], ro["shaped"], meta,
                                 orders=ro.get("orders"))
        path = save_episode(os.path.join(a.out, f"ep_{start + kept:05d}.npz"), ep)
        kept += 1
        print(f"  ep {k}: eps={eps} return {stats['sparse_return']:.0f} ({stats['soups_delivered']} soups) -> {path}")
    print(f"saved {kept}/{a.episodes} episodes to {a.out} | mean return {np.mean(rets):.1f}")


if __name__ == "__main__":
    main()
