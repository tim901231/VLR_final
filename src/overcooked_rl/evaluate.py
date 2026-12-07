"""Roll out joint policies, report scores, optionally render a 3D video.

A *joint policy* is any object with `reset()` and `__call__(env) -> np.ndarray[2]` (one action
index per chef). `env` is an `OvercookedSelfPlayEnv`, so policies can read the raw
`env.state` (scripted/planning policies) or `env.observe()` (learned policies).

    uv run python -m overcooked_rl.evaluate --policy runs/<run>/latest.pt --episodes 20 --video eval.mp4
    uv run python -m overcooked_rl.evaluate --policy scripted --layout cramped_room
    uv run python -m overcooked_rl.evaluate --policy random
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from overcooked_rl.envs import NUM_ACTIONS, EnvConfig, OvercookedSelfPlayEnv
from overcooked_rl.models import ActorCritic


class RandomJointPolicy:
    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        pass

    def __call__(self, env):
        return self.rng.integers(0, NUM_ACTIONS, 2)


class NNJointPolicy:
    """Shared-parameter network acting for both chefs from their egocentric observations."""

    def __init__(self, model: ActorCritic, obs_type: str, deterministic=False, device="cpu"):
        self.model, self.obs_type = model.to(device).eval(), obs_type
        self.deterministic, self.device = deterministic, device

    @classmethod
    def from_checkpoint(cls, path, deterministic=False, device="cpu"):
        model, ckpt = ActorCritic.from_checkpoint(path, map_location=device)
        return cls(model, ckpt["env_config"]["obs_type"], deterministic, device), ckpt

    def reset(self):
        pass

    @torch.no_grad()
    def __call__(self, env):
        obs = torch.as_tensor(env.observe(), device=self.device)
        a, *_ = self.model.act(obs, deterministic=self.deterministic)
        return a.cpu().numpy()


def run_episode(env: OvercookedSelfPlayEnv, policy):
    """Play one full episode.

    Returns (episode stats, rollout) where rollout has `states` (T+1 OvercookedStates),
    `actions` (T, 2), `rewards` (T,) sparse team reward and `shaped` (T, 2).
    """
    env.reset()
    policy.reset()
    ro = {"states": [env.state], "actions": [], "rewards": [], "shaped": []}
    queue = getattr(env, "queue", None)
    if queue is not None:
        ro["orders"] = [env.order_view()]  # open orders seen at each state (drawn on pixel observations)
    while True:
        actions = np.asarray(policy(env), dtype=np.int64)
        _, sparse, shaped, done, info = env.step(actions)
        ro["states"].append(env.state)
        ro["actions"].append(actions)
        ro["rewards"].append(sparse)
        ro["shaped"].append(shaped)
        if queue is not None:
            ro["orders"].append(env.order_view())
        if done:
            return info["episode"], ro


def render_video(mdp, episodes, path, size=(640, 480), substeps=2, fps_per_step=6, camera="fixed"):
    """episodes: list of (states, rewards) with len(states) == len(rewards) + 1."""
    import imageio.v2 as imageio

    from overcooked_ai_py.visualization.renderer_3d import Renderer3D

    r = Renderer3D(mdp, width=size[0], height=size[1], ss=2, camera=camera)
    frames = []
    for states, rewards in episodes:
        score = np.concatenate([[0.0], np.cumsum(rewards)])
        frames.append(r.render(states[0], hud={"score": 0, "time_left": len(states) - 1}))
        for i, (prev, cur) in enumerate(zip(states[:-1], states[1:])):
            hud = {"score": int(score[i + 1]), "time_left": len(states) - 2 - i}
            frames += r.render_transition(prev, cur, substeps, hud=hud)
    imageio.mimsave(path, frames, fps=fps_per_step * substeps, quality=7, macro_block_size=8)
    return path


def evaluate(policy, env_cfg: EnvConfig, episodes=10, video_path=None, video_episodes=1, verbose=True):
    env = OvercookedSelfPlayEnv(env_cfg)
    stats, kept = [], []
    for ep in range(episodes):
        s, ro = run_episode(env, policy)
        stats.append(s)
        if ep < video_episodes:
            kept.append((ro["states"], ro["rewards"]))
        if verbose:
            extra = (f" served {s['served']} wrong {s['wrong_deliveries']} expired {s['expired']}"
                     if "served" in s else "")
            print(f"  ep {ep}: sparse_return {s['sparse_return']:.0f} soups {s['soups_delivered']}{extra}")
    rets = np.array([s["sparse_return"] for s in stats])
    summary = {"mean_sparse_return": float(rets.mean()), "std": float(rets.std()),
               "mean_soups": float(np.mean([s["soups_delivered"] for s in stats])), "episodes": episodes}
    if verbose:
        print(f"[{env_cfg.layout}] mean sparse return {summary['mean_sparse_return']:.1f} +- {summary['std']:.1f} "
              f"({summary['mean_soups']:.2f} soups/episode over {episodes} episodes)")
    if video_path:
        render_video(env.mdp, kept, video_path)
        if verbose:
            print(f"wrote {video_path}")
    return summary


def _known_fields(cfg: dict) -> dict:
    """Drop env_config keys this EnvConfig no longer has (older checkpoints)."""
    import dataclasses

    names = {f.name for f in dataclasses.fields(EnvConfig)}
    return {k: v for k, v in cfg.items() if k in names and not (k == "orders" and isinstance(v, str))}


def policy_from_checkpoint(path, deterministic=False, device="cpu", env_overrides=None):
    """Joint policy for a PPO/BC checkpoint (primitive or sub-task level) and its env config."""
    model, ckpt = ActorCritic.from_checkpoint(path, map_location=device)
    env_cfg = EnvConfig(**{**_known_fields(ckpt["env_config"]), **(env_overrides or {})})
    if env_cfg.level in ("subtask", "tile"):
        from overcooked_rl.subtasks import SubtaskJointPolicy

        return SubtaskJointPolicy(model, env_cfg, deterministic, device), env_cfg
    return NNJointPolicy(model, env_cfg.obs_type, deterministic, device), env_cfg


def evaluate_checkpoint(path, episodes=10, video_path=None, deterministic=False, env_overrides=None):
    """Always from the standard start (OmniReset off). A checkpoint trained on several kitchens
    (layout "a,b") is scored on each; the video then goes to <video>_<layout>.mp4."""
    overrides = {"omni_prob": 0.0, **(env_overrides or {})}
    policy, env_cfg = policy_from_checkpoint(path, deterministic, env_overrides=overrides)
    layouts = [x for x in env_cfg.layout.split(",") if x]
    if len(layouts) == 1:
        return evaluate(policy, env_cfg, episodes, video_path)
    out = {}
    for L in layouts:
        vid = None if not video_path else video_path.replace(".mp4", f"_{L}.mp4")
        out[L] = evaluate(policy, EnvConfig(**{**env_cfg.to_dict(), "layout": L}), episodes, vid)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", required=True, help="checkpoint path | scripted | random | greedy_human")
    p.add_argument("--layout", default=None, help="default: the checkpoint's layout / cramped_room")
    p.add_argument("--horizon", type=int, default=400)
    p.add_argument("--new-dynamics", action="store_true", help="use old_dynamics=False")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--deterministic", action="store_true", help="argmax actions for NN policies")
    p.add_argument("--epsilon", type=float, default=0.0, help="random-action prob for scripted policy")
    p.add_argument("--video", default=None)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    np.random.seed(a.seed)
    env_cfg = EnvConfig(a.layout or "cramped_room", a.horizon, not a.new_dynamics, "featurized")
    if a.policy == "random":
        policy = RandomJointPolicy(a.seed)
    elif a.policy == "scripted":
        from overcooked_rl.scripted import ScriptedJointPolicy

        policy = ScriptedJointPolicy(epsilon=a.epsilon, seed=a.seed)
    elif a.policy == "greedy_human":
        from overcooked_rl.scripted import GreedyHumanJointPolicy

        policy = GreedyHumanJointPolicy(env_cfg)
    else:
        evaluate_checkpoint(a.policy, a.episodes, a.video, a.deterministic,
                            env_overrides={"layout": a.layout} if a.layout else None)
        return
    evaluate(policy, env_cfg, a.episodes, a.video)


if __name__ == "__main__":
    main()
