"""Trajectory format, recording, loading and (optional) pixel re-rendering.

One episode = one compressed .npz:
    actions          (T, 2)            int8    joint action indices (0=N 1=S 2=E 3=W 4=STAY 5=INTERACT)
    rewards          (T,)              float32 sparse team reward of step t (20 per soup)
    shaped_rewards   (T, 2)            float32 env sub-goal shaping per chef
    obs_featurized   (T, 2, 96)        float32 egocentric hand-crafted features at step t (before acting)
    obs_lossless     (T, 2, W, H, 26)  uint8   egocentric grid masks at step t
    states_json      str                       JSON list of T+1 OvercookedState dicts (s_0 .. s_T)
    meta_json        str                       layout / dynamics / horizon / source / score ...
Row i of the per-chef arrays is chef i's view; chef i took actions[:, i].

Because the raw states are stored, any other observation (e.g. 3D-rendered pixels for a
visual policy) can be regenerated later with `render_pixels` without replaying the game.
"""

from __future__ import annotations

import glob
import json
import os
import time

import numpy as np

from overcooked_rl.envs import EnvConfig, featurize, make_base_env


def episode_from_states(env_cfg: EnvConfig, states, actions, rewards, shaped, meta, orders=None) -> dict:
    """Build the on-disk episode dict from raw states (len T+1) and per-step arrays (len T)."""
    base_env = make_base_env(env_cfg)
    T = len(actions)
    assert len(states) == T + 1, (len(states), T)
    feat = np.stack([featurize(base_env, s, "featurized") for s in states[:T]]) if T else np.zeros((0, 2, 96))
    lossless = np.stack([featurize(base_env, s, "lossless") for s in states[:T]]).astype(np.uint8)
    meta = {**env_cfg.to_dict(), **meta, "length": T, "sparse_return": float(np.sum(rewards)),
            "soups_delivered": int(np.sum(np.asarray(rewards) > 0)),
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    meta.pop("obs_type", None)
    out = {} if orders is None else {"orders_json": np.array(json.dumps(orders))}  # order queue view per state
    return {
        **out,
        "actions": np.asarray(actions, np.int8).reshape(T, 2),
        "rewards": np.asarray(rewards, np.float32),
        "shaped_rewards": np.asarray(shaped, np.float32).reshape(T, 2),
        "obs_featurized": feat.astype(np.float32),
        "obs_lossless": lossless,
        "states_json": np.array(json.dumps([s.to_dict() for s in states])),
        "meta_json": np.array(json.dumps(meta)),
    }


def save_episode(path, episode: dict):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **episode)
    return path


def load_episode(path, with_states=False) -> dict:
    with np.load(path, allow_pickle=False) as z:
        ep = {k: z[k] for k in z.files if k not in ("states_json", "meta_json", "orders_json")}
        ep["meta"] = json.loads(str(z["meta_json"]))
        if "orders_json" in z.files:
            ep["orders"] = json.loads(str(z["orders_json"]))
        if with_states:
            from overcooked_ai_py.mdp.overcooked_mdp import OvercookedState

            from overcooked_rl.envs import make_mdp

            m = ep["meta"]
            make_mdp(EnvConfig(m["layout"], m["horizon"], m["old_dynamics"]))  # configures Recipe
            ep["states"] = [OvercookedState.from_dict(d) for d in json.loads(str(z["states_json"]))]
    return ep


def list_episodes(root):
    if os.path.isfile(root):
        return [root]
    return sorted(glob.glob(os.path.join(root, "**", "*.npz"), recursive=True))


def load_bc_dataset(roots, obs_type="featurized", min_return=None, pixel_size=64, camera="fixed"):
    """Flatten episodes into (obs, action) pairs, one sample per chef per step.

    Returns obs (M, *obs_shape), actions (M,) int64, episode_ids (M,). obs is float32, except
    for obs_type="pixels" (uint8 ego views re-rendered from the stored states, as the env would).
    """
    if isinstance(roots, str):
        roots = [roots]
    paths = [p for r in roots for p in list_episodes(r)]
    if obs_type == "pixels":
        return _load_bc_pixels(paths, min_return, pixel_size, camera)
    obs, acts, ids = [], [], []
    for k, p in enumerate(paths):
        ep = load_episode(p, with_states=obs_type == "pixels")
        if min_return is not None and ep["meta"]["sparse_return"] < min_return:
            continue
        if obs_type == "pixels":
            o = render_pixels(ep, pixel_size, camera=camera, ego=True)[:-1]  # (T, 2, S, S, 3) uint8, obs before each action
        else:
            o = ep[f"obs_{obs_type}"].astype(np.float32)  # (T, 2, ...)
            if obs_type == "lossless" and ep.get("orders"):  # timed orders: append the ticket planes, as the env does
                from overcooked_rl.envs import order_planes
                pl = np.stack([order_planes(od, *o.shape[2:4]) for od in ep["orders"][:len(o)]])
                o = np.concatenate([o, np.repeat(pl[:, None], 2, 1)], -1)
        obs.append(o.reshape(-1, *o.shape[2:]))
        acts.append(ep["actions"].astype(np.int64).reshape(-1))
        ids.append(np.full(o.shape[0] * 2, k))
    if not obs:
        raise FileNotFoundError(f"no episodes found under {roots}")
    return np.concatenate(obs), np.concatenate(acts), np.concatenate(ids)


def _load_bc_pixels(paths, min_return, pixel_size, camera):
    """load_bc_dataset for pixels: renders each episode straight into one preallocated uint8 array (a 224 px
    frame is 150 KB, so collecting per-episode arrays and concatenating them would double the peak memory)."""
    keep = []
    for k, p in enumerate(paths):
        ep = load_episode(p)
        if min_return is None or ep["meta"]["sparse_return"] >= min_return:
            keep.append((k, p, len(ep["actions"])))
    if not keep:
        raise FileNotFoundError(f"no episodes found in {len(paths)} paths")
    X, acts, ids, off = None, [], [], 0
    for k, p, T in keep:
        ep = load_episode(p, with_states=True)
        o = render_pixels(ep, pixel_size, camera=camera, ego=True)[:-1]  # (T, 2, S, S, 3) uint8, obs before each action
        o = o.reshape(-1, *o.shape[2:])
        if X is None:
            X = np.empty((2 * sum(t for _, _, t in keep), *o.shape[1:]), np.uint8)
        X[off:off + len(o)] = o
        off += len(o)
        acts.append(ep["actions"].astype(np.int64).reshape(-1))
        ids.append(np.full(len(o), k))
    return X[:off], np.concatenate(acts), np.concatenate(ids)


def render_pixels(path_or_episode, width=64, height=64, camera="fixed", ego=False, **renderer_kwargs):
    """Re-render an episode's states with the 3D renderer.

    ego=False -> (T+1, H, W, 3) uint8, one shared view.
    ego=True  -> (T+1, 2, S, S, 3) uint8, the exact per-chef observations of obs_type="pixels"
                 (chef i drawn as player 0), size S = width.
    """
    from overcooked_ai_py.visualization.renderer_3d import Renderer3D

    from overcooked_rl.envs import make_mdp, make_renderer, render_ego_pixels

    ep = load_episode(path_or_episode, with_states=True) if isinstance(path_or_episode, str) else path_or_episode
    m = ep["meta"]
    mdp = make_mdp(EnvConfig(m["layout"], m["horizon"], m["old_dynamics"]))
    if ego:
        r = make_renderer(mdp, width, camera)
        orders = ep.get("orders") or [None] * len(ep["states"])  # timed-order episodes: draw the tickets
        return np.stack([render_ego_pixels(r, s, {"orders": o} if o is not None else None)
                         for s, o in zip(ep["states"], orders)])
    r = Renderer3D(mdp, width=width, height=height, camera=camera, **renderer_kwargs)
    return np.stack([r.render(s) for s in ep["states"]])


def summarize(root):
    paths = list_episodes(root)
    rows = [load_episode(p)["meta"] for p in paths]
    if not rows:
        print(f"no episodes under {root}")
        return
    by = {}
    for r in rows:
        by.setdefault((r["layout"], r.get("source"), r.get("epsilon")), []).append(r["sparse_return"])
    print(f"{len(rows)} episodes, {sum(r['length'] for r in rows)} steps under {root}")
    for (layout, src, eps), rets in sorted(by.items(), key=lambda kv: str(kv[0])):
        print(f"  {layout:28s} {str(src):24s} eps={eps}: n={len(rets):3d} return {np.mean(rets):6.1f} "
              f"+- {np.std(rets):5.1f}  (min {min(rets):.0f}, max {max(rets):.0f})")


if __name__ == "__main__":
    import sys

    summarize(sys.argv[1] if len(sys.argv) > 1 else "data/trajectories")
