"""Two-player Overcooked environments for self-play RL.

`OvercookedSelfPlayEnv` exposes both chefs at once: every step takes a joint action
(one index per player) and returns one egocentric observation per player, so a single
shared policy can control both chefs (parameter-shared self-play).

`SubprocVecEnv` runs many of them in worker processes with auto-reset.
"""

from __future__ import annotations

import copy
import multiprocessing as mp
import os
from dataclasses import asdict, dataclass

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

from overcooked_ai_py.mdp.actions import Action  # noqa: E402
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv  # noqa: E402
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld  # noqa: E402

OBS_TYPES = ("featurized", "lossless", "pixels")
NUM_ACTIONS = len(Action.ALL_ACTIONS)  # 0=N 1=S 2=E 3=W 4=STAY 5=INTERACT


@dataclass
class EnvConfig:
    layout: str = "cramped_room"
    horizon: int = 400
    # old_dynamics=True: soup starts cooking automatically once the pot holds 3 items
    # (the dynamics of the original 2019 benchmark). With False a chef must INTERACT on the
    # pot to start cooking, and can cook <3-item soups that are worth 0 in most layouts.
    old_dynamics: bool = True
    obs_type: str = "featurized"
    pixel_size: int = 64  # side of the square RGB observation when obs_type == "pixels"
    # "primitive": one step = one move per chef. "subtask" / "tile": the policy picks options
    # (sub-tasks, or "walk to tile k and interact") that a planner executes (see subtasks.py);
    # one step lasts until either chef's option ends.
    level: str = "primitive"
    gamma: float = 0.99  # (macro levels) discount for rewards summed inside one option step
    subtask_wait: int = 3  # (macro levels) primitive steps of the "wait" option
    planner: str = "central"  # (macro levels) central: joint prioritised planning | decentral: own path only
    subtask_mask: bool = True  # (macro levels) mask impossible options out of the policy

    def to_dict(self):
        return asdict(self)


def make_mdp(cfg: EnvConfig) -> OvercookedGridworld:
    return OvercookedGridworld.from_layout_name(cfg.layout, old_dynamics=cfg.old_dynamics)


def make_base_env(cfg: EnvConfig) -> OvercookedEnv:
    env = OvercookedEnv.from_mdp(make_mdp(cfg), horizon=cfg.horizon, info_level=0)
    env.reset()
    return env


def featurize(base_env: OvercookedEnv, state, obs_type: str) -> np.ndarray:
    """(2, *obs_shape) float32, row i is player i's egocentric observation."""
    if obs_type == "featurized":
        obs = base_env.featurize_state_mdp(state)  # 2 x (96,) for 2 pots
    elif obs_type == "lossless":
        obs = base_env.lossless_state_encoding_mdp(state)  # 2 x (W, H, 26)
    else:
        raise ValueError(f"unknown obs_type {obs_type!r}, expected one of {OBS_TYPES}")
    return np.stack(obs).astype(np.float32)


_GL_CTX = None  # one EGL context per process, shared by all renderers in it


def make_renderer(mdp, size: int):
    """Fixed-camera 3D renderer for policy observations (headless, EGL)."""
    global _GL_CTX
    import moderngl

    from overcooked_ai_py.visualization.renderer_3d import Renderer3D

    if _GL_CTX is None:
        _GL_CTX = moderngl.create_standalone_context(backend="egl")
    return Renderer3D(mdp, width=size, height=size, ss=2, camera="fixed", ctx=_GL_CTX)


def render_ego_pixels(renderer, state) -> np.ndarray:
    """(2, H, W, 3) uint8. Row i renders the state with chef i drawn as player 0, so in every
    observation "me" is the player-0-coloured (blue) chef and the teammate the other colour."""
    out = []
    for i in range(len(state.players)):
        if i == 0:
            s = state
        else:
            s = copy.copy(state)  # shallow: only the players tuple is replaced
            s.players = (state.players[i],) + tuple(p for k, p in enumerate(state.players) if k != i)
        out.append(renderer.render(s))
    return np.stack(out)


def precompute_planners(cfg: EnvConfig) -> None:
    """Compute (or load) the motion planner pickle once, before workers race to write it."""
    env = make_base_env(cfg)
    _ = env.mlam


class OvercookedSelfPlayEnv:
    """Both players act each step; rewards are returned for the team and per agent.

    step(actions[2]) -> obs (2, *shape), sparse team reward, shaped reward per agent (2,),
                        done, info
    info["idle"] (2,) is 1 for a chef whose cell, facing and held item did not change this step
    (stood still, walked into a wall or the teammate, waited); the episode summary has `idle_frac`.
    `done` is always a time-limit truncation in the standard layouts (orders never run out).
    """

    def __init__(self, cfg: EnvConfig):
        self.cfg = cfg
        self.base_env = make_base_env(cfg)
        self.mdp = self.base_env.mdp
        self.renderer = make_renderer(self.mdp, cfg.pixel_size) if cfg.obs_type == "pixels" else None
        obs = self.observe()
        self.obs_shape, self.obs_dtype = obs.shape[1:], obs.dtype

    @property
    def state(self):
        return self.base_env.state

    def observe(self, state=None) -> np.ndarray:
        state = self.state if state is None else state
        if self.renderer is not None:
            return render_ego_pixels(self.renderer, state)  # uint8
        return featurize(self.base_env, state, self.cfg.obs_type)

    def reset(self) -> np.ndarray:
        self.base_env.reset()
        self.ep_idle = np.zeros(2, np.float32)
        return self.observe()

    def step(self, actions, observe=True):
        joint_action = tuple(Action.INDEX_TO_ACTION[int(a)] for a in actions)
        prev = self.base_env.state
        state, sparse_r, done, info = self.base_env.step(joint_action)
        shaped = np.asarray(info["shaped_r_by_agent"], dtype=np.float32)
        idle = np.array([p0.position == p1.position and p0.orientation == p1.orientation
                         and p0.held_object == p1.held_object for p0, p1 in zip(prev.players, state.players)],
                        dtype=np.float32)
        self.ep_idle = getattr(self, "ep_idle", np.zeros(2, np.float32)) + idle
        out = {
            "sparse_r_by_agent": np.asarray(info["sparse_r_by_agent"], dtype=np.float32),
            "soups": int(sum(info["sparse_r_by_agent"]) > 0),
            "idle": idle,
        }
        if done:
            ep = info["episode"]
            out["episode"] = {
                "sparse_return": float(ep["ep_sparse_r"]),
                "shaped_return": float(ep["ep_shaped_r"]),
                "length": int(ep["ep_length"]),
                "soups_delivered": len(ep["ep_game_stats"]["soup_delivery"][0])
                + len(ep["ep_game_stats"]["soup_delivery"][1]),
                "idle_frac": float(self.ep_idle.mean() / max(1, int(ep["ep_length"]))),
            }
            out["truncated"] = not self.mdp.is_terminal(state)
        return self.observe() if observe else None, float(sparse_r), shaped, bool(done), out


def make_env(cfg: EnvConfig):
    if cfg.level in ("subtask", "tile"):
        from overcooked_rl.subtasks import SubtaskSelfPlayEnv

        return SubtaskSelfPlayEnv(cfg)
    assert cfg.level == "primitive", cfg.level
    return OvercookedSelfPlayEnv(cfg)


def num_actions(cfg: EnvConfig) -> int:
    if cfg.level in ("subtask", "tile"):
        from overcooked_rl.subtasks import make_executor

        return make_executor(make_mdp(cfg), cfg).n
    return NUM_ACTIONS


# --------------------------------------------------------------------------------------
# Vectorised env
# --------------------------------------------------------------------------------------


def _worker(remote, parent_remote, cfg_dict, n_envs, seed):
    parent_remote.close()
    np.random.seed(seed)
    cfg = EnvConfig(**cfg_dict)
    envs = [make_env(cfg) for _ in range(n_envs)]
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                obs, rews, shaped, dones, infos = [], [], [], [], []
                for env, a in zip(envs, data):
                    o, r, s, d, info = env.step(a)
                    if d:
                        info["terminal_obs"] = o
                        o = env.reset()
                        if "decide" in info:  # sub-task level: decision info of the new episode
                            info["decide"], info["action_mask"] = env.decide.copy(), env.mask.copy()
                    obs.append(o)
                    rews.append(r)
                    shaped.append(s)
                    dones.append(d)
                    infos.append(info)
                remote.send((np.stack(obs), np.array(rews, np.float32), np.stack(shaped),
                             np.array(dones, bool), infos))
            elif cmd == "reset":
                remote.send(np.stack([env.reset() for env in envs]))
            elif cmd == "states":
                remote.send([env.state for env in envs])
            elif cmd == "decision_info":
                remote.send((np.stack([env.decide for env in envs]), np.stack([env.mask for env in envs])))
            elif cmd == "close":
                break
            else:
                raise ValueError(cmd)
    except KeyboardInterrupt:
        pass
    finally:
        remote.close()


class SubprocVecEnv:
    """`num_envs` OvercookedSelfPlayEnvs spread over `num_workers` processes (auto-reset).

    reset() -> obs (N, 2, *shape)
    step(actions (N, 2)) -> obs (N, 2, *shape), sparse (N,), shaped (N, 2), dones (N,), infos
    When an env finishes, its info carries `terminal_obs` and `episode`, and the returned obs
    is already the first observation of the next episode.
    """

    def __init__(self, cfg: EnvConfig, num_envs: int, num_workers: int | None = None, seed: int = 0):
        num_workers = min(num_workers or os.cpu_count() or 1, num_envs)
        assert num_envs % num_workers == 0, "num_envs must be divisible by num_workers"
        precompute_planners(cfg)
        self.cfg, self.num_envs, self.per_worker = cfg, num_envs, num_envs // num_workers
        ctx = mp.get_context("forkserver")
        self.remotes, work_remotes = zip(*[ctx.Pipe() for _ in range(num_workers)])
        self.procs = []
        for i, (wr, r) in enumerate(zip(work_remotes, self.remotes)):
            p = ctx.Process(target=_worker, args=(wr, r, cfg.to_dict(), self.per_worker, seed + 1000 * i),
                            daemon=True)
            p.start()
            wr.close()
            self.procs.append(p)
        probe = make_env(cfg)
        self.obs_shape, self.obs_dtype = probe.obs_shape, probe.obs_dtype
        self.mdp = probe.mdp
        self.n_actions = num_actions(cfg)

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        return np.concatenate([r.recv() for r in self.remotes])

    def step(self, actions):
        actions = np.asarray(actions).reshape(self.num_envs, 2)
        for i, r in enumerate(self.remotes):
            r.send(("step", actions[i * self.per_worker:(i + 1) * self.per_worker]))
        results = [r.recv() for r in self.remotes]
        obs, rews, shaped, dones, infos = zip(*results)
        return (np.concatenate(obs), np.concatenate(rews), np.concatenate(shaped),
                np.concatenate(dones), [i for sub in infos for i in sub])

    def decision_info(self):
        """(sub-task level) which chefs must choose now (N, 2) and their valid sub-tasks (N, 2, K)."""
        for r in self.remotes:
            r.send(("decision_info", None))
        dec, mask = zip(*[r.recv() for r in self.remotes])
        return np.concatenate(dec), np.concatenate(mask)

    def get_states(self):
        for r in self.remotes:
            r.send(("states", None))
        return [s for r in self.remotes for s in r.recv()]

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except (BrokenPipeError, EOFError):
                pass
        for p in self.procs:
            p.join(timeout=5)
