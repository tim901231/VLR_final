"""Two-player Overcooked environments for self-play RL.

`OvercookedSelfPlayEnv` exposes both chefs at once: every step takes a joint action
(one index per player) and returns one egocentric observation per player, so a single
shared policy can control both chefs (parameter-shared self-play).

`SubprocVecEnv` runs many of them in worker processes with auto-reset.

Extras:
- OmniReset (`EnvConfig.omni_prob`): with that probability an episode starts from a random
  mid-game state (chefs anywhere they can reach, random held items, idle ingredients in pots),
  see omni.py. Episode summaries carry `omni` so normal-start returns can be logged apart.
- Several kitchens at once: `layout="cramped_room,coordination_ring"` gives each env in
  `SubprocVecEnv` one of them (env i plays layout i mod L). Every kitchen must give the same
  observation size (featurized obs with 2 pots does).
- With `orders` and featurized obs, `ORDER_FEATURES` numbers describing the open orders are
  appended to each chef's vector (the pixel obs shows them as tickets, the lossless obs as planes).
"""

from __future__ import annotations

import copy
import multiprocessing as mp
import os
from dataclasses import asdict, dataclass, replace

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
    camera: str = "fixed"  # pixels: "fixed" (whole kitchen) | "follow" (frames both chefs, moves every step)
    # "primitive": one step = one move per chef. "subtask" / "tile": the policy picks options
    # (sub-tasks, or "walk to tile k and interact") that a planner executes (see subtasks.py);
    # one step lasts until either chef's option ends.
    level: str = "primitive"
    gamma: float = 0.99  # (macro levels) discount for rewards summed inside one option step
    subtask_wait: int = 3  # (macro levels) primitive steps of the "wait" option
    planner: str = "central"  # (macro levels) central: joint prioritised planning | decentral: own path only
    subtask_mask: bool = True  # (macro levels) mask impossible options out of the policy
    # sparse-reward cost of delivering a soup that is not on the kitchen's menu (e.g. a mixed
    # onion/tomato soup). None = the layout default from WRONG_PENALTY (0 for other kitchens).
    wrong_penalty: float | None = None
    # timed random order queue (overcooked_ai_py/mdp/order_queue.py) as the reward: a soup pays only by filling an
    # open order (+20, + speed bonus up to order_speed_bonus for serving it early, + streak tip for the oldest order),
    # an expired order costs 10, a soup matching no open order costs 10. Orders are drawn from a new random seed
    # every episode and drawn on the pixel observation (tickets with time bars).
    orders: bool = False
    order_interval: int = 30
    order_patience: int = 150
    order_start: int = 2
    order_max: int = 4
    order_speed_bonus: float = 10.0
    # per-recipe base pay, e.g. "tomato=40" (3-tomato soup pays 40, others the default 20). "" = all 20
    order_values: str = ""
    order_expire_penalty: float = 10.0
    order_tip_step: int = 4  # streak tip for serving the oldest order: tip_step, 2*tip_step, ... (cap 3*tip_step)
    # OmniReset: probability that a reset starts from a random mid-game state (see omni.py)
    omni_prob: float = 0.0

    def to_dict(self):
        return asdict(self)


WRONG_PENALTY = {"soup_rush": 10.0}  # same value as the web game's order queue


def wrong_penalty(cfg: EnvConfig) -> float:
    return WRONG_PENALTY.get(cfg.layout, 0.0) if cfg.wrong_penalty is None else float(cfg.wrong_penalty)


def wrong_deliveries(mdp, prev_state, joint_action) -> np.ndarray:
    """(2,) 1 for a chef who hands in a soup that matches no recipe on the menu this step
    (same delivery test as order_queue.deliveries: holding soup, facing a hatch, INTERACT)."""
    menu = {tuple(sorted(r["ingredients"])) for r in mdp.start_all_orders}
    out = np.zeros(len(prev_state.players), np.float32)
    for i, (p, a) in enumerate(zip(prev_state.players, joint_action)):
        if a != Action.INTERACT or not p.has_object() or p.get_object().name != "soup":
            continue
        facing = (p.position[0] + p.orientation[0], p.position[1] + p.orientation[1])
        if mdp.get_terrain_type_at_pos(facing) == "S" and tuple(sorted(p.get_object().ingredients)) not in menu:
            out[i] = 1
    return out


def layout_list(cfg: EnvConfig) -> list[str]:
    return [x.strip() for x in cfg.layout.split(",") if x.strip()]


def for_layout(cfg: EnvConfig, layout: str) -> EnvConfig:
    return replace(cfg, layout=layout)


def make_mdp(cfg: EnvConfig) -> OvercookedGridworld:
    assert "," not in cfg.layout, "pick one layout first (for_layout)"
    return OvercookedGridworld.from_layout_name(cfg.layout, old_dynamics=cfg.old_dynamics)


def make_base_env(cfg: EnvConfig) -> OvercookedEnv:
    env = OvercookedEnv.from_mdp(make_mdp(cfg), horizon=cfg.horizon, info_level=0)
    env.reset()
    return env


_MEMO_MAX = 500_000


def memoize_planner(base_env: OvercookedEnv) -> None:
    """Cache `min_cost_to_feature` (a pure function of start pose and target tiles). The featurized
    observation calls it ~16 times per step and it is over half of the env's step time."""
    mp = base_env.mlam.motion_planner
    if getattr(mp, "_memo", None) is not None:
        return
    orig, cache = mp.min_cost_to_feature, {}

    def min_cost_to_feature(start_pos_and_or, feature_pos_list, with_argmin=False, debug=False):
        key = (start_pos_and_or, tuple(feature_pos_list), with_argmin)
        r = cache.get(key)
        if r is None:
            if len(cache) >= _MEMO_MAX:
                cache.clear()
            r = cache[key] = orig(start_pos_and_or, feature_pos_list, with_argmin)
        return r

    mp.min_cost_to_feature, mp._memo = min_cost_to_feature, cache


def featurize(base_env: OvercookedEnv, state, obs_type: str) -> np.ndarray:
    """(2, *obs_shape) float32, row i is player i's egocentric observation."""
    if obs_type == "featurized":
        memoize_planner(base_env)
        obs = base_env.featurize_state_mdp(state)  # 2 x (96,) for 2 pots
    elif obs_type == "lossless":
        obs = base_env.lossless_state_encoding_mdp(state)  # 2 x (W, H, 26)
    else:
        raise ValueError(f"unknown obs_type {obs_type!r}, expected one of {OBS_TYPES}")
    return np.stack(obs).astype(np.float32)


ORDER_SLOTS = 4  # lossless obs with timed orders: per open order (oldest first) 3 planes = onion, tomato, time left


def order_planes(orders, w, h):
    """(w, h, 3*ORDER_SLOTS) float32 planes describing the open orders, broadcast over the grid."""
    out = np.zeros((w, h, 3 * ORDER_SLOTS), np.float32)
    for k, o in enumerate((orders or [])[:ORDER_SLOTS]):
        ing = o["recipe"][0]
        out[..., 3 * k + (0 if ing == "onion" else 1)] = 1.0
        out[..., 3 * k + 2] = o["left"]
    return out


ORDER_FEATURES = 4 * ORDER_SLOTS  # featurized obs with timed orders: per open order present, onion, tomato, time left


def order_features(orders) -> np.ndarray:
    f = np.zeros(ORDER_FEATURES, np.float32)
    for k, o in enumerate((orders or [])[:ORDER_SLOTS]):
        ing = o["recipe"][0]
        f[4 * k:4 * k + 4] = (1.0, float(ing == "onion"), float(ing != "onion"), o["left"])
    return f


_GL_CTX = None  # one EGL context per process, shared by all renderers in it


def make_renderer(mdp, size: int, camera: str = "fixed"):
    """3D renderer for policy observations (headless, EGL). camera="follow" frames both chefs and has
    no smoothing, so each observation depends only on the current state."""
    global _GL_CTX
    import moderngl

    from overcooked_ai_py.visualization.renderer_3d import Renderer3D

    if _GL_CTX is None:
        _GL_CTX = moderngl.create_standalone_context(backend="egl")
    return Renderer3D(mdp, width=size, height=size, ss=2, camera=camera, follow_smooth=0.0, ctx=_GL_CTX)


def parse_order_values(spec: str):
    """"tomato=40,onion=20" -> {("tomato",)*3: 40.0, ...} (single-ingredient 3-soups)."""
    out = {}
    for part in filter(None, (spec or "").split(",")):
        k, v = part.split("=")
        out[(k.strip(),) * 3] = float(v)
    return out


def make_queue(mdp, cfg: EnvConfig, seed=0):
    from overcooked_ai_py.mdp.order_queue import OrderQueue

    return OrderQueue.for_mdp(mdp, seed=seed, start_orders=cfg.order_start, max_orders=cfg.order_max,
                              interval=cfg.order_interval, patience=cfg.order_patience, expire_penalty=cfg.order_expire_penalty,
                              tip_step=cfg.order_tip_step, tip_max=3 * cfg.order_tip_step,
                              wrong_penalty=10, speed_bonus=cfg.order_speed_bonus,
                              values=parse_order_values(cfg.order_values))


def render_ego_pixels(renderer, state, hud=None) -> np.ndarray:
    """(2, H, W, 3) uint8. Row i renders the state with chef i drawn as player 0, so in every
    observation "me" is the player-0-coloured (blue) chef and the teammate the other colour."""
    out = []
    for i in range(len(state.players)):
        if i == 0:
            s = state
        else:
            s = copy.copy(state)  # shallow: only the players tuple is replaced
            s.players = (state.players[i],) + tuple(p for k, p in enumerate(state.players) if k != i)
        out.append(renderer.render(s, hud=hud))
    return np.stack(out)


def precompute_planners(cfg: EnvConfig) -> None:
    """Compute (or load) the motion planner pickles once, before workers race to write them."""
    for layout in layout_list(cfg):
        env = make_base_env(for_layout(cfg, layout))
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
        self.renderer = make_renderer(self.mdp, cfg.pixel_size, cfg.camera) if cfg.obs_type == "pixels" else None
        self.wrong_penalty = 0.0 if cfg.orders else wrong_penalty(cfg)  # with orders the queue charges wrong soups
        self.queue = make_queue(self.mdp, cfg) if cfg.orders else None
        self.omni = None
        if cfg.omni_prob > 0:
            from overcooked_rl.omni import OmniResetSampler

            self.omni = OmniResetSampler(self.mdp, np.random.default_rng(np.random.randint(1 << 30)))
        self.ep_omni = False
        obs = self.observe()
        self.obs_shape, self.obs_dtype = obs.shape[1:], obs.dtype

    @property
    def state(self):
        return self.base_env.state

    def order_view(self, state=None):
        state = self.state if state is None else state
        return self.queue.view(state.timestep) if self.queue is not None else None

    def observe(self, state=None, orders=None) -> np.ndarray:
        state = self.state if state is None else state
        if self.renderer is not None:
            if orders is None and self.queue is not None and state is self.state:
                orders = self.order_view(state)
            return render_ego_pixels(self.renderer, state, {"orders": orders} if orders is not None else None)
        obs = featurize(self.base_env, state, self.cfg.obs_type)
        if self.cfg.obs_type == "lossless" and self.queue is not None:  # the true state includes the order tickets
            if orders is None and state is self.state:
                orders = self.order_view(state)
            pl = order_planes(orders, *obs.shape[1:3])
            obs = np.concatenate([obs, np.stack([pl, pl])], -1)
        elif self.cfg.obs_type == "featurized" and self.queue is not None:
            if orders is None and state is self.state:
                orders = self.order_view(state)
            f = order_features(orders)
            obs = np.concatenate([obs, np.stack([f, f])], -1)
        return obs

    def reset(self) -> np.ndarray:
        # the kitchen is fixed: regenerating it would also reload the planner pickle (~30 ms) every episode
        self.base_env.reset(regen_mdp=False)
        self.ep_omni = self.omni is not None and np.random.rand() < self.cfg.omni_prob
        if self.ep_omni:
            self.base_env.state = self.omni.sample()
        self.ep_idle = np.zeros(2, np.float32)
        self.ep_wrong = 0
        if self.queue is not None:
            self.queue.reset(seed=int(np.random.randint(1 << 30)))  # new random order sequence every episode
            self.ep_ret = 0.0
        return self.observe()

    def step(self, actions, observe=True):
        joint_action = tuple(Action.INDEX_TO_ACTION[int(a)] for a in actions)
        prev = self.base_env.state
        wrong = wrong_deliveries(self.mdp, prev, joint_action) if self.wrong_penalty else np.zeros(2, np.float32)
        state, sparse_r, done, info = self.base_env.step(joint_action)
        shaped = np.asarray(info["shaped_r_by_agent"], dtype=np.float32)
        sparse_r -= self.wrong_penalty * float(wrong.sum())
        if self.queue is not None:
            from overcooked_ai_py.mdp.order_queue import deliveries

            self.queue.step(state.timestep, deliveries(self.mdp, prev, joint_action))
            sparse_r = float(self.queue.last_raw)  # the queue's reward replaces the menu reward
            self.ep_ret += sparse_r
        self.ep_wrong = getattr(self, "ep_wrong", 0) + int(wrong.sum())
        idle = np.array([p0.position == p1.position and p0.orientation == p1.orientation
                         and p0.held_object == p1.held_object for p0, p1 in zip(prev.players, state.players)],
                        dtype=np.float32)
        self.ep_idle = getattr(self, "ep_idle", np.zeros(2, np.float32)) + idle
        out = {
            "sparse_r_by_agent": np.asarray(info["sparse_r_by_agent"], dtype=np.float32) - self.wrong_penalty * wrong,
            "wrong": wrong,
            "soups": int(sum(info["sparse_r_by_agent"]) > 0),
            "idle": idle,
        }
        if done:
            ep = info["episode"]
            out["episode"] = {
                "layout": self.cfg.layout,
                "omni": bool(self.ep_omni),
                "sparse_return": float(ep["ep_sparse_r"]) - self.wrong_penalty * self.ep_wrong,
                "wrong_deliveries": int(self.ep_wrong),
                **({"sparse_return": self.ep_ret, "served": self.queue.served, "in_order": self.queue.in_order,
                    "expired": self.queue.expired, "wrong_deliveries": self.queue.wasted}
                   if self.queue is not None else {}),
                "shaped_return": float(ep["ep_shaped_r"]),
                "length": int(ep["ep_length"]),
                "soups_delivered": len(ep["ep_game_stats"]["soup_delivery"][0])
                + len(ep["ep_game_stats"]["soup_delivery"][1]),
                "idle_frac": float(self.ep_idle.mean() / max(1, int(ep["ep_length"]))),
            }
            out["truncated"] = not self.mdp.is_terminal(state)
        return self.observe() if observe else None, float(sparse_r), shaped, bool(done), out


def make_env(cfg: EnvConfig):
    assert "," not in cfg.layout, "pick one layout first (for_layout)"
    if cfg.level in ("subtask", "tile"):
        from overcooked_rl.subtasks import SubtaskSelfPlayEnv

        return SubtaskSelfPlayEnv(cfg)
    assert cfg.level == "primitive", cfg.level
    return OvercookedSelfPlayEnv(cfg)


def num_actions(cfg: EnvConfig) -> int:
    if cfg.level in ("subtask", "tile"):
        from overcooked_rl.subtasks import make_executor

        return make_executor(make_mdp(for_layout(cfg, layout_list(cfg)[0])), cfg).n
    return NUM_ACTIONS


# --------------------------------------------------------------------------------------
# Vectorised env
# --------------------------------------------------------------------------------------


def _worker(remote, parent_remote, cfg_dict, n_envs, seed, first_index):
    parent_remote.close()
    np.random.seed(seed)
    cfg = EnvConfig(**cfg_dict)
    layouts = layout_list(cfg)
    envs = [make_env(for_layout(cfg, layouts[(first_index + j) % len(layouts)])) for j in range(n_envs)]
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
            p = ctx.Process(target=_worker, args=(wr, r, cfg.to_dict(), self.per_worker, seed + 1000 * i,
                                                  i * self.per_worker),
                            daemon=True)
            p.start()
            wr.close()
            self.procs.append(p)
        self.layouts = layout_list(cfg)
        probes = [make_env(for_layout(cfg, L)) for L in self.layouts]
        shapes = {L: p.obs_shape for L, p in zip(self.layouts, probes)}
        assert len(set(shapes.values())) == 1, f"kitchens give different observation sizes: {shapes}"
        probe = probes[0]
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
