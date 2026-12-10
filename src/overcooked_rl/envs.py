"""Two-player Overcooked environments for self-play RL.

`OvercookedSelfPlayEnv` exposes both chefs at once: every step takes a joint action
(one index per player) and returns one egocentric observation per player, so a single
shared policy can control both chefs (parameter-shared self-play).

`SubprocVecEnv` runs many of them in worker processes with auto-reset.

Extras:
- OmniReset (`EnvConfig.omni_prob`): with that probability an episode starts from a random
  mid-game state (chefs anywhere they can reach, random held items, idle ingredients in pots),
  see omni.py. Episode summaries carry `omni` so normal-start returns can be logged apart.
  `omni_pots="full"` adds cooking and ready pots, `omni_counter_prob` items on counters, and
  `omni_len=L` starts the random state at clock `horizon - L` (so it lasts L steps) with the order
  queue already running (see `OvercookedSelfPlayEnv.warm_queue`).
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
    # several kitchens with orders on: only these kitchens (comma list) play with the order queue, e.g. "soup_rush";
    # "" = all of them. Applied whenever a config names one kitchen (see __post_init__)
    orders_layouts: str = ""
    order_interval: int = 30
    order_patience: int = 150
    order_start: int = 2
    order_max: int = 4
    order_speed_bonus: float = 10.0
    order_wrong_penalty: float = 10.0  # a served soup that no open order wants (rush hour: 10)
    # per-recipe base pay, e.g. "tomato=40" (3-tomato soup pays 40, others the default 20). "" = all 20
    order_values: str = ""
    order_expire_penalty: float = 10.0
    order_tip_step: int = 4  # streak tip for serving the oldest order: tip_step, 2*tip_step, ... (cap 3*tip_step)
    # OmniReset: probability that a reset starts from a random mid-game state (see omni.py)
    omni_prob: float = 0.0
    omni_pots: str = "idle"  # idle: pots hold 0..2 items, never cooking (original) | full: also cooking / ready pots
    omni_counter_prob: float = 0.0  # chance that each reachable counter holds a random item at a random start
    # >0: a random start begins at clock horizon - omni_len (so it lasts omni_len steps; many more random starts
    # per sample), with the order queue fast-forwarded to that clock (warm_queue). 0: clock 0, full-length game
    omni_len: int = 0
    omni_serve_rate: float = 0.045  # warm_queue: chance per step that a random open order was served (~18 per game)
    # chance that a random start's order queue asks for only one recipe (picked at random) for the whole episode, so a
    # policy that cooks one recipe only scores nothing there: pushes it to learn every recipe on the menu
    omni_one_recipe: float = 0.0
    # >0 (orders on): order-matching pot reward, paid to the chef in info["order_pot"] (PPO adds it to the reward):
    # +order_pot_reward for putting an ingredient into a pot when an open order still needs that soup (more open
    # orders for it than other pots and plated soups already making it), -order_pot_reward for mixing two kinds of
    # ingredient in one pot (a soup no order takes). Not part of the score.
    order_pot_reward: float = 0.0
    # True: every step's info carries aux_labels() for the returned observation (PPO --aux-coef: auxiliary
    # state-supervision loss on the actor's encoder; see AUX_GROUPS)
    aux_labels: bool = False

    def __post_init__(self):
        if self.orders and self.orders_layouts and "," not in self.layout:
            self.orders = self.layout in [x.strip() for x in self.orders_layouts.split(",")]

    def to_dict(self):
        return asdict(self)


WRONG_PENALTY = {"soup_rush": 10.0, "soup_rush_swap": 10.0}  # same value as the web game's order queue; _swap = onion and tomato dispensers swapped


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
                              wrong_penalty=cfg.order_wrong_penalty, speed_bonus=cfg.order_speed_bonus,
                              values=parse_order_values(cfg.order_values))


# auxiliary state labels (PPO --aux-coef): what the policy should be able to tell from what it sees.
# Soup classes: 0 none, 1 tomato soup, 2 onion soup, 3 any other soup.
AUX_SOUPS = [("tomato",) * 3, ("onion",) * 3]
AUX_GROUPS = ([(f"order{i}", 4) for i in range(4)]  # open order tickets, oldest first
              + [(f"pot{i}_{k}", n) for i in range(2) for k, n in (("tomato", 4), ("onion", 4), ("status", 5))]
              + [("held_self", 7), ("held_partner", 7),  # none, onion, tomato, dish, tomato / onion / other soup
                 ("need_tomato", 4), ("need_onion", 4)])  # open orders not yet covered by a pot or plated soup


def _soup_class(ingredients):
    t = tuple(sorted(ingredients))
    return 1 + AUX_SOUPS.index(t) if t in AUX_SOUPS else 3


def _held_class(obj):
    if obj is None:
        return 0
    if obj.name == "soup":
        return {1: 4, 2: 5}.get(_soup_class(obj.ingredients), 6)
    return {"onion": 1, "tomato": 2, "dish": 3}.get(obj.name, 0)


def aux_labels(mdp, state, orders) -> np.ndarray:
    """(2, len(AUX_GROUPS)) int64 class labels, row i for chef i (self = i, partner = 1 - i), in AUX_GROUPS order.
    orders: the open orders' recipes, oldest first ([] without an order queue). Pot status: 0 no such pot,
    1 empty, 2 filling, 3 cooking, 4 ready. need_<soup>: open orders of it minus pots making it (one kind of
    ingredient only) minus plated soups of it (held or on a counter), clipped to 0..3."""
    row = [_soup_class(orders[i]) if i < len(orders) else 0 for i in range(4)]
    pots = sorted(mdp.get_pot_locations())
    making = {"tomato": 0, "onion": 0}
    for i in range(2):
        soup = state.objects.get(pots[i]) if i < len(pots) else None
        if i >= len(pots):
            row += [0, 0, 0]
        elif soup is None:
            row += [0, 0, 1]
        else:
            ing = soup.ingredients
            row += [min(3, ing.count("tomato")), min(3, ing.count("onion")),
                    4 if soup.is_ready else 3 if soup.is_cooking else 2 if ing else 1]
            if len(set(ing)) == 1 and ing[0] in making:
                making[ing[0]] += 1
    plated = {1: 0, 2: 0, 3: 0}
    held = [p.held_object for p in state.players]
    for pos, obj in list(state.objects.items()) + [(None, h) for h in held]:
        if obj is not None and obj.name == "soup" and pos not in pots:
            plated[_soup_class(obj.ingredients)] += 1
    want = {1: 0, 2: 0}
    for r in orders:
        c = _soup_class(r)
        if c in want:
            want[c] += 1
    need = [int(np.clip(want[1] - making["tomato"] - plated[1], 0, 3)),
            int(np.clip(want[2] - making["onion"] - plated[2], 0, 3))]
    return np.array([row + [_held_class(held[i]), _held_class(held[1 - i])] + need for i in range(2)], np.int64)


def order_pot_events(mdp, prev, state, joint_action, open_recipes) -> np.ndarray:
    """Per chef, for the step prev -> state: +1 if the chef put an ingredient into a pot to make a soup that the open
    orders still need (more open orders for it than other pots and plated soups already making it; this pot not
    counted), -1 if it made a pot hold two kinds of ingredient, else 0. Soups are 3 of one ingredient."""
    out = np.zeros(len(prev.players), np.float32)
    pots = set(mdp.get_pot_locations())

    def only(obj, x):
        return obj is not None and len(obj.ingredients) > 0 and all(g == x for g in obj.ingredients)
    for i, (p, a) in enumerate(zip(prev.players, joint_action)):
        if a != Action.INTERACT or not p.has_object() or p.get_object().name not in ("onion", "tomato"):
            continue
        pot = Action.move_in_direction(p.position, p.orientation)
        if pot not in pots:
            continue
        before, after = prev.objects.get(pot), state.objects.get(pot)
        if after is None or len(after.ingredients) != (len(before.ingredients) if before is not None else 0) + 1:
            continue  # nothing went in (pot full or cooking)
        x = p.get_object().name
        if not only(after, x):
            out[i] = -1.0
            continue
        want = sum(1 for r in open_recipes if tuple(r) == (x,) * 3)
        making = sum(1 for q in pots if q != pot and only(prev.objects.get(q), x))
        making += sum(1 for c in prev.players if c.has_object() and c.get_object().name == "soup" and only(c.get_object(), x))
        out[i] = 1.0 if want > making else 0.0
    return out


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
        self.menu = list(self.queue.recipes) if self.queue is not None else []
        self.ep_recipes = None  # omni_one_recipe: the only recipe ordered this episode (None = whole menu)
        self.omni = None
        if cfg.omni_prob > 0:
            from overcooked_rl.omni import OmniResetSampler

            self.omni = OmniResetSampler(self.mdp, np.random.default_rng(np.random.randint(1 << 30)),
                                         pots=cfg.omni_pots, counter_prob=cfg.omni_counter_prob)
        self.ep_omni, self.ep_t0 = False, 0
        self.ep_count = {}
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

    def aux_labels(self) -> np.ndarray:
        """State labels for the current observation, see aux_labels / AUX_GROUPS."""
        return aux_labels(self.mdp, self.state, [o["recipe"] for o in self.queue.orders] if self.queue else [])

    def reset(self) -> np.ndarray:
        # the kitchen is fixed: regenerating it would also reload the planner pickle (~30 ms) every episode
        self.base_env.reset(regen_mdp=False)
        self.ep_omni = self.omni is not None and np.random.rand() < self.cfg.omni_prob
        self.ep_t0 = 0
        if self.ep_omni:
            self.ep_t0 = max(0, self.cfg.horizon - self.cfg.omni_len) if self.cfg.omni_len else 0
            self.base_env.state = self.omni.sample(timestep=self.ep_t0)
        self.ep_idle = np.zeros(2, np.float32)
        self.ep_wrong = 0
        self.ep_count = {}  # with orders: served / expired per recipe, order-matching pot events
        if self.queue is not None:
            self.ep_recipes = None
            if self.ep_omni and self.cfg.omni_one_recipe and np.random.rand() < self.cfg.omni_one_recipe:
                self.ep_recipes = [self.menu[np.random.randint(len(self.menu))]]
            self.queue.recipes = self.ep_recipes or self.menu
            self.queue.reset(seed=int(np.random.randint(1 << 30)))  # new random order sequence every episode
            if self.ep_t0:
                self.warm_queue(self.ep_t0)
            self.ep_ret = 0.0
        return self.observe()

    def warm_queue(self, t0: int) -> None:
        """Run the order queue from clock 0 to t0 as if someone had been serving random open orders
        (rate omni_serve_rate), so a late random start sees a mid-game queue: several open orders of
        different ages, a streak, the next arrival due. The score and counters then restart from 0."""
        q = self.queue
        for t in range(1, t0 + 1):
            served = []
            if q.orders and np.random.rand() < self.cfg.omni_serve_rate:
                served = [q.orders[np.random.randint(len(q.orders))]["recipe"]]
            q.step(t, served)
        q.score, q.last_raw = 0, 0
        q.served = q.expired = q.wasted = q.in_order = 0

    def step(self, actions, observe=True):
        joint_action = tuple(Action.INDEX_TO_ACTION[int(a)] for a in actions)
        prev = self.base_env.state
        wrong = wrong_deliveries(self.mdp, prev, joint_action) if self.wrong_penalty else np.zeros(2, np.float32)
        state, sparse_r, done, info = self.base_env.step(joint_action)
        shaped = np.asarray(info["shaped_r_by_agent"], dtype=np.float32)
        sparse_r -= self.wrong_penalty * float(wrong.sum())
        if self.queue is not None:
            from overcooked_ai_py.mdp.order_queue import deliveries

            if self.cfg.order_pot_reward:
                pot = order_pot_events(self.mdp, prev, state, joint_action, [o["recipe"] for o in self.queue.orders])
                order_pot = self.cfg.order_pot_reward * pot
                for k, n in (("pot_match", int((pot > 0).sum())), ("pot_mixed", int((pot < 0).sum()))):
                    self.ep_count[k] = self.ep_count.get(k, 0) + n
            _, events = self.queue.step(state.timestep, deliveries(self.mdp, prev, joint_action))
            for e in events:
                if e["type"] in ("served", "expired"):
                    k = f"{e['type']}_{e['recipe'][0]}"
                    self.ep_count[k] = self.ep_count.get(k, 0) + 1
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
        if self.cfg.order_pot_reward and self.queue is not None:
            out["order_pot"] = order_pot
        if done:
            ep = info["episode"]
            out["episode"] = {
                "layout": self.cfg.layout,
                "omni": bool(self.ep_omni),
                "sparse_return": float(ep["ep_sparse_r"]) - self.wrong_penalty * self.ep_wrong,
                "wrong_deliveries": int(self.ep_wrong),
                **({"sparse_return": self.ep_ret, "served": self.queue.served, "in_order": self.queue.in_order,
                    "expired": self.queue.expired, "wrong_deliveries": self.queue.wasted,
                    **{k: self.ep_count.get(k, 0) for k in ("served_tomato", "served_onion", "expired_tomato",
                                                            "expired_onion")},
                    **({k: self.ep_count.get(k, 0) for k in ("pot_match", "pot_mixed")}
                       if self.cfg.order_pot_reward else {})}
                   if self.queue is not None else {}),
                "shaped_return": float(ep["ep_shaped_r"]),
                "length": int(ep["ep_length"]) - self.ep_t0,
                "soups_delivered": len(ep["ep_game_stats"]["soup_delivery"][0])
                + len(ep["ep_game_stats"]["soup_delivery"][1]),
                "idle_frac": float(self.ep_idle.mean() / max(1, int(ep["ep_length"]) - self.ep_t0)),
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
                    if cfg.aux_labels:  # labels of the observation sent back (the new episode's after a reset)
                        info["aux"] = env.aux_labels()
                    obs.append(o)
                    rews.append(r)
                    shaped.append(s)
                    dones.append(d)
                    infos.append(info)
                remote.send((np.stack(obs), np.array(rews, np.float32), np.stack(shaped),
                             np.array(dones, bool), infos))
            elif cmd == "reset":
                remote.send(np.stack([env.reset() for env in envs]))
            elif cmd == "aux":
                remote.send(np.stack([env.aux_labels() for env in envs]))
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

    def aux_labels(self):
        """State labels of the current observations (N, 2, len(AUX_GROUPS)), e.g. right after reset()."""
        for r in self.remotes:
            r.send(("aux", None))
        return np.concatenate([r.recv() for r in self.remotes])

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
