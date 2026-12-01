"""Macro-action levels: the policy decides *what* each chef does, a planner walks.

Two option sets (EnvConfig.level):
- "subtask": one of `SUBTASKS` (get onion, put onion in a pot, ...). `SubtaskExecutor` picks the
  target tile, walks there and interacts until the sub-task succeeds, becomes impossible, or times
  out.
- "tile": "walk to tile k and interact once", for every tile a chef can interact with, plus wait
  (`TileExecutor`). No sub-task semantics: the policy must learn which tile is a pot, a dish rack or
  a hand-off counter, and when an interaction does something.

How much stays hand-written is configurable:
- planner "central": both chefs' moves are planned together (the scripted planner's prioritised
  space-time planning: the more urgent chef books its path, the other routes around it).
  planner "decentral": each chef plans only its own shortest path, treating the teammate's current
  cell as a wall; collisions and deadlocks have to be avoided by the policy's choices.
- subtask_mask True: impossible options are masked out of the policy. False: any option can be
  chosen; an impossible one wastes one step (the chef stands still) and then ends as a failure.

A chef only makes a new decision when its option ends, so the two chefs decide asynchronously.

`SubtaskSelfPlayEnv` is the semi-MDP view used for training. One step = primitive steps until
*either* chef finishes its option. It returns
    obs (2, D)   featurized state + own / partner running option + own valid-option mask + time
    sparse       team reward summed inside the step, discounted by gamma per primitive step
    shaped (2,)  per-chef shaped reward, same discounting
    info         duration (primitive steps), decide (2,) which chefs choose next, action_mask (2, K),
                 idle (2,) idle primitive steps per chef inside the step, same discounting
Only chefs with decide=True have their action applied; the trainer masks the others out of the
policy loss and discounts by gamma**duration.

`SubtaskJointPolicy` runs a trained policy as an ordinary joint policy (primitive actions per
step), so `evaluate`, videos and the trajectory tools work unchanged.
"""

from __future__ import annotations

import numpy as np
import torch

from overcooked_rl.scripted import (INTERACT, P_DELIVER, P_DISH, P_DROP, P_IDLE, P_ONION, P_SOUP,
                                    KitchenMap, ScriptedJointPolicy, Task)

SUBTASKS = ("get_onion", "get_dish", "put_onion", "get_soup", "serve", "place_counter", "wait")
GET_ONION, GET_DISH, PUT_ONION, GET_SOUP, SERVE, PLACE, WAIT = range(len(SUBTASKS))
NUM_SUBTASKS = len(SUBTASKS)
MACRO_LEVELS = ("subtask", "tile")


def _held(player):
    return player.held_object.name if player.held_object is not None else None


class _Executor:
    """Shared bookkeeping: running option per chef, timers, history, motion."""

    def __init__(self, mdp, wait_steps, timeout, seed, decentral, masked):
        assert mdp.old_dynamics, "macro-action levels assume old dynamics (pots start cooking at 3 onions)"
        self.mdp = mdp
        self.wait_steps, self.timeout = wait_steps, timeout
        self.decentral, self.masked = decentral, masked
        self.planner = ScriptedJointPolicy(seed=seed)
        self.km = self.planner.km = KitchenMap(mdp)
        self.reset()

    def reset(self):
        self.planner.reset()
        self.current = [None, None]  # running option index per chef
        self.elapsed = [0, 0]
        self.t_start = [0, 0]
        self.invalid = [False, False]  # chosen option was impossible when chosen (unmasked runs)
        self.history = []  # (chef, option, t_start, t_end, succeeded)

    def _reach(self, state, i, tile):
        return self.km.cost_to_interact(state.players[i].position, tile) < 1e6

    def _finish(self, i, state, ok, finished):
        self.history.append((i, self.current[i], self.t_start[i], state.timestep, bool(ok)))
        self.current[i] = None
        finished[i] = True

    def _move(self, state, tasks):
        if self.decentral:  # each chef: own shortest path, teammate's cell is a wall
            return np.array([self.planner._plan_free(i, state, tasks[i], blocked={state.players[1 - i].position})[0]
                             for i in range(2)], dtype=np.int64)
        return np.asarray(self.planner.motion(state, tasks), dtype=np.int64)


class SubtaskExecutor(_Executor):
    """Options = the 7 `SUBTASKS`."""

    def __init__(self, mdp, wait_steps=3, timeout=30, soup_timeout=50, seed=None, decentral=False, masked=True):
        self.n, self.soup_timeout = NUM_SUBTASKS, soup_timeout
        super().__init__(mdp, wait_steps, timeout, seed, decentral, masked)
        self.counter_set = set(self.km.counters)

    def _counter_items(self, state, name):
        return [p for p, o in state.objects.items() if o.name == name and p in self.counter_set]

    def targets(self, state, i, k):
        """Tiles chef i could act on for sub-task k (empty list = not possible now)."""
        h = _held(state.players[i])
        km, objs = self.km, state.objects
        if k == GET_ONION and h is None:
            tg = km.onion_disp + self._counter_items(state, "onion")
        elif k == GET_DISH and h is None:
            tg = km.dish_disp + self._counter_items(state, "dish")
        elif k == PUT_ONION and h == "onion":
            tg = [p for p in km.pots if p not in objs or (objs[p].is_idle and len(objs[p].ingredients) < 3)]
        elif k == GET_SOUP and h == "dish":
            tg = [p for p in km.pots if p in objs and (objs[p].is_ready or objs[p].is_cooking)]
        elif k == GET_SOUP and h is None:
            tg = self._counter_items(state, "soup")
        elif k == SERVE and h == "soup":
            tg = km.serve
        elif k == PLACE and h is not None:
            free = [c for c in km.counters if c not in objs]
            # hand-off counters: ones the teammate can reach too (all of them in open kitchens)
            shared = [c for c in free if self._reach(state, 1 - i, c)]
            tg = shared or free
        else:
            return []
        return [t for t in tg if self._reach(state, i, t)]

    def valid_mask(self, state, i):
        if not self.masked:
            return np.ones(NUM_SUBTASKS, dtype=bool)
        m = np.zeros(NUM_SUBTASKS, dtype=bool)
        for k in range(NUM_SUBTASKS):
            m[k] = k == WAIT or bool(self.targets(state, i, k))
        return m

    def start(self, i, k, state):
        k = int(k)
        self.current[i], self.elapsed[i], self.t_start[i] = k, 0, state.timestep
        self.invalid[i] = k != WAIT and not self.targets(state, i, k)

    def _task(self, state, i):
        k = self.current[i]
        if k is None or k == WAIT or self.invalid[i]:
            return Task("wait", [], P_IDLE)
        tg = self.targets(state, i, k)
        if not tg:
            return Task("wait", [], P_IDLE)
        if k == GET_SOUP and _held(state.players[i]) == "dish":
            # pot access cells are bottlenecks: stand next to the pot only when the soup is (nearly) ready
            me, objs = state.players[i].position, state.objects
            pot = min(tg, key=lambda p: (objs[p].cook_time_remaining, self.km.cost_to_interact(me, p)))
            if objs[pot].is_ready or objs[pot].cook_time_remaining <= self.km.cost_to_interact(me, pot) + 1:
                return Task("pickup_soup", [pot], P_SOUP, wait_until_ready=True)
            return Task("park", [pot], P_IDLE)
        kind, prio = {GET_ONION: ("get_onion", P_ONION), GET_DISH: ("get_dish", P_DISH),
                      PUT_ONION: ("put_onion", P_ONION), GET_SOUP: ("take", P_SOUP),
                      SERVE: ("deliver", P_DELIVER), PLACE: ("drop", P_DROP)}[k]
        return Task(kind, tg, prio)

    def actions(self, state):
        return self._move(state, [self._task(state, i) for i in range(2)])

    def update(self, prev, state):
        """Advance timers after a primitive step; returns which chefs' sub-tasks just ended."""
        finished = np.zeros(2, dtype=bool)
        for i in range(2):
            k = self.current[i]
            if k is None:
                continue
            self.elapsed[i] += 1
            if self.invalid[i]:  # impossible choice: one wasted step
                self._finish(i, state, False, finished)
                continue
            h0, h1 = _held(prev.players[i]), _held(state.players[i])
            ok = {GET_ONION: h1 == "onion", GET_DISH: h1 == "dish", PUT_ONION: h0 == "onion" and h1 is None,
                  GET_SOUP: h1 == "soup", SERVE: h0 == "soup" and h1 is None, PLACE: h0 is not None and h1 is None,
                  WAIT: self.elapsed[i] >= self.wait_steps}[k]
            limit = self.soup_timeout if k == GET_SOUP else self.timeout
            fail = not ok and (h0 != h1 or self.elapsed[i] >= limit
                               or (k != WAIT and not self.targets(state, i, k)))
            if ok or fail:
                self._finish(i, state, ok, finished)
        return finished


def _tile_sig(state, tile):
    o = state.objects.get(tile)
    return None if o is None else (o.name, len(getattr(o, "ingredients", None) or []), getattr(o, "is_ready", None))


class TileExecutor(_Executor):
    """Options = "walk next to tile k, face it, INTERACT once" for every tile with a walkable
    neighbour (counters, pots, dispensers, serving window), plus wait. Ends right after the
    INTERACT whether or not it changed anything, or on timeout."""

    def __init__(self, mdp, wait_steps=3, timeout=30, seed=None, decentral=True, masked=False):
        km = KitchenMap(mdp)
        self.tiles = sorted(t for t, cells in km.access.items() if cells)
        self.n = len(self.tiles) + 1
        self.WAIT = len(self.tiles)
        super().__init__(mdp, wait_steps, timeout, seed, decentral, masked)
        self.pending = [False, False]  # INTERACT issued this step

    def reset(self):
        super().reset()
        self.pending = [False, False]

    def valid_mask(self, state, i):
        m = np.ones(self.n, dtype=bool)
        if self.masked:  # only "is it reachable at all" (static map)
            m[:-1] = [self._reach(state, i, t) for t in self.tiles]
        return m

    def start(self, i, k, state):
        k = int(k)
        self.current[i], self.elapsed[i], self.t_start[i] = k, 0, state.timestep
        self.invalid[i] = k != self.WAIT and not self._reach(state, i, self.tiles[k])
        self.pending[i] = False

    def _task(self, state, i):
        k = self.current[i]
        if k is None or k == self.WAIT or self.invalid[i]:
            return Task("wait", [], P_IDLE)
        return Task("interact", [self.tiles[k]], P_IDLE + 1)

    def actions(self, state):
        tasks = [self._task(state, i) for i in range(2)]
        acts = self._move(state, tasks)
        for i in range(2):
            self.pending[i] = tasks[i].kind == "interact" and int(acts[i]) == INTERACT
        return acts

    def update(self, prev, state):
        finished = np.zeros(2, dtype=bool)
        for i in range(2):
            k = self.current[i]
            if k is None:
                continue
            self.elapsed[i] += 1
            if self.invalid[i]:
                self._finish(i, state, False, finished)
            elif k == self.WAIT:
                if self.elapsed[i] >= self.wait_steps:
                    self._finish(i, state, True, finished)
            elif self.pending[i]:
                tile = self.tiles[k]
                changed = (_held(prev.players[i]) != _held(state.players[i])
                           or _tile_sig(prev, tile) != _tile_sig(state, tile))
                self._finish(i, state, changed, finished)
            elif self.elapsed[i] >= self.timeout:
                self._finish(i, state, False, finished)
        return finished


def make_executor(mdp, cfg, seed=None):
    decentral, masked = cfg.planner == "decentral", cfg.subtask_mask
    if cfg.level == "tile":
        return TileExecutor(mdp, cfg.subtask_wait, seed=seed, decentral=decentral, masked=masked)
    assert cfg.level == "subtask", cfg.level
    return SubtaskExecutor(mdp, cfg.subtask_wait, seed=seed, decentral=decentral, masked=masked)


def subtask_obs(base_obs, current, masks, timestep, horizon):
    """(2, D) float32: base featurized obs + own running option + partner's + own mask + time.
    The one-hots have one extra "nothing running" slot."""
    n = masks.shape[1]
    out = []
    for i in range(2):
        own, partner = np.zeros(n + 1, np.float32), np.zeros(n + 1, np.float32)
        own[n if current[i] is None else current[i]] = 1
        partner[n if current[1 - i] is None else current[1 - i]] = 1
        out.append(np.concatenate([base_obs[i], own, partner, masks[i].astype(np.float32),
                                   [timestep / horizon]]).astype(np.float32))
    return np.stack(out)


class SubtaskSelfPlayEnv:
    """Semi-MDP over options (see module docstring). Same step() signature as
    OvercookedSelfPlayEnv so SubprocVecEnv can run it."""

    def __init__(self, cfg):
        from overcooked_rl.envs import OvercookedSelfPlayEnv

        assert cfg.obs_type == "featurized", "macro-action levels currently use the featurized state"
        self.cfg = cfg
        self.env = OvercookedSelfPlayEnv(cfg)
        self.mdp, self.base_env = self.env.mdp, self.env.base_env
        self.exec = make_executor(self.mdp, cfg)
        obs = self.reset()
        self.obs_shape, self.obs_dtype = obs.shape[1:], obs.dtype

    @property
    def state(self):
        return self.env.state

    def _refresh(self):
        s = self.state
        self.decide = np.array([c is None for c in self.exec.current])
        self.mask = np.stack([self.exec.valid_mask(s, i) for i in range(2)])

    def observe(self):
        return subtask_obs(self.env.observe(), self.exec.current, self.mask, self.state.timestep, self.cfg.horizon)

    def reset(self):
        self.env.reset()
        self.exec.reset()
        self.decisions = 0
        self._refresh()
        return self.observe()

    def step(self, options):
        state = self.state
        for i in range(2):
            if self.exec.current[i] is None:
                assert self.mask[i][int(options[i])], f"masked option {int(options[i])} chosen for chef {i}"
                self.exec.start(i, options[i], state)
                self.decisions += 1
        sparse, shaped, idle, disc, dur = 0.0, np.zeros(2, np.float32), np.zeros(2, np.float32), 1.0, 0
        while True:
            prev = self.state
            _, r, s, done, info = self.env.step(self.exec.actions(prev), observe=False)
            sparse += disc * r
            shaped += disc * s
            idle += disc * info["idle"]
            disc *= self.cfg.gamma
            dur += 1
            finished = self.exec.update(prev, self.state)
            if done or finished.any():
                break
        self._refresh()
        info["duration"] = dur
        info["idle"] = idle
        if done:
            info["episode"]["decisions"] = self.decisions
        info["decide"], info["action_mask"] = self.decide.copy(), self.mask.copy()
        return self.observe(), float(sparse), shaped, bool(done), info


class SubtaskJointPolicy:
    """A trained macro-action policy as a primitive joint policy (for evaluate / videos / metrics)."""

    def __init__(self, model, env_cfg, deterministic=False, device="cpu", seed=None):
        self.model, self.cfg = model.to(device).eval(), env_cfg
        self.deterministic, self.device, self.seed = deterministic, device, seed
        self.exec, self.prev = None, None

    def reset(self):
        if self.exec is not None:
            self.exec.reset()
        self.prev = None

    @torch.no_grad()
    def __call__(self, env):
        if self.exec is None or self.exec.mdp is not env.mdp:
            self.exec = make_executor(env.mdp, self.cfg, seed=self.seed)
        state = env.state
        if self.prev is not None:
            self.exec.update(self.prev, state)
        need = [i for i in range(2) if self.exec.current[i] is None]
        if need:
            masks = np.stack([self.exec.valid_mask(state, i) for i in range(2)])
            obs = subtask_obs(env.observe(), self.exec.current, masks, state.timestep, self.cfg.horizon)
            a, *_ = self.model.act(torch.as_tensor(obs, device=self.device), deterministic=self.deterministic,
                                   mask=torch.as_tensor(masks, device=self.device))
            for i in need:
                self.exec.start(i, int(a[i]), state)
        self.prev = state
        return self.exec.actions(state)
