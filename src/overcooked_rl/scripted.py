"""Hand-written strategy ("Claude's policy") that plays both chefs, for demonstration data.

Two layers:
1. Task allocation (centralised, per step): counts what the kitchen needs
   (onions for idle pots, dishes for cooking/ready pots, a cook-start under new dynamics,
   pre-fetching onions for the next soup) and assigns tasks so the chefs don't duplicate
   work. Held items and the teammate's current task are treated as claims.
2. Motion: BFS on the walkable grid treating the teammate as an obstacle, turn-to-face +
   INTERACT at the target, yielding when blocking the teammate, and a random unstuck move
   when positions have not changed for a few steps.

Supports single-ingredient soups (3 onions or 3 tomatoes). Each pot cooks one ingredient: the one
already in it, else the one whose dispenser is nearest (soup_rush: left pot onion, right pot tomato),
and a chef only puts an ingredient into a pot of that type, so it never makes a mixed soup (worth 0,
and a penalty on soup_rush). In onion-only kitchens this is the original onion strategy. In split kitchens (forced_coordination) a chef
that cannot reach any pot becomes a supplier that passes onions/dishes over the shared
counters, and the other chef picks them up from there.

`follow_orders=True` (env with the timed order queue, envs.EnvConfig.orders) gives each empty pot the recipe of
the oldest open order that no pot or held soup already covers (oldest first, so streak tips are kept), and
holds a finished soup until an open order matches it (a soup matching no order costs a penalty).
`priority="value"` instead serves the highest-paying open order first (orders with per-recipe pay, EnvConfig.order_values).

`epsilon` replaces each chef's action with a uniform random one with that probability,
which diversifies demonstrations (useful for BC robustness).
"""

from __future__ import annotations

import itertools
from collections import deque

import numpy as np

from overcooked_ai_py.mdp.actions import Action, Direction

N, S, E, W, STAY, INTERACT = range(6)
DIR_TO_IDX = {Direction.NORTH: N, Direction.SOUTH: S, Direction.EAST: E, Direction.WEST: W}
IDX_TO_DIR = {v: k for k, v in DIR_TO_IDX.items()}

# task priorities (higher first)
P_DELIVER, P_SOUP, P_START, P_DISH, P_ONION, P_ONION_NEXT, P_DROP, P_IDLE = 9, 8, 7, 6, 5, 3, 2, 0


class Task:
    __slots__ = ("kind", "targets", "priority", "wait_until_ready", "ing")

    def __init__(self, kind, targets, priority, wait_until_ready=False, ing="onion"):
        self.kind, self.targets, self.priority, self.ing = kind, list(targets), priority, ing
        self.wait_until_ready = wait_until_ready  # stand facing target but STAY until soup is ready

    def __repr__(self):
        return f"Task({self.kind}, {self.targets})"


class KitchenMap:
    """Static layout info + all-pairs BFS distances on walkable cells."""

    def __init__(self, mdp):
        self.mdp = mdp
        self.walkable = set(mdp.get_valid_player_positions())
        self.pots = list(mdp.get_pot_locations())
        self.onion_disp = list(mdp.get_onion_dispenser_locations())
        self.tomato_disp = list(mdp.get_tomato_dispenser_locations())
        self.dish_disp = list(mdp.get_dish_dispenser_locations())
        self.serve = list(mdp.get_serving_locations())
        self.counters = list(mdp.get_counter_locations())
        self.dist = {c: self._bfs(c, blocked=()) for c in self.walkable}
        self.access = {}  # feature tile -> walkable neighbour cells
        for x in range(mdp.width):
            for y in range(mdp.height):
                t = (x, y)
                if t not in self.walkable:
                    self.access[t] = [n for n in _neighbours(t) if n in self.walkable]
        pot_cells = {c for p in self.pots for c in self.access[p]}
        # ingredients with a dispenser whose pure 3-soup is on the menu (any, if the menu is open)
        menu = {tuple(sorted(r["ingredients"])) for r in mdp.start_all_orders}
        self.disp = {}
        for ing, ds in (("onion", self.onion_disp), ("tomato", self.tomato_disp)):
            if ds and (not menu or (ing,) * 3 in menu):
                self.disp[ing] = ds
        if not self.disp:
            self.disp = {"onion": self.onion_disp}
        self.ings = tuple(self.disp)
        # default ingredient of each pot: the nearest dispenser (walking distance between access cells)
        self.pot_pref = {}
        for p in self.pots:
            def d(ing):
                return min((self.dist[a].get(b, 1e6) for a in self.access[p] for ds in self.disp[ing]
                            for b in self.access.get(ds, [])), default=1e6)
            self.pot_pref[p] = min(self.ings, key=d)
        self.parking = [c for c in self.walkable if c not in pot_cells] or list(self.walkable)

    def _bfs(self, src, blocked):
        d = {src: 0}
        q = deque([src])
        while q:
            c = q.popleft()
            for n in _neighbours(c):
                if n in self.walkable and n not in d and n not in blocked:
                    d[n] = d[c] + 1
                    q.append(n)
        return d

    def cost_to_interact(self, pos, target):
        cells = self.access.get(target, [])
        return min((self.dist[pos].get(c, 1e6) for c in cells), default=1e6)


def _neighbours(c):
    x, y = c
    return [(x, y - 1), (x, y + 1), (x + 1, y), (x - 1, y)]


def _add(c, d):
    return (c[0] + d[0], c[1] + d[1])


class ScriptedJointPolicy:
    def __init__(self, epsilon=0.0, seed=None, stuck_patience=3, follow_orders=False, priority="fifo"):
        self.epsilon = epsilon
        self.follow_orders = follow_orders
        # "fifo": oldest order first | "value": highest-paying order first (ties: oldest)
        # "hold": cook each pot's default recipe like the naive expert, only hold soups no open order wants
        self.priority = priority
        self.orders = None  # open orders (OrderQueue.view), oldest first, when following orders
        self._dyn_pref = {}
        self.rng = np.random.default_rng(seed)
        self.stuck_patience = stuck_patience
        self.km = None
        self.reset()

    def reset(self):
        self.prev_pos = None
        self.stuck = 0
        self.last_tasks = None

    # ------------------------------------------------------------------ API
    def __call__(self, env):
        self.orders = env.order_view() if self.follow_orders and getattr(env, "queue", None) is not None else None
        return self.act(env.mdp, env.state)

    def act(self, mdp, state):
        if self.km is None or self.km.mdp is not mdp:
            self.km = KitchenMap(mdp)
        tasks = self.assign_tasks(state)
        self.last_tasks = tasks
        actions = self.motion(state, tasks)
        for i in range(2):
            if self.epsilon > 0 and self.rng.random() < self.epsilon:
                actions[i] = int(self.rng.integers(0, 6))
        return np.array(actions, dtype=np.int64)

    # ------------------------------------------------------- task allocation
    def _pot_ing(self, state, p):
        """The ingredient pot p accepts: what is already in it, else its default."""
        if state.has_object(p):
            ings = set(state.get_object(p).ingredients)
            if len(ings) == 1:
                return ings.pop()
        return self._dyn_pref.get(p, self.km.pot_pref[p])

    def _order_prefs(self, state):
        """Empty pot -> ingredient of the oldest open order not yet covered by a pot's contents or a held soup."""
        km = self.km
        if self.priority == "hold":
            return {}
        orders = self.orders
        if self.priority == "value":
            orders = sorted(orders, key=lambda o: -o.get("value", 0))  # stable: oldest first among equals
        demand = [o["recipe"][0] for o in orders if len(set(o["recipe"])) == 1 and o["recipe"][0] in km.ings]
        covered = []
        for p in km.pots:
            if state.has_object(p):
                ings = set(state.get_object(p).ingredients)
                if len(ings) == 1:
                    covered.append(next(iter(ings)))
        for pl in state.players:
            if pl.held_object is not None and pl.held_object.name == "soup":
                ings = set(pl.held_object.ingredients)
                if len(ings) == 1:
                    covered.append(next(iter(ings)))
        for g in covered:
            if g in demand:
                demand.remove(g)
        empty = [p for p in km.pots if not state.has_object(p)]
        prefs = {}
        for g in demand:
            if not empty:
                break
            p = min(empty, key=lambda p: min((km.dist[a].get(b, 1e6) for a in km.access[p] for ds in km.disp[g]
                                              for b in km.access.get(ds, [])), default=1e6))
            prefs[p] = g; empty.remove(p)
        return prefs

    def _soup_wanted(self, soup):
        if self.orders is None:
            return True
        return any(sorted(o["recipe"]) == sorted(soup.ingredients) for o in self.orders)

    def _pot_info(self, state):
        info = {}
        for p in self.km.pots:
            if not state.has_object(p):
                info[p] = ("empty", 0, 0)
            else:
                soup = state.get_object(p)
                if soup.is_ready:
                    info[p] = ("ready", 3, 0)
                elif soup.is_cooking:
                    info[p] = ("cooking", 3, soup.cook_time_remaining)
                else:
                    info[p] = ("idle", len(soup.ingredients), 0)
        return info

    def _counter_items(self, state, name):
        return [pos for pos, obj in state.objects.items() if obj.name == name and pos in self.km.counters]

    def assign_tasks(self, state):
        km, mdp = self.km, self.km.mdp
        self._dyn_pref = self._order_prefs(state) if self.orders is not None else {}
        pots = self._pot_info(state)
        players = state.players
        held = [p.held_object.name if p.held_object is not None else None for p in players]
        pos = [p.position for p in players]

        idle_pots = [p for p, (st, n, _) in pots.items() if st in ("empty", "idle") and n < 3]
        soup_pots = [p for p, (st, n, _) in pots.items()
                     if st in ("cooking", "ready") or (st == "idle" and n == 3)]
        pot_ing = {p: self._pot_ing(state, p) for p in km.pots}
        INGS = km.ings
        # anticipate: a pot whose missing ingredients are all in the chefs' hands will need a dish soon
        in_hand = {g: sum(h == g for h in held) for g in INGS}
        for p in sorted(idle_pots, key=lambda p: -pots[p][1]):
            g = pot_ing[p]
            if pots[p][1] > 0 and 3 - pots[p][1] <= in_hand.get(g, 0):
                in_hand[g] -= 3 - pots[p][1]
                soup_pots.append(p)
        start_pots = [p for p, (st, n, _) in pots.items() if st == "idle" and n == 3 and not mdp.old_dynamics]

        tasks = [None, None]
        slots = {p: 3 - pots[p][1] for p in idle_pots}  # open onion slots per pot
        dish_needed = list(soup_pots)

        # reachability: in split kitchens (forced_coordination) a chef that cannot reach any pot
        # is a *supplier* that passes onions/dishes over counters both chefs can reach
        def can(i, tile):
            return km.cost_to_interact(pos[i], tile) < 1e6

        reaches_pot = [any(can(i, p) for p in km.pots) for i in range(2)]
        split = not all(reaches_pot)
        handoff = [c for c in km.counters if can(0, c) and can(1, c)] if split else []
        free_handoff = [c for c in handoff if not state.has_object(c)]
        onions_on_handoff = sum(state.objects[c].name == "onion" for c in handoff if c in state.objects)
        dishes_on_handoff = sum(state.objects[c].name == "dish" for c in handoff if c in state.objects)

        def handoff_task(i, priority):
            tg = sorted(free_handoff, key=lambda c: km.cost_to_interact(pos[i], c))
            return Task("drop", tg, priority) if tg else Task("idle", [], P_IDLE)

        # 1. players already holding something
        order = sorted(range(2), key=lambda i: {"soup": 0, "dish": 1, "onion": 2, "tomato": 2}.get(held[i], 3))
        for i in order:
            h = held[i]
            if h is not None and not reaches_pot[i] and h in ("onion", "dish"):
                tasks[i] = handoff_task(i, P_DISH if h == "dish" else P_ONION)
            elif h == "soup":
                if self._soup_wanted(players[i].held_object):
                    tasks[i] = Task("deliver", km.serve, P_DELIVER)
                else:  # no open order for it yet: wait with it (delivering would cost a penalty)
                    tasks[i] = Task("park", km.serve, P_IDLE)
            elif h == "dish":
                if dish_needed:
                    tgt = min(dish_needed, key=lambda p: (pots[p][0] != "ready", pots[p][0] != "cooking",
                                                          pots[p][2], km.cost_to_interact(pos[i], p)))
                    dish_needed.remove(tgt)
                    st, _, remaining = pots[tgt]
                    # only occupy the pot's access cell when the soup is (nearly) ready; pot access
                    # cells are bottlenecks (e.g. one cell serves both pots in coordination_ring)
                    if st == "ready" or (st == "cooking" and remaining <= km.cost_to_interact(pos[i], tgt) + 1):
                        tasks[i] = Task("pickup_soup", [tgt], P_SOUP, wait_until_ready=st != "ready")
                    else:
                        tasks[i] = Task("park", [tgt], P_IDLE)
                else:  # extra dish: park it on a counter if the teammate also has one, else wait near pots
                    tasks[i] = (Task("drop", self._free_counters(state, near=pos[i]), P_DROP)
                                if held[1 - i] == "dish" else Task("park", km.pots, P_IDLE))
            elif h in ("onion", "tomato"):
                open_pots = [p for p in idle_pots if slots[p] > 0 and can(i, p) and pot_ing[p] == h]
                if open_pots:
                    tgt = min(open_pots, key=lambda p: (-pots[p][1], km.cost_to_interact(pos[i], p)))
                    slots[tgt] -= 1
                    tasks[i] = Task("put_onion", [tgt], P_ONION, ing=h)
                elif dish_needed and held[1 - i] not in ("dish", "soup") and \
                        any(pots[p][0] == "ready" for p in dish_needed):
                    tasks[i] = Task("drop", self._free_counters(state, near=pos[i]), P_DROP)
                else:
                    tasks[i] = Task("park", idle_pots or km.pots, P_IDLE)

        # 2. empty-handed players: choose jointly among candidate tasks
        free = [i for i in range(2) if held[i] is None]
        if free:
            onion_src = km.onion_disp + self._counter_items(state, "onion")
            dish_src = km.dish_disp + self._counter_items(state, "dish")
            n_open = sum(max(0, s) for s in slots.values())
            # onions to pre-fetch for the soups that follow the ones currently cooking
            parked = {g: sum(t is not None and t.kind == "park" and held[k] == g for k, t in enumerate(tasks)) for g in INGS}
            open_by = {g: sum(max(0, slots[p]) for p in slots if pot_ing[p] == g) for g in INGS}
            next_by = {g: 3 * sum(km.pot_pref[p] == g for p in soup_pots) - parked[g] for g in INGS}
            next_slots = sum(next_by.values())

            def candidates(i):
                c = [Task("idle", [], P_IDLE)]
                my_onions = [t for t in onion_src if can(i, t)]
                my_dishes = [t for t in dish_src if can(i, t)]
                if not reaches_pot[i]:  # supplier: stock the hand-off counters, keep one counter free
                    if len(dish_needed) - dishes_on_handoff > 0 and my_dishes and free_handoff:
                        c.append(Task("supply_dish", my_dishes, P_DISH))
                    room = len(handoff) - 1 - onions_on_handoff - dishes_on_handoff
                    if min(n_open + next_slots - onions_on_handoff, room) > 0 and my_onions:
                        c.append(Task("supply_onion", my_onions, P_ONION))
                    return c
                for p in start_pots:
                    if can(i, p):
                        c.append(Task("start_cook", [p], P_START))
                if dish_needed and my_dishes:
                    c.append(Task("get_dish", my_dishes, P_DISH))
                for g in INGS:
                    src = [t for t in km.disp[g] + self._counter_items(state, g) if can(i, t)]
                    if open_by[g] > 0 and src:
                        c.append(Task("get_onion", src, P_ONION, ing=g))
                    elif next_by[g] > 0 and src and not split and n_open == 0:
                        c.append(Task("get_onion_next", src, P_ONION_NEXT, ing=g))
                return c

            def cost(i, t):
                return min((km.cost_to_interact(pos[i], g) for g in t.targets), default=0)

            best, best_key = None, None
            for combo in itertools.product(*[candidates(i) for i in free]):
                kinds = [t.kind for t in combo]
                # capacity constraints
                if kinds.count("get_dish") > len(dish_needed) or kinds.count("start_cook") > len(start_pots):
                    continue
                if any(sum(t.kind == "get_onion" and t.ing == g for t in combo) > open_by[g] or
                       sum(t.kind == "get_onion_next" and t.ing == g for t in combo) > max(0, next_by[g])
                       for g in INGS):
                    continue
                key = (sum(t.priority for t in combo), -sum(cost(i, t) for i, t in zip(free, combo)),
                       self.rng.random())  # random tie-break -> diverse but equally good play
                if best_key is None or key > best_key:
                    best, best_key = combo, key
            for i, t in zip(free, best):
                tasks[i] = t
        return tasks

    def _free_counters(self, state, near):
        free = [c for c in self.km.counters if not state.has_object(c) and self.km.access[c]]
        free.sort(key=lambda c: self.km.cost_to_interact(near, c))
        return free[:4]

    # ------------------------------------------------------------------ motion
    def motion(self, state, tasks):
        """Prioritised planning: the higher-priority chef plans freely and reserves its path in
        time; the other plans in (cell, time) space around that reservation (or steps aside)."""
        pos = [p.position for p in state.players]
        hi = 0 if tasks[0].priority >= tasks[1].priority else 1
        lo = 1 - hi

        a_hi, path_hi = self._plan_free(hi, state, tasks[hi], blocked=set())
        reserved = [pos[hi]] + path_hi  # hi's cell at t = 0, 1, ...; it stays at the end
        a_lo = self._plan_spacetime(lo, state, tasks[lo], reserved)
        if a_lo is None:  # lo cannot get out of the way -> hi routes around lo instead
            a_hi, _ = self._plan_free(hi, state, tasks[hi], blocked={pos[lo]})
            a_lo = STAY
        actions = [0, 0]
        actions[hi], actions[lo] = a_hi, a_lo

        # last resort: nobody moved for a while although someone wanted to
        if self.prev_pos == pos and any(a in (N, S, E, W) for a in actions):
            self.stuck += 1
        else:
            self.stuck = 0
        self.prev_pos = pos
        if self.stuck >= self.stuck_patience:
            k = int(self.rng.integers(0, 2))
            actions[k] = int(self.rng.choice([N, S, E, W, STAY]))
            self.stuck = 0
        return actions

    def _shuffled(self, xs):
        return [xs[k] for k in self.rng.permutation(len(xs))]

    def _goal_cells(self, i, state, task):
        """Cells where chef i should stand for its task (with the tile it should face, if any)."""
        km = self.km
        other = state.players[1 - i].position
        me = state.players[i].position
        if task.kind == "goto":
            return {c: None for c in task.targets}
        if task.kind == "wait":
            return {me: None}
        if task.kind == "park":
            # wait at the parking cells closest to the targets' access cells (off the bottleneck)
            access = [c for t in (task.targets or km.pots) for c in km.access.get(t, [])]
            cand = [c for c in km.parking if c != other]
            if not cand or not access:
                return {me: None}
            d = {c: min(km.dist[c].get(a, 1e6) for a in access) for c in cand}
            dmin = min(d.values())
            return {c: None for c in cand if d[c] <= dmin}
        if task.kind == "idle" or not task.targets:
            if me in km.parking:
                return {me: None}
            return {c: None for c in km.parking if c != other} or {me: None}
        cells = {}
        for tgt in task.targets:
            for c in km.access.get(tgt, []):
                cells.setdefault(c, tgt)
        return cells

    def _action_at_goal(self, i, state, task, tgt):
        """Turn to face `tgt`, then INTERACT (or STAY while waiting for a soup to finish)."""
        p = state.players[i]
        if tgt is None:
            return STAY
        if _add(p.position, p.orientation) != tgt:
            return DIR_TO_IDX[(tgt[0] - p.position[0], tgt[1] - p.position[1])]
        if task.wait_until_ready:
            soup = state.get_object(tgt) if state.has_object(tgt) else None
            if soup is None or not soup.is_ready:
                return STAY
        return INTERACT

    def _plan_free(self, i, state, task, blocked):
        """Shortest path to the nearest goal cell (BFS), ignoring the teammate unless `blocked`."""
        km = self.km
        me = state.players[i].position
        goals = self._goal_cells(i, state, task)
        if me in goals:
            return self._action_at_goal(i, state, task, goals[me]), []
        prev, q, found = {me: None}, deque([me]), None
        while q:
            c = q.popleft()
            if c in goals:
                found = c
                break
            for n in self._shuffled(_neighbours(c)):
                if n in km.walkable and n not in prev and n not in blocked:
                    prev[n] = c
                    q.append(n)
        if found is None:
            return STAY, []
        path = []
        while found != me:
            path.append(found)
            found = prev[found]
        path.reverse()
        return DIR_TO_IDX[(path[0][0] - me[0], path[0][1] - me[1])], path

    def _plan_spacetime(self, i, state, task, reserved, linger=2):
        """BFS over (cell, t) avoiding the reserved trajectory (vertex + swap conflicts).
        Reaches a goal cell if possible, otherwise the nearest safe cell off the reserved path.
        Returns the first action, or None if no safe move exists at all."""
        km = self.km
        me = state.players[i].position
        T = len(reserved) - 1

        def occ(t):
            return reserved[min(t, T)]

        goals = self._goal_cells(i, state, task)

        def safe_to_stay(c, t):
            return all(occ(t + k) != c for k in range(linger + 1))

        def dist_to_goal(c):
            return min((km.dist[c].get(g, 1e6) for g in goals), default=0)

        start = (me, 0)
        prev = {start: None}
        q = deque([start])
        best_goal, best_refuge, refuge_key = None, None, None
        on_path = set(reserved)
        while q:
            c, t = q.popleft()
            if c in goals and safe_to_stay(c, t):
                best_goal = (c, t)
                break
            # refuge: off the reserved path, as close to the goal as possible (wait there)
            if t >= T and c not in on_path and safe_to_stay(c, t):
                key = (dist_to_goal(c), t)
                if refuge_key is None or key < refuge_key:
                    best_refuge, refuge_key = (c, t), key
            if t > T + len(km.walkable):
                continue
            for n in [c] + self._shuffled(_neighbours(c)):  # waiting first: prefer not to move
                if n not in km.walkable:
                    continue
                t1 = t + 1
                if n == occ(t1) or (n == occ(t) and c == occ(t1)):
                    continue
                key = (n, min(t1, T + len(km.walkable) + 1))
                if key not in prev:
                    prev[key] = (c, t)
                    q.append(key)
        node = best_goal or best_refuge
        if node is None:
            return None
        if node == start:
            return self._action_at_goal(i, state, task, goals.get(me)) if best_goal else STAY
        while prev[node] != start:
            node = prev[node]
        nxt = node[0]
        if nxt == me:
            return STAY
        return DIR_TO_IDX[(nxt[0] - me[0], nxt[1] - me[1])]


class GreedyHumanJointPolicy:
    """The repo's GreedyHumanModel for both chefs (baseline)."""

    def __init__(self, env_cfg):
        from overcooked_ai_py.agents.agent import AgentPair, GreedyHumanModel
        from overcooked_ai_py.planning.planners import NO_COUNTERS_PARAMS, MediumLevelActionManager

        from overcooked_rl.envs import make_mdp

        mdp = make_mdp(env_cfg)
        mlam = MediumLevelActionManager.from_pickle_or_compute(mdp, NO_COUNTERS_PARAMS, force_compute=False)
        self.pair = AgentPair(GreedyHumanModel(mlam), GreedyHumanModel(mlam))
        self.pair.set_mdp(mdp)

    def reset(self):
        self.pair.reset()

    def __call__(self, env):
        joint = self.pair.joint_action(env.state)
        return np.array([Action.ACTION_TO_INDEX[a] for a, _ in joint])
