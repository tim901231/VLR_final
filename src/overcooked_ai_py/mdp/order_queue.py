"""Timed order queue on top of OvercookedGridworld (orders arrive, expire, pay tips).

The base MDP only checks whether a delivered soup is a valid recipe. This adds the
restaurant layer: a short queue of orders that arrive over time, each with a deadline.

Rules (all timings in env ticks, so training and the web game share them):
  * The round starts with `start_orders` orders; a new one arrives every `interval` ticks
    (or at once if the queue empties). At most `max_orders` are open; arrivals wait for space.
  * Delivering a soup fills the oldest open order of that recipe: `base` coins.
    If that order is the oldest one overall (leftmost), add a tip that grows with the
    streak of in-order deliveries: tip_step, 2*tip_step, ... capped at tip_max.
    Filling any other order resets the streak. With `speed_bonus` > 0 a delivery also earns
    round(speed_bonus * fraction of the order's time left), so orders served sooner pay more.
  * A soup matching no open order is thrown away and costs `wrong_penalty` (default 0;
    soup_rush uses 10), and resets the streak.
  * An order that runs out of time costs `expire_penalty` and resets the streak.
  * `values` (optional) gives some recipes a different base pay than `base` (e.g. tomato soup 40).
  * The score never drops below 0.

Typical use (wraps OvercookedEnv.step):

    q = OrderQueue.for_mdp(mdp, seed=0)
    q.reset()
    prev = env.state
    env.step(joint_action)
    reward, events = q.step(env.state.timestep, deliveries(mdp, prev, joint_action))
"""

import random

from overcooked_ai_py.mdp.actions import Action


def deliveries(mdp, prev_state, joint_action):
    """Recipes (ingredient tuples) served this step: a chef holding a cooked soup who
    interacts while facing a serving hatch always hands it in."""
    out = []
    for player, action in zip(prev_state.players, joint_action):
        if action != Action.INTERACT or not player.has_object():
            continue
        obj = player.get_object()
        if obj.name != "soup":
            continue
        dx, dy = player.orientation
        x, y = player.position
        if mdp.get_terrain_type_at_pos((x + dx, y + dy)) == "S":
            out.append(tuple(sorted(obj.ingredients)))
    return out


class OrderQueue:
    def __init__(self, recipes, seed=0, start_orders=3, max_orders=4, interval=56,
                 patience=280, base=20, tip_step=4, tip_max=12, expire_penalty=10, wrong_penalty=0, speed_bonus=0,
                 values=None):
        self.recipes = [tuple(sorted(r)) for r in recipes]
        self.seed = seed
        self.start_orders = start_orders
        self.max_orders = max_orders
        self.interval = interval
        self.patience = patience
        self.base = base
        self.tip_step = tip_step
        self.tip_max = tip_max
        self.expire_penalty = expire_penalty
        self.wrong_penalty = wrong_penalty
        self.speed_bonus = speed_bonus
        # optional per-recipe base pay, keyed by the recipe's ingredient tuple (e.g. tomato soup pays more)
        self.values = {tuple(sorted(k)): float(v) for k, v in (values or {}).items()}
        self.last_raw = 0  # reward of the last step before the score's floor at 0 (for RL)
        self.reset()

    @classmethod
    def for_mdp(cls, mdp, **kw):
        """Order menu = the layout's start_all_orders."""
        return cls([r["ingredients"] for r in mdp.start_all_orders], **kw)

    def reset(self, seed=None):
        if seed is not None:
            self.seed = seed
        self.rng = random.Random(self.seed)
        self.orders = []          # oldest first: {"id", "recipe", "born", "deadline"}
        self.score = 0
        self.streak = 0
        self.next_id = 0
        self.next_arrival = self.interval
        self.served = self.expired = self.wasted = self.in_order = 0
        self.last_raw = 0
        for _ in range(self.start_orders):
            self._add(0)

    def _add(self, t):
        self.orders.append({"id": self.next_id, "recipe": self.rng.choice(self.recipes),
                            "born": t, "deadline": t + self.patience})
        self.next_id += 1

    def step(self, t, delivered=()):
        """Advance to tick `t` with the soups delivered on this tick.
        Returns (reward, events); reward is the change in the (non-negative) score."""
        before, raw, events = self.score, 0, []
        for recipe in delivered:
            recipe = tuple(sorted(recipe))
            idx = next((i for i, o in enumerate(self.orders) if o["recipe"] == recipe), None)
            if idx is None:
                raw -= self.wrong_penalty
                self.streak = 0
                self.wasted += 1
                events.append({"type": "wasted", "recipe": list(recipe), "penalty": self.wrong_penalty})
                continue
            order = self.orders.pop(idx)
            fast = round(self.speed_bonus * max(0.0, (order["deadline"] - t) / self.patience)) if self.speed_bonus else 0
            tip = 0
            if idx == 0:
                self.streak += 1
                tip = min(self.tip_step * self.streak, self.tip_max)
            else:
                self.streak = 0
            raw += self.value(recipe) + tip + fast
            self.served += 1
            self.in_order += int(idx == 0)
            events.append({"type": "served", "id": order["id"], "recipe": list(recipe),
                           "tip": tip, "speed_bonus": fast, "in_order": idx == 0})
        for order in [o for o in self.orders if o["deadline"] <= t]:
            self.orders.remove(order)
            raw -= self.expire_penalty
            self.streak = 0
            self.expired += 1
            events.append({"type": "expired", "id": order["id"], "recipe": list(order["recipe"])})
        if not self.orders or t >= self.next_arrival:
            if len(self.orders) < self.max_orders:
                self._add(t)
                self.next_arrival = t + self.interval
        self.score = max(0, self.score + raw)
        self.last_raw = raw
        return self.score - before, events

    def value(self, recipe):
        return self.values.get(tuple(sorted(recipe)), self.base)

    def view(self, t):
        """Open orders for drawing: oldest first, with the fraction of time left."""
        return [{"id": o["id"], "recipe": list(o["recipe"]),
                 "left": max(0.0, (o["deadline"] - t) / self.patience), "value": self.value(o["recipe"])}
                for o in self.orders]

    def to_dict(self):
        return {"orders": [dict(o, recipe=list(o["recipe"])) for o in self.orders],
                "score": self.score, "streak": self.streak, "served": self.served,
                "expired": self.expired, "wasted": self.wasted, "seed": self.seed}
