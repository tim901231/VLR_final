"""OmniReset: start episodes from random mid-game situations instead of the empty kitchen.

The standard start (empty pots, empty hands, fixed spawn cells) shows the policy only the very
beginning of a game. With `EnvConfig.omni_prob = p`, each reset is, with probability p, a random
state from `OmniResetSampler.sample`:

  * chefs: a random free cell inside the same connected region as their default spawn (so in
    split kitchens such as forced_coordination each chef stays on its own side), random facing;
  * hands: each chef independently holds nothing, an ingredient the kitchen has a dispenser for,
    a dish, or a finished soup of a recipe on the menu;
  * pots (`pots="idle"`, the original sampler): each pot independently holds 0..k ingredients of one
    type and is *not cooking* (k = 2 under old dynamics, where a 3rd item starts the pot by itself;
    3 under new dynamics, where a full pot waits for a chef to start it).
    `pots="full"` also gives cooking pots (random progress) and finished soups waiting in the pot, so
    starts cover the whole cook -> dish -> serve chain, not only filling;
  * counters (`counter_prob` > 0): each counter a chef can reach holds, with that probability, a
    random ingredient, a dish or a finished soup.

Where in the game the start sits (the clock and the order queue) is set by the env, see
`EnvConfig.omni_len` in envs.py. Evaluation always uses the standard start (omni_prob = 0).
"""

from __future__ import annotations

from collections import deque

import numpy as np

from overcooked_ai_py.mdp.actions import Direction
from overcooked_ai_py.mdp.overcooked_mdp import ObjectState, OvercookedState, PlayerState, SoupState

HAND_PROBS = {"none": 0.35, "ingredient": 0.3, "dish": 0.2, "soup": 0.15}
# pots="full": state of each pot (idle = 1..k ingredients, not cooking)
POT_PROBS = {"empty": 0.25, "idle": 0.35, "cooking": 0.25, "ready": 0.15}
COUNTER_ITEM_PROBS = {"ingredient": 0.5, "dish": 0.35, "soup": 0.15}
POT_MODES = ("idle", "full")


def _regions(mdp):
    """Connected components of walkable cells: {cell: component id}."""
    free = set(mdp.get_valid_player_positions())
    comp, cid = {}, 0
    for start in sorted(free):
        if start in comp:
            continue
        comp[start] = cid
        q = deque([start])
        while q:
            x, y = q.popleft()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (x + dx, y + dy)
                if n in free and n not in comp:
                    comp[n] = cid
                    q.append(n)
        cid += 1
    return comp


class OmniResetSampler:
    def __init__(self, mdp, rng: np.random.Generator | None = None, max_idle_items: int | None = None,
                 pots: str = "idle", counter_prob: float = 0.0):
        assert pots in POT_MODES, pots
        self.mdp = mdp
        self.rng = rng or np.random.default_rng()
        self.pot_mode, self.counter_prob = pots, counter_prob
        comp = _regions(mdp)
        # candidate cells per chef: the region of its default spawn
        self.cells = [[c for c, k in comp.items() if k == comp[tuple(p)]] for p in mdp.start_player_positions]
        self.ingredients = (["onion"] if mdp.get_onion_dispenser_locations() else []) + \
                           (["tomato"] if mdp.get_tomato_dispenser_locations() else [])
        self.recipes = [list(o["ingredients"]) for o in mdp.start_all_orders] or [["onion"] * 3]
        self.pots = mdp.get_pot_locations()
        self.max_idle = max_idle_items if max_idle_items is not None else (2 if mdp.old_dynamics else 3)
        # counters next to a walkable cell (a chef can put down / pick up there)
        free = set(comp)
        self.counters = [c for c in mdp.get_counter_locations()
                         if any((c[0] + dx, c[1] + dy) in free for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))]

    def _choice(self, probs: dict):
        return self.rng.choice(list(probs), p=list(probs.values()))

    def _soup(self, pos):
        r = self.recipes[self.rng.integers(len(self.recipes))]
        return SoupState.get_soup(pos, num_onions=r.count("onion"), num_tomatoes=r.count("tomato"), finished=True)

    def _held(self, pos):
        kind = self._choice(HAND_PROBS)
        if kind == "ingredient" and self.ingredients:
            return ObjectState(str(self.rng.choice(self.ingredients)), pos)
        if kind == "dish":
            return ObjectState("dish", pos)
        if kind == "soup":
            return self._soup(pos)
        return None

    def _pot(self, pot):
        """SoupState for one pot, or None for an empty pot."""
        if not self.ingredients:
            return None
        if self.pot_mode == "idle":
            n = int(self.rng.integers(0, self.max_idle + 1))
            kind = "idle" if n else "empty"
        else:
            kind = self._choice(POT_PROBS)
            n = int(self.rng.integers(1, self.max_idle + 1))
        if kind == "empty":
            return None
        ing = self.rng.choice(self.ingredients)
        if kind == "idle":
            return SoupState.get_soup(pot, num_onions=n if ing == "onion" else 0, num_tomatoes=n if ing == "tomato" else 0)
        # cooking / ready pots hold a full recipe of one ingredient (what the menu serves)
        k = 3
        soup = SoupState.get_soup(pot, num_onions=k if ing == "onion" else 0, num_tomatoes=k if ing == "tomato" else 0,
                                  cooking_tick=0)
        soup._cooking_tick = soup.cook_time if kind == "ready" else int(self.rng.integers(0, soup.cook_time))
        return soup

    def _counter_item(self, pos):
        kind = self._choice(COUNTER_ITEM_PROBS)
        if kind == "ingredient" and self.ingredients:
            return ObjectState(str(self.rng.choice(self.ingredients)), pos)
        if kind == "soup":
            return self._soup(pos)
        return ObjectState("dish", pos)

    def sample(self, timestep: int = 0) -> OvercookedState:
        mdp = self.mdp
        positions = []
        for cells in self.cells:
            options = [c for c in cells if c not in positions]
            positions.append(options[self.rng.integers(len(options))])
        players = []
        for pos in positions:
            o = Direction.ALL_DIRECTIONS[self.rng.integers(len(Direction.ALL_DIRECTIONS))]
            players.append(PlayerState(pos, o, held_object=self._held(pos)))
        objects = {}
        for pot in self.pots:
            soup = self._pot(pot)
            if soup is not None:
                objects[pot] = soup
        if self.counter_prob > 0:
            for c in self.counters:
                if self.rng.random() < self.counter_prob:
                    objects[c] = self._counter_item(c)
        return OvercookedState(players, objects, bonus_orders=mdp.start_bonus_orders,
                               all_orders=mdp.start_all_orders, timestep=timestep)
