"""OmniReset: start episodes from random mid-game situations instead of the empty kitchen.

The standard start (empty pots, empty hands, fixed spawn cells) shows the policy only the very
beginning of a game. With `EnvConfig.omni_prob = p`, each reset is, with probability p, a random
state from `random_start_state`:

  * chefs: a random free cell inside the same connected region as their default spawn (so in
    split kitchens such as forced_coordination each chef stays on its own side), random facing;
  * hands: each chef independently holds nothing, an ingredient the kitchen has a dispenser for,
    a dish, or a finished soup of a recipe on the menu;
  * pots: each pot independently holds 0..k ingredients of one type and is *not cooking*
    (k = 2 under old dynamics, where a 3rd item starts the pot by itself; 3 under new dynamics,
    where a full pot waits for a chef to start it).

The clock always starts at 0, so every episode is a full-length game and returns stay comparable.
Evaluation uses the standard start (omni_prob = 0).
"""

from __future__ import annotations

from collections import deque

import numpy as np

from overcooked_ai_py.mdp.actions import Direction
from overcooked_ai_py.mdp.overcooked_mdp import ObjectState, OvercookedState, PlayerState, SoupState

HAND_PROBS = {"none": 0.35, "ingredient": 0.3, "dish": 0.2, "soup": 0.15}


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
    def __init__(self, mdp, rng: np.random.Generator | None = None, max_idle_items: int | None = None):
        self.mdp = mdp
        self.rng = rng or np.random.default_rng()
        comp = _regions(mdp)
        # candidate cells per chef: the region of its default spawn
        self.cells = [[c for c, k in comp.items() if k == comp[tuple(p)]] for p in mdp.start_player_positions]
        self.ingredients = (["onion"] if mdp.get_onion_dispenser_locations() else []) + \
                           (["tomato"] if mdp.get_tomato_dispenser_locations() else [])
        self.recipes = [list(o["ingredients"]) for o in mdp.start_all_orders] or [["onion"] * 3]
        self.pots = mdp.get_pot_locations()
        self.max_idle = max_idle_items if max_idle_items is not None else (2 if mdp.old_dynamics else 3)

    def _held(self, pos):
        kind = self.rng.choice(list(HAND_PROBS), p=list(HAND_PROBS.values()))
        if kind == "ingredient" and self.ingredients:
            return ObjectState(str(self.rng.choice(self.ingredients)), pos)
        if kind == "dish":
            return ObjectState("dish", pos)
        if kind == "soup":
            r = self.recipes[self.rng.integers(len(self.recipes))]
            return SoupState.get_soup(pos, num_onions=r.count("onion"), num_tomatoes=r.count("tomato"),
                                      finished=True)
        return None

    def sample(self) -> OvercookedState:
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
            n = int(self.rng.integers(0, self.max_idle + 1))
            if n and self.ingredients:
                ing = self.rng.choice(self.ingredients)
                objects[pot] = SoupState.get_soup(pot, num_onions=n if ing == "onion" else 0,
                                                  num_tomatoes=n if ing == "tomato" else 0)
        return OvercookedState(players, objects, bonus_orders=mdp.start_bonus_orders,
                               all_orders=mdp.start_all_orders)
