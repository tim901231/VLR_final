"""Turn-based play: control both chefs with low-level actions or high-level macros.

The session lives in a JSON file, so every CLI call continues the same game. This is how
Claude plays through tool calls; `repl` is an interactive prompt for humans.

    python -m overcooked_rl.play new --layout cramped_room
    python -m overcooked_rl.play show
    python -m overcooked_rl.play act --p0 "rri" --p1 "u.i"      # per-step chars: u d l r . i
    python -m overcooked_rl.play macro --p0 "onion pot onion pot" --p1 "dish soup serve"
    python -m overcooked_rl.play undo 3
    python -m overcooked_rl.play save --out data/trajectories/cramped_room/claude_play
    python -m overcooked_rl.play repl --layout cramped_room

Macros (executed by the scripted policy's collision-aware motion planner):
    onion | dish          fetch from the nearest dispenser / counter holding one
    pot                   put held onion in a pot | pick up soup with a held dish (waits until
                          ready) | start cooking with empty hands (new dynamics)
    soup                  pick up soup with a held dish (waits until ready)
    serve                 deliver held soup
    drop                  put held item on the nearest free counter
    take@x,y              interact with a tile until the held item changes (pick up / hand over)
    use@x,y               interact with a tile until the held item or the tile's contents change
    goto:x,y              walk to a floor cell
    wait[:n]              stay n steps (default 1)
"""

from __future__ import annotations

import argparse
import os
import json
import shlex
import sys

import numpy as np

from overcooked_ai_py.mdp.actions import Action

from overcooked_rl.envs import EnvConfig, make_mdp
from overcooked_rl.scripted import (P_DELIVER, P_DISH, P_DROP, P_IDLE, P_ONION, P_SOUP, P_START,
                                    KitchenMap, ScriptedJointPolicy, Task)

CHAR_TO_ACTION = {"u": 0, "d": 1, "r": 2, "l": 3, ".": 4, "s": 4, "i": 5}
ACTION_TO_CHAR = "udrl.i"
ARROWS = {(0, -1): "^", (0, 1): "v", (1, 0): ">", (-1, 0): "<"}
DEFAULT_SESSION = "data/play_sessions/session.json"
MACRO_TIMEOUT = 80


def _held(p):
    return p.held_object.name if p.held_object is not None else None


def _tile_signature(state, tile):
    o = state.objects.get(tile)
    if o is None:
        return None
    if o.name == "soup":
        return ("soup", tuple(o.ingredients), o.is_cooking or o.is_ready)
    return (o.name,)


class PlaySession:
    def __init__(self, cfg: EnvConfig, source="claude_interactive"):
        self.cfg = cfg
        self.mdp = make_mdp(cfg)
        self.states = [self.mdp.get_standard_start_state()]
        self.actions, self.rewards, self.shaped = [], [], []
        self.log = []  # human-readable event / command log
        self.source = source

    # ------------------------------------------------------------------ core
    @property
    def state(self):
        return self.states[-1]

    @property
    def t(self):
        return self.state.timestep

    @property
    def done(self):
        return self.t >= self.cfg.horizon

    @property
    def score(self):
        return float(np.sum(self.rewards))

    def step(self, a0: int, a1: int):
        if self.done:
            raise RuntimeError("episode finished (horizon reached); `save` it or start `new`")
        prev = self.state
        joint = (Action.INDEX_TO_ACTION[a0], Action.INDEX_TO_ACTION[a1])
        nxt, infos = self.mdp.get_state_transition(prev, joint)
        r = float(sum(infos["sparse_reward_by_agent"]))
        self.states.append(nxt)
        self.actions.append((a0, a1))
        self.rewards.append(r)
        self.shaped.append(list(infos["shaped_reward_by_agent"]))
        events = [f"t={prev.timestep} {e}" for e in describe_events(self.mdp, prev, nxt, r)]
        self.log += events
        return events

    def undo(self, n=1):
        n = min(n, len(self.actions))
        for _ in range(n):
            self.states.pop()
            self.actions.pop()
            self.rewards.pop()
            self.shaped.pop()
        self.log.append(f"undo {n} -> t={self.t}")

    # ------------------------------------------------------------- low level
    def act(self, seq0: str, seq1: str):
        seq0, seq1 = seq0.replace(" ", ""), seq1.replace(" ", "")
        n = max(len(seq0), len(seq1))
        seq0, seq1 = seq0.ljust(n, "."), seq1.ljust(n, ".")
        out = []
        for c0, c1 in zip(seq0, seq1):
            if self.done:
                break
            out += self.step(CHAR_TO_ACTION[c0.lower()], CHAR_TO_ACTION[c1.lower()])
        return out

    # ---------------------------------------------------------------- macros
    def run_macros(self, q0, q1, until="any", max_steps=200):
        """Execute macro queues for both chefs. Stops when `until` queue(s) are empty, the step
        budget is used up, or the episode ends. Returns (events, leftover queues)."""
        planner = ScriptedJointPolicy(seed=len(self.actions))
        planner.km = KitchenMap(self.mdp)
        queues = [list(q0), list(q1)]
        has_work = [bool(q) for q in queues]
        active = [None, None]  # (macro_str, Task, start_state, steps)
        events = []
        for _ in range(max_steps):
            if self.done:
                break
            for i in range(2):
                if active[i] is None and queues[i]:
                    m = queues[i].pop(0)
                    active[i] = (m, self._macro_task(i, m), self.state, 0)
                    self.log.append(f"t={self.t} p{i} macro {m}")
            finished = [active[i] is None and not queues[i] for i in range(2)]
            if until == "any" and any(f and w for f, w in zip(finished, has_work)):
                break
            if all(finished):
                break
            # a chef with no macro left idles: it stays unless it blocks the other (then yields)
            tasks = [self._effective_task(i, a[1]) if a is not None else Task("idle", [], -1)
                     for i, a in enumerate(active)]
            waiting = [t.kind == "wait" for t in tasks]
            if any(waiting):  # a waiting chef stays put; the other routes around it
                acts = [4, 4]
                for i in range(2):
                    if not waiting[i]:
                        acts[i], _ = planner._plan_free(i, self.state, tasks[i],
                                                        blocked={self.state.players[1 - i].position})
            else:
                acts = planner.motion(self.state, tasks)
            prev = self.state
            events += self.step(int(acts[0]), int(acts[1]))
            for i in range(2):
                if active[i] is None:
                    continue
                m, task, s0, k = active[i]
                k += 1
                if self._macro_done(i, task, s0, prev, self.state, k):
                    active[i] = None
                elif k >= MACRO_TIMEOUT:
                    events.append(f"p{i} macro '{m}' timed out after {k} steps; queue cleared")
                    active[i], queues[i] = None, []
                else:
                    active[i] = (m, task, s0, k)
        leftovers = [([a[0]] if a else []) + q for a, q in zip(active, queues)]
        return events, leftovers

    def _effective_task(self, i, task):
        """Pot access cells are bottlenecks: a dish-holder waiting for soup parks next to the pot
        until the soup is (nearly) ready, and an onion-holder parks while the pot is busy."""
        km, st = KitchenMap(self.mdp), self.state
        if task.kind == "put_onion":  # wait off the access cell while no target pot accepts onions
            accepting = [p for p in task.targets if p not in st.objects or
                         (st.objects[p].is_idle and len(st.objects[p].ingredients) < 3)]
            return Task("put_onion", accepting, P_ONION) if accepting else Task("park", task.targets, P_IDLE)
        if task.kind != "pickup_soup":
            return task
        # re-target every step: a ready pot first, else the cooking pot closest to done
        me = st.players[i].position
        cands = [p for p in task.targets if p in st.objects and (st.objects[p].is_ready or st.objects[p].is_cooking)]
        if not cands:
            return Task("park", task.targets, P_IDLE)
        pot = min(cands, key=lambda p: (st.objects[p].cook_time_remaining, km.cost_to_interact(me, p)))
        soup = st.objects[pot]
        if soup.is_ready or soup.cook_time_remaining <= km.cost_to_interact(me, pot) + 1:
            return Task("pickup_soup", [pot], P_SOUP, wait_until_ready=True)
        return Task("park", [pot], P_IDLE)

    def _macro_task(self, i, m):
        km, st = KitchenMap(self.mdp), self.state
        me = st.players[i]
        h = _held(me)
        objs = {pos: o for pos, o in st.objects.items()}
        counters_with = lambda name: [p for p, o in objs.items() if o.name == name and p in km.counters]  # noqa
        name, _, arg = m.partition(":")
        if "@" in m:
            name, _, arg = m.partition("@")
        if name == "onion":
            return Task("get_onion", km.onion_disp + counters_with("onion"), P_ONION)
        if name == "dish":
            return Task("get_dish", km.dish_disp + counters_with("dish"), P_DISH)
        if name in ("pot", "soup", "cook"):
            pot_objs = {p: objs.get(p) for p in km.pots}
            if h == "dish" or name == "soup":  # target chosen dynamically in _effective_task
                return Task("pickup_soup", list(km.pots), P_SOUP, wait_until_ready=True)
            if h == "onion":
                tg = [p for p, o in pot_objs.items() if o is None or (o.is_idle and len(o.ingredients) < 3)]
                tg.sort(key=lambda p: -(len(pot_objs[p].ingredients) if pot_objs[p] else 0))
                return Task("put_onion", tg or km.pots, P_ONION)
            tg = [p for p, o in pot_objs.items() if o is not None and o.is_idle and len(o.ingredients) > 0]
            return Task("start_cook", tg or km.pots, P_START)
        if name == "serve":
            return Task("deliver", km.serve, P_DELIVER)
        if name == "drop":
            free = [c for c in km.counters if c not in objs and km.access[c]]
            free.sort(key=lambda c: km.cost_to_interact(me.position, c))
            return Task("drop", free[:4], P_DROP)
        if name in ("take", "use"):
            x, y = (int(v) for v in arg.split(","))
            # take@: done only once the held item changes; use@: also when the tile's contents change
            return Task("take" if name == "take" else "interact", [(x, y)], P_DROP)
        if name == "goto":
            x, y = (int(v) for v in arg.split(","))
            return Task("goto", [(x, y)], P_IDLE + 1)
        if name == "wait":
            t = Task("wait", [], -1)
            t.targets = [int(arg) if arg else 1]
            return t
        raise ValueError(f"unknown macro {m!r}")

    def _macro_done(self, i, task, s0, prev, cur, k):
        h_prev, h = _held(prev.players[i]), _held(cur.players[i])
        kind = task.kind
        if kind == "get_onion":
            return h == "onion"
        if kind == "get_dish":
            return h == "dish"
        if kind == "put_onion":
            return h_prev == "onion" and h != "onion"
        if kind == "pickup_soup":
            return h == "soup"
        if kind == "deliver":
            return h_prev == "soup" and h != "soup"
        if kind == "drop":
            return h is None
        if kind == "start_cook":
            return any(cur.has_object(p) and cur.get_object(p).is_cooking for p in task.targets)
        if kind == "take":
            return h != h_prev
        if kind == "interact":
            # holding something: done once the held item changes (e.g. dish -> soup);
            # empty-handed: also done when the tile's contents change (ignoring cook ticks)
            if h != h_prev:
                return True
            tile = task.targets[0]
            return _held(s0.players[i]) is None and _tile_signature(prev, tile) != _tile_signature(cur, tile)
        if kind == "goto":
            return cur.players[i].position == task.targets[0]
        if kind == "wait":
            return k >= task.targets[0]
        return True

    # ---------------------------------------------------------------- output
    def render(self):
        return render_state(self.mdp, self.state, self.cfg.horizon, self.score)

    def to_episode(self, extra_meta=None):
        from overcooked_rl.trajectory import episode_from_states

        meta = {"source": self.source, "policy": "turn_based_play", "epsilon": None, "command_log": self.log[-2000:],
                **(extra_meta or {})}
        return episode_from_states(self.cfg, self.states, self.actions, self.rewards, self.shaped, meta)


# ---------------------------------------------------------------------- text UI
def render_state(mdp, state, horizon, score):
    players = {p.position: (i, p) for i, p in enumerate(state.players)}
    W = 5
    lines = [f"t={state.timestep}/{horizon}  score={score:.0f}",
             "    " + "".join(f"{x:<{W}d}" for x in range(mdp.width))]
    for y, row in enumerate(mdp.terrain_mtx):
        cells = []
        for x, ch in enumerate(row):
            pos = (x, y)
            if pos in players:
                i, p = players[pos]
                h = _held(p)
                cell = f"{i}{ARROWS[p.orientation]}{(h or '')[:1]}"
            elif ch == "X":
                o = state.objects.get(pos)
                cell = "#" + (o.name[0] if o else "#")
            elif ch == "P":
                o = state.objects.get(pos)
                if o is None:
                    cell = "P0"
                elif o.is_ready:
                    cell = "R!"
                elif o.is_cooking:
                    cell = f"C{o.cook_time_remaining}"
                else:
                    cell = f"P{len(o.ingredients)}"
            else:
                cell = {"O": "On", "T": "Tm", "D": "Di", "S": "Se", " ": "."}.get(ch, ch)
            cells.append(f"{cell:<{W}s}")
        lines.append(f"{y:<4d}" + "".join(cells))
    for i, p in enumerate(state.players):
        lines.append(f"p{i} at {p.position} facing {ARROWS[p.orientation]} holding {_held(p)}")
    for pos in mdp.get_pot_locations():
        o = state.objects.get(pos)
        if o is None:
            desc = "empty"
        elif o.is_ready:
            desc = f"READY ({len(o.ingredients)} items)"
        elif o.is_cooking:
            desc = f"cooking, {o.cook_time_remaining} left"
        else:
            desc = f"{len(o.ingredients)} items, idle"
        lines.append(f"pot {pos}: {desc}")
    lines.append("legend: ## counter (#o/#d/#s = item on it), On onion, Di dish, Se serve, "
                 "P<n> pot with n onions, C<k> cooking k left, R! ready, <idx><dir><held>")
    return "\n".join(lines)


def describe_events(mdp, prev, cur, reward):
    ev = []
    for i, (a, b) in enumerate(zip(prev.players, cur.players)):
        ha, hb = _held(a), _held(b)
        if ha == hb:
            continue
        if ha is None:
            ev.append(f"p{i} picked up {hb}")
        elif hb is None:
            if ha == "soup" and reward > 0:
                ev.append(f"p{i} DELIVERED soup (+{reward:.0f})")
            else:
                ev.append(f"p{i} put down {ha}")
        else:
            ev.append(f"p{i} {ha} -> {hb}")
    for pos in mdp.get_pot_locations():
        a, b = prev.objects.get(pos), cur.objects.get(pos)
        if b is not None and b.is_cooking and not (a is not None and a.is_cooking):
            ev.append(f"pot {pos} started cooking")
        if b is not None and b.is_ready and not (a is not None and a.is_ready):
            ev.append(f"pot {pos} soup READY")
    return ev


# --------------------------------------------------------------------------- CLI
def load(path) -> PlaySession:
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedState

    with open(path) as f:
        d = json.load(f)
    sess = PlaySession(EnvConfig(**d["cfg"]), source=d["source"])  # building the mdp configures Recipe
    sess.states = [OvercookedState.from_dict(x) for x in d["states"]]
    sess.actions = [tuple(a) for a in d["actions"]]
    sess.rewards, sess.shaped, sess.log = d["rewards"], d["shaped"], d["log"]
    return sess


def dump(sess: PlaySession, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    d = {"cfg": sess.cfg.to_dict(), "source": sess.source, "states": [s.to_dict() for s in sess.states],
         "actions": [list(map(int, a)) for a in sess.actions], "rewards": sess.rewards,
         "shaped": sess.shaped, "log": sess.log}
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f)
    os.replace(tmp, path)


def save_episode_cmd(sess, out):
    from overcooked_rl.trajectory import save_episode

    os.makedirs(out, exist_ok=True)
    k = len([f for f in os.listdir(out) if f.endswith(".npz")])
    path = save_episode(os.path.join(out, f"ep_{k:05d}.npz"), sess.to_episode())
    return path


def repl(sess, session_path):
    print(__doc__.split("Macros")[0])
    print("REPL: type per-step action pairs like 'ri' (p0=r, p1=i), several per line ('ri ri ..');\n"
          "  ':m <p0 macros> | <p1 macros>'  ':undo [n]'  ':save <dir>'  ':show'  ':q'")
    print(sess.render())
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if not line:
            continue
        try:
            if line in (":q", ":quit"):
                break
            if line.startswith(":undo"):
                parts = line.split()
                sess.undo(int(parts[1]) if len(parts) > 1 else 1)
            elif line.startswith(":save"):
                parts = line.split()
                print("saved", save_episode_cmd(sess, parts[1] if len(parts) > 1 else "data/trajectories/human_play"))
            elif line.startswith(":m"):
                left, _, right = line[2:].partition("|")
                ev, rest = sess.run_macros(left.split(), right.split(), until="all")
                print("\n".join(ev))
            elif line.startswith(":show"):
                pass
            else:
                for pair in line.split():
                    if len(pair) != 2:
                        raise ValueError(f"expected 2 chars per step, got {pair!r}")
                    print("\n".join(sess.act(pair[0], pair[1])))
        except Exception as e:  # keep the REPL alive
            print(f"error: {e}")
        dump(sess, session_path)
        print(sess.render())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", default=DEFAULT_SESSION)
    sub = p.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new")
    n.add_argument("--layout", default="cramped_room")
    n.add_argument("--horizon", type=int, default=400)
    n.add_argument("--new-dynamics", action="store_true")
    n.add_argument("--source", default="claude_interactive")
    sub.add_parser("show")
    a = sub.add_parser("act")
    a.add_argument("--p0", default="")
    a.add_argument("--p1", default="")
    m = sub.add_parser("macro")
    m.add_argument("--p0", default="")
    m.add_argument("--p1", default="")
    m.add_argument("--until", default="any", choices=["any", "all"])
    m.add_argument("--max-steps", type=int, default=200)
    u = sub.add_parser("undo")
    u.add_argument("n", type=int, nargs="?", default=1)
    s = sub.add_parser("save")
    s.add_argument("--out", required=True)
    sub.add_parser("log")
    r = sub.add_parser("repl")
    r.add_argument("--layout", default=None, help="start a new game on this layout (else resume)")
    args = p.parse_args(argv)

    if args.cmd == "new":
        sess = PlaySession(EnvConfig(args.layout, args.horizon, not args.new_dynamics), source=args.source)
        dump(sess, args.session)
        print(sess.render())
        return
    if args.cmd == "repl":
        if args.layout or not os.path.exists(args.session):
            sess = PlaySession(EnvConfig(args.layout or "cramped_room"), source="human_interactive")
        else:
            sess = load(args.session)
        repl(sess, args.session)
        return

    sess = load(args.session)
    if args.cmd == "act":
        ev = sess.act(args.p0, args.p1)
        print("\n".join(ev))
    elif args.cmd == "macro":
        ev, rest = sess.run_macros(shlex.split(args.p0), shlex.split(args.p1), args.until, args.max_steps)
        print("\n".join(ev))
        print(f"unfinished: p0 {rest[0]} | p1 {rest[1]}")
    elif args.cmd == "undo":
        sess.undo(args.n)
    elif args.cmd == "save":
        print("saved", save_episode_cmd(sess, args.out))
        return
    elif args.cmd == "log":
        print("\n".join(sess.log[-80:]))
        return
    dump(sess, args.session)
    print(sess.render())


if __name__ == "__main__":
    sys.exit(main())
