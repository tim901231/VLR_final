"""Let Him Cook: web server for Overcooked-AI with a browser-side 3D renderer.

The server runs the (unchanged) grid game logic and broadcasts compact JSON
states over a WebSocket; each browser renders them with Three.js
(static/game.js, a port of overcooked_ai_py/visualization/renderer_3d.py)
and interpolates between ticks at display frame rate.

    python web_play/server.py --port 8000
    # then open http://<this machine>:8000 and share the room code

Each finished game is saved to web_play/logs/ as JSON (states + joint
actions), usable as human demonstration data.
"""
import argparse
import asyncio
import json
import logging
import os
import random
import string
import time
from pathlib import Path

from websockets.asyncio.server import broadcast, serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Response

from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
from overcooked_ai_py.mdp.order_queue import OrderQueue, deliveries

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
LOGS = ROOT / "logs"
BOARD_PATH = ROOT / "leaderboard.json"
STATIC_FILES = {  # url path -> (file, content type); nothing else is served
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/game.js": ("game.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
LAYOUTS = ["cramped_room", "asymmetric_advantages", "coordination_ring",
           "forced_coordination", "counter_circuit_o_1order", "soup_rush"]
# kitchens that use the timed order queue (orders arrive, expire, pay tips); see order_queue.py
ORDER_LAYOUTS = ("soup_rush",)
WRONG_PENALTY = {"soup_rush": 10}  # coins lost for a soup nobody ordered
KEYS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0), "interact": "interact",
        "swap": "swap"}  # swap = switch chef (solo mode)
STAY = (0, 0)
MAX_ROOMS = 50
ROUND_SECONDS = int(os.environ.get("LHC_ROUND_SECONDS", 90))  # override only for quick local tests
# coop: two people. solo: one chef only ("pure solo"). both: one person drives both chefs
# (Shift switches). ai: one person + the GreedyHumanModel partner ("dumb AI").
MODES = ("coop", "solo", "both", "ai")
SINGLE = ("solo", "both", "ai")          # one human driver in seat 0
NO_PURE_SOLO = ("forced_coordination",)  # split kitchen: one chef can never deliver
DEMO_REFRESH_S = 600
BOARD_SIZE = 10

log = logging.getLogger("overcooked-web")


class Leaderboard:
    """Finished 90 s rounds per (layout, mode), persisted as a JSON list."""

    def __init__(self, path):
        self.path = path
        self.rows = []
        if path.exists():
            try:
                self.rows = json.loads(path.read_text())
                for r in self.rows:  # v1 "solo" rows were control-both rounds
                    if r.get("mode") == "solo" and r.get("v", 1) < 2:
                        r["mode"] = "both"
            except ValueError:  # keep the unreadable file instead of overwriting it later
                backup = path.with_suffix(f".corrupt-{int(time.time())}.json")
                os.replace(path, backup)
                log.warning("leaderboard unreadable, moved to %s", backup.name)

    def _board(self, layout, mode):
        rows = [r for r in self.rows if r["layout"] == layout and r.get("mode", "coop") == mode
                and r.get("seconds", ROUND_SECONDS) == ROUND_SECONDS]
        return sorted(rows, key=lambda r: (-r["score"], r["time"]))

    def top(self, layout, mode, n=BOARD_SIZE):
        return [{"players": r["players"], "score": r["score"], "time": r["time"]}
                for r in self._board(layout, mode)[:n]]

    def all_tops(self, n=5):
        return {layout: {mode: self.top(layout, mode, n) for mode in MODES} for layout in LAYOUTS}

    def add(self, layout, mode, players, score):
        row = {"v": 2, "layout": layout, "mode": mode, "seconds": ROUND_SECONDS, "players": players,
               "score": score, "time": time.strftime("%Y-%m-%d %H:%M")}
        self.rows.append(row)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.rows))
        os.replace(tmp, self.path)  # atomic, so a crash never leaves a half-written file
        return self._board(layout, mode).index(row) + 1


BOARD = Leaderboard(BOARD_PATH)
ROOMS = {}
_TERRAIN = {}


def terrain_rows(layout):
    if layout not in _TERRAIN:
        mdp = OvercookedGridworld.from_layout_name(layout)
        _TERRAIN[layout] = ["".join(r) for r in mdp.terrain_mtx]
    return _TERRAIN[layout]


def obj_json(o):
    d = {"name": o.name, "pos": list(o.position)}
    if o.name == "soup":
        d["ings"] = list(o.ingredients)
        if o.is_idle:
            d["state"] = "idle"
        elif o.is_ready:
            d["state"] = "ready"
        else:
            d["state"] = "cooking"
            d["progress"] = 1.0 - o.cook_time_remaining / max(o.cook_time, 1)
    return d


def state_json(state):
    return {
        "t": state.timestep,
        "players": [{"pos": list(p.position), "ori": list(p.orientation),
                     "held": obj_json(p.held_object) if p.held_object is not None else None}
                    for p in state.players],
        "objects": [obj_json(o) for o in state.objects.values()],
    }


def action_json(a):
    return a if isinstance(a, str) else list(a)


class Room:
    def __init__(self, code, layout, mode="coop"):
        self.code = code
        self.layout = layout
        self.mode = mode
        self.active = 0            # chef driven by the solo player
        self.clients = {}          # websocket -> name
        self.slots = [None, None]  # websocket per chef (index 0 = blue, 1 = red)
        self.status = "lobby"
        self.task = None
        self.held = [None, None]   # direction currently held down
        self.tap = [None, None]    # one-shot action pressed since last tick
        self.last_score = None
        self.start_msg = None      # replayed to people who join mid-game

    # ------------------------------------------------------------ membership
    def info(self, ws=None):
        return {"type": "room", "code": self.code, "layout": self.layout, "layouts": LAYOUTS, "mode": self.mode,
                "no_pure_solo": list(NO_PURE_SOLO),
                "terrain": terrain_rows(self.layout),
                "status": self.status, "last_score": self.last_score,
                "slots": [self.clients.get(w) if w else None for w in self.slots],
                "spectators": sum(1 for w in self.clients if w not in self.slots),
                "you": self.slots.index(ws) if ws in self.slots else -1}

    def announce(self):
        for ws in list(self.clients):
            asyncio.ensure_future(self._send(ws, self.info(ws)))

    @staticmethod
    async def _send(ws, msg):
        try:
            await ws.send(json.dumps(msg))
        except ConnectionClosed:
            pass

    def _free_seat(self):
        """Seat index a newcomer may take (solo rooms have a single driver in seat 0)."""
        if self.mode in SINGLE:
            return 0 if self.slots[0] is None else None
        return self.slots.index(None) if None in self.slots else None

    def join(self, ws, name):
        self.clients[ws] = name
        if self.status == "lobby" and self._free_seat() is not None:
            self.slots[self._free_seat()] = ws
        elif self.status == "playing" and self.start_msg:
            asyncio.ensure_future(ws.send(self.start_msg))  # spectator: start rendering right away
        self.announce()

    def leave(self, ws):
        self.clients.pop(ws, None)
        if ws in self.slots:
            i = self.slots.index(ws)
            self.slots[i] = None
            for j in ((0, 1) if self.mode in SINGLE else (i,)):  # the driver may control both chefs
                self.held[j] = self.tap[j] = None
        if not self.clients:
            if self.task:
                self.task.cancel()
            ROOMS.pop(self.code, None)
        else:
            self.announce()

    # ------------------------------------------------------------ input
    def key(self, ws, action, down):
        if ws not in self.slots or action not in KEYS:
            return
        a = KEYS[action]
        if a == "swap":
            if down and self.mode == "both":  # hand the held direction over to the other chef
                new = 1 - self.active
                self.held[new], self.held[self.active] = self.held[self.active], None
                self.tap[self.active] = None
                self.active = new
            return
        i = self.active if self.mode == "both" else self.slots.index(ws)
        if down:
            self.tap[i] = a
            if a != "interact":
                self.held[i] = a
        elif self.held[i] == a:
            self.held[i] = None

    def _human_action(self, i):
        a = self.tap[i] or self.held[i] or STAY
        self.tap[i] = None
        return a

    # ------------------------------------------------------------ game loop
    async def run(self, tick_hz):
        seconds = ROUND_SECONDS
        mdp = make_mdp(self.layout, self.mode)
        n_chefs = len(mdp.start_player_positions)
        horizon = int(seconds * tick_hz)
        env = OvercookedEnv.from_mdp(mdp, horizon=horizon, info_level=0)
        env.reset()
        queue = None
        if self.layout in ORDER_LAYOUTS:
            queue = OrderQueue.for_mdp(mdp, seed=random.randrange(1 << 30),
                                     wrong_penalty=WRONG_PENALTY.get(self.layout, 0))
        ai = [None] * n_chefs
        if self.mode == "ai":
            try:
                ai[1] = await asyncio.get_running_loop().run_in_executor(None, make_ai, mdp, 1)
            except Exception:  # noqa: BLE001  (planner unsupported for this layout)
                log.exception("AI partner unavailable")
        driver = self.clients.get(self.slots[0], "Chef")
        if self.mode in ("solo", "both"):
            names = [driver] * n_chefs
            players = [{"name": driver, "ai": False}]
        elif self.mode == "ai":
            names = [driver, "AI"]
            players = [{"name": driver, "ai": False}, {"name": "AI", "ai": True}]
        else:
            names = [self.clients.get(w) if w else ("AI" if ai[i] else None) for i, w in enumerate(self.slots)]
            players = [{"name": n or "-", "ai": bool(ai[i])} for i, n in enumerate(names)]
        self.held, self.tap, self.active = [None, None], [None, None], 0
        self.status = "playing"
        self.announce()
        score, traj, events = 0, [], []
        tick = 1.0 / tick_hz

        def frame(kind):
            msg = {"type": kind, "state": state_json(env.state), "score": score,
                   "time_left": (horizon - env.state.timestep) / tick_hz,
                   "active": self.active if self.mode == "both" else None}
            if queue is not None:
                msg["orders"] = queue.view(env.state.timestep)
                msg["events"] = events
            return json.dumps(msg)

        self.start_msg = json.dumps({
            "type": "start", "tick_ms": tick * 1000, "names": names, "mode": self.mode,
            "layout": {"terrain": ["".join(r) for r in mdp.terrain_mtx],
                       "orders": [list(r.ingredients) for r in env.state.all_orders]},
            "timed_orders": queue is not None})
        broadcast(self.clients, self.start_msg)
        broadcast(self.clients, frame("state"))
        loop = asyncio.get_running_loop()
        next_t = loop.time()
        try:
            while not env.is_done():
                next_t += tick
                await asyncio.sleep(max(0.0, next_t - loop.time()))
                joint = []
                for i in range(n_chefs):
                    if ai[i] is not None:
                        try:
                            joint.append(ai[i].action(env.state)[0])
                        except Exception:  # noqa: BLE001
                            joint.append(STAY)
                    else:
                        joint.append(self._human_action(i))
                prev = env.state
                _, r, _, _ = env.step(tuple(joint))
                step = {"state": prev.to_dict(), "joint_action": [action_json(a) for a in joint]}
                if queue is not None:
                    r, events = queue.step(env.state.timestep, deliveries(mdp, prev, joint))
                    step["orders"] = queue.view(prev.timestep)
                    if events:
                        step["order_events"] = events
                score += r
                step["reward"] = r
                traj.append(step)
                broadcast(self.clients, frame("state"))
        except asyncio.CancelledError:
            return
        finally:
            self.status = "lobby"
            self.task = None
            self.start_msg = None
        self.last_score = score
        save_log(self.layout, self.code, names, score, tick_hz, traj, env.state)
        rank = BOARD.add(self.layout, self.mode, players, score)
        broadcast(self.clients, json.dumps({
            "type": "end", "score": score, "rank": rank, "layout": self.layout, "mode": self.mode,
            "players": players, "board": BOARD.top(self.layout, self.mode)}))
        # people who joined mid-game take free seats for the next round
        for ws in self.clients:
            if ws not in self.slots and self._free_seat() is not None:
                self.slots[self._free_seat()] = ws
        self.announce()


def report_crash(task, room):
    """Game tasks run in the background: surface failures instead of losing them."""
    if task.cancelled() or task.exception() is None:
        return
    log.error("game in room %s crashed", room.code, exc_info=task.exception())
    broadcast(room.clients, json.dumps({"type": "error", "msg": "Something broke in the kitchen. Please start again."}))
    room.announce()


def make_mdp(layout, mode):
    if mode == "solo":  # same kitchen, only the first chef
        first = OvercookedGridworld.from_layout_name(layout).start_player_positions[0]
        mdp = OvercookedGridworld.from_layout_name(layout, start_player_positions=[first])
        mdp.layout_name = f"{layout}_solo"  # keeps its planner cache apart from the 2-chef kitchen
        return mdp
    return OvercookedGridworld.from_layout_name(layout)


_DEMO = {"at": 0.0, "msg": None}


def demo_replay(tick_hz):
    """A recorded round for the home-screen background: the best co-op log (real people
    playing), or a greedy AI-vs-AI round if nobody has played yet. Cached for 10 min."""
    if _DEMO["msg"] and time.time() - _DEMO["at"] < DEMO_REFRESH_S:
        return _DEMO["msg"]
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedState

    best = None
    for f in LOGS.glob("*.json") if LOGS.exists() else []:
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if d.get("layout") in LAYOUTS and len(d.get("players") or []) == 2 and d.get("transitions") \
                and len(d["transitions"][0]["state"]["players"]) == 2 and (best is None or d["score"] > best["score"]):
            best = d
    if best is not None:
        OvercookedGridworld.from_layout_name(best["layout"])  # configures Recipe for from_dict
        states = [OvercookedState.from_dict(t["state"]) for t in best["transitions"]]
        states.append(OvercookedState.from_dict(best["final_state"]))
        layout, hz, score = best["layout"], best["tick_hz"], best["score"]
    else:
        from overcooked_ai_py.agents.agent import AgentPair

        layout, hz = "cramped_room", tick_hz
        mdp = OvercookedGridworld.from_layout_name(layout)
        env = OvercookedEnv.from_mdp(mdp, horizon=int(ROUND_SECONDS * hz), info_level=0)
        traj = env.get_rollouts(AgentPair(make_ai(mdp, 0), make_ai(mdp, 1)), 1, info=False)
        states, score = list(traj["ep_states"][0]), float(traj["ep_returns"][0])
    _DEMO["msg"] = json.dumps({"type": "demo", "layout": layout, "terrain": terrain_rows(layout),
                               "tick_ms": 1000.0 / hz, "score": score,
                               "states": [state_json(st) for st in states]})
    _DEMO["at"] = time.time()
    return _DEMO["msg"]


def make_ai(mdp, idx):
    from overcooked_ai_py.agents.agent import GreedyHumanModel
    from overcooked_ai_py.planning.planners import NO_COUNTERS_PARAMS, MediumLevelActionManager

    class OnionOnly(GreedyHumanModel):
        """The greedy planner only knows 3-onion soup; on multi-recipe kitchens it just keeps
        making onion soup (the "dumb AI" partner), ignoring the order queue."""
        def ml_action(self, state):
            if len(state.all_orders) > 1:
                from overcooked_ai_py.mdp.overcooked_mdp import Recipe
                state = state.deepcopy()
                state._all_orders = [Recipe(("onion", "onion", "onion"))]
            return super().ml_action(state)

    mlam = MediumLevelActionManager.from_pickle_or_compute(mdp, NO_COUNTERS_PARAMS, force_compute=False)
    agent = OnionOnly(mlam)
    agent.set_agent_index(idx)
    agent.set_mdp(mdp)
    return agent


def save_log(layout, code, names, score, tick_hz, traj, final_state):
    LOGS.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = LOGS / f"{stamp}_{layout}_{code}.json"
    with open(path, "w") as f:
        json.dump({"layout": layout, "players": names, "score": score, "tick_hz": tick_hz,
                   "final_state": final_state.to_dict(), "transitions": traj}, f)
    log.info("saved %s (score %s, %d steps)", path.name, score, len(traj))


def new_code():
    while True:
        code = "".join(random.choices(string.ascii_uppercase, k=4))
        if code not in ROOMS:
            return code


# ---------------------------------------------------------------- handlers
def clean_name(n):
    n = "".join(ch for ch in str(n or "") if ch.isprintable()).strip()[:16]
    return n or "Chef"


async def handler(ws, args):
    room = None
    try:
        async for raw in ws:
            try:
                msg = json.loads(raw)
                kind = msg.get("type")
            except (ValueError, AttributeError):
                continue
            if kind == "key" and room:
                room.key(ws, msg.get("action"), bool(msg.get("down")))
            elif kind in ("create", "join") and room is None:
                if kind == "create":
                    if len(ROOMS) >= MAX_ROOMS:
                        await ws.send(json.dumps({"type": "error", "msg": "Server is full"}))
                        continue
                    layout = msg.get("layout") if msg.get("layout") in LAYOUTS else LAYOUTS[0]
                    mode = msg.get("mode") if msg.get("mode") in MODES else "coop"
                    if mode == "solo" and layout in NO_PURE_SOLO:
                        await ws.send(json.dumps({"type": "error", "msg": "That kitchen needs two chefs. "
                                                  "Try Control both or With dumb AI."}))
                        continue
                    code = new_code()
                    room = ROOMS[code] = Room(code, layout, mode)
                else:
                    room = ROOMS.get(str(msg.get("code", "")).strip().upper())
                    if room is None:
                        await ws.send(json.dumps({"type": "error", "msg": "Room not found"}))
                        continue
                room.join(ws, clean_name(msg.get("name")))
            elif kind == "layout" and room and room.status == "lobby" and msg.get("layout") in LAYOUTS \
                    and not (room.mode == "solo" and msg["layout"] in NO_PURE_SOLO):
                room.layout = msg["layout"]
                room.announce()
            elif kind == "leaderboard":
                layout = msg.get("layout") if msg.get("layout") in LAYOUTS else LAYOUTS[0]
                mode = msg.get("mode") if msg.get("mode") in MODES else "coop"
                await ws.send(json.dumps({"type": "leaderboard", "layout": layout, "mode": mode,
                                          "rows": BOARD.top(layout, mode)}))
            elif kind == "demo":
                try:
                    await ws.send(await asyncio.get_running_loop().run_in_executor(None, demo_replay, args.tick_hz))
                except Exception:  # noqa: BLE001  (background only; never break the lobby)
                    log.exception("demo replay unavailable")
            elif kind == "leaderboards":
                await ws.send(json.dumps({"type": "leaderboards", "boards": BOARD.all_tops(),
                                          "terrains": {L: terrain_rows(L) for L in LAYOUTS}}))
            elif kind == "start" and room and room.status == "lobby" and ws in room.slots:
                room.task = asyncio.create_task(room.run(args.tick_hz))
                room.task.add_done_callback(lambda t, r=room: report_crash(t, r))
    except ConnectionClosed:
        pass
    finally:
        if room:
            room.leave(ws)


def static_response(connection, request):
    if request.path.split("?")[0] == "/ws":
        return None  # proceed with the WebSocket handshake
    if request.path == "/favicon.ico":
        return Response(204, "No Content", Headers([("Content-Length", "0")]), b"")
    entry = STATIC_FILES.get(request.path.split("?")[0])
    if entry is None:
        return connection.respond(404, "Not found\n")
    body = (STATIC / entry[0]).read_bytes()
    return Response(200, "OK", Headers([("Content-Type", entry[1]), ("Content-Length", str(len(body))),
                                        ("Cache-Control", "no-cache")]), body)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--tick-hz", type=float, default=7.0, help="game steps per second")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    async with serve(lambda ws: handler(ws, args), args.host, args.port,
                     process_request=static_response, max_size=4096):
        log.info("serving on http://%s:%d", args.host, args.port)
        await asyncio.get_running_loop().create_future()


if __name__ == "__main__":
    asyncio.run(main())
