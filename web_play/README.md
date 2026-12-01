# Let Him Cook: play in the browser

Play Overcooked-AI in the browser. Every round lasts 90 seconds. Modes: **Pure solo** (one chef),
**Control both** (you drive both chefs, Shift switches), **With dumb AI** (you + a GreedyHumanModel
partner) and **co-op** (two people in a room). Kitchens: the five classic layouts plus **Soup Rush**
(onion + tomato soup with a timed order queue, see `overcooked_ai_py/mdp/order_queue.py`).
The server runs the unchanged grid game; each browser draws it with Three.js using a
port of `overcooked_ai_py/visualization/renderer_3d.py` (same models, colours,
follow camera and tick interpolation), so humans see what the vision agents see.

## Run

```bash
conda activate overcooked          # needs overcooked_ai + websockets
python web_play/server.py --port 8000
```

Open `http://localhost:8000`, enter a name, pick a kitchen, then use the **Solo** tab (pick a mode,
Start cooking) or the **With friends** tab (Create a room, or join with a code). Friends can also open
the room link (`...?room=ABCD`). First-time visitors get a short "How to cook" tutorial (also under
"How to play").

Controls: WASD or arrow keys to move, Space (or E) to pick up / put down / start cooking / serve,
Shift (or Q) to switch chef in Control both. In these layouts a full pot only starts cooking when a
chef presses Space at it with empty hands.
On phones and tablets the page shows touch controls instead: drag anywhere on the left half
(a floating joystick, acting like WASD), tap the hand button on the right for Space, and the
⇄ button to switch chef in Control both.

Soup Rush scoring: 20 per order filled; filling the oldest (leftmost) order adds a tip that grows
with the in-order streak (+4, +8, +12 max); an order that runs out costs 10; a soup nobody ordered
earns nothing; the score never drops below 0. Orders: 3 at the start, one more every 8 s (max 4
open), 40 s each. The dumb AI only cooks onion soup there.

Leaderboards: one per kitchen and mode, top 10, stored in
`web_play/leaderboard.json` (git-ignored). The home screen shows every kitchen's top 3 drifting
around behind the menu; the room screen and the end-of-round screen show the full top 10.

Options: `--tick-hz 7` (game steps per second), `--host 127.0.0.1` to keep it local.

Each finished game is saved to `web_play/logs/<time>_<layout>_<room>.json` with every
state (`OvercookedState.to_dict()`), the joint action and the reward per step, which you
can use as human demonstration data. `logs/` is git-ignored.

## Letting friends connect

The server listens on port 8000 of this machine, which sits behind a home router, so it
is not reachable from the internet by default. Options, easiest first:

| Option | Friends need | Notes |
|---|---|---|
| **Cloudflare quick tunnel**: `cloudflared tunnel --url http://localhost:8000` | just the printed `https://….trycloudflare.com` link | No router changes, HTTPS, works behind CGNAT. URL changes on every run. |
| **Tailscale** on your machine and theirs | the Tailscale app + your invite | Private network; use `http://<your-tailscale-ip>:8000`. |
| **Router port forwarding** TCP 8000 → this machine | `http://<your public IP>:8000` | Needs router admin access and a public (non-CGNAT) WAN IP. Plain HTTP, open to anyone who finds the port; close it when you are done. |

The server only serves `index.html`, `game.js`, `style.css` and the `/ws` game socket,
caps messages at 4 KB, and has no accounts: anyone with the URL and a room code can join.
