"""Render a game state with Renderer3D, run the scope-2 encoder, and decode the per-tile state.

Run from the repo root:  PYTHONPATH=src:. python scope2_encoder/example.py
"""
import numpy as np
import torch

from overcooked_ai_py.mdp.overcooked_mdp import ObjectState, OvercookedGridworld, Recipe, SoupState
from overcooked_ai_py.visualization.renderer_3d import Renderer3D
from scope2_encoder.encoder import decode_state, load_encoder, to_input

Recipe.configure({})
mdp = OvercookedGridworld.from_layout_name("asymmetric_advantages")
state = mdp.get_standard_start_state()
# make the scene a little more interesting: chef 0 (facing south) holds an onion, a pot is cooking, a dish lies on a counter
state.players[0].set_object(ObjectState("onion", state.players[0].position))
state.players[0].orientation = (0, 1)  # face the camera (south) so the held onion is visible
pot = mdp.get_pot_locations()[0]
state.objects[pot] = SoupState(pot, [ObjectState("onion", pot)] * 3, cooking_tick=8, cook_time=20)
grid = [[" " if c.isdigit() else c for c in row] for row in mdp.terrain_mtx]
ctr = next((x, y) for y, row in enumerate(grid) for x, c in enumerate(row) if c == "X" and any(
    0 <= y + dy < len(grid) and 0 <= x + dx < len(row) and grid[y + dy][x + dx] == " " for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0))))
state.objects[ctr] = ObjectState("dish", ctr)

r = Renderer3D(mdp, width=224, height=224, ss=2, camera="fixed")
img = r.render(state)                                   # (224, 224, 3) uint8

enc, head = load_encoder("scope2_encoder/cnn8_procgen3d_224.pt", with_head=True)
enc.eval(); head.eval()
with torch.no_grad():
    fmap = enc(to_input(img))
print("feature map for a policy:", tuple(fmap.shape))   # (1, 256, 28, 28)

pred = decode_state(enc, head, img, r, grid)
print("\npredicted per-tile state (asymmetric_advantages):")
for y in range(len(grid)):
    cells = []
    for x in range(len(grid[0])):
        t = pred["terrain"][y, x]
        if pred["player"][y, x] != "none":
            cells.append(f"{pred['player'][y, x]}:{pred['orient'][y, x]}/{pred['held'][y, x]}")
        elif t == "pot":
            st = pred["pot_status"][y, x]
            cells.append(f"pot:{st}" + (f"@{pred['cook_prog'][y, x]}" if st == "cooking" else ""))
        elif t == "counter" and pred["counter_obj"][y, x] != "none":
            cells.append(f"counter:{pred['counter_obj'][y, x]}")
        else:
            cells.append(t)
    print("  " + " | ".join(f"{c:18s}" for c in cells))
print("\nground truth: p0 at", state.players[0].position, "holding onion; p1 at", state.players[1].position,
      "; pot", pot, "cooking 40%; dish on counter", ctr)
