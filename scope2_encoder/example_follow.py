"""Grid-unaware model: read the per-tile state from a FOLLOW-camera frame with no camera/box information.

Run from the repo root:  PYTHONPATH=src:. python scope2_encoder/example_follow.py
"""
import torch

from overcooked_ai_py.mdp.overcooked_mdp import ObjectState, OvercookedGridworld, Recipe, SoupState
from overcooked_ai_py.visualization.renderer_3d import Renderer3D
from scope2_encoder.encoder import decode_state_boxfree, load_boxfree, to_input

Recipe.configure({})
mdp = OvercookedGridworld.from_layout_name("asymmetric_advantages")
state = mdp.get_standard_start_state()
state.players[0].set_object(ObjectState("onion", state.players[0].position))
state.players[0].orientation = (0, 1)
pot = mdp.get_pot_locations()[0]
state.objects[pot] = SoupState(pot, [ObjectState("onion", pot)] * 3, cooking_tick=8, cook_time=20)
grid = [[" " if c.isdigit() else c for c in row] for row in mdp.terrain_mtx]

r = Renderer3D(mdp, width=224, height=224, ss=2, camera="follow", follow_smooth=0.0)  # as in training
img = r.render(state)

enc, head = load_boxfree("scope2_encoder/cnn8_follow_boxfree_224.pt")
enc.eval(); head.eval()
with torch.no_grad():
    print("feature map for a policy:", tuple(enc(to_input(img)).shape))  # (1, 256, 28, 28)

pred = decode_state_boxfree(enc, head, img, grid)  # image only: no renderer camera, no tile boxes
for y in range(len(grid)):
    row = []
    for x in range(len(grid[0])):
        if pred["player"][y, x] != "none":
            row.append(f"{pred['player'][y, x]}:{pred['orient'][y, x]}/{pred['held'][y, x]}")
        elif pred["terrain"][y, x] == "pot":
            row.append(f"pot:{pred['pot_status'][y, x]}")
        else:
            row.append(pred["terrain"][y, x])
    print("  " + " | ".join(f"{c:16s}" for c in row))
print("\nground truth: p0 at", state.players[0].position, "holding onion, facing S; p1 at", state.players[1].position,
      "; pot", pot, "cooking")
