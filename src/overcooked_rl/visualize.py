"""Render saved trajectories with the 3D renderer: MP4 video + contact sheet of key moments.

    uv run python -m overcooked_rl.visualize data/trajectories/cramped_room/claude_interactive/ep_00000.npz \\
        --out renders/claude_play --camera fixed
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from overcooked_rl.envs import EnvConfig, make_mdp
from overcooked_rl.evaluate import render_video
from overcooked_rl.trajectory import load_episode


def key_frames(ep, n=8):
    """Timesteps worth showing: start, each 'started cooking'/'delivered' moment (subsampled), end."""
    states, rewards = ep["states"], ep["rewards"]
    deliveries = [t + 1 for t, r in enumerate(rewards) if r > 0]
    cook_starts = []
    for t in range(1, len(states)):
        for pos, o in states[t].objects.items():
            prev = states[t - 1].objects.get(pos)
            if o.name == "soup" and o.is_cooking and not (prev is not None and prev.is_cooking):
                cook_starts.append(t)
    events = sorted(set(cook_starts[:2] + deliveries[:2] + [t - 6 for t in deliveries[:1]]))
    picks = [0] + events + [len(states) - 1]
    if len(picks) < n:  # pad with evenly spaced frames
        extra = np.linspace(0, len(states) - 1, n - len(picks) + 2).astype(int)[1:-1]
        picks = sorted(set(picks) | set(extra.tolist()))
    return picks[:n]


def contact_sheet(ep, path, size=(320, 240), cols=4, camera="fixed"):
    import imageio.v2 as imageio

    from overcooked_ai_py.visualization.renderer_3d import Renderer3D

    m = ep["meta"]
    mdp = make_mdp(EnvConfig(m["layout"], m["horizon"], m["old_dynamics"]))
    r = Renderer3D(mdp, width=size[0], height=size[1], ss=2, camera=camera)
    score = np.concatenate([[0.0], np.cumsum(ep["rewards"])])
    tiles = [r.render(ep["states"][t], hud={"score": int(score[t]), "time_left": len(ep["states"]) - 1 - t})
             for t in key_frames(ep, cols * 2)]
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.concatenate(tiles[i:i + cols], 1) for i in range(0, len(tiles), cols)]
    imageio.imwrite(path, np.concatenate(rows, 0))
    return path


def policy_view_video(ep, size, path, scale=4, fps=6):
    """[chef 0's view | chef 1's view], each upscaled `scale`x (nearest) so pixels stay visible."""
    import imageio.v2 as imageio

    from overcooked_rl.trajectory import render_pixels

    views = render_pixels(ep, size, ego=True)  # (T+1, 2, S, S, 3)
    gap = np.full((size, 2, 3), 255, np.uint8)
    frames = [np.kron(np.concatenate([v[0], gap, v[1]], 1), np.ones((scale, scale, 1), np.uint8)) for v in views]
    imageio.mimsave(path, frames, fps=fps, quality=8, macro_block_size=8)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("episodes", nargs="+")
    p.add_argument("--out", default="renders/trajectories")
    p.add_argument("--camera", default="fixed", choices=["fixed", "follow"])
    p.add_argument("--size", type=int, nargs=2, default=[640, 480])
    p.add_argument("--substeps", type=int, default=2, help="interpolated frames per game step")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--policy-view", type=int, default=0, metavar="S",
                   help="also write a video of the SxS ego observations a pixel policy sees (e.g. 64)")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for path in a.episodes:
        ep = load_episode(path, with_states=True)
        m = ep["meta"]
        source = str(m.get("source", "ep")).replace(":", "_").replace("/", "_")
        stem = f"{m['layout']}_{source}_{os.path.splitext(os.path.basename(path))[0]}"
        sheet = contact_sheet(ep, os.path.join(a.out, stem + "_sheet.png"), camera=a.camera)
        print(f"{path}: return {m['sparse_return']:.0f} ({m['soups_delivered']} soups) -> {sheet}")
        if not a.no_video:
            mdp = make_mdp(EnvConfig(m["layout"], m["horizon"], m["old_dynamics"]))
            vid = render_video(mdp, [(ep["states"], ep["rewards"])], os.path.join(a.out, stem + ".mp4"),
                               size=tuple(a.size), substeps=a.substeps, camera=a.camera)
            print(f"  video -> {vid}")
        if a.policy_view:
            vid = policy_view_video(ep, a.policy_view, os.path.join(a.out, stem + f"_policy_view{a.policy_view}.mp4"))
            print(f"  policy view -> {vid}")


if __name__ == "__main__":
    main()
